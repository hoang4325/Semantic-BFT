"""Stronger threat models for ATSA robustness evaluation (zero modifications to core files).

Implements:
1. ``ContentAdaptiveNetwork(AsyncNetwork)``: content-adaptive asynchronous scheduler that orders
   message delivery using payload vertex proximity to ``ground_truth`` while strictly guaranteeing
   eventual delivery (all delays finite and bounded by ``max_delay``).
2. ``AdaptivePhase2ByzantineNode(ByzantineNode)``: adaptive Phase-2 adversary that observes
   RB-delivered values of round ``r`` and dynamically re-selects its round ``r+1`` vertex inside
   the observed honest convex hull to push the decision center maximally far from ``ground_truth``.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable, Sequence

from .atsa import ATSAConfig, ByzantineNode, InitMessage, WitnessMessage
from .bracha_rb import KIND_ECHO, KIND_READY, KIND_VAL, RBMessage
from .network import AsyncNetwork
from .tree_ops import RootedTree, depth, distance, safe_area, shallow_center, tree_convex_hull


def _extract_payload_vertices(payload: Any) -> list[Any]:
    """Extract semantic tree vertex/vertices carried by an ATSA protocol message."""
    if isinstance(payload, InitMessage):
        return [payload.vertex]
    if isinstance(payload, RBMessage):
        return [payload.value]
    if isinstance(payload, WitnessMessage):
        return [v for _sid, v in payload.witness]
    return []


class ContentAdaptiveNetwork(AsyncNetwork):
    """Content-aware, receiver-uniform asynchronous scheduler subclassing ``AsyncNetwork``.

    Prioritizes Byzantine messages and honest messages diverging from ``ground_truth`` while delaying
    ``ground_truth``-aligned honest messages up to a finite ``max_delay`` bound, so every sent message
    is still guaranteed to be delivered eventually.

    Scope limitation (documented in ``docs/threat_model.md``): ``_sample_delay`` depends on message
    content and sender identity, NOT on the receiver ID. Hence all honest nodes observe the same
    content-dependent delay distribution rather than tailored receiver-specific asymmetric quorums.
    """

    def __init__(
        self,
        num_nodes: int,
        seed: int = 0,
        scheduler_mode: str = "adversarial_async",
        byzantine_ids: Iterable[int] = (),
        tree: RootedTree | None = None,
        ground_truth: Any = None,
        max_delay: float = 5.0,
    ) -> None:
        super().__init__(
            num_nodes=num_nodes,
            seed=seed,
            scheduler_mode="adversarial_async" if scheduler_mode == "adversarial_async" else "random_async",
            byzantine_ids=byzantine_ids,
        )
        self.tree: RootedTree | None = tree
        self.ground_truth: Any = ground_truth
        self.max_delay: float = max(0.5, float(max_delay))
        self.delays_by_category: dict[str, list[float]] = {
            "byzantine": [],
            "honest_aligned": [],
            "honest_divergent": [],
            "other": [],
        }
        self._pending_msg: Any = None

    def _sample_delay(self, sender: int, receiver: int) -> float:
        del receiver
        return self._sample_content_delay(sender, self._pending_msg)

    def _sample_content_delay(self, sender: int, payload: Any) -> float:
        if sender in self.byzantine_ids:
            d = 0.005 + self._rng.uniform(0.0, 0.035)
            self.delays_by_category["byzantine"].append(d)
            return min(d, self.max_delay)

        if self.tree is not None and self.ground_truth is not None and self.ground_truth in self.tree:
            verts = [v for v in _extract_payload_vertices(payload) if v in self.tree]
            if verts:
                avg_dist = sum(distance(self.tree, v, self.ground_truth) for v in verts) / len(verts)
                if avg_dist <= 0.5:
                    # Honest message supporting ground_truth: push toward back of finite window.
                    lo = 0.55 * self.max_delay
                    d = lo + self._rng.uniform(0.0, self.max_delay - lo)
                    self.delays_by_category["honest_aligned"].append(d)
                    return min(d, self.max_delay)
                # Honest message supporting a divergent/shallower vertex: deliver early to bias quorum slices.
                d = 0.05 + self._rng.uniform(0.0, 0.20)
                self.delays_by_category["honest_divergent"].append(d)
                return min(d, self.max_delay)

        d = 0.25 + self._rng.uniform(0.0, 0.75)
        self.delays_by_category["other"].append(d)
        return min(d, self.max_delay)

    def send(self, sender: int, receiver: int, msg: Any) -> float:
        self._pending_msg = msg
        try:
            return super().send(sender, receiver, msg)
        finally:
            self._pending_msg = None


class AdaptivePhase2ByzantineNode(ByzantineNode):
    """Round-2+ adaptive Phase-2 Byzantine adversary reacting to observed round-``r`` RB deliveries.

    Tracks ``READY`` counts across ``(round_idx, origin, value)`` to identify RB-delivered values
    in round ``r`` (``READY >= 2f + 1``) and dynamically re-selects its round ``r + 1`` proposal
    inside the observed honest convex hull to maximize the distance from ``ground_truth`` to the
    resulting ``shallow_center(safe_area(...))``.

    Scope limitation (documented in ``docs/threat_model.md``): Round 1 uses a static initial target
    and adaptation begins from Round 2 onward. In addition, ``on_message`` deliberately omits
    ``super().on_message(...)``, so corrupt nodes do not emit ECHO/READY for honest Bracha RB
    instances (equivalent to crash-silent participation in honest RB instances, which is valid
    Byzantine behavior but weaker than an active RB-echoing adaptive adversary).
    """

    def __init__(
        self,
        node_id: int,
        tree: RootedTree,
        config: ATSAConfig,
        network: AsyncNetwork,
        honest_ids: tuple[int, ...],
        outside_hull_vertices: tuple[Any, ...],
        attack_plan: Any,
        ground_truth: Any = None,
        seed: int = 0,
    ) -> None:
        super().__init__(
            node_id=node_id,
            tree=tree,
            config=config,
            network=network,
            honest_ids=honest_ids,
            outside_hull_vertices=outside_hull_vertices,
            seed=seed,
        )
        self.attack_plan = attack_plan
        self.ground_truth = ground_truth if ground_truth is not None else attack_plan.ground_truth
        self._honest_set = set(honest_ids)
        self._ready_senders: dict[tuple[int, int, Any], set[int]] = defaultdict(set)
        self._delivered_by_round: dict[int, dict[int, Any]] = defaultdict(dict)
        self._broadcast_rounds: set[int] = set()
        self.round_targets_chosen: dict[int, Any] = {}

    def _broadcast_round_value(self, round_idx: int, target_v: Any) -> None:
        if round_idx in self._broadcast_rounds or round_idx < 1 or round_idx > self.R:
            return
        self._broadcast_rounds.add(round_idx)
        self.round_targets_chosen[round_idx] = target_v
        self.network.broadcast(self.node_id, RBMessage(KIND_VAL, round_idx, self.node_id, target_v))
        self.network.broadcast(self.node_id, RBMessage(KIND_ECHO, round_idx, self.node_id, target_v))
        self.network.broadcast(self.node_id, RBMessage(KIND_READY, round_idx, self.node_id, target_v))

    def _choose_adaptive_target(self, round_idx: int) -> Any:
        """Select a vertex in ``conv_T(delivered_r)`` pushing ``shallow_center(SafeArea)`` farthest from GT."""
        delivered = self._delivered_by_round.get(round_idx, {})
        honest_deliv = {sid: v for sid, v in delivered.items() if sid in self._honest_set and v in self.tree}
        if not honest_deliv:
            return self.attack_plan.phase2_targets_by_byz.get(
                self.node_id, (self.tree.root, self.tree.root)
            )[0]

        conv_r = tree_convex_hull(self.tree, honest_deliv.values())
        gt = self.ground_truth if self.ground_truth in self.tree else self.tree.root
        f = self.config.f
        n = self.config.n
        honest_pairs = [(sid, v) for sid, v in sorted(honest_deliv.items())]
        keep_honest = max(1, min(len(honest_pairs), n - 2 * f))
        # Prioritize honest votes farthest from ground_truth in the adversarial slice.
        honest_pairs.sort(key=lambda kv: (-distance(self.tree, kv[1], gt), str(kv[1]), kv[0]))
        sliced_honest = honest_pairs[:keep_honest]

        best_v: Any = None
        best_score: tuple[int, int, int, str] | None = None
        byz_placeholder_ids = tuple(-(k + 1) for k in range(max(1, f)))
        for cand in sorted(conv_r, key=str):
            sim_votes = sliced_honest + [(bid, cand) for bid in byz_placeholder_ids]
            if len(sim_votes) >= 2 * f + 1:
                H_sim = safe_area(self.tree, sim_votes, f)
                center = shallow_center(self.tree, H_sim)
            else:
                center = cand
            score = (
                distance(self.tree, center, gt),
                distance(self.tree, cand, gt),
                depth(self.tree, cand),
                str(cand),
            )
            if best_score is None or score > best_score:
                best_score = score
                best_v = cand
        return best_v if best_v is not None else self.tree.root

    def start(self) -> None:
        if self.config.use_phase1:
            init_map = self.attack_plan.phase1_init_by_byz.get(self.node_id)
            if init_map:
                self.network.send_equivocating(self.node_id, init_map)

        # Round 1 uses the initial whitebox Phase-2 target; rounds 2..R adapt to observed deliveries.
        v_r1, _ = self.attack_plan.phase2_targets_by_byz.get(
            self.node_id, (self.tree.root, self.tree.root)
        )
        self._broadcast_round_value(1, v_r1)

    def on_message(self, sender: int, msg: Any) -> None:
        if isinstance(msg, RBMessage):
            r = int(msg.tag)
            if msg.kind == KIND_READY:
                key = (r, msg.broadcaster, msg.value)
                self._ready_senders[key].add(sender)
                if len(self._ready_senders[key]) >= 2 * self.config.f + 1:
                    if msg.broadcaster not in self._delivered_by_round[r]:
                        self._delivered_by_round[r][msg.broadcaster] = msg.value

            # Trigger adaptive round r+1 target selection once enough round-r values are RB-delivered.
            next_r = r + 1
            if next_r <= self.R and next_r not in self._broadcast_rounds:
                honest_deliv_cnt = sum(
                    1 for sid in self._delivered_by_round[r] if sid in self._honest_set
                )
                threshold = max(1, min(len(self._honest_set), self.config.n - 2 * self.config.f))
                if honest_deliv_cnt >= threshold:
                    v_next = self._choose_adaptive_target(r)
                    self._broadcast_round_value(next_r, v_next)

            # Also emit a valid round-r witness biased away from ground_truth once n - f deliveries exist.
            if len(self._delivered_by_round[r]) >= self.config.n - self.config.f:
                gt = self.ground_truth if self.ground_truth in self.tree else self.tree.root
                items = sorted(
                    self._delivered_by_round[r].items(),
                    key=lambda kv: (-distance(self.tree, kv[1], gt), kv[0]),
                )[: self.config.n - self.config.f]
                self.network.broadcast(self.node_id, WitnessMessage(r, tuple(items)))
        elif isinstance(msg, WitnessMessage):
            # If honest nodes already moved ahead to round r while we haven't broadcast r yet, adapt now.
            r = msg.round_idx
            if r >= 2 and r <= self.R and r not in self._broadcast_rounds:
                v_adapt = self._choose_adaptive_target(r - 1)
                self._broadcast_round_value(r, v_adapt)
