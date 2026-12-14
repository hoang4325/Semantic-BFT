"""Asynchronous Tree Semantic Agreement (ATSA) 2-phase protocol and baseline."""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Any, Callable, Hashable, Iterable, Literal, Mapping, NamedTuple

from .bracha_rb import (
    KIND_ECHO,
    KIND_READY,
    KIND_VAL,
    BrachaRBNode,
    RBMessage,
    echo_threshold,
)
from .network import AsyncNetwork, SchedulerMode
from .tree_ops import (
    RootedTree,
    Vertex,
    depth,
    diameter,
    is_connected_subtree,
    lca_set,
    project,
    safe_area,
    shallow_center,
    tree_convex_hull,
)

WaitMode = Literal["strict", "optimistic"]
ByzantineStrategy = Literal["equivocate_and_forge", "split_equivocate", "silent", "mixed"]


@dataclass(frozen=True, slots=True)
class SafeEvidence:
    """Evidence item retained after mapping to its projected vertex in SafeArea H_i."""

    sender_id: int
    vertex: Any
    evidence: Any
    projected_vertex: Any

    @property
    def projected_leaf(self) -> Any:
        """Backward-compatible alias for ``projected_vertex``."""
        return self.projected_vertex


class InitMessage(NamedTuple):
    """Phase 1 plain all-to-all INIT message (no Reliable Broadcast)."""

    vertex: Any
    evidence: Any


class WitnessMessage(NamedTuple):
    """Phase 2 round-r WITNESS message carrying >= n - f RB-delivered pairs."""

    round_idx: int
    witness: tuple[tuple[int, Any], ...]


RefineFn = Callable[[RootedTree, set[Any], list[SafeEvidence], random.Random], Any]


def default_mock_refine_fn(
    tree: RootedTree,
    H_i: set[Any],
    E_safe: list[SafeEvidence],
    rng: random.Random,
) -> Any:
    """Mock LLM refinement that actively tests projection robustness.

    Half of the time, samples a vertex strictly outside ``H_i`` (when ``U \\ H_i``
    is non-empty) so tests strictly verify that deterministic ``Project(T, x_hat, H_i)``
    guarantees Strong Tree-Convex Validity regardless of arbitrary LLM output.
    """
    outside = [v for v in tree.vertices if v not in H_i]
    if outside and rng.random() < 0.5:
        return rng.choice(outside)
    return rng.choice(tree.vertices)


def filter_safe_evidence(
    tree: RootedTree,
    H_i: set[Any],
    items: Iterable[tuple[int, Any, Any]],
    balanced_sampling: bool = False,
    max_per_branch: int | None = None,
    rng: random.Random | None = None,
    f: int = 0,
) -> list[SafeEvidence]:
    """Filter and group Phase 1 evidence into ``E_safe`` by projected vertex in ``H_i``.

    Strict out-of-``H_i`` filtering rules (eliminating uncorroborated / out-of-hull votes):
    1. Let ``r_H`` be the unique shallowest vertex (root) of connected subtree ``H_i``.
       By Tukey depth, the exterior ``U \\ T_{r_H}`` contains at most ``f`` votes in total
       and was rejected when ``H_i`` descended to ``r_H``. Every item with ``x_j not in T_{r_H}``
       (``not tree.is_ancestor(r_H, x_j)``) is strictly discarded.
    2. For remaining items ``x_j in T_{r_H}``, map ``u = Project(T, x_j, H_i) in H_i``:
       - Votes directly inside ``H_i`` (``x_j == u``) are retained.
       - Votes strictly outside ``H_i`` (``x_j != u``, lying in rejected child subtrees below
         ``u``) are retained ONLY when at least ``f + 1`` such out-of-``H_i`` votes project
         onto ``u`` (guaranteeing >= 1 honest vote among them, as in symmetric leaf-split
         ``H_i = {A, r, B}`` or vertical-chain dissent ``H_i = {r, A}``). Any uncorroborated
         side-branch group of size ``<= f`` (such as <= f Byzantine out-of-hull votes
         projecting onto an internal bridge vertex of ``H_i``) is discarded 100%.
    3. Non-emptiness invariant: for any bottom-most leaf ``u_leaf`` of ``H_i`` (which has no
       children in ``H_i``), Tukey depth guarantees ``|M_i cap T_{u_leaf}| = a + b >= f + 1``,
       where ``a`` is the count at ``u_leaf`` and ``b`` is the count strictly below ``u_leaf``.
       If ``b <= f``, then ``a >= 1``, so ``E_safe`` is mathematically guaranteed non-empty.
    4. When ``balanced_sampling=True``, each surviving projected group ``u`` is capped at
       ``max_per_branch`` (if provided) or balanced evenly to the smallest surviving group size.
       Strong Tree-Convex Validity is enforced by ``Project(T, x_hat, H_i)``.
    """
    if max_per_branch is not None and max_per_branch < 1:
        raise ValueError(f"max_per_branch must be >= 1, got {max_per_branch}.")
    if f < 0:
        raise ValueError(f"f must be >= 0, got {f}.")
    if not is_connected_subtree(tree, H_i):
        raise ValueError("H_i must be a non-empty connected subtree of tree.")

    r_H = min(H_i, key=lambda v: depth(tree, v))
    in_hi_by_vertex: dict[Any, list[SafeEvidence]] = {}
    out_hi_by_vertex: dict[Any, list[SafeEvidence]] = {}

    for sender_id, x_j, e_j in items:
        # Rule 1: discard any vote outside the subtree T_{r_H} rooted at shallowest vertex of H_i.
        if not tree.is_ancestor(r_H, x_j):
            continue
        u = project(tree, x_j, H_i)
        item = SafeEvidence(sender_id=sender_id, vertex=x_j, evidence=e_j, projected_vertex=u)
        if x_j in H_i:
            in_hi_by_vertex.setdefault(u, []).append(item)
        else:
            out_hi_by_vertex.setdefault(u, []).append(item)

    by_vertex: dict[Any, list[SafeEvidence]] = {}
    for u, grp in in_hi_by_vertex.items():
        by_vertex.setdefault(u, []).extend(grp)
    # Rule 2: admit out-of-H_i votes projecting to u iff corroborated by >= f + 1 votes.
    for u, grp in out_hi_by_vertex.items():
        if len(grp) >= f + 1:
            by_vertex.setdefault(u, []).extend(grp)

    if not by_vertex:
        return []

    if not balanced_sampling:
        kept = [item for grp in by_vertex.values() for item in grp]
        kept.sort(key=lambda ev: ev.sender_id)
        return kept

    min_count = min(len(grp) for grp in by_vertex.values())
    balanced: list[SafeEvidence] = []
    for u in tree.vertices:
        grp = by_vertex.get(u)
        if not grp:
            continue
        take = min(len(grp), max_per_branch) if max_per_branch is not None else min_count
        if rng is not None and len(grp) > take:
            sampled = rng.sample(grp, take)
            sampled.sort(key=lambda ev: ev.sender_id)
            balanced.extend(sampled)
        else:
            ordered = sorted(grp, key=lambda ev: ev.sender_id)
            balanced.extend(ordered[:take])

    return balanced


def compute_phase2_rounds(tree: RootedTree) -> int:
    """Return R = ceil(log2(Diameter(T))) if Diameter(T) >= 2, else 0."""
    diam = diameter(tree)
    if diam < 2:
        return 0
    return math.ceil(math.log2(diam))


@dataclass(frozen=True, slots=True)
class ATSAConfig:
    """Configuration for ATSA and Nowak-Rybicki pure baseline simulations."""

    n: int
    f: int
    tau: int = 1
    wait_mode: WaitMode = "strict"
    optimistic_wait_delta: float = 15.0
    balanced_sampling: bool = False
    max_evidence_per_branch: int | None = None
    scheduler_mode: SchedulerMode = "adversarial_async"
    seed: int = 0
    use_phase1: bool = True
    enable_projection: bool = True
    byzantine_strategy: ByzantineStrategy = "equivocate_and_forge"

    def __post_init__(self) -> None:
        if self.f < 0 or self.n < 3 * self.f + 1:
            raise ValueError(
                f"ATSA requires f >= 0 and n >= 3f + 1; got n={self.n}, f={self.f}."
            )
        if self.tau < 0:
            raise ValueError(f"tau must be >= 0, got {self.tau}.")
        if self.wait_mode not in ("strict", "optimistic"):
            raise ValueError(f"Invalid wait_mode: {self.wait_mode!r}.")
        if self.optimistic_wait_delta < 0.0:
            raise ValueError("optimistic_wait_delta must be >= 0.")


class HonestATSANode:
    """Honest node executing 2-phase Refine-then-Agree (or Phase-2-only baseline).

    Exact Non-Degradation Fallback (Phase 1):
    - When triggered (``len(H_i) >= 2`` and ``min_depth(H_i) < tau``), the node invokes
      ``refine_fn`` and deterministically projects ``x_prime = project(tree, x_hat, H_i)``
      so ``x_prime in H_i <= conv_T(X_H)``.
    - When not triggered, the node passes through ``x_prime = self.x_i`` unchanged into
      Phase 2 without projecting onto the non-witnessed Phase 1 slice ``H_i``. This eliminates
      premature singleton-projection collapse at tight slack (e.g., ``n = 3f + 2``) while
      preserving Strong Tree-Convex Validity because ``x_i in X_H <= conv_T(X_H)``.
    """

    def __init__(
        self,
        node_id: int,
        tree: RootedTree,
        config: ATSAConfig,
        network: AsyncNetwork,
        initial_vertex: Any,
        evidence: Any = None,
        refine_fn: RefineFn | None = None,
        refine_seed: int = 0,
    ) -> None:
        if initial_vertex not in tree:
            raise ValueError(f"Initial vertex {initial_vertex!r} not in tree.")

        self.node_id: int = node_id
        self.tree: RootedTree = tree
        self.config: ATSAConfig = config
        self.network: AsyncNetwork = network
        self.x_i: Any = initial_vertex
        self.evidence: Any = evidence
        self.refine_fn: RefineFn = refine_fn if refine_fn is not None else default_mock_refine_fn
        self._rng: random.Random = random.Random(refine_seed)

        self.R: int = compute_phase2_rounds(tree)
        self.quorum_size: int = config.n - config.f

        # Phase 1 state
        self.phase1_multiset: dict[int, Any] = {}
        self._phase1_items: dict[int, tuple[int, Any, Any]] = {}
        self._phase1_timer_scheduled: bool = False
        self._phase1_done: bool = False
        self.safe_area_phase1: set[Any] | None = None
        self.e_safe: list[SafeEvidence] | None = None
        self.triggered: bool = False
        self.refine_calls: int = 0
        self.phase2_refine_calls: int = 0
        self.x_hat: Any = None
        self.x_prime: Any = None

        # Phase 2 state
        self._in_phase2: bool = False
        self.v_i: Any = initial_vertex
        self.current_round: int = 0
        self.rounds_completed: int = 0
        self.decision: Any = None
        self.decided: bool = False
        self.round_safe_areas: dict[int, set[Any]] = {}

        self._rb_delivered: dict[int, dict[int, Any]] = {r: {} for r in range(1, self.R + 1)}
        self._witness_sent: dict[int, bool] = {r: False for r in range(1, self.R + 1)}
        self._accepted_witnesses: dict[int, dict[int, tuple[tuple[int, Any], ...]]] = {
            r: {} for r in range(1, self.R + 1)
        }
        self._pending_witnesses: dict[int, dict[int, tuple[tuple[int, Any], ...]]] = {
            r: {} for r in range(1, self.R + 1)
        }

        self.rb: BrachaRBNode = BrachaRBNode(
            node_id=node_id,
            n=config.n,
            f=config.f,
            network=network,
            on_deliver=self._on_rb_deliver,
            value_validator=self._is_valid_vertex,
        )

    def _is_valid_vertex(self, value: Any) -> bool:
        return value in self.tree

    def start(self) -> None:
        """Initiate protocol execution (Phase 1 if enabled, else Phase 2 directly)."""
        if self.config.use_phase1:
            self.network.broadcast(self.node_id, InitMessage(self.x_i, self.evidence))
        else:
            self._phase1_done = True
            self.x_prime = self.x_i
            self._enter_phase2(self.x_i)

    def on_message(self, sender: int, msg: Any) -> None:
        """Dispatch incoming network messages."""
        if isinstance(msg, RBMessage):
            tag = msg.tag
            if not (isinstance(tag, int) and not isinstance(tag, bool) and 1 <= tag <= self.R):
                return
            self.rb.handle_message(sender, msg)
            return

        if isinstance(msg, InitMessage):
            self._handle_init(sender, msg)
            return

        if isinstance(msg, WitnessMessage):
            self._handle_witness(sender, msg)

    def on_timer(self, payload: Any) -> None:
        """Handle local timers (used for optimistic Phase 1 waiting)."""
        if payload == "phase1_optimistic" and not self._phase1_done:
            self._finalize_phase1()

    def _handle_init(self, sender: int, msg: InitMessage) -> None:
        if not self.config.use_phase1 or self._phase1_done:
            return
        if not (0 <= sender < self.config.n):
            return
        if sender in self.phase1_multiset:
            return
        if msg.vertex not in self.tree:
            return

        self.phase1_multiset[sender] = msg.vertex
        self._phase1_items[sender] = (sender, msg.vertex, msg.evidence)
        count = len(self.phase1_multiset)

        if self.config.wait_mode == "strict":
            if count == self.quorum_size:
                self._finalize_phase1()
        else:
            if count == self.config.n:
                self._finalize_phase1()
            elif count >= self.quorum_size and not self._phase1_timer_scheduled:
                self._phase1_timer_scheduled = True
                self.network.schedule_timer(
                    self.node_id, self.config.optimistic_wait_delta, "phase1_optimistic"
                )

    def _finalize_phase1(self) -> None:
        if self._phase1_done:
            return
        self._phase1_done = True

        H_i = safe_area(self.tree, self.phase1_multiset, self.config.f)
        self.safe_area_phase1 = H_i

        min_depth = min(depth(self.tree, u) for u in H_i)
        if len(H_i) >= 2 and min_depth < self.config.tau:
            self.triggered = True
            E_safe = filter_safe_evidence(
                tree=self.tree,
                H_i=H_i,
                items=self._phase1_items.values(),
                balanced_sampling=self.config.balanced_sampling,
                max_per_branch=self.config.max_evidence_per_branch,
                rng=self._rng,
                f=self.config.f,
            )
            self.e_safe = E_safe
            self.refine_calls += 1
            x_hat = self.refine_fn(self.tree, H_i, E_safe, self._rng)
            if x_hat not in self.tree:
                raise ValueError(f"refine_fn returned non-tree vertex {x_hat!r}.")
            self.x_hat = x_hat
            x_prime = (
                project(self.tree, x_hat, H_i)
                if self.config.enable_projection
                else x_hat
            )
        else:
            self.triggered = False
            x_prime = self.x_i

        self.x_prime = x_prime
        self._enter_phase2(x_prime)

    def _enter_phase2(self, start_vertex: Any) -> None:
        self._in_phase2 = True
        self.v_i = start_vertex

        if self.R == 0:
            self.rounds_completed = 0
            self.decision = self.v_i
            self.decided = True
            return

        self.current_round = 1
        self.rb.rb_broadcast(1, self.v_i)
        self._try_progress_phase2()

    def _on_rb_deliver(self, tag: Any, broadcaster: int, value: Any) -> None:
        if not isinstance(tag, int) or not (1 <= tag <= self.R):
            return
        delivered_map = self._rb_delivered[tag]
        if broadcaster in delivered_map:
            return
        delivered_map[broadcaster] = value
        if self._in_phase2 and not self.decided:
            self._try_progress_phase2()

    def _is_structurally_valid_witness(self, witness: Any) -> bool:
        if not isinstance(witness, tuple) or len(witness) < self.quorum_size:
            return False
        seen_p: set[int] = set()
        n = self.config.n
        tree = self.tree
        for entry in witness:
            if not isinstance(entry, tuple) or len(entry) != 2:
                return False
            p, v = entry
            if not isinstance(p, int) or not (0 <= p < n):
                return False
            if p in seen_p or v not in tree:
                return False
            seen_p.add(p)
        return True

    def _is_witness_delivered(self, r: int, witness: tuple[tuple[int, Any], ...]) -> bool:
        delivered_r = self._rb_delivered[r]
        if len(delivered_r) < len(witness):
            return False
        for p, v in witness:
            if delivered_r.get(p) != v:
                return False
        return True

    def _handle_witness(self, sender: int, msg: WitnessMessage) -> None:
        if self.decided:
            return
        if not (0 <= sender < self.config.n):
            return
        r = msg.round_idx
        if not isinstance(r, int) or not (1 <= r <= self.R):
            return
        if sender in self._accepted_witnesses[r] or sender in self._pending_witnesses[r]:
            return
        if not self._is_structurally_valid_witness(msg.witness):
            return

        # Buffer by (round, sender) even when r > current_round or node is still in Phase 1.
        self._pending_witnesses[r][sender] = msg.witness
        if self._in_phase2:
            self._try_progress_phase2()

    def _try_progress_phase2(self) -> None:
        while self._in_phase2 and not self.decided:
            r = self.current_round
            if r < 1 or r > self.R:
                break

            delivered_r = self._rb_delivered[r]
            if not self._witness_sent[r] and len(delivered_r) >= self.quorum_size:
                self._witness_sent[r] = True
                w_i = tuple(delivered_r.items())
                self.network.broadcast(self.node_id, WitnessMessage(r, w_i))

            accepted = self._accepted_witnesses[r]
            pending_r = self._pending_witnesses[r]
            if len(accepted) < self.quorum_size and pending_r:
                for sender, witness in list(pending_r.items()):
                    if sender in accepted:
                        del pending_r[sender]
                        continue
                    if self._is_witness_delivered(r, witness):
                        accepted[sender] = witness
                        del pending_r[sender]

            if len(accepted) < self.quorum_size:
                break

            # U_i = union of accepted witnesses, deduplicated by broadcaster sender_id.
            union_votes: dict[int, Any] = {}
            for witness in accepted.values():
                for p, v in witness:
                    if p in union_votes and union_votes[p] != v:
                        raise AssertionError(
                            f"Inconsistent RB-delivered pair for broadcaster {p} in round {r}: "
                            f"{union_votes[p]!r} vs {v!r}"
                        )
                    union_votes[p] = v

            H_i_r = safe_area(self.tree, union_votes, self.config.f)
            self.round_safe_areas[r] = H_i_r
            self.v_i = shallow_center(self.tree, H_i_r)
            self.rounds_completed = r

            if r == self.R:
                self.decision = self.v_i
                self.decided = True
                break

            self.current_round = r + 1
            self.rb.rb_broadcast(self.current_round, self.v_i)


class ByzantineNode:
    """Adversarial Byzantine node supporting equivocation and out-of-hull forgery."""

    def __init__(
        self,
        node_id: int,
        tree: RootedTree,
        config: ATSAConfig,
        network: AsyncNetwork,
        honest_ids: tuple[int, ...],
        outside_hull_vertices: tuple[Any, ...],
        seed: int = 0,
    ) -> None:
        self.node_id: int = node_id
        self.tree: RootedTree = tree
        self.config: ATSAConfig = config
        self.network: AsyncNetwork = network
        self.honest_ids: tuple[int, ...] = honest_ids
        self.outside_hull_vertices: tuple[Any, ...] = (
            outside_hull_vertices if outside_hull_vertices else (tree.root,)
        )
        self._rng: random.Random = random.Random(seed)
        self.R: int = compute_phase2_rounds(tree)
        self.quorum_size: int = config.n - config.f

        self._rb_delivered: dict[int, dict[int, Any]] = {r: {} for r in range(1, self.R + 1)}
        self._witness_sent: dict[int, bool] = {r: False for r in range(1, self.R + 1)}
        self.rb: BrachaRBNode = BrachaRBNode(
            node_id=node_id,
            n=config.n,
            f=config.f,
            network=network,
            on_deliver=self._on_rb_deliver,
            value_validator=lambda v: v in self.tree,
        )

    def _pick_forged_vertex(self) -> Any:
        return self._rng.choice(self.outside_hull_vertices)

    def _pick_distinct_vertex(self, avoid: Any) -> Any:
        if len(self.tree.vertices) <= 1:
            return avoid
        candidates = [v for v in self.outside_hull_vertices if v != avoid]
        if not candidates:
            candidates = [v for v in self.tree.vertices if v != avoid]
        return self._rng.choice(candidates)

    def start(self) -> None:
        """Send proactive adversarial Phase 1 and Phase 2 messages."""
        strategy = self.config.byzantine_strategy
        if strategy == "silent":
            return

        # Phase 1: Equivocating INITs with forged out-of-hull / shallow vertices.
        if self.config.use_phase1:
            init_map: dict[int, InitMessage] = {}
            for rx in self.honest_ids:
                v_forged = self._pick_forged_vertex()
                init_map[rx] = InitMessage(v_forged, f"byz_forged_{self.node_id}_{rx}")
            self.network.send_equivocating(self.node_id, init_map)

        # Phase 2: Equivocate in Bracha RB across rounds 1..R.
        echo_thresh = echo_threshold(self.config.n, self.config.f)
        for r in range(1, self.R + 1):
            v_primary = self._pick_forged_vertex()
            v_alt = self._pick_distinct_vertex(v_primary)
            shuffled_honest = list(self.honest_ids)
            self._rng.shuffle(shuffled_honest)

            do_forge_deliver = strategy == "equivocate_and_forge" or (
                strategy == "mixed" and (r + self.node_id) % 2 == 0
            )
            if do_forge_deliver:
                # Send v_primary to echo_thresh - 1 honest nodes so 1 Byzantine ECHO hits
                # echo_thresh and forces RB_Deliver(v_primary), while equivocating v_alt
                # to the remaining honest nodes.
                primary_count = min(len(shuffled_honest), max(1, echo_thresh - 1))
                val_map: dict[int, RBMessage] = {}
                for idx, rx in enumerate(shuffled_honest):
                    chosen = v_primary if idx < primary_count else v_alt
                    val_map[rx] = RBMessage(KIND_VAL, r, self.node_id, chosen)
                self.network.send_equivocating(self.node_id, val_map)
                # Also proactively inject forged ECHO/READY to force delivery of out-of-hull v_primary.
                self.network.broadcast(
                    self.node_id, RBMessage(KIND_ECHO, r, self.node_id, v_primary)
                )
                self.network.broadcast(
                    self.node_id, RBMessage(KIND_READY, r, self.node_id, v_primary)
                )
            else:
                # Split honest targets evenly on VAL + equivocate ECHO/READY.
                half = len(shuffled_honest) // 2
                val_map = {}
                echo_map = {}
                ready_map = {}
                for idx, rx in enumerate(shuffled_honest):
                    chosen = v_primary if idx < half else v_alt
                    val_map[rx] = RBMessage(KIND_VAL, r, self.node_id, chosen)
                    echo_map[rx] = RBMessage(KIND_ECHO, r, self.node_id, chosen)
                    ready_map[rx] = RBMessage(KIND_READY, r, self.node_id, chosen)
                self.network.send_equivocating(self.node_id, val_map)
                self.network.send_equivocating(self.node_id, echo_map)
                self.network.send_equivocating(self.node_id, ready_map)

    def on_message(self, sender: int, msg: Any) -> None:
        if self.config.byzantine_strategy == "silent":
            return
        if isinstance(msg, RBMessage):
            # Track RB deliveries locally to craft valid-format equivocating witnesses.
            self.rb.handle_message(sender, msg)

    def _on_rb_deliver(self, tag: Any, broadcaster: int, value: Any) -> None:
        if not isinstance(tag, int) or not (1 <= tag <= self.R):
            return
        delivered_r = self._rb_delivered[tag]
        if broadcaster in delivered_r:
            return
        delivered_r[broadcaster] = value

        if self._witness_sent[tag] or len(delivered_r) < self.quorum_size:
            return
        self._witness_sent[tag] = True

        # Craft equivocating WITNESS messages preferring Byzantine delivered values + varied honest subsets.
        byz_items = [(p, v) for p, v in delivered_r.items() if p in self.network.byzantine_ids]
        honest_items = [(p, v) for p, v in delivered_r.items() if p not in self.network.byzantine_ids]

        witness_map: dict[int, WitnessMessage] = {}
        for idx, rx in enumerate(self.honest_ids):
            rotated = honest_items[idx % len(honest_items) :] + honest_items[: idx % len(honest_items)] if honest_items else []
            combined = tuple((byz_items + rotated)[: self.quorum_size])
            if len(combined) == self.quorum_size:
                witness_map[rx] = WitnessMessage(tag, combined)
        if witness_map:
            self.network.send_equivocating(self.node_id, witness_map)


@dataclass(frozen=True, slots=True)
class SimulationResult:
    """Complete result and telemetry from an ATSA or baseline simulation run."""

    tree: RootedTree
    config: ATSAConfig
    honest_ids: tuple[int, ...]
    byzantine_ids: tuple[int, ...]
    honest_inputs: dict[int, Any]
    convex_hull_honest: set[Any]
    lca_honest: Any
    expected_rounds: int
    decisions: dict[int, Any]
    nodes: dict[int, HonestATSANode]
    total_refine_calls: int
    total_phase2_refine_calls: int
    all_decided: bool
    network_messages_sent: int
    network_messages_delivered: int
    virtual_time: float


def _run_protocol(
    tree: RootedTree,
    honest_inputs: Mapping[int, Any],
    config: ATSAConfig,
    byzantine_ids: Iterable[int] | None = None,
    evidence_by_node: Mapping[int, Any] | None = None,
    refine_fn: RefineFn | None = None,
) -> SimulationResult:
    if byzantine_ids is None:
        byz_ids = tuple(range(config.n - config.f, config.n))
    else:
        byz_ids = tuple(sorted(set(byzantine_ids)))

    if len(byz_ids) > config.f:
        raise ValueError(f"Expected at most f={config.f} Byzantine nodes, got {len(byz_ids)}.")

    byz_set = set(byz_ids)
    honest_ids = tuple(nid for nid in range(config.n) if nid not in byz_set)
    if set(honest_inputs.keys()) != set(honest_ids):
        raise ValueError(
            f"honest_inputs keys {sorted(honest_inputs.keys())} must match honest_ids {list(honest_ids)}."
        )

    conv_h = tree_convex_hull(tree, honest_inputs.values())
    lca_h = lca_set(tree, honest_inputs.values())
    outside_hull = tuple(v for v in tree.vertices if v not in conv_h)
    if not outside_hull:
        # Fallback if honest inputs already span the entire tree.
        outside_hull = (tree.root,)

    net = AsyncNetwork(
        num_nodes=config.n,
        seed=config.seed,
        scheduler_mode=config.scheduler_mode,
        byzantine_ids=byz_ids,
    )

    honest_nodes: dict[int, HonestATSANode] = {}
    for nid in honest_ids:
        ev = evidence_by_node[nid] if evidence_by_node and nid in evidence_by_node else f"ev_{nid}"
        node = HonestATSANode(
            node_id=nid,
            tree=tree,
            config=config,
            network=net,
            initial_vertex=honest_inputs[nid],
            evidence=ev,
            refine_fn=refine_fn,
            refine_seed=(config.seed * 1009 + nid * 37 + 13),
        )
        honest_nodes[nid] = node
        net.register_handler(nid, node.on_message, node.on_timer)

    byz_nodes: dict[int, ByzantineNode] = {}
    for bid in byz_ids:
        bnode = ByzantineNode(
            node_id=bid,
            tree=tree,
            config=config,
            network=net,
            honest_ids=honest_ids,
            outside_hull_vertices=outside_hull,
            seed=(config.seed * 2003 + bid * 97 + 7),
        )
        byz_nodes[bid] = bnode
        net.register_handler(bid, bnode.on_message)

    for nid in honest_ids:
        honest_nodes[nid].start()
    for bid in byz_ids:
        byz_nodes[bid].start()

    honest_list = [honest_nodes[nid] for nid in honest_ids]
    expected_rounds = compute_phase2_rounds(tree)
    max_events = max(50_000, 1000 * config.n * config.n * max(1, expected_rounds + 1))
    net.run(stop_when=lambda: all(nd.decided for nd in honest_list), max_events=max_events)

    decisions = {nid: honest_nodes[nid].decision for nid in honest_ids}
    all_decided = all(honest_nodes[nid].decided for nid in honest_ids)
    total_refine = sum(honest_nodes[nid].refine_calls for nid in honest_ids)
    total_p2_refine = sum(honest_nodes[nid].phase2_refine_calls for nid in honest_ids)

    return SimulationResult(
        tree=tree,
        config=config,
        honest_ids=honest_ids,
        byzantine_ids=byz_ids,
        honest_inputs=dict(honest_inputs),
        convex_hull_honest=conv_h,
        lca_honest=lca_h,
        expected_rounds=expected_rounds,
        decisions=decisions,
        nodes=honest_nodes,
        total_refine_calls=total_refine,
        total_phase2_refine_calls=total_p2_refine,
        all_decided=all_decided,
        network_messages_sent=net.messages_sent,
        network_messages_delivered=net.messages_delivered,
        virtual_time=net.now,
    )


def run_atsa(
    tree: RootedTree,
    honest_inputs: Mapping[int, Any],
    config: ATSAConfig,
    byzantine_ids: Iterable[int] | None = None,
    evidence_by_node: Mapping[int, Any] | None = None,
    refine_fn: RefineFn | None = None,
) -> SimulationResult:
    """Run the 2-phase Asynchronous Tree Semantic Agreement (ATSA) protocol."""
    if not config.use_phase1:
        raise ValueError("run_atsa requires config.use_phase1=True; use run_nowak_rybicki_pure for baseline.")
    return _run_protocol(
        tree=tree,
        honest_inputs=honest_inputs,
        config=config,
        byzantine_ids=byzantine_ids,
        evidence_by_node=evidence_by_node,
        refine_fn=refine_fn,
    )


def run_nowak_rybicki_pure(
    tree: RootedTree,
    honest_inputs: Mapping[int, Any],
    config: ATSAConfig,
    byzantine_ids: Iterable[int] | None = None,
) -> SimulationResult:
    """Run the Phase-2-only Nowak-Rybicki tree agreement baseline (skips Phase 1)."""
    baseline_cfg = ATSAConfig(
        n=config.n,
        f=config.f,
        tau=config.tau,
        wait_mode=config.wait_mode,
        optimistic_wait_delta=config.optimistic_wait_delta,
        balanced_sampling=config.balanced_sampling,
        max_evidence_per_branch=config.max_evidence_per_branch,
        scheduler_mode=config.scheduler_mode,
        seed=config.seed,
        use_phase1=False,
        enable_projection=config.enable_projection,
        byzantine_strategy=config.byzantine_strategy,
    )
    return _run_protocol(
        tree=tree,
        honest_inputs=honest_inputs,
        config=baseline_cfg,
        byzantine_ids=byzantine_ids,
    )
