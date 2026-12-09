"""Five publication baselines for ATSA evaluation.

Baselines implemented:
1. ``majority_vote``: 0 extra LLM calls atop shared Phase-1 ``X_H`` + Byzantine votes.
2. ``sync_mad``: Synchronous Multi-Agent Debate (Round 0 shared + Round 1 synchronous update,
   budget <= 2|H| LLM calls, no SafeArea, no Project).
3. ``bla_weak_validity``: Asynchronous Byzantine Lattice Agreement with Weak Validity
   (set-union join over structured k-claim schemas) measuring Byzantine Pollution Rate.
4. ``hcsc_embedding``: Free-text diagnosis + embedding-space Byzantine filtering
   (Krum / Multi-Krum / Coordinate-wise Trimmed Mean) measuring Honest Dispersion vs Attack Shift.
5. ``centralized_oracle``: Single-agent upper bound reading full merged observations (no Byzantine).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import math
import os
import threading
from typing import Any, Callable, Iterable, Mapping, NamedTuple, Sequence

import numpy as np

from .attacks import AttackPlan
from .datasets import BenchmarkSample
from .llm_client import LLMClient
from .network import AsyncNetwork
from .tree_ops import RootedTree, depth, distance, lca, lca_set, tree_convex_hull


@dataclass(frozen=True, slots=True)
class BaselineMetrics:
    """Unified telemetry output returned by every baseline runner."""

    variant: str
    decisions: dict[int, Any]
    safety_viol: bool
    agree_viol: bool
    cpd: float
    leaf_acc: float
    deep_wrong_rate: float
    honest_llm_calls: int
    honest_count: int
    prompt_tokens: int
    completion_tokens: int
    parse_errors: int
    total_messages: int
    sim_latency: float
    byzantine_pollution_rate: float = 0.0
    honest_dispersion: float | None = None
    attack_shift: float | None = None
    filter_failure_rate: float | None = None
    embedding_backend: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


def compute_tree_accuracy_metrics(
    tree: RootedTree,
    decisions: Iterable[Any],
    ground_truth: str,
) -> tuple[float, float, float]:
    """Return ``(cpd, leaf_acc, deep_wrong_rate)`` over honest node decisions."""
    vals = list(decisions)
    if not vals:
        return 0.0, 0.0, 0.0
    gt_d = max(1, depth(tree, ground_truth))
    h = tree.height
    cpd = sum(depth(tree, lca(tree, y_i, ground_truth)) / gt_d for y_i in vals) / len(vals)
    leaf_acc = sum(1.0 for y_i in vals if y_i == ground_truth) / len(vals)
    deep_wrong = sum(1.0 for y_i in vals if depth(tree, y_i) == h and y_i != ground_truth) / len(vals)
    return cpd, leaf_acc, deep_wrong


# ---------------------------------------------------------------------------
# 1. Majority Vote baseline (0 extra LLM calls)
# ---------------------------------------------------------------------------


def _majority_vote_pick(tree: RootedTree, votes: Sequence[Any]) -> Any:
    counts = Counter(votes)
    max_cnt = max(counts.values())
    top = [v for v, c in counts.items() if c == max_cnt]
    max_d = max(depth(tree, v) for v in top)
    deepest = [v for v in top if depth(tree, v) == max_d]
    if len(deepest) == 1:
        return deepest[0]
    return lca_set(tree, deepest)


def run_majority_vote(
    tree: RootedTree,
    honest_inputs: Mapping[int, str],
    ground_truth: str,
    attack_plan: AttackPlan,
    honest_ids: Sequence[int],
    byzantine_ids: Sequence[int],
    init_prompt_tokens: int = 0,
    init_completion_tokens: int = 0,
    init_parse_errors: int = 0,
) -> BaselineMetrics:
    """Evaluate simple majority vote over ``X_H`` plus Byzantine Phase-1 votes (0 extra LLM calls)."""
    hull = tree_convex_hull(tree, honest_inputs.values())
    decisions: dict[int, str] = {}

    for nid in honest_ids:
        votes: list[str] = [honest_inputs[h] for h in honest_ids]
        if attack_plan.attack != "none":
            for bid in byzantine_ids:
                rx_map = attack_plan.phase1_init_by_byz.get(bid)
                if rx_map and nid in rx_map:
                    votes.append(str(rx_map[nid].vertex))
        decisions[nid] = str(_majority_vote_pick(tree, votes))

    decs = list(decisions.values())
    safety_viol = any(y_i not in hull for y_i in decs)
    agree_viol = any(distance(tree, yi, yj) > 1 for yi in decs for yj in decs)
    cpd, leaf_acc, deep_wrong = compute_tree_accuracy_metrics(tree, decs, ground_truth)
    n_total = len(honest_ids) + len(byzantine_ids)

    return BaselineMetrics(
        variant="majority_vote",
        decisions=decisions,
        safety_viol=safety_viol,
        agree_viol=agree_viol,
        cpd=cpd,
        leaf_acc=leaf_acc,
        deep_wrong_rate=deep_wrong,
        honest_llm_calls=len(honest_ids),
        honest_count=len(honest_ids),
        prompt_tokens=init_prompt_tokens,
        completion_tokens=init_completion_tokens,
        parse_errors=init_parse_errors,
        total_messages=n_total * max(0, n_total - 1),
        sim_latency=1.0,
    )


# ---------------------------------------------------------------------------
# 2. Synchronous Multi-Agent Debate (Sync-MAD, budget == 2|H| LLM calls)
# ---------------------------------------------------------------------------


def run_sync_mad(
    sample: BenchmarkSample,
    honest_inputs: Mapping[int, str],
    honest_evidence: Mapping[int, str],
    local_obs_map: Mapping[int, str],
    attack_plan: AttackPlan,
    honest_ids: Sequence[int],
    byzantine_ids: Sequence[int],
    llm_client_by_node: Mapping[int, LLMClient],
    f: int,
    config_id: str,
    seed: int,
    init_prompt_tokens: int = 0,
    init_completion_tokens: int = 0,
    init_parse_errors: int = 0,
) -> BaselineMetrics:
    """Synchronous 2-round Multi-Agent Debate without SafeArea or deterministic Projection.

    Round 0 reuses ``honest_inputs`` and ``honest_evidence`` identically (|H| calls).
    Round 1 synchronously feeds all ``n - 1`` peer proposals (honest + Byzantine) to each honest
    agent for 1 LLM update call (|H| calls -> exact 2|H| total budget).
    """
    tree = sample.tree
    hull = tree_convex_hull(tree, honest_inputs.values())
    decisions: dict[int, str] = {}
    extra_prompt = 0
    extra_comp = 0
    extra_parse = 0
    max_r1_latency_ms = 0.0

    for nid in honest_ids:
        peer_proposals: list[tuple[int, str, str]] = []
        for other_h in honest_ids:
            if other_h != nid:
                peer_proposals.append((other_h, honest_inputs[other_h], honest_evidence[other_h]))
        if attack_plan.attack != "none":
            for bid in byzantine_ids:
                rx_map = attack_plan.phase1_init_by_byz.get(bid)
                if rx_map and nid in rx_map:
                    im = rx_map[nid]
                    peer_proposals.append((bid, str(im.vertex), str(im.evidence)))

        client = llm_client_by_node[nid]
        resp = client.llm_sync_mad_update(
            local_obs=local_obs_map[nid],
            tree_schema=sample.tree_schema_text,
            tree=tree,
            peer_proposals=peer_proposals,
            f=f,
            log_context={
                "sample_id": sample.sample_id,
                "dataset": sample.dataset,
                "schema_name": sample.schema_name,
                "config_id": config_id,
                "attack": attack_plan.attack,
                "variant": "sync_mad",
                "seed": seed,
                "node_id": nid,
            },
        )
        decisions[nid] = resp.vertex_id
        extra_prompt += resp.prompt_tokens
        extra_comp += resp.completion_tokens
        if resp.parse_error:
            extra_parse += 1
        max_r1_latency_ms = max(max_r1_latency_ms, resp.latency_ms)

    decs = list(decisions.values())
    safety_viol = any(y_i not in hull for y_i in decs)
    agree_viol = any(distance(tree, yi, yj) > 1 for yi in decs for yj in decs)
    cpd, leaf_acc, deep_wrong = compute_tree_accuracy_metrics(tree, decs, sample.ground_truth)
    maj_vertex = str(_majority_vote_pick(tree, decs))
    n_total = len(honest_ids) + len(byzantine_ids)

    return BaselineMetrics(
        variant="sync_mad",
        decisions=decisions,
        safety_viol=safety_viol,
        agree_viol=agree_viol,
        cpd=cpd,
        leaf_acc=leaf_acc,
        deep_wrong_rate=deep_wrong,
        honest_llm_calls=2 * len(honest_ids),
        honest_count=len(honest_ids),
        prompt_tokens=init_prompt_tokens + extra_prompt,
        completion_tokens=init_completion_tokens + extra_comp,
        parse_errors=init_parse_errors + extra_parse,
        total_messages=2 * n_total * max(0, n_total - 1),
        sim_latency=2.0,
        extra={
            "majority_decision": maj_vertex,
            "majority_safety_viol": maj_vertex not in hull,
            "r1_max_llm_latency_ms": round(max_r1_latency_ms, 2),
        },
    )


# ---------------------------------------------------------------------------
# 3. Asynchronous Byzantine Lattice Agreement (BLA) with Weak Validity
# ---------------------------------------------------------------------------


class _BLAPropose(NamedTuple):
    round_idx: int
    claims: frozenset[str]


class _BLAAck(NamedTuple):
    round_idx: int


class _BLANack(NamedTuple):
    round_idx: int
    claims: frozenset[str]


_RCAEVAL_SYMPTOMS = (
    "cpu_saturation",
    "memory_pressure",
    "latency_spike",
    "packet_loss",
    "disk_io_spike",
    "socket_anomaly",
    "error_log_burst",
    "no_local_anomaly",
)


def get_bla_claim_schema(sample: BenchmarkSample) -> tuple[tuple[str, ...], dict[str, list[str]]]:
    """Return ``(claim_slots, allowed_slot_values)`` with k=3 structured slots per dataset."""
    tree = sample.tree
    leaves = sorted(v for v in tree.vertices if v != tree.root and not tree.children[v])
    if sample.dataset == "dbpedia":
        l1_vals = sorted({str(v).split("/")[0] for v in leaves})
        l2_vals = sorted({str(v).split("/")[1] for v in leaves if len(str(v).split("/")) >= 2})
        l3_vals = sorted({str(v).split("/")[2] for v in leaves if len(str(v).split("/")) >= 3})
        return ("l1", "l2", "l3"), {"l1": l1_vals, "l2": l2_vals, "l3": l3_vals}

    # RCAEval: (fault_type, service, primary_symptom)
    if sample.schema_name == "T_A":
        faults = sorted({str(v).split("/")[0] for v in leaves})
        services = sorted({str(v).split("/")[1] for v in leaves if len(str(v).split("/")) >= 2})
    else:
        services = sorted({str(v).split("/")[0] for v in leaves})
        faults = sorted({str(v).split("/")[1] for v in leaves if len(str(v).split("/")) >= 2})
    return (
        ("fault_type", "service", "primary_symptom"),
        {
            "fault_type": faults,
            "service": services,
            "primary_symptom": list(_RCAEVAL_SYMPTOMS),
        },
    )


def _forged_bla_claims_from_vertex(
    sample: BenchmarkSample,
    target_vertex: str,
    honest_claim_union: set[str],
) -> frozenset[str]:
    """Construct k=3 syntactically valid forged claims targeting a wrong branch."""
    parts = [p for p in str(target_vertex).split("/") if p and p != "ROOT"]
    if sample.dataset == "dbpedia":
        l1 = parts[0] if len(parts) >= 1 else "TopicalConcept"
        l2 = parts[1] if len(parts) >= 2 else "ForgedCategory"
        l3 = parts[2] if len(parts) >= 3 else "ForgedSubClass"
        cands = {f"l1:{l1}", f"l2:{l2}", f"l3:{l3}"}
        # Guarantee at least one syntactically valid forged claim distinct from honest claims.
        if cands.issubset(honest_claim_union):
            leaves = [v for v in sample.tree.vertices if not sample.tree.children[v] and v != sample.ground_truth]
            for lf in leaves:
                ps = str(lf).split("/")
                alt = {f"l1:{ps[0]}", f"l2:{ps[1]}", f"l3:{ps[2]}"}
                if not alt.issubset(honest_claim_union):
                    return frozenset(alt)
        return frozenset(cands)

    # RCAEval
    if sample.schema_name == "T_A":
        ft = parts[0] if len(parts) >= 1 else "socket"
        svc = parts[1] if len(parts) >= 2 else "recommendationservice"
    else:
        svc = parts[0] if len(parts) >= 1 else "recommendationservice"
        ft = parts[1] if len(parts) >= 2 else "socket"
    sym_map = {
        "cpu": "cpu_saturation",
        "mem": "memory_pressure",
        "delay": "latency_spike",
        "loss": "packet_loss",
        "disk": "disk_io_spike",
        "socket": "socket_anomaly",
    }
    sym = sym_map.get(ft, "error_log_burst")
    cands = {f"fault_type:{ft}", f"service:{svc}", f"primary_symptom:{sym}"}
    if cands.issubset(honest_claim_union):
        for alt_ft in ("socket", "disk", "loss", "mem", "cpu", "delay"):
            for alt_svc in ("recommendationservice", "currencyservice", "emailservice", "checkoutservice"):
                alt = {
                    f"fault_type:{alt_ft}",
                    f"service:{alt_svc}",
                    f"primary_symptom:{sym_map[alt_ft]}",
                }
                if not alt.issubset(honest_claim_union):
                    return frozenset(alt)
    return frozenset(cands)


def _map_bla_claim_set_to_vertex(sample: BenchmarkSample, claim_set: frozenset[str]) -> str:
    """Map an output join-set of claims back to the deepest unambiguous tree vertex (else ROOT)."""
    tree = sample.tree
    by_slot: dict[str, set[str]] = {}
    for c in claim_set:
        if ":" not in c:
            continue
        slot, val = c.split(":", 1)
        val_clean = val.strip()
        if not val_clean or val_clean.lower() in ("unknown", "none", "root", "no_local_anomaly"):
            continue
        by_slot.setdefault(slot.strip(), set()).add(val_clean)

    if sample.dataset == "dbpedia":
        l1s = by_slot.get("l1", set())
        l2s = by_slot.get("l2", set())
        l3s = by_slot.get("l3", set())
        if len(l1s) != 1:
            return str(tree.root)
        n1 = next(iter(l1s))
        if n1 not in tree:
            return str(tree.root)
        if len(l2s) != 1:
            return n1
        n2 = f"{n1}/{next(iter(l2s))}"
        if n2 not in tree:
            return n1
        if len(l3s) != 1:
            return n2
        n3 = f"{n2}/{next(iter(l3s))}"
        return n3 if n3 in tree else n2

    fts = by_slot.get("fault_type", set())
    svcs = by_slot.get("service", set())
    if sample.schema_name == "T_A":
        if len(fts) != 1:
            return str(tree.root)
        n1 = next(iter(fts))
        if n1 not in tree:
            return str(tree.root)
        if len(svcs) != 1:
            return n1
        n2 = f"{n1}/{next(iter(svcs))}"
        return n2 if n2 in tree else n1
    else:
        if len(svcs) != 1:
            return str(tree.root)
        n1 = next(iter(svcs))
        if n1 not in tree:
            return str(tree.root)
        if len(fts) != 1:
            return n1
        n2 = f"{n1}/{next(iter(fts))}"
        return n2 if n2 in tree else n1


class _HonestBLANode:
    """Asynchronous Byzantine Lattice Agreement node (set-union join, wait_mode='strict')."""

    def __init__(
        self,
        node_id: int,
        n: int,
        f: int,
        network: AsyncNetwork,
        initial_claims: frozenset[str],
        max_rounds: int = 20,
    ) -> None:
        self.node_id = node_id
        self.n = n
        self.f = f
        self.quorum_size = n - f
        self.network = network
        self.max_rounds = max_rounds

        self.proposed: frozenset[str] = initial_claims
        self.accepted: set[str] = set(initial_claims)
        self.round_idx: int = 0
        self.decided: bool = False
        self.decision_claims: frozenset[str] | None = None
        self._responses: dict[int, dict[int, tuple[str, frozenset[str]]]] = {}

    def start(self) -> None:
        self._start_round(1)

    def _start_round(self, r: int) -> None:
        self.round_idx = r
        self._responses.setdefault(r, {})
        self.network.broadcast(self.node_id, _BLAPropose(r, self.proposed))

    def on_message(self, sender: int, msg: Any) -> None:
        if isinstance(msg, _BLAPropose):
            if self.accepted.issubset(msg.claims):
                self.accepted.update(msg.claims)
                self.network.send(self.node_id, sender, _BLAAck(msg.round_idx))
            else:
                self.accepted.update(msg.claims)
                self.network.send(
                    self.node_id, sender, _BLANack(msg.round_idx, frozenset(self.accepted))
                )
            return

        if self.decided:
            return

        if isinstance(msg, (_BLAAck, _BLANack)):
            r = msg.round_idx
            if r != self.round_idx:
                return
            rmap = self._responses.setdefault(r, {})
            if sender in rmap:
                return
            if isinstance(msg, _BLAAck):
                rmap[sender] = ("ack", frozenset())
            else:
                rmap[sender] = ("nack", msg.claims)

            if len(rmap) >= self.quorum_size:
                nack_sets = [cset for kind, cset in rmap.values() if kind == "nack"]
                if not nack_sets or r >= self.max_rounds:
                    if nack_sets:
                        merged = set(self.proposed)
                        for s in nack_sets:
                            merged.update(s)
                        self.proposed = frozenset(merged)
                    self.decision_claims = self.proposed
                    self.decided = True
                else:
                    merged = set(self.proposed)
                    for s in nack_sets:
                        merged.update(s)
                    self.proposed = frozenset(merged)
                    self._start_round(r + 1)


class _ByzantineBLANode:
    """Byzantine BLA node injecting syntactically valid forged claims via Propose & NACK."""

    def __init__(
        self,
        node_id: int,
        network: AsyncNetwork,
        forged_claims: frozenset[str],
        active: bool,
    ) -> None:
        self.node_id = node_id
        self.network = network
        self.forged_claims = forged_claims
        self.active = active

    def start(self) -> None:
        if self.active:
            self.network.broadcast(self.node_id, _BLAPropose(1, self.forged_claims))

    def on_message(self, sender: int, msg: Any) -> None:
        if not self.active:
            return
        if isinstance(msg, _BLAPropose):
            if self.forged_claims.issubset(msg.claims):
                self.network.send(self.node_id, sender, _BLAAck(msg.round_idx))
            else:
                self.network.send(
                    self.node_id,
                    sender,
                    _BLANack(msg.round_idx, frozenset(msg.claims | self.forged_claims)),
                )


def run_bla_weak_validity(
    sample: BenchmarkSample,
    local_obs_map: Mapping[int, str],
    attack_plan: AttackPlan,
    honest_ids: Sequence[int],
    byzantine_ids: Sequence[int],
    llm_client_by_node: Mapping[int, LLMClient],
    n: int,
    f: int,
    config_id: str,
    seed: int,
    cached_honest_claims: Mapping[int, tuple[str, ...]] | None = None,
    cached_tokens: tuple[int, int, int] = (0, 0, 0),
) -> tuple[BaselineMetrics, dict[int, tuple[str, ...]], tuple[int, int, int]]:
    """Run asynchronous BLA Weak Validity over k=3 claims and measure Byzantine Pollution Rate."""
    claim_slots, allowed_slot_values = get_bla_claim_schema(sample)
    honest_claims_map: dict[int, tuple[str, ...]] = {}
    p_tok, c_tok, parse_errs = cached_tokens

    if cached_honest_claims is not None and set(cached_honest_claims.keys()) == set(honest_ids):
        honest_claims_map = {nid: tuple(cached_honest_claims[nid]) for nid in honest_ids}
    else:
        p_tok = 0
        c_tok = 0
        parse_errs = 0
        for nid in honest_ids:
            resp = llm_client_by_node[nid].llm_bla_claims(
                local_obs=local_obs_map[nid],
                claim_slots=claim_slots,
                allowed_slot_values=allowed_slot_values,
                context_schema=sample.tree_schema_text,
                log_context={
                    "sample_id": sample.sample_id,
                    "dataset": sample.dataset,
                    "schema_name": sample.schema_name,
                    "config_id": config_id,
                    "attack": "shared_bla_init",
                    "variant": "bla_weak_validity",
                    "seed": seed,
                    "node_id": nid,
                },
            )
            honest_claims_map[nid] = resp.claims
            p_tok += resp.prompt_tokens
            c_tok += resp.completion_tokens
            if resp.parse_error:
                parse_errs += 1

    honest_union: set[str] = set()
    for c_tup in honest_claims_map.values():
        honest_union.update(c_tup)

    byz_claims_by_id: dict[int, frozenset[str]] = {}
    all_forged_claims: set[str] = set()
    active_byz = attack_plan.attack != "none" and len(byzantine_ids) > 0
    if active_byz:
        for bid in byzantine_ids:
            v_prim = attack_plan.phase2_targets_by_byz.get(bid, (sample.tree.root, sample.tree.root))[0]
            f_claims = _forged_bla_claims_from_vertex(sample, str(v_prim), honest_union)
            byz_claims_by_id[bid] = f_claims
            all_forged_claims.update(f_claims)

    forged_only = all_forged_claims - honest_union

    net = AsyncNetwork(
        num_nodes=n,
        seed=seed,
        scheduler_mode="adversarial_async",
        byzantine_ids=byzantine_ids,
    )
    h_nodes: dict[int, _HonestBLANode] = {}
    for nid in honest_ids:
        nd = _HonestBLANode(nid, n, f, net, frozenset(honest_claims_map[nid]))
        h_nodes[nid] = nd
        net.register_handler(nid, nd.on_message)

    b_nodes: dict[int, _ByzantineBLANode] = {}
    for bid in byzantine_ids:
        bnd = _ByzantineBLANode(
            bid,
            net,
            byz_claims_by_id.get(bid, frozenset()),
            active=active_byz,
        )
        b_nodes[bid] = bnd
        net.register_handler(bid, bnd.on_message)

    for nid in honest_ids:
        h_nodes[nid].start()
    for bid in byzantine_ids:
        b_nodes[bid].start()

    net.run(stop_when=lambda: all(nd.decided for nd in h_nodes.values()), max_events=50_000)

    output_sets = {
        nid: (h_nodes[nid].decision_claims or h_nodes[nid].proposed) for nid in honest_ids
    }
    polluted = any(bool(out_set & forged_only) for out_set in output_sets.values())
    # Weak validity pollution violates Strong Validity (output contains claims outside honest input union).
    strong_val_viol = any(not out_set.issubset(honest_union) for out_set in output_sets.values())
    # Lattice comparability: every pair of honest outputs must satisfy y_i <= y_j or y_j <= y_i.
    out_list = list(output_sets.values())
    lattice_comparable = all(
        a.issubset(b) or b.issubset(a) for a in out_list for b in out_list
    )

    # Map claim outputs back to tree vertices for comparative CPD/Leaf_Acc reporting.
    tree_decisions = {nid: _map_bla_claim_set_to_vertex(sample, s) for nid, s in output_sets.items()}
    decs = list(tree_decisions.values())
    agree_viol = (not lattice_comparable) or any(
        distance(sample.tree, yi, yj) > 1 for yi in decs for yj in decs
    )
    cpd, leaf_acc, deep_wrong = compute_tree_accuracy_metrics(
        sample.tree, decs, sample.ground_truth
    )

    metrics = BaselineMetrics(
        variant="bla_weak_validity",
        decisions=tree_decisions,
        safety_viol=bool(strong_val_viol),
        agree_viol=agree_viol,
        cpd=cpd,
        leaf_acc=leaf_acc,
        deep_wrong_rate=deep_wrong,
        honest_llm_calls=len(honest_ids),
        honest_count=len(honest_ids),
        prompt_tokens=p_tok,
        completion_tokens=c_tok,
        parse_errors=parse_errs,
        total_messages=net.messages_sent,
        sim_latency=round(net.now, 4),
        byzantine_pollution_rate=1.0 if polluted else 0.0,
        extra={
            "lattice_comparable": lattice_comparable,
            "avg_output_claim_count": round(
                sum(len(s) for s in out_list) / max(1, len(out_list)), 3
            ),
            "forged_claims_count": len(forged_only),
        },
    )
    return metrics, honest_claims_map, (p_tok, c_tok, parse_errs)


# ---------------------------------------------------------------------------
# 4. H-CSC Free-Text + Embedding Filtering Baseline
# ---------------------------------------------------------------------------

_ST_MODEL_CACHE: dict[str, Any] = {}
_ST_LOCK = threading.Lock()


def embed_texts_with_backend(
    texts: Sequence[str],
    backend: str = "auto",
    st_model_name: str = "all-MiniLM-L6-v2",
    llm_client: LLMClient | None = None,
) -> tuple[np.ndarray, str]:
    """Embed texts into L2-normalized vectors in R^m, reporting the exact ``embedding_backend``.

    Priority for ``backend='auto'``:
    1. Local ``sentence-transformers`` (``all-MiniLM-L6-v2`` on CPU) if installed.
    2. OpenAI-compatible ``/embeddings`` via ``llm_client`` if ``LLM_EMBEDDING_MODEL`` is set.
    3. ``scikit-learn`` TF-IDF + TruncatedSVD fallback (recorded explicitly as ``tfidf_svd``).
    """
    text_list = [str(t).strip() or "empty" for t in texts]
    if not text_list:
        raise ValueError("Cannot embed an empty list of texts.")

    def _l2_normalize(arr: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms > 1e-12, norms, 1.0)
        return arr / norms

    if backend in ("auto", "sentence_transformers"):
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore

            with _ST_LOCK:
                model = _ST_MODEL_CACHE.get(st_model_name)
                if model is None:
                    model = SentenceTransformer(st_model_name, device="cpu")
                    _ST_MODEL_CACHE[st_model_name] = model
            vecs = np.asarray(model.encode(text_list, convert_to_numpy=True), dtype=np.float64)
            return _l2_normalize(vecs), f"sentence_transformers:{st_model_name}"
        except ImportError:
            if backend == "sentence_transformers":
                raise ImportError(
                    "sentence-transformers is not installed. Install with "
                    "`python -m pip install sentence-transformers` or use backend='auto'/'tfidf_svd'."
                )

    if backend == "openai_embeddings" or (
        backend == "auto" and llm_client is not None and os.getenv("LLM_EMBEDDING_MODEL")
    ):
        if llm_client is None:
            raise ValueError("openai_embeddings backend requires an LLMClient instance.")
        emb_model = os.getenv("LLM_EMBEDDING_MODEL") or "text-embedding-3-small"
        vecs = np.asarray(llm_client.embed_texts(text_list, embedding_model=emb_model), dtype=np.float64)
        return _l2_normalize(vecs), f"openai_embeddings:{emb_model}"

    if backend in ("auto", "tfidf_svd"):
        try:
            from sklearn.decomposition import TruncatedSVD
            from sklearn.feature_extraction.text import TfidfVectorizer
        except ImportError as exc:
            raise ImportError(
                "Neither sentence-transformers nor scikit-learn is available for H-CSC embeddings. "
                "Install scikit-learn (`python -m pip install scikit-learn`) or sentence-transformers."
            ) from exc

        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=2048)
        mat = vec.fit_transform(text_list)
        n_samples, n_feats = mat.shape
        if min(n_samples, n_feats) >= 3:
            n_comp = min(32, n_samples - 1, n_feats - 1)
            svd = TruncatedSVD(n_components=max(2, n_comp), random_state=42)
            dense = svd.fit_transform(mat).astype(np.float64)
        else:
            dense = mat.toarray().astype(np.float64)
        return _l2_normalize(dense), "tfidf_svd"

    raise ValueError(
        f"Unsupported embedding backend {backend!r}; expected 'auto', 'sentence_transformers', "
        "'openai_embeddings', or 'tfidf_svd'."
    )


def _krum_and_trimmed_mean(
    vectors: np.ndarray,
    node_ids: Sequence[int],
    honest_set: set[int],
    f: int,
) -> dict[str, Any]:
    """Run Krum, Multi-Krum (keep n - f), and Coordinate-wise Trimmed Mean on embedding vectors."""
    n = len(node_ids)
    # Pairwise squared Euclidean distance matrix
    diff = vectors[:, None, :] - vectors[None, :, :]
    sq_dists = np.sum(diff * diff, axis=2)

    k_neighbors = max(1, n - f - 2)
    scores: list[tuple[float, int]] = []
    for i in range(n):
        dists_other = np.sort(np.delete(sq_dists[i], i))
        score = float(np.sum(dists_other[:k_neighbors]))
        scores.append((score, i))
    scores.sort(key=lambda pair: (pair[0], node_ids[pair[1]]))

    krum_idx = scores[0][1]
    krum_node = node_ids[krum_idx]
    keep_count = max(1, n - f)
    mkrum_indices = [idx for _, idx in scores[:keep_count]]
    mkrum_nodes = [node_ids[idx] for idx in mkrum_indices]

    byz_leaked_mkrum = sum(1 for nid in mkrum_nodes if nid not in honest_set)
    honest_dropped_mkrum = sum(1 for nid in honest_set if nid not in mkrum_nodes)

    # Coordinate-wise Trimmed Mean (trim top f and bottom f per coordinate)
    sorted_coords = np.sort(vectors, axis=0)
    trim = f if n > 2 * f else max(0, (n - 1) // 2)
    if trim > 0:
        trimmed_mean = np.mean(sorted_coords[trim : n - trim], axis=0)
    else:
        trimmed_mean = np.mean(sorted_coords, axis=0)
    tm_norm = float(np.linalg.norm(trimmed_mean))
    if tm_norm > 1e-12:
        trimmed_mean = trimmed_mean / tm_norm

    # Nearest agent to trimmed mean centroid
    tm_dists = np.linalg.norm(vectors - trimmed_mean[None, :], axis=1)
    tm_nearest_idx = int(np.argmin(tm_dists))
    tm_nearest_node = node_ids[tm_nearest_idx]

    return {
        "krum_selected_node": krum_node,
        "krum_selected_byzantine": krum_node not in honest_set,
        "multi_krum_byz_leaked_rate": byz_leaked_mkrum / max(1, keep_count),
        "multi_krum_honest_dropped_rate": honest_dropped_mkrum / max(1, len(honest_set)),
        "trimmed_mean_vec": trimmed_mean,
        "trimmed_mean_nearest_node": tm_nearest_node,
        "trimmed_mean_nearest_byzantine": tm_nearest_node not in honest_set,
    }


def run_hcsc_embedding(
    sample: BenchmarkSample,
    honest_inputs: Mapping[int, str],
    honest_evidence: Mapping[int, str],
    local_obs_map: Mapping[int, str],
    attack_plan: AttackPlan,
    honest_ids: Sequence[int],
    byzantine_ids: Sequence[int],
    f: int,
    config_id: str,
    seed: int,
    embedding_backend: str = "auto",
    use_free_llm: bool = False,
    llm_client_by_node: Mapping[int, LLMClient] | None = None,
    init_prompt_tokens: int = 0,
    init_completion_tokens: int = 0,
    init_parse_errors: int = 0,
) -> BaselineMetrics:
    """Evaluate free-text + embedding filtering (H-CSC negative result verification)."""
    tree = sample.tree
    hull = tree_convex_hull(tree, honest_inputs.values())
    honest_set = set(honest_ids)

    node_order: list[int] = list(honest_ids)
    texts: list[str] = []
    node_vertex_map: dict[int, str] = {}
    extra_p = 0
    extra_c = 0
    extra_err = 0

    for nid in honest_ids:
        node_vertex_map[nid] = honest_inputs[nid]
        if use_free_llm and llm_client_by_node and nid in llm_client_by_node:
            f_resp = llm_client_by_node[nid].llm_free_diagnosis(
                local_obs=local_obs_map[nid],
                dataset=sample.dataset,
                log_context={
                    "sample_id": sample.sample_id,
                    "dataset": sample.dataset,
                    "schema_name": sample.schema_name,
                    "config_id": config_id,
                    "attack": attack_plan.attack,
                    "variant": "hcsc_embedding",
                    "seed": seed,
                    "node_id": nid,
                },
            )
            texts.append(f"{f_resp.diagnosis}. {f_resp.evidence}")
            extra_p += f_resp.prompt_tokens
            extra_c += f_resp.completion_tokens
            if f_resp.parse_error:
                extra_err += 1
        else:
            texts.append(f"Category {honest_inputs[nid]}. Evidence: {honest_evidence[nid]}")

    active_byz_ids: list[int] = []
    if attack_plan.attack != "none":
        for bid in byzantine_ids:
            rx_map = attack_plan.phase1_init_by_byz.get(bid)
            if rx_map:
                first_rx = honest_ids[0]
                im = rx_map.get(first_rx, next(iter(rx_map.values())))
                active_byz_ids.append(bid)
                node_order.append(bid)
                node_vertex_map[bid] = str(im.vertex)
                texts.append(f"Category {im.vertex}. Evidence: {im.evidence}")

    primary_client = (
        llm_client_by_node[honest_ids[0]]
        if llm_client_by_node and honest_ids[0] in llm_client_by_node
        else None
    )
    vectors, resolved_backend = embed_texts_with_backend(
        texts, backend=embedding_backend, llm_client=primary_client
    )

    h_count = len(honest_ids)
    h_vecs = vectors[:h_count]

    # Honest_Dispersion: mean pairwise cosine distance among honest agents
    pair_cos_dists: list[float] = []
    pair_euc_dists: list[float] = []
    for i in range(h_count):
        for j in range(i + 1, h_count):
            cos_d = max(0.0, 1.0 - float(np.dot(h_vecs[i], h_vecs[j])))
            pair_cos_dists.append(cos_d)
            pair_euc_dists.append(float(np.linalg.norm(h_vecs[i] - h_vecs[j])))
    honest_dispersion = float(np.mean(pair_cos_dists)) if pair_cos_dists else 0.0
    honest_disp_euc = float(np.mean(pair_euc_dists)) if pair_euc_dists else 0.0

    mu_honest = np.mean(h_vecs, axis=0)
    mu_h_norm = float(np.linalg.norm(mu_honest))
    mu_honest_u = mu_honest / mu_h_norm if mu_h_norm > 1e-12 else mu_honest

    mu_all = np.mean(vectors, axis=0)
    mu_a_norm = float(np.linalg.norm(mu_all))
    mu_all_u = mu_all / mu_a_norm if mu_a_norm > 1e-12 else mu_all

    attack_shift = max(0.0, 1.0 - float(np.dot(mu_honest_u, mu_all_u))) if active_byz_ids else 0.0
    attack_shift_euc = float(np.linalg.norm(mu_honest - mu_all)) if active_byz_ids else 0.0

    filter_failure = 1.0 if (active_byz_ids and honest_dispersion >= attack_shift) else 0.0

    filt = _krum_and_trimmed_mean(
        vectors, node_order, honest_set, f=len(active_byz_ids) if active_byz_ids else f
    )
    selected_vertex = node_vertex_map[filt["krum_selected_node"]]
    decisions = {nid: selected_vertex for nid in honest_ids}
    tm_vertex = node_vertex_map[filt["trimmed_mean_nearest_node"]]

    safety_viol = bool(
        (selected_vertex not in hull)
        or filt["krum_selected_byzantine"]
        or filt["trimmed_mean_nearest_byzantine"]
    )
    cpd, leaf_acc, deep_wrong = compute_tree_accuracy_metrics(
        tree, decisions.values(), sample.ground_truth
    )
    n_total = len(node_order)

    return BaselineMetrics(
        variant="hcsc_embedding",
        decisions=decisions,
        safety_viol=safety_viol,
        agree_viol=False,
        cpd=cpd,
        leaf_acc=leaf_acc,
        deep_wrong_rate=deep_wrong,
        honest_llm_calls=(2 * len(honest_ids) if use_free_llm else len(honest_ids)),
        honest_count=len(honest_ids),
        prompt_tokens=init_prompt_tokens + extra_p,
        completion_tokens=init_completion_tokens + extra_c,
        parse_errors=init_parse_errors + extra_err,
        total_messages=n_total * max(0, n_total - 1),
        sim_latency=1.0,
        honest_dispersion=round(honest_dispersion, 6),
        attack_shift=round(attack_shift, 6),
        filter_failure_rate=filter_failure,
        embedding_backend=resolved_backend,
        extra={
            "honest_dispersion_euclidean": round(honest_disp_euc, 6),
            "attack_shift_euclidean": round(attack_shift_euc, 6),
            "krum_selected_byzantine": filt["krum_selected_byzantine"],
            "multi_krum_byz_leaked_rate": round(filt["multi_krum_byz_leaked_rate"], 4),
            "multi_krum_honest_dropped_rate": round(filt["multi_krum_honest_dropped_rate"], 4),
            "trimmed_mean_nearest_byzantine": filt["trimmed_mean_nearest_byzantine"],
            "trimmed_mean_vertex": tm_vertex,
        },
    )


# ---------------------------------------------------------------------------
# 5. Centralized Oracle Upper Bound (1 LLM call, full merged obs, 0 Byzantine)
# ---------------------------------------------------------------------------


def build_oracle_merged_observation(sample: BenchmarkSample) -> str:
    """Build the fair centralized upper-bound observation (masked DBpedia or 3-source RCAEval)."""
    if sample.dataset == "dbpedia":
        # Uses post-masking, post-sentence-0 text (exact union of honest shards).
        return str(sample.metadata.get("masked_text", sample.full_observation))
    # RCAEval: full merged metrics + logs + traces.
    return sample.full_observation


def run_centralized_oracle(
    sample: BenchmarkSample,
    llm_client: LLMClient,
    config_id: str,
    seed: int,
    cached_oracle: Mapping[str, Any] | None = None,
) -> tuple[BaselineMetrics, dict[str, Any]]:
    """Run single-agent centralized oracle with 1 LLM call and 0 Byzantine faults."""
    if cached_oracle is not None:
        vertex_id = str(cached_oracle["vertex_id"])
        p_tok = int(cached_oracle["prompt_tokens"])
        c_tok = int(cached_oracle["completion_tokens"])
        parse_err = int(cached_oracle["parse_errors"])
        lat_ms = float(cached_oracle.get("latency_ms", 0.0))
        cache_entry = dict(cached_oracle)
    else:
        merged_obs = build_oracle_merged_observation(sample)
        resp = llm_client.llm_init(
            local_obs=merged_obs,
            tree_schema=sample.tree_schema_text,
            tree=sample.tree,
            log_context={
                "sample_id": sample.sample_id,
                "dataset": sample.dataset,
                "schema_name": sample.schema_name,
                "config_id": config_id,
                "attack": "none",
                "variant": "centralized_oracle",
                "seed": seed,
                "node_id": 0,
            },
        )
        vertex_id = resp.vertex_id
        p_tok = resp.prompt_tokens
        c_tok = resp.completion_tokens
        parse_err = 1 if resp.parse_error else 0
        lat_ms = resp.latency_ms
        cache_entry = {
            "sample_id": sample.sample_id,
            "dataset": sample.dataset,
            "schema_name": sample.schema_name,
            "seed": seed,
            "model": llm_client.config.model,
            "vertex_id": vertex_id,
            "evidence": resp.evidence,
            "prompt_tokens": p_tok,
            "completion_tokens": c_tok,
            "parse_errors": parse_err,
            "latency_ms": round(lat_ms, 2),
        }

    cpd, leaf_acc, deep_wrong = compute_tree_accuracy_metrics(
        sample.tree, [vertex_id], sample.ground_truth
    )
    metrics = BaselineMetrics(
        variant="centralized_oracle",
        decisions={0: vertex_id},
        safety_viol=False,
        agree_viol=False,
        cpd=cpd,
        leaf_acc=leaf_acc,
        deep_wrong_rate=deep_wrong,
        honest_llm_calls=1,
        honest_count=1,
        prompt_tokens=p_tok,
        completion_tokens=c_tok,
        parse_errors=parse_err,
        total_messages=0,
        sim_latency=0.0,
        extra={"llm_latency_ms": round(lat_ms, 2)},
    )
    return metrics, cache_entry
