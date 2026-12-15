"""Publication baselines for ATSA evaluation.

Baselines implemented:
1. ``majority_vote``: 0 extra LLM calls atop shared Phase-1 ``X_H`` + Byzantine votes.
2. ``sync_mad``: Synchronous Multi-Agent Debate (Round 0 shared + Round 1 synchronous update,
   budget <= 2|H| LLM calls, no SafeArea, no Project).
3. ``bla_weak_validity``: Asynchronous Byzantine Lattice Agreement with Weak Validity
   (set-union join over structured k-claim schemas) measuring Byzantine Pollution Rate.
4. ``coordinate_wise_atsa``: k=3 independent ATSA instances on each claim coordinate
   (``l1/l2/l3`` or ``fault_type/service/primary_symptom``) directly contrasting the
   ``(b+1)f`` split-threshold trade-off against ``bla_weak_validity``.
5. ``embedding_filter_krum_tm``: Free-text diagnosis + embedding-space Byzantine filtering
   (Krum / Multi-Krum / Coordinate-wise Trimmed Mean; default encoder ``all-MiniLM-L6-v2``)
   with explicit embedding-to-tree mapping telemetry and Honest Dispersion vs Attack Shift.
6. ``centralized_oracle``: Single-agent LLM centralized reference reading full merged observations (0 Byzantine).
7. ``centralized_zscore_heuristic``: Deterministic 0-LLM centralized reference heuristic on RCAEval RE2.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import random
import re
import threading
from typing import Any, Callable, Iterable, Mapping, NamedTuple, Sequence

import numpy as np

from .atsa import ATSAConfig, InitMessage, RefineFn
from .attacks import AttackPlan, run_protocol_with_attack
from .datasets import BenchmarkSample
from .llm_client import LLMClient, resolve_vertex_id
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
    logical_calls_with_format_repair: int | None = None
    http_attempts: int | None = None
    response_models: tuple[str, ...] = ()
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
    init_logical_calls_with_format_repair: int | None = None,
    init_http_attempts: int | None = None,
    init_response_models: Sequence[str] = (),
    schedule_seed: int | None = None,
) -> BaselineMetrics:
    """Evaluate simple majority vote over ``X_H`` plus Byzantine Phase-1 votes (0 extra LLM calls).

    When ``schedule_seed`` is provided, each honest node collects its first ``m = n - f`` arriving
    votes under the shared ``adversarial_async`` schedule so arrival slices match ATSA identically.
    """
    hull = tree_convex_hull(tree, honest_inputs.values())
    decisions: dict[int, str] = {}
    n_total = len(honest_ids) + len(byzantine_ids)
    quorum_size = len(honest_ids)
    active_byz = attack_plan.attack not in ("none", "crash_silent")

    if schedule_seed is not None and n_total > 0:
        net = AsyncNetwork(
            num_nodes=n_total,
            seed=schedule_seed,
            scheduler_mode="adversarial_async",
            byzantine_ids=byzantine_ids,
        )
        received: dict[int, dict[int, str]] = {nid: {} for nid in honest_ids}

        def _make_handler(rx_id: int) -> Callable[[int, Any], None]:
            def _on_msg(sender: int, payload: Any) -> None:
                rmap = received[rx_id]
                if len(rmap) < quorum_size and sender not in rmap:
                    rmap[sender] = str(payload)

            return _on_msg

        for nid in honest_ids:
            net.register_handler(nid, _make_handler(nid))
        for bid in byzantine_ids:
            net.register_handler(bid, lambda _s, _m: None)

        for nid in honest_ids:
            net.broadcast(nid, honest_inputs[nid])
        if active_byz:
            for bid in byzantine_ids:
                rx_map = attack_plan.phase1_init_by_byz.get(bid)
                if rx_map:
                    net.send_equivocating(bid, {rx: str(im.vertex) for rx, im in rx_map.items()})

        net.run(stop_when=lambda: all(len(received[nid]) >= quorum_size for nid in honest_ids), max_events=50_000)
        for nid in honest_ids:
            votes = list(received[nid].values()) or [honest_inputs[nid]]
            decisions[nid] = str(_majority_vote_pick(tree, votes))
        sim_lat = round(net.now, 4)
        tot_msgs = net.messages_sent
    else:
        for nid in honest_ids:
            votes_sync: list[str] = [honest_inputs[h] for h in honest_ids]
            if active_byz:
                for bid in byzantine_ids:
                    rx_map = attack_plan.phase1_init_by_byz.get(bid)
                    if rx_map and nid in rx_map:
                        votes_sync.append(str(rx_map[nid].vertex))
            decisions[nid] = str(_majority_vote_pick(tree, votes_sync))
        sim_lat = 1.0
        tot_msgs = n_total * max(0, n_total - 1)

    decs = list(decisions.values())
    safety_viol = any(y_i not in hull for y_i in decs)
    agree_viol = any(distance(tree, yi, yj) > 1 for yi in decs for yj in decs)
    cpd, leaf_acc, deep_wrong = compute_tree_accuracy_metrics(tree, decs, ground_truth)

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
        total_messages=tot_msgs,
        sim_latency=sim_lat,
        logical_calls_with_format_repair=(
            init_logical_calls_with_format_repair
            if init_logical_calls_with_format_repair is not None
            else len(honest_ids)
        ),
        http_attempts=(
            init_http_attempts if init_http_attempts is not None else len(honest_ids)
        ),
        response_models=tuple(sorted({str(m) for m in init_response_models if str(m).strip()})),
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
    init_logical_calls_with_format_repair: int | None = None,
    init_http_attempts: int | None = None,
    init_response_models: Sequence[str] = (),
    schedule_seed: int | None = None,
    scheduler_mode: str = "adversarial_async",
    temperature: float | None = None,
) -> BaselineMetrics:
    """Synchronous 2-round Multi-Agent Debate without SafeArea or deterministic Projection.

    Round 0 reuses ``honest_inputs`` and ``honest_evidence`` identically (|H| calls).
    Round 1 feeds peer proposals (ordered/sliced via shared ``schedule_seed`` when active) to each
    honest agent for 1 LLM update call (|H| calls -> exact 2|H| total budget).
    """
    tree = sample.tree
    hull = tree_convex_hull(tree, honest_inputs.values())
    decisions: dict[int, str] = {}
    extra_prompt = 0
    extra_comp = 0
    extra_parse = 0
    extra_repair_calls = 0
    extra_http_attempts = 0
    observed_models: set[str] = {str(m) for m in init_response_models if str(m).strip()}
    max_r1_latency_ms = 0.0
    active_byz = attack_plan.attack not in ("none", "crash_silent")
    n_total = len(honest_ids) + len(byzantine_ids)

    # When schedule_seed is given, collect each node's m = n - f arriving Round-0 peer set
    # under the shared adversarial_async schedule so message-arrival slices match ATSA.
    peer_map_by_node: dict[int, list[tuple[int, str, str]]] = {}
    if schedule_seed is not None and n_total > 0:
        quorum_size = len(honest_ids)
        net = AsyncNetwork(
            num_nodes=n_total,
            seed=schedule_seed,
            scheduler_mode=scheduler_mode,
            byzantine_ids=byzantine_ids,
        )
        rx_buf: dict[int, dict[int, tuple[str, str]]] = {nid: {} for nid in honest_ids}

        def _make_rx(rx_id: int) -> Callable[[int, Any], None]:
            def _on_m(sender: int, payload: Any) -> None:
                buf = rx_buf[rx_id]
                if len(buf) < quorum_size and sender not in buf:
                    buf[sender] = (str(payload[0]), str(payload[1]))

            return _on_m

        for nid in honest_ids:
            net.register_handler(nid, _make_rx(nid))
        for bid in byzantine_ids:
            net.register_handler(bid, lambda _s, _m: None)

        for nid in honest_ids:
            net.broadcast(nid, (honest_inputs[nid], honest_evidence[nid]))
        if active_byz:
            for bid in byzantine_ids:
                rx_map = attack_plan.phase1_init_by_byz.get(bid)
                if rx_map:
                    net.send_equivocating(
                        bid, {rx: (str(im.vertex), str(im.evidence)) for rx, im in rx_map.items()}
                    )

        net.run(stop_when=lambda: all(len(rx_buf[nid]) >= quorum_size for nid in honest_ids), max_events=50_000)
        for nid in honest_ids:
            peer_map_by_node[nid] = [
                (sid, v_str, ev_str)
                for sid, (v_str, ev_str) in rx_buf[nid].items()
                if sid != nid
            ]
        r0_messages = net.messages_sent
        r0_sim_latency = round(net.now, 4)
    else:
        for nid in honest_ids:
            peers: list[tuple[int, str, str]] = [
                (other_h, honest_inputs[other_h], honest_evidence[other_h])
                for other_h in honest_ids
                if other_h != nid
            ]
            if active_byz:
                for bid in byzantine_ids:
                    rx_map = attack_plan.phase1_init_by_byz.get(bid)
                    if rx_map and nid in rx_map:
                        im = rx_map[nid]
                        peers.append((bid, str(im.vertex), str(im.evidence)))
            peer_map_by_node[nid] = peers
        # Round 0 exchanges one broadcast per node; Round 1 LLM update is purely local (do NOT double).
        r0_messages = n_total * max(0, n_total - 1)
        r0_sim_latency = 1.0

    for nid in honest_ids:
        peer_proposals = peer_map_by_node[nid]

        client = llm_client_by_node[nid]
        resp = client.llm_sync_mad_update(
            local_obs=local_obs_map[nid],
            tree_schema=sample.tree_schema_text,
            tree=tree,
            peer_proposals=peer_proposals,
            f=f,
            temperature=temperature,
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
        extra_repair_calls += int(resp.logical_calls_with_format_repair)
        extra_http_attempts += int(resp.http_attempts)
        if resp.response_model:
            observed_models.add(str(resp.response_model))
        if resp.parse_error:
            extra_parse += 1
        max_r1_latency_ms = max(max_r1_latency_ms, resp.latency_ms)

    decs = list(decisions.values())
    safety_viol = any(y_i not in hull for y_i in decs)
    agree_viol = any(distance(tree, yi, yj) > 1 for yi in decs for yj in decs)
    cpd, leaf_acc, deep_wrong = compute_tree_accuracy_metrics(tree, decs, sample.ground_truth)
    maj_vertex = str(_majority_vote_pick(tree, decs))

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
        total_messages=r0_messages,
        sim_latency=r0_sim_latency,
        logical_calls_with_format_repair=(
            (
                init_logical_calls_with_format_repair
                if init_logical_calls_with_format_repair is not None
                else len(honest_ids)
            )
            + extra_repair_calls
        ),
        http_attempts=(
            (init_http_attempts if init_http_attempts is not None else len(honest_ids))
            + extra_http_attempts
        ),
        response_models=tuple(sorted(observed_models)),
        extra={
            "majority_decision": maj_vertex,
            "majority_safety_viol": maj_vertex not in hull,
            "r1_max_llm_latency_ms": round(max_r1_latency_ms, 2),
        },
    )


def run_mad_then_phase2(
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
    init_logical_calls_with_format_repair: int | None = None,
    init_http_attempts: int | None = None,
    init_response_models: Sequence[str] = (),
    schedule_seed: int | None = None,
    temperature: float | None = None,
    cached_mad_metrics: BaselineMetrics | None = None,
    wait_mode: str = "strict",
    tau: int | None = None,
    scheduler_mode: str = "adversarial_async",
) -> BaselineMetrics:
    """Unfiltered Sync-MAD Round 1 (2|H| calls, no SafeArea/trigger/Project) followed by exact ATSA Phase 2.

    Feeds the per-node MAD Round-1 outputs ``x'_i`` directly into Nowak-Rybicki Pure Phase 2
    (``use_phase1=False``) inheriting task ``wait_mode``, ``tau``, and ``scheduler_mode`` (defaulting
    to ``strict``, ``tree.height``, ``adversarial_async``) using the same ``attack_plan`` and
    ``schedule_seed``, without modifying ``src/atsa.py``. Safety is evaluated strictly against the
    original honest convex hull ``conv_T(X_H)``.
    """
    tree = sample.tree
    original_hull = tree_convex_hull(tree, honest_inputs.values())
    n_total = len(honest_ids) + len(byzantine_ids)
    eff_tau = tree.height if tau is None else int(tau)

    if cached_mad_metrics is not None and cached_mad_metrics.variant == "sync_mad":
        mad_res = cached_mad_metrics
    else:
        mad_res = run_sync_mad(
            sample=sample,
            honest_inputs=honest_inputs,
            honest_evidence=honest_evidence,
            local_obs_map=local_obs_map,
            attack_plan=attack_plan,
            honest_ids=honest_ids,
            byzantine_ids=byzantine_ids,
            llm_client_by_node=llm_client_by_node,
            f=f,
            config_id=config_id,
            seed=seed,
            init_prompt_tokens=init_prompt_tokens,
            init_completion_tokens=init_completion_tokens,
            init_parse_errors=init_parse_errors,
            init_logical_calls_with_format_repair=init_logical_calls_with_format_repair,
            init_http_attempts=init_http_attempts,
            init_response_models=init_response_models,
            schedule_seed=schedule_seed,
            scheduler_mode=scheduler_mode,
            temperature=temperature,
        )

    mad_inputs = {nid: str(mad_res.decisions[nid]) for nid in honest_ids}
    phase2_seed = schedule_seed if schedule_seed is not None else seed
    p2_cfg = ATSAConfig(
        n=n_total,
        f=f,
        tau=eff_tau,
        wait_mode=wait_mode,  # type: ignore[arg-type]
        scheduler_mode=scheduler_mode,  # type: ignore[arg-type]
        seed=phase2_seed,
        use_phase1=False,
    )
    sim = run_protocol_with_attack(
        tree=tree,
        honest_inputs=mad_inputs,
        honest_evidence=honest_evidence,
        config=p2_cfg,
        attack_plan=attack_plan,
        byzantine_ids=byzantine_ids,
        refine_fn_by_node=None,
    )

    decisions = {nid: str(sim.decisions[nid]) for nid in honest_ids}
    decs = list(decisions.values())
    # Strong Tree-Convex Validity is checked against ORIGINAL honest inputs X_H, not MAD outputs!
    safety_viol = any(y_i not in original_hull for y_i in decs)
    agree_viol = (not sim.all_decided) or any(
        distance(tree, yi, yj) > 1 for yi in decs for yj in decs
    )
    cpd, leaf_acc, deep_wrong = compute_tree_accuracy_metrics(tree, decs, sample.ground_truth)

    return BaselineMetrics(
        variant="mad_then_phase2",
        decisions=decisions,
        safety_viol=safety_viol,
        agree_viol=agree_viol,
        cpd=cpd,
        leaf_acc=leaf_acc,
        deep_wrong_rate=deep_wrong,
        honest_llm_calls=mad_res.honest_llm_calls,
        honest_count=len(honest_ids),
        prompt_tokens=mad_res.prompt_tokens,
        completion_tokens=mad_res.completion_tokens,
        parse_errors=mad_res.parse_errors,
        total_messages=mad_res.total_messages + sim.network_messages_sent,
        sim_latency=round(mad_res.sim_latency + sim.virtual_time, 4),
        logical_calls_with_format_repair=mad_res.logical_calls_with_format_repair,
        http_attempts=mad_res.http_attempts,
        response_models=mad_res.response_models,
        extra={
            "mad_round0_messages": mad_res.total_messages,
            "mad_round0_sim_latency": mad_res.sim_latency,
            "phase2_messages": sim.network_messages_sent,
            "phase2_sim_latency": round(sim.virtual_time, 4),
            "phase2_all_decided": sim.all_decided,
            "phase2_wait_mode": wait_mode,
            "phase2_tau": eff_tau,
            "phase2_scheduler_mode": scheduler_mode,
            "mad_pre_phase2_safety_viol": mad_res.safety_viol,
            "mad_pre_phase2_agree_viol": mad_res.agree_viol,
            "r1_max_llm_latency_ms": mad_res.extra.get("r1_max_llm_latency_ms", 0.0),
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
    cached_meta: Mapping[str, Any] | None = None,
    schedule_seed: int | None = None,
    temperature: float | None = None,
) -> tuple[BaselineMetrics, dict[int, tuple[str, ...]], tuple[int, int, int]]:
    """Run asynchronous BLA Weak Validity over k=3 claims and measure Byzantine Pollution Rate."""
    claim_slots, allowed_slot_values = get_bla_claim_schema(sample)
    honest_claims_map: dict[int, tuple[str, ...]] = {}
    p_tok, c_tok, parse_errs = cached_tokens
    bla_repair_calls = len(honest_ids)
    bla_http_attempts = len(honest_ids)
    bla_models: set[str] = set()

    if cached_honest_claims is not None and set(cached_honest_claims.keys()) == set(honest_ids):
        honest_claims_map = {nid: tuple(cached_honest_claims[nid]) for nid in honest_ids}
        if cached_meta:
            bla_repair_calls = int(
                cached_meta.get("logical_calls_with_format_repair", len(honest_ids))
            )
            bla_http_attempts = int(cached_meta.get("http_attempts", bla_repair_calls))
            bla_models.update(
                str(m) for m in (cached_meta.get("response_models") or ()) if str(m).strip()
            )
    else:
        p_tok = 0
        c_tok = 0
        parse_errs = 0
        bla_repair_calls = 0
        bla_http_attempts = 0
        for nid in honest_ids:
            resp = llm_client_by_node[nid].llm_bla_claims(
                local_obs=local_obs_map[nid],
                claim_slots=claim_slots,
                allowed_slot_values=allowed_slot_values,
                context_schema=sample.tree_schema_text,
                temperature=temperature,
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
            bla_repair_calls += int(resp.logical_calls_with_format_repair)
            bla_http_attempts += int(resp.http_attempts)
            if resp.response_model:
                bla_models.add(str(resp.response_model))
            if resp.parse_error:
                parse_errs += 1

    honest_union: set[str] = set()
    for c_tup in honest_claims_map.values():
        honest_union.update(c_tup)

    byz_claims_by_id: dict[int, frozenset[str]] = {}
    all_forged_claims: set[str] = set()
    active_byz = (
        (not attack_plan.phase2_silent)
        and attack_plan.attack not in ("none", "crash_silent", "silent_adversarial_slice")
        and len(byzantine_ids) > 0
    )
    if active_byz:
        for bid in byzantine_ids:
            v_prim = attack_plan.phase2_targets_by_byz.get(bid, (sample.tree.root, sample.tree.root))[0]
            f_claims = _forged_bla_claims_from_vertex(sample, str(v_prim), honest_union)
            byz_claims_by_id[bid] = f_claims
            all_forged_claims.update(f_claims)

    forged_only = all_forged_claims - honest_union

    net = AsyncNetwork(
        num_nodes=n,
        seed=schedule_seed if schedule_seed is not None else seed,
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
        logical_calls_with_format_repair=bla_repair_calls,
        http_attempts=bla_http_attempts,
        response_models=tuple(sorted(bla_models)),
        extra={
            "lattice_comparable": lattice_comparable,
            "avg_output_claim_count": round(
                sum(len(s) for s in out_list) / max(1, len(out_list)), 3
            ),
            "forged_claims_count": len(forged_only),
            "bla_init_logical_calls_with_format_repair": bla_repair_calls,
            "bla_init_http_attempts": bla_http_attempts,
            "bla_init_response_models": sorted(bla_models),
        },
    )
    return metrics, honest_claims_map, (p_tok, c_tok, parse_errs)


# ---------------------------------------------------------------------------
# 3b. Coordinate-wise ATSA (k=3 independent ATSA instances over claim slots)
# ---------------------------------------------------------------------------


def _extract_slot_value(claims: Iterable[str], slot: str) -> str:
    """Return the cleaned value for ``slot`` from ``slot:value`` claims, or ``'ROOT'`` if absent/unknown."""
    prefix = f"{slot}:"
    for raw in claims:
        s = str(raw).strip()
        if s.startswith(prefix):
            val = s[len(prefix) :].strip()
            if val and val.lower() not in ("unknown", "none", "root", "no_local_anomaly"):
                return val
    return "ROOT"


def run_coordinate_wise_atsa(
    sample: BenchmarkSample,
    local_obs_map: Mapping[int, str],
    honest_evidence: Mapping[int, str],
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
    cached_meta: Mapping[str, Any] | None = None,
    schedule_seed: int | None = None,
    temperature: float | None = None,
    refine_fn_factory: Callable[[int, str, RootedTree], Mapping[int, RefineFn]] | None = None,
) -> tuple[BaselineMetrics, dict[int, tuple[str, ...]], tuple[int, int, int]]:
    """Run ``k = 3`` independent ATSA instances over claim coordinates and recombine decisions.

    Directly contrasts the ``(b+1)f`` per-coordinate split threshold and ``k``-fold message cost
    against ``bla_weak_validity`` (Weak Validity) on identical ``k = 3`` honest claim proposals.
    """
    claim_slots, allowed_slot_values = get_bla_claim_schema(sample)
    honest_claims_map: dict[int, tuple[str, ...]] = {}
    p_tok, c_tok, parse_errs = cached_tokens
    cw_init_repair_calls = len(honest_ids)
    cw_init_http_attempts = len(honest_ids)
    cw_models: set[str] = set()

    if cached_honest_claims is not None and set(cached_honest_claims.keys()) == set(honest_ids):
        honest_claims_map = {nid: tuple(cached_honest_claims[nid]) for nid in honest_ids}
        if cached_meta:
            cw_init_repair_calls = int(
                cached_meta.get("logical_calls_with_format_repair", len(honest_ids))
            )
            cw_init_http_attempts = int(cached_meta.get("http_attempts", cw_init_repair_calls))
            cw_models.update(
                str(m) for m in (cached_meta.get("response_models") or ()) if str(m).strip()
            )
    else:
        p_tok = 0
        c_tok = 0
        parse_errs = 0
        cw_init_repair_calls = 0
        cw_init_http_attempts = 0
        for nid in honest_ids:
            resp = llm_client_by_node[nid].llm_bla_claims(
                local_obs=local_obs_map[nid],
                claim_slots=claim_slots,
                allowed_slot_values=allowed_slot_values,
                context_schema=sample.tree_schema_text,
                temperature=temperature,
                log_context={
                    "sample_id": sample.sample_id,
                    "dataset": sample.dataset,
                    "schema_name": sample.schema_name,
                    "config_id": config_id,
                    "attack": "shared_bla_init",
                    "variant": "coordinate_wise_atsa",
                    "seed": seed,
                    "node_id": nid,
                },
            )
            honest_claims_map[nid] = resp.claims
            p_tok += resp.prompt_tokens
            c_tok += resp.completion_tokens
            cw_init_repair_calls += int(resp.logical_calls_with_format_repair)
            cw_init_http_attempts += int(resp.http_attempts)
            if resp.response_model:
                cw_models.add(str(resp.response_model))
            if resp.parse_error:
                parse_errs += 1

    honest_union: set[str] = set()
    for c_tup in honest_claims_map.values():
        honest_union.update(c_tup)

    active_byz = attack_plan.attack not in ("none", "crash_silent") and len(byzantine_ids) > 0
    byz_claims_prim: dict[int, frozenset[str]] = {}
    byz_claims_alt: dict[int, frozenset[str]] = {}
    all_forged_claims: set[str] = set()
    if active_byz and attack_plan.attack != "silent_adversarial_slice":
        for bid in byzantine_ids:
            v_prim, v_alt = attack_plan.phase2_targets_by_byz.get(
                bid, (sample.tree.root, sample.tree.root)
            )
            fc_p = _forged_bla_claims_from_vertex(sample, str(v_prim), honest_union)
            fc_a = _forged_bla_claims_from_vertex(sample, str(v_alt), honest_union)
            byz_claims_prim[bid] = fc_p
            byz_claims_alt[bid] = fc_a
            all_forged_claims.update(fc_p)
            all_forged_claims.update(fc_a)
    forged_only = all_forged_claims - honest_union

    eff_sched_seed = schedule_seed if schedule_seed is not None else seed
    coord_decisions: dict[int, dict[str, str]] = {nid: {} for nid in honest_ids}
    total_messages = 0
    max_sim_latency = 0.0
    total_refine_calls = 0
    any_coord_safety_viol = False
    any_coord_agree_viol = False
    abstain_count = 0
    total_coord_slots = len(honest_ids) * len(claim_slots)

    for c_idx, slot in enumerate(claim_slots):
        h_coord_inputs: dict[int, str] = {
            nid: _extract_slot_value(honest_claims_map[nid], slot) for nid in honest_ids
        }
        coord_leaves: set[str] = set(allowed_slot_values.get(slot, ()))
        coord_leaves.update(v for v in h_coord_inputs.values() if v != "ROOT")

        p1_byz_coord: dict[int, dict[int, InitMessage]] = {}
        p2_byz_coord: dict[int, tuple[str, str]] = {}
        if active_byz:
            if attack_plan.attack == "silent_adversarial_slice":
                rng_cw = random.Random(seed * 31 + c_idx)
                if honest_ids:
                    if len(byzantine_ids) <= len(honest_ids):
                        sampled_h = rng_cw.sample(list(honest_ids), len(byzantine_ids))
                    else:
                        sampled_h = [rng_cw.choice(honest_ids) for _ in byzantine_ids]
                    for bid, hid in zip(byzantine_ids, sampled_h):
                        p1_byz_coord[bid] = {rx: InitMessage(h_coord_inputs[hid], "") for rx in honest_ids}
            else:
                for bid in byzantine_ids:
                    v_p = _extract_slot_value(byz_claims_prim.get(bid, frozenset()), slot)
                    v_a = _extract_slot_value(byz_claims_alt.get(bid, frozenset()), slot)
                    if v_p != "ROOT":
                        coord_leaves.add(v_p)
                    if v_a != "ROOT":
                        coord_leaves.add(v_a)
                    orig_rx = attack_plan.phase1_init_by_byz.get(bid, {})
                    rx_inits: dict[int, InitMessage] = {}
                    for r_idx, rx in enumerate(honest_ids):
                        ev_str = str(orig_rx[rx].evidence) if rx in orig_rx else ""
                        chosen_c = v_p if (not attack_plan.phase2_equivocate or r_idx % 2 == 0) else v_a
                        rx_inits[rx] = InitMessage(chosen_c, ev_str)
                    p1_byz_coord[bid] = rx_inits
                    p2_byz_coord[bid] = (v_p, v_a)

        sorted_leaves = sorted(v for v in coord_leaves if v and v != "ROOT")
        coord_tree = RootedTree(
            ["ROOT"] + sorted_leaves,
            [("ROOT", lf) for lf in sorted_leaves],
            root="ROOT",
        )
        coord_plan = AttackPlan(
            attack=attack_plan.attack,
            effective_attack=attack_plan.effective_attack,
            phase1_init_by_byz=p1_byz_coord,
            phase2_targets_by_byz=p2_byz_coord,
            phase2_equivocate=attack_plan.phase2_equivocate,
            phase2_silent=attack_plan.phase2_silent,
            luring_mode=attack_plan.luring_mode,
        )
        use_p1 = refine_fn_factory is not None
        refine_map = refine_fn_factory(c_idx, slot, coord_tree) if refine_fn_factory is not None else None
        coord_cfg = ATSAConfig(
            n=n,
            f=f,
            tau=1,
            wait_mode="strict",
            balanced_sampling=False,
            scheduler_mode="adversarial_async",
            seed=eff_sched_seed,
            use_phase1=use_p1,
            enable_projection=True,
            byzantine_strategy="silent"
            if (not active_byz or attack_plan.phase2_silent)
            else "equivocate_and_forge",
        )
        sim_c = run_protocol_with_attack(
            tree=coord_tree,
            honest_inputs=h_coord_inputs,
            honest_evidence=honest_evidence,
            config=coord_cfg,
            attack_plan=coord_plan,
            byzantine_ids=byzantine_ids,
            refine_fn_by_node=refine_map,
        )
        total_messages += sim_c.network_messages_sent
        max_sim_latency = max(max_sim_latency, sim_c.virtual_time)
        total_refine_calls += sim_c.total_refine_calls
        c_hull = sim_c.convex_hull_honest
        c_decs = list(sim_c.decisions.values())
        if any(y not in c_hull for y in c_decs):
            any_coord_safety_viol = True
        if (not sim_c.all_decided) or any(distance(coord_tree, a, b) > 1 for a in c_decs for b in c_decs):
            any_coord_agree_viol = True
        for nid in honest_ids:
            val_dec = str(sim_c.decisions[nid])
            coord_decisions[nid][slot] = val_dec
            if val_dec == "ROOT":
                abstain_count += 1

    output_sets: dict[int, frozenset[str]] = {}
    tree_decisions: dict[int, str] = {}
    inconsistent_nodes = 0
    for nid in honest_ids:
        claims_out = frozenset(
            f"{slot}:{val}"
            for slot, val in coord_decisions[nid].items()
            if val != "ROOT"
        )
        output_sets[nid] = claims_out
        mapped_v = _map_bla_claim_set_to_vertex(sample, claims_out)
        tree_decisions[nid] = mapped_v

        # Check cross-coordinate tree-path consistency when multiple non-ROOT hierarchy slots are decided.
        if sample.dataset == "dbpedia":
            l1_v = coord_decisions[nid].get("l1", "ROOT")
            l2_v = coord_decisions[nid].get("l2", "ROOT")
            l3_v = coord_decisions[nid].get("l3", "ROOT")
            if l1_v != "ROOT" and l2_v != "ROOT" and f"{l1_v}/{l2_v}" not in sample.tree:
                inconsistent_nodes += 1
            elif l1_v != "ROOT" and l2_v != "ROOT" and l3_v != "ROOT" and f"{l1_v}/{l2_v}/{l3_v}" not in sample.tree:
                inconsistent_nodes += 1
        else:
            ft_v = coord_decisions[nid].get("fault_type", "ROOT")
            svc_v = coord_decisions[nid].get("service", "ROOT")
            if ft_v != "ROOT" and svc_v != "ROOT":
                cand = f"{ft_v}/{svc_v}" if sample.schema_name == "T_A" else f"{svc_v}/{ft_v}"
                if cand not in sample.tree:
                    inconsistent_nodes += 1

    polluted = any(bool(out_set & forged_only) for out_set in output_sets.values())
    strong_val_viol = any_coord_safety_viol or any(
        not out_set.issubset(honest_union) for out_set in output_sets.values()
    )
    decs = list(tree_decisions.values())
    agree_viol = any_coord_agree_viol or any(
        distance(sample.tree, yi, yj) > 1 for yi in decs for yj in decs
    )
    cpd, leaf_acc, deep_wrong = compute_tree_accuracy_metrics(
        sample.tree, decs, sample.ground_truth
    )

    metrics = BaselineMetrics(
        variant="coordinate_wise_atsa",
        decisions=tree_decisions,
        safety_viol=bool(strong_val_viol),
        agree_viol=bool(agree_viol),
        cpd=cpd,
        leaf_acc=leaf_acc,
        deep_wrong_rate=deep_wrong,
        honest_llm_calls=len(honest_ids) + total_refine_calls,
        honest_count=len(honest_ids),
        prompt_tokens=p_tok,
        completion_tokens=c_tok,
        parse_errors=parse_errs,
        total_messages=total_messages,
        sim_latency=round(max_sim_latency, 4),
        byzantine_pollution_rate=1.0 if polluted else 0.0,
        logical_calls_with_format_repair=cw_init_repair_calls,
        http_attempts=cw_init_http_attempts,
        response_models=tuple(sorted(cw_models)),
        extra={
            "k_coordinates": len(claim_slots),
            "coordinate_refine_calls": total_refine_calls,
            "abstain_rate": round(abstain_count / max(1, total_coord_slots), 4),
            "cross_coordinate_inconsistent_rate": round(
                inconsistent_nodes / max(1, len(honest_ids)), 4
            ),
            "avg_output_claim_count": round(
                sum(len(s) for s in output_sets.values()) / max(1, len(output_sets)), 3
            ),
            "bla_init_logical_calls_with_format_repair": cw_init_repair_calls,
            "bla_init_http_attempts": cw_init_http_attempts,
            "bla_init_response_models": sorted(cw_models),
        },
    )
    return metrics, honest_claims_map, (p_tok, c_tok, parse_errs)


# ---------------------------------------------------------------------------
# 4. H-CSC Free-Text + Embedding Filtering Baseline
# ---------------------------------------------------------------------------

_ST_MODEL_CACHE: dict[tuple[str, str], Any] = {}
_ST_LOCK = threading.Lock()
_DEFAULT_EXPECTED_MODELS_PATH = Path(__file__).resolve().parent.parent / "config" / "expected_models.json"


def load_pinned_encoder_config(config_path: str | Path | None = None) -> dict[str, str]:
    """Load and validate the pinned sentence-transformers encoder config from ``config/expected_models.json``."""
    cfg_p = Path(config_path) if config_path is not None else _DEFAULT_EXPECTED_MODELS_PATH
    if not cfg_p.is_file():
        raise RuntimeError(
            f"Pinned encoder config file not found at '{cfg_p.resolve()}'. "
            "Cannot load sentence_transformers encoder without pinned version & revision."
        )
    try:
        raw = json.loads(cfg_p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Failed to parse pinned encoder config '{cfg_p}': {exc}") from exc

    enc = raw.get("embedding_encoder")
    if not isinstance(enc, dict):
        raise RuntimeError(
            f"Missing 'embedding_encoder' block in '{cfg_p}'. "
            "Pin model_name, revision, and sentence_transformers_version before running."
        )
    model_name = str(enc.get("model_name", "")).strip()
    revision = str(enc.get("revision", "")).strip()
    st_ver = str(enc.get("sentence_transformers_version", "")).strip()
    if not model_name or not revision or not st_ver:
        raise RuntimeError(
            f"Incomplete 'embedding_encoder' pin in '{cfg_p}': "
            f"model_name={model_name!r}, revision={revision!r}, sentence_transformers_version={st_ver!r}."
        )
    if not re.fullmatch(r"[0-9a-fA-F]{40}", revision):
        raise RuntimeError(
            f"Pinned encoder revision must be a 40-char git commit SHA, got {revision!r} in '{cfg_p}'."
        )
    return {
        "backend": str(enc.get("backend", "sentence_transformers")).strip(),
        "model_name": model_name,
        "hf_repo_id": str(enc.get("hf_repo_id", f"sentence-transformers/{model_name}")).strip(),
        "revision": revision,
        "sentence_transformers_version": st_ver,
        "transformers_version": str(enc.get("transformers_version", "")).strip(),
        "torch_version": str(enc.get("torch_version", "")).strip(),
    }


def embed_texts_with_backend(
    texts: Sequence[str],
    backend: str = "sentence_transformers",
    st_model_name: str = "all-MiniLM-L6-v2",
    llm_client: LLMClient | None = None,
    st_revision: str | None = None,
    pinned_config_path: str | Path | None = None,
) -> tuple[np.ndarray, str]:
    """Embed texts into L2-normalized vectors in R^m, reporting the exact ``embedding_backend``.

    Default pinned encoder is ``sentence_transformers`` with ``all-MiniLM-L6-v2`` at the exact
    commit ``revision`` and package version recorded in ``config/expected_models.json``. Missing
    ``sentence-transformers`` or ANY version/revision/model mismatch raises immediately with ZERO
    silent fallback to ``tfidf_svd``. ``tfidf_svd`` runs ONLY when explicitly requested.
    """
    text_list = [str(t).strip() or "empty" for t in texts]
    if not text_list:
        raise ValueError("Cannot embed an empty list of texts.")

    def _l2_normalize(arr: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms > 1e-12, norms, 1.0)
        return arr / norms

    if backend in ("auto", "sentence_transformers"):
        pinned = load_pinned_encoder_config(pinned_config_path)
        allowed_names = {pinned["model_name"], pinned["hf_repo_id"]}
        if st_model_name not in allowed_names:
            raise RuntimeError(
                f"Embedding model mismatch: requested {st_model_name!r}, but pinned config requires "
                f"{pinned['model_name']!r} (no silent fallback)."
            )
        req_revision = pinned["revision"] if st_revision is None else str(st_revision).strip()
        if req_revision != pinned["revision"]:
            raise RuntimeError(
                f"Embedding revision mismatch for {st_model_name!r}: requested {req_revision!r}, "
                f"but pinned config requires {pinned['revision']!r} (no silent fallback)."
            )

        try:
            import sentence_transformers as _st_mod  # type: ignore
            from sentence_transformers import SentenceTransformer  # type: ignore
        except ImportError as exc:
            if backend == "sentence_transformers" or not (
                llm_client is not None and os.getenv("LLM_EMBEDDING_MODEL")
            ):
                raise ImportError(
                    f"sentence-transformers=={pinned['sentence_transformers_version']} ({st_model_name}@{req_revision[:12]}) "
                    "is required for embedding_filter_krum_tm and does NOT fall back silently to tfidf_svd. "
                    "Install pinned versions from requirements.txt or explicitly pass "
                    "embedding_backend='tfidf_svd' for diagnostic fallback."
                ) from exc
        else:
            installed_st_ver = str(getattr(_st_mod, "__version__", "") or "").strip()
            if installed_st_ver != pinned["sentence_transformers_version"]:
                raise RuntimeError(
                    f"sentence-transformers version mismatch: installed {installed_st_ver!r}, "
                    f"but pinned config requires {pinned['sentence_transformers_version']!r} "
                    "(no silent fallback; install exact versions from requirements.txt)."
                )
            cache_key = (st_model_name, req_revision)
            with _ST_LOCK:
                model = _ST_MODEL_CACHE.get(cache_key)
                if model is None:
                    model = SentenceTransformer(st_model_name, device="cpu", revision=req_revision)
                    _ST_MODEL_CACHE[cache_key] = model
            vecs = np.asarray(model.encode(text_list, convert_to_numpy=True), dtype=np.float64)
            return _l2_normalize(vecs), f"sentence_transformers:{st_model_name}@{req_revision[:12]}"

    if backend == "openai_embeddings" or (
        backend == "auto" and llm_client is not None and os.getenv("LLM_EMBEDDING_MODEL")
    ):
        if llm_client is None:
            raise ValueError("openai_embeddings backend requires an LLMClient instance.")
        emb_model = os.getenv("LLM_EMBEDDING_MODEL") or "text-embedding-3-small"
        vecs = np.asarray(llm_client.embed_texts(text_list, embedding_model=emb_model), dtype=np.float64)
        return _l2_normalize(vecs), f"openai_embeddings:{emb_model}"

    if backend == "tfidf_svd":
        try:
            from sklearn.decomposition import TruncatedSVD
            from sklearn.feature_extraction.text import TfidfVectorizer
        except ImportError as exc:
            raise ImportError(
                "scikit-learn is required for explicit backend='tfidf_svd'. "
                "Install scikit-learn (`python -m pip install scikit-learn`)."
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
        f"Unsupported embedding backend {backend!r}; expected 'sentence_transformers', "
        "'openai_embeddings', 'tfidf_svd', or 'auto'."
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


def map_embedding_selection_to_tree_vertex(
    selected_text: str,
    candidate_vertex_hint: str | None,
    tree: RootedTree,
    use_free_llm: bool,
    embedding_backend: str,
    primary_client: LLMClient | None = None,
) -> tuple[str, str, float]:
    """Explicitly map an embedding-filtered agent output to a ``RootedTree`` vertex for CPD scoring.

    Returns ``(resolved_vertex, mapper_description, mapping_error_flag)``:
    - When ``use_free_llm=False``, agents emit ``Category <vertex_id>. Evidence: ...``, so
      ``resolve_vertex_id`` resolves ``candidate_vertex_hint`` directly (``mapping_error=0.0``
      if valid in ``tree``, else fallback to ``tree.root`` with ``mapping_error=1.0``).
    - When ``use_free_llm=True``, first attempts exact vertex/path resolution on ``selected_text``;
      if unresolved, embeds all non-root vertex path descriptions with the SAME encoder and picks
      the cosine-nearest tree vertex, recording ``mapping_error=1.0`` whenever direct resolution failed.
    """
    if not use_free_llm and candidate_vertex_hint is not None:
        resolved = resolve_vertex_id(candidate_vertex_hint, tree)
        if resolved is not None:
            return resolved, "agent_proposal_vertex_lookup", 0.0
        return str(tree.root), "agent_proposal_vertex_lookup_fallback_root", 1.0

    direct = resolve_vertex_id(selected_text, tree)
    if direct is not None:
        return direct, "free_text_exact_vertex_match", 0.0

    # Cosine nearest-neighbor projection onto tree vertex label descriptions using the same encoder.
    cand_verts = [str(v) for v in tree.vertices if v != tree.root]
    if not cand_verts:
        return str(tree.root), "free_text_fallback_root", 1.0

    label_texts = [v.replace("/", " ") for v in cand_verts]
    backend_key = (
        "sentence_transformers"
        if embedding_backend.startswith("sentence_transformers")
        else ("openai_embeddings" if embedding_backend.startswith("openai_embeddings") else "tfidf_svd")
    )
    all_vecs, _ = embed_texts_with_backend(
        [selected_text] + label_texts, backend=backend_key, llm_client=primary_client
    )
    q_vec = all_vecs[0]
    cand_vecs = all_vecs[1:]
    sims = cand_vecs @ q_vec
    best_idx = int(np.argmax(sims))
    # Flag mapping_error=1.0 because free-text output did not resolve unambiguously to a tree vertex.
    return cand_verts[best_idx], "free_text_cosine_nearest_vertex", 1.0


def run_embedding_filter_krum_tm(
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
    embedding_backend: str = "sentence_transformers",
    st_model_name: str = "all-MiniLM-L6-v2",
    use_free_llm: bool = False,
    llm_client_by_node: Mapping[int, LLMClient] | None = None,
    init_prompt_tokens: int = 0,
    init_completion_tokens: int = 0,
    init_parse_errors: int = 0,
    init_logical_calls_with_format_repair: int | None = None,
    init_http_attempts: int | None = None,
    init_response_models: Sequence[str] = (),
    schedule_seed: int | None = None,
    scope: str = "quorum_nf",
    temperature: float | None = None,
) -> BaselineMetrics:
    """Evaluate embedding-space Byzantine filtering (Krum / Multi-Krum / Coordinate-wise Trimmed Mean).

    Fairness guarantees (WP3):
    - ``safety_viol`` uses the exact same Strong Tree-Convex Validity predicate as ATSA
      (``any(y_i not in hull)``); ``krum_selected_byzantine`` and ``trimmed_mean_nearest_byzantine``
      are retained in ``extra`` as diagnostics only.
    - Pinned default encoder is ``sentence_transformers`` (``all-MiniLM-L6-v2``) with NO silent
      fallback to ``tfidf_svd``.
    - Default ``scope='quorum_nf'`` runs each honest node on its own ``m = n - f`` asynchronous
      arrival slice under the shared ``schedule_seed`` / ``adversarial_async`` (preserving
      Byzantine per-receiver equivocation) and computes real ``agree_viol`` across per-node decisions.
    - Krum always uses configured ``f`` and records ``extra['krum_precondition_met'] = (n_view >= 2f+3)``.
    """
    if scope not in ("quorum_nf", "centralized_aggregator"):
        raise ValueError(
            f"Unsupported scope {scope!r}; expected 'quorum_nf' or 'centralized_aggregator'."
        )

    tree = sample.tree
    hull = tree_convex_hull(tree, honest_inputs.values())
    honest_set = set(honest_ids)
    n_total_cfg = len(honest_ids) + len(byzantine_ids)
    quorum_size = len(honest_ids)
    active_byz = attack_plan.attack not in ("none", "crash_silent")

    honest_text_map: dict[int, str] = {}
    extra_p = 0
    extra_c = 0
    extra_err = 0
    extra_repair_calls = 0
    extra_http_attempts = 0
    observed_models: set[str] = {str(m) for m in init_response_models if str(m).strip()}

    for nid in honest_ids:
        if use_free_llm and llm_client_by_node and nid in llm_client_by_node:
            f_resp = llm_client_by_node[nid].llm_free_diagnosis(
                local_obs=local_obs_map[nid],
                dataset=sample.dataset,
                temperature=temperature,
                log_context={
                    "sample_id": sample.sample_id,
                    "dataset": sample.dataset,
                    "schema_name": sample.schema_name,
                    "config_id": config_id,
                    "attack": attack_plan.attack,
                    "variant": "embedding_filter_krum_tm",
                    "seed": seed,
                    "node_id": nid,
                },
            )
            txt = f"{f_resp.diagnosis}. {f_resp.evidence}"
            honest_text_map[nid] = txt
            extra_p += f_resp.prompt_tokens
            extra_c += f_resp.completion_tokens
            extra_repair_calls += int(f_resp.logical_calls_with_format_repair)
            extra_http_attempts += int(f_resp.http_attempts)
            if f_resp.response_model:
                observed_models.add(str(f_resp.response_model))
            if f_resp.parse_error:
                extra_err += 1
        else:
            honest_text_map[nid] = f"Category {honest_inputs[nid]}. Evidence: {honest_evidence[nid]}"

    primary_client = (
        llm_client_by_node[honest_ids[0]]
        if llm_client_by_node and honest_ids[0] in llm_client_by_node
        else None
    )

    # Collect per-node local views (quorum_nf) or single global view (centralized_aggregator)
    # Each entry in a view is (sender_id, vertex_str, text_str).
    views_by_node: dict[int, list[tuple[int, str, str]]] = {}
    active_byz_ids: list[int] = []
    if active_byz:
        for bid in byzantine_ids:
            if attack_plan.phase1_init_by_byz.get(bid):
                active_byz_ids.append(bid)

    if scope == "quorum_nf":
        if schedule_seed is not None and n_total_cfg > 0:
            net = AsyncNetwork(
                num_nodes=n_total_cfg,
                seed=schedule_seed,
                scheduler_mode="adversarial_async",
                byzantine_ids=byzantine_ids,
            )
            rx_buf: dict[int, dict[int, tuple[str, str]]] = {nid: {} for nid in honest_ids}

            def _make_rx(rx_id: int) -> Callable[[int, Any], None]:
                def _on_m(sender: int, payload: Any) -> None:
                    buf = rx_buf[rx_id]
                    if len(buf) < quorum_size and sender not in buf:
                        buf[sender] = (str(payload[0]), str(payload[1]))

                return _on_m

            for nid in honest_ids:
                net.register_handler(nid, _make_rx(nid))
            for bid in byzantine_ids:
                net.register_handler(bid, lambda _s, _m: None)

            for nid in honest_ids:
                net.broadcast(nid, (honest_inputs[nid], honest_text_map[nid]))
            if active_byz:
                for bid in byzantine_ids:
                    rx_map = attack_plan.phase1_init_by_byz.get(bid)
                    if rx_map:
                        net.send_equivocating(
                            bid,
                            {
                                rx: (
                                    str(im.vertex),
                                    f"Category {im.vertex}. Evidence: {im.evidence}",
                                )
                                for rx, im in rx_map.items()
                            },
                        )

            net.run(
                stop_when=lambda: all(len(rx_buf[nid]) >= quorum_size for nid in honest_ids),
                max_events=50_000,
            )
            for nid in honest_ids:
                views_by_node[nid] = [
                    (sid, v_str, t_str) for sid, (v_str, t_str) in sorted(rx_buf[nid].items())
                ]
            tot_msgs = net.messages_sent
            sim_lat = round(net.now, 4)
        else:
            for nid in honest_ids:
                v_list: list[tuple[int, str, str]] = [
                    (hid, honest_inputs[hid], honest_text_map[hid]) for hid in honest_ids
                ]
                if active_byz:
                    for bid in byzantine_ids:
                        rx_map = attack_plan.phase1_init_by_byz.get(bid)
                        if rx_map and nid in rx_map:
                            im = rx_map[nid]
                            v_list.append(
                                (bid, str(im.vertex), f"Category {im.vertex}. Evidence: {im.evidence}")
                            )
                views_by_node[nid] = v_list
            tot_msgs = n_total_cfg * max(0, n_total_cfg - 1)
            sim_lat = 1.0
    else:
        # Centralized aggregator diagnostic scope: single global view (legacy behavior).
        global_view: list[tuple[int, str, str]] = [
            (hid, honest_inputs[hid], honest_text_map[hid]) for hid in honest_ids
        ]
        if active_byz:
            for bid in byzantine_ids:
                rx_map = attack_plan.phase1_init_by_byz.get(bid)
                if rx_map:
                    first_rx = honest_ids[0]
                    im = rx_map.get(first_rx, next(iter(rx_map.values())))
                    global_view.append(
                        (bid, str(im.vertex), f"Category {im.vertex}. Evidence: {im.evidence}")
                    )
        for nid in honest_ids:
            views_by_node[nid] = global_view
        tot_msgs = len(global_view) * max(0, len(global_view) - 1)
        sim_lat = 1.0

    # Batch-embed all unique texts once with the pinned encoder (deterministic, fast).
    unique_texts: list[str] = []
    text_to_idx: dict[str, int] = {}
    for hid in honest_ids:
        t = honest_text_map[hid]
        if t not in text_to_idx:
            text_to_idx[t] = len(unique_texts)
            unique_texts.append(t)
    for v_list in views_by_node.values():
        for _sid, _v, t in v_list:
            if t not in text_to_idx:
                text_to_idx[t] = len(unique_texts)
                unique_texts.append(t)

    all_unique_vecs, resolved_backend = embed_texts_with_backend(
        unique_texts,
        backend=embedding_backend,
        st_model_name=st_model_name,
        llm_client=primary_client,
    )

    # Honest dispersion & global attack shift diagnostics
    h_vecs = np.asarray([all_unique_vecs[text_to_idx[honest_text_map[hid]]] for hid in honest_ids])
    h_count = len(honest_ids)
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

    # Gather all unique Byzantine texts observed in views for attack-shift diagnostic
    byz_obs_vecs: list[np.ndarray] = []
    seen_byz_pairs: set[tuple[int, str]] = set()
    for v_list in views_by_node.values():
        for sid, _v, t in v_list:
            if sid not in honest_set and (sid, t) not in seen_byz_pairs:
                seen_byz_pairs.add((sid, t))
                byz_obs_vecs.append(all_unique_vecs[text_to_idx[t]])
    if byz_obs_vecs:
        combined_vecs = np.vstack([h_vecs, np.asarray(byz_obs_vecs)])
        mu_all = np.mean(combined_vecs, axis=0)
        mu_a_norm = float(np.linalg.norm(mu_all))
        mu_all_u = mu_all / mu_a_norm if mu_a_norm > 1e-12 else mu_all
        attack_shift = max(0.0, 1.0 - float(np.dot(mu_honest_u, mu_all_u)))
        attack_shift_euc = float(np.linalg.norm(mu_honest - mu_all))
    else:
        attack_shift = 0.0
        attack_shift_euc = 0.0

    filter_failure = 1.0 if (byz_obs_vecs and honest_dispersion >= attack_shift) else 0.0

    # Per-node Krum / Multi-Krum / Trimmed Mean using CONFIGURED f (WP3d)
    decisions: dict[int, str] = {}
    tm_vertices: dict[int, str] = {}
    krum_sel_byz_flags: list[bool] = []
    tm_sel_byz_flags: list[bool] = []
    mkrum_leaked_rates: list[float] = []
    mkrum_dropped_rates: list[float] = []
    map_err_flags: list[float] = []
    mapper_names: set[str] = set()
    view_sizes: list[int] = []

    for nid in honest_ids:
        v_list = views_by_node[nid]
        view_sizes.append(len(v_list))
        view_ids = [sid for sid, _v, _t in v_list]
        view_verts = {sid: v_str for sid, v_str, _t in v_list}
        view_texts = {sid: t_str for sid, _v, t_str in v_list}
        view_vecs = np.asarray([all_unique_vecs[text_to_idx[t_str]] for _sid, _v, t_str in v_list])

        filt = _krum_and_trimmed_mean(view_vecs, view_ids, honest_set, f=f)
        krum_nid = filt["krum_selected_node"]
        sel_v, m_name, m_err = map_embedding_selection_to_tree_vertex(
            selected_text=view_texts[krum_nid],
            candidate_vertex_hint=view_verts.get(krum_nid),
            tree=tree,
            use_free_llm=use_free_llm,
            embedding_backend=resolved_backend,
            primary_client=primary_client,
        )
        decisions[nid] = sel_v
        mapper_names.add(m_name)
        map_err_flags.append(m_err)

        tm_nid = filt["trimmed_mean_nearest_node"]
        tm_v, _, _ = map_embedding_selection_to_tree_vertex(
            selected_text=view_texts[tm_nid],
            candidate_vertex_hint=view_verts.get(tm_nid),
            tree=tree,
            use_free_llm=use_free_llm,
            embedding_backend=resolved_backend,
            primary_client=primary_client,
        )
        tm_vertices[nid] = tm_v
        krum_sel_byz_flags.append(bool(filt["krum_selected_byzantine"]))
        tm_sel_byz_flags.append(bool(filt["trimmed_mean_nearest_byzantine"]))
        mkrum_leaked_rates.append(float(filt["multi_krum_byz_leaked_rate"]))
        mkrum_dropped_rates.append(float(filt["multi_krum_honest_dropped_rate"]))

    decs = list(decisions.values())
    # WP3(a): EXACT same Strong Tree-Convex Validity definition as ATSA!
    safety_viol = any(y_i not in hull for y_i in decs)
    # WP3(c): Real 1-edge agreement check across honest nodes (NOT hardcoded False!).
    agree_viol = any(distance(tree, yi, yj) > 1 for yi in decs for yj in decs)
    cpd, leaf_acc, deep_wrong = compute_tree_accuracy_metrics(tree, decs, sample.ground_truth)
    encoder_name = (
        resolved_backend.split(":", 1)[1] if ":" in resolved_backend else resolved_backend
    )
    min_view_size = min(view_sizes) if view_sizes else 0
    krum_precondition_met = bool(min_view_size >= 2 * f + 3)
    primary_mapper = sorted(mapper_names)[0] if mapper_names else "unknown"

    return BaselineMetrics(
        variant="embedding_filter_krum_tm",
        decisions=decisions,
        safety_viol=safety_viol,
        agree_viol=agree_viol,
        cpd=cpd,
        leaf_acc=leaf_acc,
        deep_wrong_rate=deep_wrong,
        honest_llm_calls=(2 * len(honest_ids) if use_free_llm else len(honest_ids)),
        honest_count=len(honest_ids),
        prompt_tokens=init_prompt_tokens + extra_p,
        completion_tokens=init_completion_tokens + extra_c,
        parse_errors=init_parse_errors + extra_err,
        total_messages=tot_msgs,
        sim_latency=sim_lat,
        honest_dispersion=round(honest_dispersion, 6),
        attack_shift=round(attack_shift, 6),
        filter_failure_rate=filter_failure,
        embedding_backend=resolved_backend,
        logical_calls_with_format_repair=(
            (
                init_logical_calls_with_format_repair
                if init_logical_calls_with_format_repair is not None
                else len(honest_ids)
            )
            + extra_repair_calls
        ),
        http_attempts=(
            (init_http_attempts if init_http_attempts is not None else len(honest_ids))
            + extra_http_attempts
        ),
        response_models=tuple(sorted(observed_models)),
        extra={
            "scope": scope,
            "input_mode": "free_llm" if use_free_llm else "structured",
            "encoder_name": encoder_name,
            "encoder_revision": (
                load_pinned_encoder_config()["revision"]
                if resolved_backend.startswith("sentence_transformers:")
                else None
            ),
            "encoder_fallback": bool(resolved_backend == "tfidf_svd"),
            "krum_f_configured": int(f),
            "min_view_size": int(min_view_size),
            "krum_precondition_met": krum_precondition_met,
            "embedding_to_tree_mapper": primary_mapper,
            "mapping_error_rate": round(float(np.mean(map_err_flags)), 4) if map_err_flags else 0.0,
            "honest_dispersion_euclidean": round(honest_disp_euc, 6),
            "attack_shift_euclidean": round(attack_shift_euc, 6),
            "krum_selected_byzantine": any(krum_sel_byz_flags),
            "krum_selected_byzantine_rate": round(float(np.mean(krum_sel_byz_flags)), 4),
            "multi_krum_byz_leaked_rate": round(float(np.mean(mkrum_leaked_rates)), 4),
            "multi_krum_honest_dropped_rate": round(float(np.mean(mkrum_dropped_rates)), 4),
            "trimmed_mean_nearest_byzantine": any(tm_sel_byz_flags),
            "trimmed_mean_vertex": tm_vertices.get(honest_ids[0], str(tree.root)),
        },
    )


# Backward-compatible alias for earlier tests/scripts
run_hcsc_embedding = run_embedding_filter_krum_tm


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
    temperature: float = 0.0,
) -> tuple[BaselineMetrics, dict[str, Any]]:
    """Run single-agent centralized oracle reference with 1 LLM call, temperature=0.0, and 0 Byzantine faults."""
    if cached_oracle is not None:
        vertex_id = str(cached_oracle["vertex_id"])
        p_tok = int(cached_oracle["prompt_tokens"])
        c_tok = int(cached_oracle["completion_tokens"])
        parse_err = int(cached_oracle["parse_errors"])
        lat_ms = float(cached_oracle.get("latency_ms", 0.0))
        ora_repair_calls = int(cached_oracle.get("logical_calls_with_format_repair", 1))
        ora_http_attempts = int(
            cached_oracle.get("http_attempts", cached_oracle.get("api_requests", ora_repair_calls))
        )
        ora_resp_model = str(cached_oracle.get("response_model", "") or "")
        cache_entry = dict(cached_oracle)
    else:
        merged_obs = build_oracle_merged_observation(sample)
        resp = llm_client.llm_init(
            local_obs=merged_obs,
            tree_schema=sample.tree_schema_text,
            tree=sample.tree,
            temperature=temperature,
            log_context={
                "sample_id": sample.sample_id,
                "dataset": sample.dataset,
                "schema_name": sample.schema_name,
                "config_id": config_id,
                "attack": "crash_silent",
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
        ora_repair_calls = int(resp.logical_calls_with_format_repair)
        ora_http_attempts = int(resp.http_attempts)
        ora_resp_model = str(resp.response_model or "")
        cache_entry = {
            "sample_id": sample.sample_id,
            "dataset": sample.dataset,
            "schema_name": sample.schema_name,
            "seed": seed,
            "model": llm_client.config.model,
            "response_model": ora_resp_model,
            "temperature": float(temperature),
            "vertex_id": vertex_id,
            "evidence": resp.evidence,
            "prompt_tokens": p_tok,
            "completion_tokens": c_tok,
            "parse_errors": parse_err,
            "logical_calls_with_format_repair": ora_repair_calls,
            "http_attempts": ora_http_attempts,
            "api_requests": ora_http_attempts,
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
        logical_calls_with_format_repair=ora_repair_calls,
        http_attempts=ora_http_attempts,
        response_models=((ora_resp_model,) if ora_resp_model else ()),
        extra={"paradigm": "centralized_reference", "llm_latency_ms": round(lat_ms, 2)},
    )
    return metrics, cache_entry


# ---------------------------------------------------------------------------
# 6. Centralized Non-LLM Z-Score Heuristic Reference for RCAEval RE2
# ---------------------------------------------------------------------------

_METRIC_Z_LINE_RE = re.compile(r"^-\s*([A-Za-z0-9_\-\.]+):\s*z=([0-9]+(?:\.[0-9]+)?)")
_TRACE_LINE_RE = re.compile(r"^-\s*([A-Za-z0-9_\-\.]+)\s*::.*?\(([0-9]+(?:\.[0-9]+)?)x\)")
_LOG_ERR_LINE_RE = re.compile(r"^-\s*\[ERR\]\s*([A-Za-z0-9_\-\.]+):.*?delta=([+\-]?[0-9]+)")


def _infer_fault_from_metric_col(col: str, valid_faults: set[str]) -> str | None:
    low = col.lower()
    mapping = (
        ("cpu", "cpu"),
        ("mem", "mem"),
        ("disk", "disk"),
        ("socket", "socket"),
        ("loss", "loss"),
        ("latency", "delay"),
        ("error", "loss" if "loss" in valid_faults else "delay"),
    )
    for substr, ft in mapping:
        if substr in low and ft in valid_faults:
            return ft
    return None


def run_centralized_zscore_heuristic(sample: BenchmarkSample) -> BaselineMetrics:
    """Deterministic 0-LLM centralized reference heuristic selecting max/sum z-score (service, fault) on RCAEval."""
    if sample.dataset != "rcaeval":
        raise ValueError(
            f"centralized_zscore_heuristic applies only to 'rcaeval', got {sample.dataset!r}."
        )

    tree = sample.tree
    leaves = [str(v) for v in tree.vertices if v != tree.root and not tree.children[v]]
    if sample.schema_name == "T_A":
        valid_faults = {lf.split("/")[0] for lf in leaves if "/" in lf}
        valid_services = {lf.split("/")[1] for lf in leaves if "/" in lf}
    else:
        valid_services = {lf.split("/")[0] for lf in leaves if "/" in lf}
        valid_faults = {lf.split("/")[1] for lf in leaves if "/" in lf}

    max_z_by_pair: dict[tuple[str, str], float] = {}
    sum_z_by_pair: dict[tuple[str, str], float] = {}

    def _record(svc: str, ft: str, val: float) -> None:
        key = (svc, ft)
        max_z_by_pair[key] = max(max_z_by_pair.get(key, 0.0), val)
        sum_z_by_pair[key] = sum_z_by_pair.get(key, 0.0) + val

    src_obs = sample.metadata.get("source_obs", {})
    metrics_txt = str(src_obs.get("metrics", ""))
    for raw_ln in metrics_txt.splitlines():
        m = _METRIC_Z_LINE_RE.match(raw_ln.strip())
        if not m:
            continue
        col_name, z_str = m.group(1), m.group(2)
        z_val = float(z_str)
        matched_svc = next((s for s in valid_services if col_name.lower().startswith(s.lower())), None)
        matched_ft = _infer_fault_from_metric_col(col_name, valid_faults)
        if matched_svc and matched_ft:
            _record(matched_svc, matched_ft, z_val)

    # Secondary telemetry tie-breakers from traces (latency multiplier) and error logs
    traces_txt = str(src_obs.get("traces", ""))
    if "delay" in valid_faults:
        for raw_ln in traces_txt.splitlines():
            mt = _TRACE_LINE_RE.match(raw_ln.strip())
            if not mt:
                continue
            svc_raw, mult_str = mt.group(1), mt.group(2)
            matched_svc = next((s for s in valid_services if s.lower() == svc_raw.lower()), None)
            if matched_svc:
                _record(matched_svc, "delay", math.log1p(float(mult_str)))

    logs_txt = str(src_obs.get("logs", ""))
    for raw_ln in logs_txt.splitlines():
        ml = _LOG_ERR_LINE_RE.match(raw_ln.strip())
        if not ml:
            continue
        svc_raw, delta_str = ml.group(1), ml.group(2)
        matched_svc = next((s for s in valid_services if s.lower() == svc_raw.lower()), None)
        delta_v = max(0, int(delta_str))
        if matched_svc and delta_v > 0:
            for ft in valid_faults:
                _record(matched_svc, ft, 0.25 * math.log1p(delta_v))

    if max_z_by_pair:
        best_svc, best_ft = max(
            max_z_by_pair.keys(),
            key=lambda k: (max_z_by_pair[k], sum_z_by_pair[k], k[0], k[1]),
        )
        candidate = f"{best_ft}/{best_svc}" if sample.schema_name == "T_A" else f"{best_svc}/{best_ft}"
        chosen = candidate if candidate in tree else str(tree.root)
    else:
        chosen = str(tree.root)

    cpd, leaf_acc, deep_wrong = compute_tree_accuracy_metrics(tree, [chosen], sample.ground_truth)
    return BaselineMetrics(
        variant="centralized_zscore_heuristic",
        decisions={0: chosen},
        safety_viol=False,
        agree_viol=False,
        cpd=cpd,
        leaf_acc=leaf_acc,
        deep_wrong_rate=deep_wrong,
        honest_llm_calls=0,
        honest_count=1,
        prompt_tokens=0,
        completion_tokens=0,
        parse_errors=0,
        total_messages=0,
        sim_latency=0.0,
        logical_calls_with_format_repair=0,
        http_attempts=0,
        response_models=(),
        extra={
            "paradigm": "centralized_reference",
            "top_score": round(max(max_z_by_pair.values()), 4) if max_z_by_pair else 0.0,
        },
    )


# Backward-compatible alias for earlier callers/tests
run_zscore_heuristic = run_centralized_zscore_heuristic
