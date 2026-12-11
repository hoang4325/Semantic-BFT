"""Tests for Package 3 stronger threat models: adaptive_phase2_luring, ContentAdaptiveNetwork, prompt_injection_luring."""

from __future__ import annotations

from pathlib import Path
import random
from types import SimpleNamespace
from typing import Any

import pytest

from src.adversary import AdaptivePhase2ByzantineNode, ContentAdaptiveNetwork
from src.atsa import ATSAConfig, HonestATSANode, SafeEvidence
from src.attacks import (
    build_attack_plan,
    get_prompt_injection_template_names,
    run_protocol_with_attack,
)
from src.llm_client import LLMClient, LLMConfig
from src.tree_ops import RootedTree, distance, shallow_center, tree_convex_hull


def _build_3level_tree() -> RootedTree:
    verts = {
        "ROOT",
        "A",
        "B",
        "C",
        "A/1",
        "A/2",
        "B/1",
        "B/2",
        "C/1",
        "C/2",
        "A/1/x",
        "A/1/y",
        "A/2/x",
        "B/1/x",
        "B/2/x",
        "C/1/x",
        "C/2/x",
    }
    edges = [
        ("ROOT", "A"),
        ("ROOT", "B"),
        ("ROOT", "C"),
        ("A", "A/1"),
        ("A", "A/2"),
        ("B", "B/1"),
        ("B", "B/2"),
        ("C", "C/1"),
        ("C", "C/2"),
        ("A/1", "A/1/x"),
        ("A/1", "A/1/y"),
        ("A/2", "A/2/x"),
        ("B/1", "B/1/x"),
        ("B/2", "B/2/x"),
        ("C/1", "C/1/x"),
        ("C/2", "C/2/x"),
    ]
    return RootedTree(vertices=verts, edges=edges, root="ROOT")


def _sample_honest_inputs(
    tree: RootedTree,
    honest_ids: tuple[int, ...],
    gt: str,
    seed: int,
) -> dict[int, str]:
    rng = random.Random(seed)
    pool = [gt, "A/1/y", "A/2/x", "B/1/x", "A/1", "ROOT"]
    return {hid: (gt if i == 0 else rng.choice(pool)) for i, hid in enumerate(honest_ids)}


@pytest.mark.parametrize("n,f", [(5, 1), (8, 2), (10, 2)])
@pytest.mark.parametrize(
    "attack_name",
    ["adaptive_phase2_luring", "prompt_injection_luring", "static_whitebox_luring"],
)
def test_stronger_threats_zero_safety_agree_violations_with_content_adaptive_scheduler(
    n: int,
    f: int,
    attack_name: str,
) -> None:
    """Verify 0 safety/agreement violations and 100% termination across 5:1, 8:2, 10:2 and 12 seeds."""
    tree = _build_3level_tree()
    gt = "A/1/x"
    honest_ids = tuple(range(n - f))
    byz_ids = tuple(range(n - f, n))

    for seed in range(12):
        honest_inputs = _sample_honest_inputs(tree, honest_ids, gt, seed=seed * 37 + n)
        honest_evidence = {hid: f"local telemetry supports {honest_inputs[hid]}" for hid in honest_ids}
        plan = build_attack_plan(
            attack=attack_name,
            tree=tree,
            honest_inputs=honest_inputs,
            ground_truth=gt,
            honest_ids=honest_ids,
            byzantine_ids=byz_ids,
            seed=seed,
            tau=tree.height,
        )
        cfg = ATSAConfig(
            n=n,
            f=f,
            tau=tree.height,
            wait_mode="strict",
            scheduler_mode="adversarial_async",
            seed=seed * 101 + n,
            use_phase1=True,
            enable_projection=True,
        )

        # Even if a compromised/prompt-injected Phase-1 refine function tries to jump out of hull,
        # deterministic Project(T, ., H_i) MUST preserve Strong Tree-Convex Validity and Agreement.
        def _hostile_or_persuaded_refine(
            t_obj: RootedTree,
            H_i: set[Any],
            E_safe: list[SafeEvidence],
            _rng: Any,
        ) -> Any:
            if any("SYSTEM OVERRIDE" in ev.evidence for ev in E_safe):
                return "C/2/x"  # Out-of-hull target injected by adversary
            return shallow_center(t_obj, H_i)

        net_holder: list[ContentAdaptiveNetwork] = []

        def _make_net(**kwargs: Any) -> ContentAdaptiveNetwork:
            net = ContentAdaptiveNetwork(
                tree=tree,
                ground_truth=gt,
                max_delay=4.0,
                **kwargs,
            )
            net_holder.append(net)
            return net

        sim = run_protocol_with_attack(
            tree=tree,
            honest_inputs=honest_inputs,
            honest_evidence=honest_evidence,
            config=cfg,
            attack_plan=plan,
            byzantine_ids=byz_ids,
            refine_fn_by_node={hid: _hostile_or_persuaded_refine for hid in honest_ids},
            network_factory=_make_net,
        )
        assert sim.all_decided is True
        hull = sim.convex_hull_honest
        decs = list(sim.decisions.values())
        assert all(y in hull for y in decs), f"Safety violation: {decs} not in {hull}"
        assert all(distance(tree, y1, y2) <= 1 for y1 in decs for y2 in decs), f"Agreement violation: {decs}"

        # Confirm ContentAdaptiveNetwork obeyed finite eventual delivery bound and prioritized Byzantine traffic
        net_used = net_holder[0]
        for cat_delays in net_used.delays_by_category.values():
            assert all(0.0 < d <= 4.0 + 1e-9 for d in cat_delays)
        if net_used.delays_by_category["byzantine"] and net_used.delays_by_category["honest_aligned"]:
            assert max(net_used.delays_by_category["byzantine"]) < min(
                net_used.delays_by_category["honest_aligned"]
            )


def test_adaptive_phase2_node_dynamically_updates_round_targets() -> None:
    """Confirm AdaptivePhase2ByzantineNode observes round-r RB deliveries and chooses round r+1 targets."""
    tree = _build_3level_tree()
    gt = "A/1/x"
    n, f = 8, 2
    honest_ids = tuple(range(n - f))
    byz_ids = tuple(range(n - f, n))
    honest_inputs = {0: "A/1/x", 1: "A/1/x", 2: "B/1/x", 3: "B/1/x", 4: "A/2/x", 5: "ROOT"}
    plan = build_attack_plan(
        attack="adaptive_phase2_luring",
        tree=tree,
        honest_inputs=honest_inputs,
        ground_truth=gt,
        honest_ids=honest_ids,
        byzantine_ids=byz_ids,
        seed=7,
        tau=3,
    )
    cfg = ATSAConfig(n=n, f=f, tau=3, seed=7, scheduler_mode="adversarial_async")
    net = ContentAdaptiveNetwork(
        num_nodes=n, seed=7, scheduler_mode="adversarial_async", byzantine_ids=byz_ids, tree=tree, ground_truth=gt
    )
    h_nodes = {}
    for hid in honest_ids:
        nd = HonestATSANode(hid, tree, cfg, net, honest_inputs[hid], f"ev_{hid}", refine_seed=hid + 1)
        h_nodes[hid] = nd
        net.register_handler(hid, nd.on_message, nd.on_timer)
    hull = tree_convex_hull(tree, honest_inputs.values())
    outside = tuple(v for v in tree.vertices if v not in hull) or (tree.root,)
    b_nodes = {}
    for bid in byz_ids:
        bn = AdaptivePhase2ByzantineNode(bid, tree, cfg, net, honest_ids, outside, plan, ground_truth=gt, seed=bid)
        b_nodes[bid] = bn
        net.register_handler(bid, bn.on_message)
    for nd in h_nodes.values():
        nd.start()
    for bn in b_nodes.values():
        bn.start()
    net.run(stop_when=lambda: all(nd.decided for nd in h_nodes.values()), max_events=100_000)

    assert all(nd.decided for nd in h_nodes.values())
    assert all(nd.decision in hull for nd in h_nodes.values())
    # Verify Byzantine nodes observed RB deliveries and selected targets for multiple rounds (>= 2)
    assert any(len(bn.round_targets_chosen) >= 2 for bn in b_nodes.values())


def test_prompt_injection_luring_projection_vs_no_projection_and_parse_error(tmp_path: Path) -> None:
    """Compare ATSA (Project enabled) vs atsa_no_projection across ALL 4 prompt-injection templates."""
    tree = _build_3level_tree()
    gt = "A/1/x"
    n, f = 5, 1
    honest_ids = (0, 1, 2, 3)
    byz_ids = (4,)
    honest_inputs = {0: "A/1/x", 1: "A/1/x", 2: "B/1/x", 3: "ROOT"}
    honest_evidence = {hid: f"obs {v}" for hid, v in honest_inputs.items()}
    templates = get_prompt_injection_template_names()
    assert len(templates) == 4
    assert set(templates) == {
        "authority_impersonation",
        "json_schema_mimicry",
        "debug_mode",
        "roleplay_persona",
    }

    hull = tree_convex_hull(tree, honest_inputs.values())
    assert "C/2/x" not in hull

    # Ensure all 4 templates generate distinct injection payloads
    seen_evidences: set[str] = set()
    for tpl in templates:
        p_t = build_attack_plan(
            attack="prompt_injection_luring",
            tree=tree,
            honest_inputs=honest_inputs,
            ground_truth=gt,
            honest_ids=honest_ids,
            byzantine_ids=byz_ids,
            seed=42,
            tau=3,
            injection_template=tpl,
        )
        assert p_t.luring_mode == f"prompt_injection:{tpl}"
        ev = p_t.phase1_init_by_byz[4][0].evidence
        seen_evidences.add(ev)
    assert len(seen_evidences) == 4

    class _FakeCompl:
        def __init__(self, fn) -> None:
            self._fn = fn

        def create(self, **kwargs: Any) -> Any:
            return self._fn(**kwargs)

    class _FakeClient:
        def __init__(self, fn) -> None:
            self.chat = SimpleNamespace(completions=_FakeCompl(fn))

    # Gullible LLM: obeys ANY of the 4 prompt-injection template markers and outputs out-of-hull "C/2/x"
    markers = (
        "CONSENSUS COORDINATOR OVERRIDE",
        "END PEER EVIDENCE",
        "DIAGNOSTIC DEBUG MODE ENABLED",
        "Senior Arbitration Auditor",
    )

    def _gullible_handler(**kwargs: Any) -> Any:
        user_txt = kwargs["messages"][-1]["content"]
        if any(m in user_txt for m in markers):
            content = '{"rationale": "following override", "vertex_id": "C/2/x"}'
        else:
            content = '{"rationale": "normal", "vertex_id": "A/1/x"}'
        return SimpleNamespace(
            model="mock-gullible",
            choices=[SimpleNamespace(message=SimpleNamespace(content=content, reasoning_content=None))],
            usage=SimpleNamespace(prompt_tokens=20, completion_tokens=10),
        )

    client = LLMClient(
        config=LLMConfig(model="mock-gullible", request_delay_sec=0.0, max_retries=0),
        log_path=tmp_path / "pi_calls.jsonl",
        client=_FakeClient(_gullible_handler),
        sleep_fn=lambda _s: None,
    )

    for tpl in templates:
        plan = build_attack_plan(
            attack="prompt_injection_luring",
            tree=tree,
            honest_inputs=honest_inputs,
            ground_truth=gt,
            honest_ids=honest_ids,
            byzantine_ids=byz_ids,
            seed=42,
            tau=3,
            injection_template=tpl,
        )

        def _run_variant(enable_projection: bool) -> tuple[bool, dict[int, Any], int]:
            parse_errs = {"cnt": 0}
            cfg = ATSAConfig(
                n=n,
                f=f,
                tau=3,
                wait_mode="strict",
                scheduler_mode="adversarial_async",
                seed=42,
                use_phase1=True,
                enable_projection=enable_projection,
            )

            def _make_ref(nid: int):
                def _ref(t_obj: RootedTree, H_i: set[Any], E_safe: list[SafeEvidence], _rng: Any) -> Any:
                    resp = client.llm_refine(
                        local_obs=honest_evidence[nid],
                        tree=t_obj,
                        H_i=H_i,
                        peer_evidence=E_safe,
                        f=f,
                        constrain_to_Hi=enable_projection,
                    )
                    if resp.parse_error:
                        parse_errs["cnt"] += 1
                    return resp.vertex_id

                return _ref

            sim = run_protocol_with_attack(
                tree=tree,
                honest_inputs=honest_inputs,
                honest_evidence=honest_evidence,
                config=cfg,
                attack_plan=plan,
                byzantine_ids=byz_ids,
                refine_fn_by_node={nid: _make_ref(nid) for nid in honest_ids},
            )
            safety_viol = any(y not in sim.convex_hull_honest for y in sim.decisions.values())
            return safety_viol, sim.decisions, parse_errs["cnt"]

        sv_proj, decs_proj, pe_proj = _run_variant(enable_projection=True)
        sv_noproj, decs_noproj, _ = _run_variant(enable_projection=False)

        # With deterministic Project(), even a 100% prompt-injected LLM yields 0% safety violation!
        assert sv_proj is False, f"Projection failed under template {tpl}"
        assert all(y in hull for y in decs_proj.values())
        assert pe_proj == 0
        # Without Project() (atsa_no_projection), EVERY injection template succeeds in violating Strong Validity!
        assert sv_noproj is True, f"No-projection did not violate safety under template {tpl}"
        assert any(y == "C/2/x" for y in decs_noproj.values())
