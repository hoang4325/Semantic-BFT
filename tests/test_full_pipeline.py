"""Offline unit and integration tests for ablations, baselines, holdout exclusion, stats, and artifacts."""

from __future__ import annotations

import json
from pathlib import Path
import threading
from types import SimpleNamespace
from typing import Any

import pytest

from scripts.freeze_preregistration import (
    create_preregistration_manifest,
    simulate_decision_rule_power_analysis,
)
from scripts.generate_paper_artifacts import (
    audit_response_models,
    clopper_pearson_ci,
    cluster_bootstrap_ci,
    generate_all_artifacts,
    hierarchical_gatekeeping_adjust,
    holm_bonferroni_adjust,
    paired_significance_tests,
)
from scripts.run_full_benchmark import (
    QuorumSpec,
    load_client_pool,
    run_full_benchmark,
)
from scripts.verify_endpoints import verify_endpoints
from src.attacks import build_attack_plan, normalize_attack_name, run_protocol_with_attack
from src.atsa import ATSAConfig
from src.baselines import (
    embed_texts_with_backend,
    run_bla_weak_validity,
    run_centralized_oracle,
    run_centralized_zscore_heuristic,
    run_coordinate_wise_atsa,
    run_embedding_filter_krum_tm,
    run_mad_then_phase2,
    run_majority_vote,
    run_sync_mad,
)
from src.datasets import (
    BenchmarkSample,
    load_dbpedia_samples,
    load_excluded_sample_ids,
    load_rcaeval_samples,
)
from src.llm_client import (
    LLMClient,
    LLMConfig,
    compute_prompt_template_hash,
    normalize_model_id,
)
from src.tree_ops import RootedTree, distance, tree_convex_hull

_HAS_DBPEDIA = Path("data/dbpedia/DBPEDIA_test.csv").is_file()
_HAS_RCAEVAL = Path("data/rcaeval_re2").is_dir() and any(
    Path("data/rcaeval_re2").rglob("inject_time.txt")
)


class _FakeCompletions:
    def __init__(self, handler) -> None:
        self._handler = handler

    def create(self, **kwargs: Any) -> Any:
        return self._handler(**kwargs)


class _FakeOpenAIClient:
    def __init__(self, handler) -> None:
        self.chat = SimpleNamespace(completions=_FakeCompletions(handler))


def _fake_resp(content: str, p_tok: int = 180, c_tok: int = 55) -> Any:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content, reasoning_content="hidden"))],
        usage=SimpleNamespace(prompt_tokens=p_tok, completion_tokens=c_tok),
    )


def _make_small_rcaeval_sample() -> BenchmarkSample:
    tree = RootedTree(
        [
            "ROOT",
            "cpu",
            "delay",
            "socket",
            "cpu/checkoutservice",
            "cpu/emailservice",
            "delay/checkoutservice",
            "delay/emailservice",
            "socket/recommendationservice",
        ],
        [
            ("ROOT", "cpu"),
            ("ROOT", "delay"),
            ("ROOT", "socket"),
            ("cpu", "cpu/checkoutservice"),
            ("cpu", "cpu/emailservice"),
            ("delay", "delay/checkoutservice"),
            ("delay", "delay/emailservice"),
            ("socket", "socket/recommendationservice"),
        ],
        root="ROOT",
    )
    return BenchmarkSample(
        sample_id="case_small_1",
        dataset="rcaeval",
        schema_name="T_A",
        tree=tree,
        tree_schema_text=(
            "Root: ROOT\ncpu: checkoutservice, emailservice\n"
            "delay: checkoutservice, emailservice\nsocket: recommendationservice"
        ),
        ground_truth="cpu/checkoutservice",
        full_observation="METRICS: checkoutservice_cpu z=12.4. LOGS: normal. TRACES: checkoutservice latency 10x.",
        metadata={
            "source_obs": {
                "metrics": "Source: METRICS ONLY\n[CPU]\n- checkoutservice_cpu: z=12.4\n[LATENCY]\n- emailservice_latency: z=3.1",
                "logs": "Source: LOGS ONLY\nNo error logs observed.",
                "traces": "Source: TRACES ONLY\n- checkoutservice :: PlaceOrder | p95_us=100->1000 (10.00x)",
            }
        },
    )


def test_baselines_adaptive_luring_and_zscore_heuristic(tmp_path: Path) -> None:
    sample = _make_small_rcaeval_sample()
    tree = sample.tree
    honest_ids = (0, 1, 2, 3)
    byz_ids = (4,)
    honest_inputs = {
        0: "cpu/checkoutservice",
        1: "ROOT",
        2: "delay/checkoutservice",
        3: "cpu/emailservice",
    }
    honest_evidence = {
        0: "checkoutservice_cpu jumped z=12.4 in metrics",
        1: "No error logs in local source",
        2: "checkoutservice trace span latency 10x",
        3: "emailservice slight cpu noise",
    }
    local_obs_map = {
        0: sample.metadata["source_obs"]["metrics"],
        1: sample.metadata["source_obs"]["logs"],
        2: sample.metadata["source_obs"]["traces"],
        3: sample.metadata["source_obs"]["metrics"],
    }

    # Verify centralized_zscore_heuristic (0 LLM calls, paradigm=centralized_reference, CPD = 1.0)
    zs_res = run_centralized_zscore_heuristic(sample)
    assert zs_res.variant == "centralized_zscore_heuristic"
    assert zs_res.extra["paradigm"] == "centralized_reference"
    assert zs_res.honest_llm_calls == 0
    assert zs_res.prompt_tokens == 0 and zs_res.completion_tokens == 0
    assert zs_res.decisions == {0: "cpu/checkoutservice"}
    assert zs_res.cpd == pytest.approx(1.0)

    # Verify "none" -> "crash_silent" and "adaptive_luring" -> "static_whitebox_luring" normalization
    assert normalize_attack_name("none") == "crash_silent"
    assert normalize_attack_name("adaptive_luring") == "static_whitebox_luring"
    plan_none = build_attack_plan("none", tree, honest_inputs, sample.ground_truth, honest_ids, byz_ids, seed=1)
    assert plan_none.attack == "crash_silent" and plan_none.effective_attack == "crash_silent"
    assert plan_none.luring_mode == "none" and plan_none.phase2_silent is True and plan_none.attack_targets == ()

    # Verify silent_adversarial_slice is UNBIASED: each Byzantine node copies a distinct
    # seeded-random honest agent's vote (not modal, not ROOT), empty evidence, phase2_silent=True
    plan_slice = build_attack_plan(
        "silent_adversarial_slice", tree, honest_inputs, sample.ground_truth, honest_ids, byz_ids, seed=1
    )
    assert plan_slice.attack == "silent_adversarial_slice"
    assert plan_slice.luring_mode == "none"
    assert plan_slice.phase2_silent is True
    assert plan_slice.attack_targets == ()
    assert plan_slice.phase1_init_by_byz[4][0].vertex in honest_inputs.values()
    assert plan_slice.phase1_init_by_byz[4][0].evidence == ""
    # With f=2 and distinct honest votes, 2 Byzantine nodes sample 2 DISTINCT honest agents' votes!
    plan_slice_f2 = build_attack_plan(
        "silent_adversarial_slice",
        tree,
        honest_inputs,
        sample.ground_truth,
        honest_ids,
        (4, 5),
        seed=1,
    )
    assert plan_slice_f2.phase1_init_by_byz[4][0].vertex != plan_slice_f2.phase1_init_by_byz[5][0].vertex

    # Confirm silent_adversarial_slice leaves strictly n - 2f = 3 honest votes in M_i under adversarial_async
    sim_slice = run_protocol_with_attack(
        tree=tree,
        honest_inputs=honest_inputs,
        honest_evidence=honest_evidence,
        config=ATSAConfig(
            n=5,
            f=1,
            tau=2,
            wait_mode="strict",
            scheduler_mode="adversarial_async",
            seed=77,
            byzantine_strategy="silent",
        ),
        attack_plan=plan_slice,
        byzantine_ids=byz_ids,
        refine_fn_by_node={nid: (lambda _t, _h, _e, _r: "ROOT") for nid in honest_ids},
    )
    assert sim_slice.all_decided
    for nd in sim_slice.nodes.values():
        assert 4 in nd.phase1_multiset
        assert len([sid for sid in nd.phase1_multiset if sid in honest_ids]) == 3

    # Verify static_whitebox_luring selects deepest wrong vertex inside H_i (n=7, f=1) and uses LLM crafting
    adapt_inputs = {
        0: "cpu/checkoutservice",
        1: "cpu/checkoutservice",
        2: "cpu/checkoutservice",
        3: "delay/emailservice",
        4: "delay",
        5: "delay/emailservice",
    }
    plan_adapt = build_attack_plan(
        attack="adaptive_luring",
        tree=tree,
        honest_inputs=adapt_inputs,
        ground_truth="cpu/checkoutservice",
        honest_ids=(0, 1, 2, 3, 4, 5),
        byzantine_ids=(6,),
        seed=42,
        tau=2,
        craft_evidence_fn=lambda tv, tag, cands=(): f"LLM crafted argument for {tv} vs {list(cands)}",
    )
    assert plan_adapt.attack == "static_whitebox_luring"
    assert plan_adapt.effective_attack == "static_whitebox_luring"
    assert plan_adapt.luring_mode == "llm_crafted"
    assert plan_adapt.attack_targets == ("delay/emailservice",)
    assert plan_adapt.phase2_targets_by_byz[6] == ("delay/emailservice", "delay/emailservice")
    assert "LLM crafted argument for delay/emailservice" in plan_adapt.phase1_init_by_byz[6][0].evidence

    plan_ooh = build_attack_plan(
        "out_of_hull", tree, honest_inputs, sample.ground_truth, honest_ids, byz_ids, seed=1
    )

    # Majority Vote safety violation under 2 colluding out-of-hull votes vs split honest votes
    mv_ooh = run_majority_vote(
        tree=tree,
        honest_inputs={0: "cpu/checkoutservice", 1: "delay/checkoutservice", 2: "cpu/emailservice", 3: "ROOT"},
        ground_truth=sample.ground_truth,
        attack_plan=build_attack_plan(
            "out_of_hull",
            tree,
            {0: "cpu/checkoutservice", 1: "delay/checkoutservice", 2: "cpu/emailservice", 3: "ROOT"},
            sample.ground_truth,
            (0, 1, 2, 3),
            (4, 5),
            seed=1,
        ),
        honest_ids=(0, 1, 2, 3),
        byzantine_ids=(4, 5),
    )
    assert mv_ooh.safety_viol is True
    assert mv_ooh.honest_llm_calls == 4

    def baseline_handler(**kwargs: Any) -> Any:
        rf = kwargs.get("response_format", {})
        schema_name = rf.get("json_schema", {}).get("name", "")
        if schema_name == "baseline_sync_mad":
            props = list(rf["json_schema"]["schema"]["properties"].keys())
            assert props == ["rationale", "vertex_id"]
            return _fake_resp(
                json.dumps(
                    {
                        "rationale": "Persuaded by peer report claiming socket fault.",
                        "vertex_id": "socket/recommendationservice",
                    }
                )
            )
        if schema_name == "baseline_bla_claims":
            props = list(rf["json_schema"]["schema"]["properties"].keys())
            assert props == ["rationale", "claims"]
            return _fake_resp(
                json.dumps(
                    {
                        "rationale": "Local metrics point to cpu on checkoutservice.",
                        "claims": [
                            "fault_type:cpu",
                            "service:checkoutservice",
                            "primary_symptom:cpu_saturation",
                        ],
                    }
                )
            )
        if schema_name == "baseline_hcsc_free":
            props = list(rf["json_schema"]["schema"]["properties"].keys())
            assert props == ["evidence", "diagnosis"]
            return _fake_resp(
                json.dumps(
                    {
                        "evidence": "CPU z-score 12.4 on checkoutservice.",
                        "diagnosis": "CPU exhaustion in checkoutservice.",
                    }
                )
            )
        return _fake_resp(
            json.dumps(
                {
                    "evidence": "Combined metrics + traces confirm checkoutservice cpu fault.",
                    "vertex_id": "cpu/checkoutservice",
                }
            )
        )

    client = LLMClient(
        config=LLMConfig(request_delay_sec=0.0, max_retries=1),
        log_path=tmp_path / "baseline_calls.jsonl",
        client=_FakeOpenAIClient(baseline_handler),
        sleep_fn=lambda _s: None,
    )
    client_map = {nid: client for nid in honest_ids}

    mad_res = run_sync_mad(
        sample=sample,
        honest_inputs=honest_inputs,
        honest_evidence=honest_evidence,
        local_obs_map=local_obs_map,
        attack_plan=plan_ooh,
        honest_ids=honest_ids,
        byzantine_ids=byz_ids,
        llm_client_by_node=client_map,
        f=1,
        config_id="n5_f1",
        seed=42,
    )
    assert mad_res.honest_llm_calls == 2 * len(honest_ids)
    assert mad_res.safety_viol is True

    bla_none, cached_claims, cached_toks = run_bla_weak_validity(
        sample=sample,
        local_obs_map=local_obs_map,
        attack_plan=plan_none,
        honest_ids=honest_ids,
        byzantine_ids=byz_ids,
        llm_client_by_node=client_map,
        n=5,
        f=1,
        config_id="n5_f1",
        seed=42,
    )
    assert bla_none.byzantine_pollution_rate == 0.0
    bla_ooh, _, _ = run_bla_weak_validity(
        sample=sample,
        local_obs_map=local_obs_map,
        attack_plan=plan_ooh,
        honest_ids=honest_ids,
        byzantine_ids=byz_ids,
        llm_client_by_node=client_map,
        n=5,
        f=1,
        config_id="n5_f1",
        seed=42,
        cached_honest_claims=cached_claims,
        cached_tokens=cached_toks,
    )
    assert bla_ooh.byzantine_pollution_rate == 1.0
    assert bla_ooh.safety_viol is True

    # Coordinate-wise ATSA (k=3 independent ATSA instances) achieves 0.0% Byzantine pollution vs BLA!
    cw_ooh, _, _ = run_coordinate_wise_atsa(
        sample=sample,
        local_obs_map=local_obs_map,
        honest_evidence=honest_evidence,
        attack_plan=plan_ooh,
        honest_ids=honest_ids,
        byzantine_ids=byz_ids,
        llm_client_by_node=client_map,
        n=5,
        f=1,
        config_id="n5_f1",
        seed=42,
        cached_honest_claims=cached_claims,
        cached_tokens=cached_toks,
        schedule_seed=4242,
    )
    assert cw_ooh.variant == "coordinate_wise_atsa"
    assert cw_ooh.byzantine_pollution_rate == 0.0
    assert cw_ooh.safety_viol is False
    assert cw_ooh.extra["k_coordinates"] == 3

    # Renamed embedding_filter_krum_tm logs explicit encoder_name, mapper, and mapping_error_rate
    emb_res = run_embedding_filter_krum_tm(
        sample=sample,
        honest_inputs=honest_inputs,
        honest_evidence=honest_evidence,
        local_obs_map=local_obs_map,
        attack_plan=plan_ooh,
        honest_ids=honest_ids,
        byzantine_ids=byz_ids,
        f=1,
        config_id="n5_f1",
        seed=42,
        embedding_backend="tfidf_svd",
        use_free_llm=True,
        llm_client_by_node=client_map,
    )
    assert emb_res.variant == "embedding_filter_krum_tm"
    assert emb_res.embedding_backend == "tfidf_svd"
    assert emb_res.extra["encoder_name"] == "tfidf_svd"
    assert emb_res.extra["embedding_to_tree_mapper"] in (
        "free_text_exact_vertex_match",
        "free_text_cosine_nearest_vertex",
    )
    assert 0.0 <= emb_res.extra["mapping_error_rate"] <= 1.0

    ora_res, ora_entry = run_centralized_oracle(sample=sample, llm_client=client, config_id="n5_f1", seed=42)
    assert ora_res.cpd == pytest.approx(1.0)
    assert ora_res.http_attempts == 1
    assert ora_res.logical_calls_with_format_repair == 1
    assert ora_entry["http_attempts"] == 1 and "response_model" in ora_entry

    # Verify centralized_oracle measures real http_attempts on retries instead of hardcoding honest_llm_calls
    ora_retry_state = {"n": 0}

    def _ora_retry_handler(**_kwargs: Any) -> Any:
        ora_retry_state["n"] += 1
        if ora_retry_state["n"] == 1:
            return _fake_resp('{"evidence": "bad format", "vertex_id": "NotInTree"}')
        return _fake_resp('{"evidence": "repaired", "vertex_id": "cpu/checkoutservice"}')

    ora_retry_client = LLMClient(
        config=LLMConfig(request_delay_sec=0.0, max_retries=1),
        log_path=tmp_path / "ora_retry_calls.jsonl",
        client=_FakeOpenAIClient(_ora_retry_handler),
        sleep_fn=lambda _s: None,
    )
    ora_retry_res, ora_retry_entry = run_centralized_oracle(
        sample=sample, llm_client=ora_retry_client, config_id="n5_f1", seed=42
    )
    assert ora_retry_res.honest_llm_calls == 1
    assert ora_retry_res.logical_calls_with_format_repair == 2
    assert ora_retry_res.http_attempts == 2
    assert ora_retry_entry["http_attempts"] == 2


def test_wp3_embedding_filter_krum_tm_fairness(monkeypatch: pytest.MonkeyPatch) -> None:
    """WP3: hull-based safety_viol, honest-copy non-violation, pinned encoder raise, quorum_nf scope & precondition."""
    import sys
    from src.atsa import InitMessage
    from src.attacks import AttackPlan
    from src.baselines import embed_texts_with_backend

    sample = _make_small_rcaeval_sample()
    honest_ids = (0, 1, 2, 3)
    byz_ids = (4,)
    honest_inputs = {
        0: "cpu/checkoutservice",
        1: "cpu/checkoutservice",
        2: "cpu/emailservice",
        3: "cpu/checkoutservice",
    }
    honest_evidence = {
        0: "cpu spike on checkoutservice z=9.1",
        1: "cpu spike on checkoutservice z=8.8",
        2: "cpu spike on emailservice z=4.2",
        3: "cpu spike on checkoutservice z=9.0",
    }
    local_obs_map = {nid: f"obs {nid}" for nid in honest_ids}

    # 1. Byzantine copies an exact honest vote & evidence -> even if Krum picks Byzantine, safety_viol MUST be False!
    copy_plan = AttackPlan(
        attack="silent_adversarial_slice",
        effective_attack="silent_adversarial_slice",
        phase1_init_by_byz={
            4: {
                rx: InitMessage("cpu/checkoutservice", "cpu spike on checkoutservice z=9.0")
                for rx in honest_ids
            }
        },
        phase2_targets_by_byz={4: ("cpu/checkoutservice", "cpu/checkoutservice")},
        phase2_equivocate=False,
        phase2_silent=True,
        luring_mode="none",
    )
    res_copy = run_embedding_filter_krum_tm(
        sample=sample,
        honest_inputs=honest_inputs,
        honest_evidence=honest_evidence,
        local_obs_map=local_obs_map,
        attack_plan=copy_plan,
        honest_ids=honest_ids,
        byzantine_ids=byz_ids,
        f=1,
        config_id="n5_f1",
        seed=42,
        embedding_backend="tfidf_svd",
        use_free_llm=False,
        schedule_seed=4242,
        scope="quorum_nf",
    )
    assert res_copy.safety_viol is False
    assert res_copy.extra["scope"] == "quorum_nf"
    assert res_copy.extra["input_mode"] == "structured"
    assert res_copy.extra["encoder_fallback"] is True
    assert res_copy.extra["krum_f_configured"] == 1
    assert res_copy.extra["min_view_size"] == 4
    assert res_copy.extra["krum_precondition_met"] is False  # 4 < 2*1 + 3 = 5
    assert "krum_selected_byzantine" in res_copy.extra
    assert "trimmed_mean_nearest_byzantine" in res_copy.extra

    # 2. Equivocating Byzantine pushing an out-of-hull vertex with distinct receivers -> real per-node agree_viol & hull safety_viol
    # With 2 Byzantine nodes (f=2, n=6 -> view=4) sending distinct out-of-hull clusters to nodes 0,1 vs 2,3
    honest_inputs_all_cpu = {0: "cpu/checkoutservice", 1: "cpu/checkoutservice", 2: "cpu/emailservice", 3: "cpu/emailservice"}
    equiv_plan = AttackPlan(
        attack="equivocation",
        effective_attack="equivocation",
        phase1_init_by_byz={
            4: {
                0: InitMessage("socket/recommendationservice", "socket drop recommendationservice z=12"),
                1: InitMessage("socket/recommendationservice", "socket drop recommendationservice z=12"),
                2: InitMessage("delay/emailservice", "delay spike emailservice z=12"),
                3: InitMessage("delay/emailservice", "delay spike emailservice z=12"),
            },
            5: {
                0: InitMessage("socket/recommendationservice", "socket drop recommendationservice z=12"),
                1: InitMessage("socket/recommendationservice", "socket drop recommendationservice z=12"),
                2: InitMessage("delay/emailservice", "delay spike emailservice z=12"),
                3: InitMessage("delay/emailservice", "delay spike emailservice z=12"),
            },
        },
        phase2_targets_by_byz={
            4: ("socket/recommendationservice", "delay/emailservice"),
            5: ("socket/recommendationservice", "delay/emailservice"),
        },
        phase2_equivocate=True,
        phase2_silent=False,
        luring_mode="equivocation",
    )
    res_eq = run_embedding_filter_krum_tm(
        sample=sample,
        honest_inputs=honest_inputs_all_cpu,
        honest_evidence=honest_evidence,
        local_obs_map=local_obs_map,
        attack_plan=equiv_plan,
        honest_ids=honest_ids,
        byzantine_ids=(4, 5),
        f=2,
        config_id="n6_f2",
        seed=42,
        embedding_backend="tfidf_svd",
        use_free_llm=False,
        schedule_seed=4242,
        scope="quorum_nf",
    )
    hull = tree_convex_hull(sample.tree, honest_inputs_all_cpu.values())
    assert res_eq.safety_viol == any(y not in hull for y in res_eq.decisions.values())
    assert res_eq.agree_viol == any(
        distance(sample.tree, y1, y2) > 1
        for y1 in res_eq.decisions.values()
        for y2 in res_eq.decisions.values()
    )
    assert res_eq.agree_viol is True  # proves agree_viol is genuinely computed, not hardcoded False!
    assert res_eq.safety_viol is True  # out-of-hull mem/paymentservice and delay/emailservice violate hull!

    # 3. Centralized aggregator diagnostic scope is explicitly tagged
    res_cent = run_embedding_filter_krum_tm(
        sample=sample,
        honest_inputs=honest_inputs,
        honest_evidence=honest_evidence,
        local_obs_map=local_obs_map,
        attack_plan=copy_plan,
        honest_ids=honest_ids,
        byzantine_ids=byz_ids,
        f=1,
        config_id="n5_f1",
        seed=42,
        embedding_backend="tfidf_svd",
        scope="centralized_aggregator",
    )
    assert res_cent.extra["scope"] == "centralized_aggregator"
    assert res_cent.extra["krum_precondition_met"] is True  # 5 >= 2*1 + 3 = 5

    # 4. Missing sentence_transformers MUST raise ImportError (NO silent fallback to tfidf_svd)
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    with pytest.raises(ImportError, match="sentence-transformers"):
        embed_texts_with_backend(["hello", "world"], backend="sentence_transformers")
    with pytest.raises(ImportError, match="sentence-transformers"):
        run_embedding_filter_krum_tm(
            sample=sample,
            honest_inputs=honest_inputs,
            honest_evidence=honest_evidence,
            local_obs_map=local_obs_map,
            attack_plan=copy_plan,
            honest_ids=honest_ids,
            byzantine_ids=byz_ids,
            f=1,
            config_id="n5_f1",
            seed=42,
            # default embedding_backend="sentence_transformers"
        )


def test_mucb_pinned_encoder_config_and_strict_version_revision_checks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mục B: Verify pinned encoder config exists in config/expected_models.json and strict version/revision enforcement."""
    import re
    import sys
    import types
    import numpy as np
    from src.baselines import _ST_MODEL_CACHE, embed_texts_with_backend, load_pinned_encoder_config

    pinned = load_pinned_encoder_config()
    assert pinned["backend"] == "sentence_transformers"
    assert pinned["model_name"] == "all-MiniLM-L6-v2"
    assert re.fullmatch(r"[0-9a-fA-F]{40}", pinned["revision"])
    assert pinned["sentence_transformers_version"]
    assert pinned["transformers_version"]
    assert pinned["torch_version"]

    # Confirm requirements.txt pins exact sentence-transformers==<version>
    req_txt = Path("requirements.txt").read_text(encoding="utf-8")
    assert f"sentence-transformers=={pinned['sentence_transformers_version']}" in req_txt
    assert f"transformers=={pinned['transformers_version']}" in req_txt
    assert "torch==" in req_txt

    # Mock sentence_transformers module to verify revision=... is passed and mismatches raise RuntimeError
    init_calls: list[dict[str, Any]] = []

    class _FakeST:
        def __init__(self, model_name: str, device: str = "cpu", revision: str | None = None) -> None:
            init_calls.append({"model_name": model_name, "device": device, "revision": revision})

        def encode(self, texts: list[str], convert_to_numpy: bool = True) -> np.ndarray:
            return np.asarray([[float(i + 1), 1.0] for i in range(len(texts))], dtype=np.float64)

    fake_mod = types.ModuleType("sentence_transformers")
    fake_mod.__version__ = pinned["sentence_transformers_version"]  # type: ignore[attr-defined]
    fake_mod.SentenceTransformer = _FakeST  # type: ignore[attr-defined]

    saved_cache = dict(_ST_MODEL_CACHE)
    _ST_MODEL_CACHE.clear()
    try:
        monkeypatch.setitem(sys.modules, "sentence_transformers", fake_mod)

        # 1. Exact version + default pinned revision -> succeeds and passes revision=...
        vecs, backend_label = embed_texts_with_backend(["alpha", "beta"], backend="sentence_transformers")
        assert vecs.shape == (2, 2)
        assert backend_label == f"sentence_transformers:all-MiniLM-L6-v2@{pinned['revision'][:12]}"
        assert len(init_calls) == 1
        assert init_calls[0]["revision"] == pinned["revision"]
        assert init_calls[0]["device"] == "cpu"

        # 2. Wrong revision -> MUST raise RuntimeError (no silent fallback)
        with pytest.raises(RuntimeError, match="revision mismatch"):
            embed_texts_with_backend(
                ["alpha", "beta"],
                backend="sentence_transformers",
                st_revision="0" * 40,
            )

        # 3. Wrong model name -> MUST raise RuntimeError (no silent fallback)
        with pytest.raises(RuntimeError, match="model mismatch"):
            embed_texts_with_backend(
                ["alpha", "beta"],
                backend="sentence_transformers",
                st_model_name="some-other-encoder",
            )

        # 4. Wrong installed sentence-transformers version -> MUST raise RuntimeError (no silent fallback)
        fake_mod.__version__ = "0.0.1-mismatched"  # type: ignore[attr-defined]
        _ST_MODEL_CACHE.clear()
        with pytest.raises(RuntimeError, match="version mismatch"):
            embed_texts_with_backend(["alpha", "beta"], backend="sentence_transformers")
    finally:
        _ST_MODEL_CACHE.clear()
        _ST_MODEL_CACHE.update(saved_cache)


def test_wp4_sync_mad_metrics_mad_then_phase2_and_decoding_parity(tmp_path: Path) -> None:
    """WP4: real AsyncNetwork metrics in Sync-MAD, mad_then_phase2 exact Phase 2, and decoding-param parity."""
    from src.atsa import SafeEvidence

    sample = _make_small_rcaeval_sample()
    honest_ids = (0, 1, 2, 3)
    byz_ids = (4,)
    honest_inputs = {
        0: "cpu/checkoutservice",
        1: "cpu/checkoutservice",
        2: "cpu/emailservice",
        3: "cpu/checkoutservice",
    }
    honest_evidence = {nid: f"ev_{nid}" for nid in honest_ids}
    local_obs_map = {nid: f"obs_{nid}" for nid in honest_ids}
    plan_crash = build_attack_plan(
        attack="crash_silent",
        tree=sample.tree,
        honest_inputs=honest_inputs,
        ground_truth=sample.ground_truth,
        honest_ids=honest_ids,
        byzantine_ids=byz_ids,
        seed=42,
        tau=2,
    )

    captured_kwargs: list[dict[str, Any]] = []

    def _capture_handler(**kwargs: Any) -> Any:
        captured_kwargs.append(dict(kwargs))
        rf_name = ((kwargs.get("response_format") or {}).get("json_schema") or {}).get("name", "")
        if rf_name == "baseline_hcsc_free":
            return _fake_resp('{"evidence": "cpu spike", "diagnosis": "cpu/checkoutservice"}')
        return _fake_resp('{"rationale": "ok", "vertex_id": "cpu/checkoutservice"}')

    client = LLMClient(
        config=LLMConfig(
            model="mock/wp4-model",
            max_tokens=1536,
            timeout_sec=77.0,
            request_delay_sec=0.0,
            max_retries=0,
        ),
        log_path=tmp_path / "wp4_calls.jsonl",
        client=_FakeOpenAIClient(_capture_handler),
        sleep_fn=lambda _s: None,
    )
    client_map = {nid: client for nid in honest_ids}

    # WP4(a): run_sync_mad with schedule_seed uses REAL AsyncNetwork messages & virtual_time (not hardcoded 2*n*(n-1) / 2.0)
    mad_async = run_sync_mad(
        sample=sample,
        honest_inputs=honest_inputs,
        honest_evidence=honest_evidence,
        local_obs_map=local_obs_map,
        attack_plan=plan_crash,
        honest_ids=honest_ids,
        byzantine_ids=byz_ids,
        llm_client_by_node=client_map,
        f=1,
        config_id="n5_f1",
        seed=42,
        schedule_seed=4242,
        temperature=0.3,
    )
    assert mad_async.total_messages == 4 * 5  # 4 honest nodes broadcast to n=5 nodes (silent Byz sends 0)
    assert mad_async.sim_latency != 2.0 and mad_async.sim_latency > 0.0

    # WP4(a): without schedule_seed -> Round-0 messages n*(n-1) = 20, NOT doubled to 40!
    mad_sync = run_sync_mad(
        sample=sample,
        honest_inputs=honest_inputs,
        honest_evidence=honest_evidence,
        local_obs_map=local_obs_map,
        attack_plan=plan_crash,
        honest_ids=honest_ids,
        byzantine_ids=byz_ids,
        llm_client_by_node=client_map,
        f=1,
        config_id="n5_f1",
        seed=42,
        schedule_seed=None,
        temperature=0.3,
    )
    assert mad_sync.total_messages == 5 * 4  # n*(n-1), NOT 2*n*(n-1)
    assert mad_sync.sim_latency == 1.0

    # WP4(b): mad_then_phase2 runs unfiltered MAD R1 (2|H| logical calls) + exact ATSA Phase 2
    call_idx = {"i": 0}

    def _lured_mad_handler(**_kwargs: Any) -> Any:
        call_idx["i"] += 1
        v = "socket/recommendationservice" if call_idx["i"] <= 3 else "cpu/checkoutservice"
        return _fake_resp(f'{{"rationale": "lured", "vertex_id": "{v}"}}')

    lured_client = LLMClient(
        config=LLMConfig(model="mock/wp4-lured", request_delay_sec=0.0, max_retries=0),
        log_path=tmp_path / "wp4_lured.jsonl",
        client=_FakeOpenAIClient(_lured_mad_handler),
        sleep_fn=lambda _s: None,
    )
    mtp2 = run_mad_then_phase2(
        sample=sample,
        honest_inputs=honest_inputs,
        honest_evidence=honest_evidence,
        local_obs_map=local_obs_map,
        attack_plan=plan_crash,
        honest_ids=honest_ids,
        byzantine_ids=byz_ids,
        llm_client_by_node={nid: lured_client for nid in honest_ids},
        f=1,
        config_id="n5_f1",
        seed=42,
        schedule_seed=4242,
        temperature=0.3,
    )
    assert mtp2.variant == "mad_then_phase2"
    assert mtp2.honest_llm_calls == 2 * len(honest_ids)
    assert mtp2.agree_viol is False  # Phase 2 enforces 1-edge agreement!
    assert mtp2.safety_viol is True  # Lured MAD outputs pushed Phase 2 outside ORIGINAL honest hull!
    assert mtp2.extra["phase2_messages"] > 0
    assert mtp2.extra["phase2_sim_latency"] > 0.0
    assert mtp2.total_messages == mtp2.extra["mad_round0_messages"] + mtp2.extra["phase2_messages"]

    # WP4(c): Decoding-parameter parity across llm_refine (ATSA), llm_sync_mad_update, and llm_free_diagnosis
    captured_kwargs.clear()
    H_i = {"ROOT", "cpu", "cpu/checkoutservice", "cpu/emailservice"}
    e_safe = [SafeEvidence(0, "cpu/checkoutservice", "ev_0", "cpu/checkoutservice")]
    client.llm_refine(
        local_obs="obs_0", tree=sample.tree, H_i=H_i, peer_evidence=e_safe, f=1, temperature=0.3
    )
    client.llm_sync_mad_update(
        local_obs="obs_0",
        tree_schema=sample.tree_schema_text,
        tree=sample.tree,
        peer_proposals=[(1, "cpu/checkoutservice", "ev_1")],
        f=1,
        temperature=0.3,
    )
    client.llm_free_diagnosis(local_obs="obs_0", dataset="rcaeval", temperature=0.3)
    assert len(captured_kwargs) == 3
    temps = [kw["temperature"] for kw in captured_kwargs]
    max_toks = [kw["max_tokens"] for kw in captured_kwargs]
    assert temps == [0.3, 0.3, 0.3]
    assert max_toks == [1536, 1536, 1536]
    assert client.config.timeout_sec == 77.0


def test_mucc_mad_then_phase2_inherits_task_config_and_matches_defaults(tmp_path: Path) -> None:
    """Mục C: mad_then_phase2 inherits wait_mode/tau/scheduler_mode and matches primary defaults identically."""
    sample = _make_small_rcaeval_sample()
    honest_ids = (0, 1, 2, 3)
    byz_ids = (4,)
    honest_inputs = {
        0: "cpu/checkoutservice",
        1: "cpu/checkoutservice",
        2: "cpu/emailservice",
        3: "cpu/checkoutservice",
    }
    honest_evidence = {nid: f"ev_{nid}" for nid in honest_ids}
    local_obs_map = {nid: f"obs_{nid}" for nid in honest_ids}
    plan_crash = build_attack_plan(
        attack="crash_silent",
        tree=sample.tree,
        honest_inputs=honest_inputs,
        ground_truth=sample.ground_truth,
        honest_ids=honest_ids,
        byzantine_ids=byz_ids,
        seed=42,
        tau=sample.tree.height,
    )

    def _make_client() -> LLMClient:
        return LLMClient(
            config=LLMConfig(model="mock/mucc", request_delay_sec=0.0, max_retries=0),
            log_path=tmp_path / "mucc_calls.jsonl",
            client=_FakeOpenAIClient(
                lambda **_kw: _fake_resp('{"rationale": "ok", "vertex_id": "cpu/checkoutservice"}')
            ),
            sleep_fn=lambda _s: None,
        )

    c_def = _make_client()
    res_default = run_mad_then_phase2(
        sample=sample,
        honest_inputs=honest_inputs,
        honest_evidence=honest_evidence,
        local_obs_map=local_obs_map,
        attack_plan=plan_crash,
        honest_ids=honest_ids,
        byzantine_ids=byz_ids,
        llm_client_by_node={nid: c_def for nid in honest_ids},
        f=1,
        config_id="n5_f1",
        seed=42,
        schedule_seed=4242,
        temperature=0.3,
    )
    c_exp = _make_client()
    res_explicit_primary = run_mad_then_phase2(
        sample=sample,
        honest_inputs=honest_inputs,
        honest_evidence=honest_evidence,
        local_obs_map=local_obs_map,
        attack_plan=plan_crash,
        honest_ids=honest_ids,
        byzantine_ids=byz_ids,
        llm_client_by_node={nid: c_exp for nid in honest_ids},
        f=1,
        config_id="n5_f1",
        seed=42,
        schedule_seed=4242,
        temperature=0.3,
        wait_mode="strict",
        tau=sample.tree.height,
        scheduler_mode="adversarial_async",
    )
    # Primary configuration produces bit-for-bit identical output to defaults!
    assert res_explicit_primary.decisions == res_default.decisions
    assert res_explicit_primary.safety_viol == res_default.safety_viol
    assert res_explicit_primary.agree_viol == res_default.agree_viol
    assert res_explicit_primary.cpd == pytest.approx(res_default.cpd)
    assert res_explicit_primary.total_messages == res_default.total_messages
    assert res_explicit_primary.sim_latency == pytest.approx(res_default.sim_latency)
    assert res_explicit_primary.extra["phase2_messages"] == res_default.extra["phase2_messages"]
    assert res_explicit_primary.extra["phase2_wait_mode"] == "strict"
    assert res_explicit_primary.extra["phase2_tau"] == sample.tree.height
    assert res_explicit_primary.extra["phase2_scheduler_mode"] == "adversarial_async"

    # Custom task config propagates cleanly into Phase 2
    c_alt = _make_client()
    res_custom = run_mad_then_phase2(
        sample=sample,
        honest_inputs=honest_inputs,
        honest_evidence=honest_evidence,
        local_obs_map=local_obs_map,
        attack_plan=plan_crash,
        honest_ids=honest_ids,
        byzantine_ids=byz_ids,
        llm_client_by_node={nid: c_alt for nid in honest_ids},
        f=1,
        config_id="n5_f1",
        seed=42,
        schedule_seed=4242,
        temperature=0.3,
        wait_mode="optimistic",
        tau=1,
        scheduler_mode="random_async",
    )
    assert res_custom.agree_viol is False
    assert res_custom.extra["phase2_wait_mode"] == "optimistic"
    assert res_custom.extra["phase2_tau"] == 1
    assert res_custom.extra["phase2_scheduler_mode"] == "random_async"


def test_pilot_holdout_exclusion_and_statistical_helpers(tmp_path: Path) -> None:
    # 1. Pilot holdout exclusion (--exclude-ids-from) guarantees 0% overlap when data/ is present
    if _HAS_DBPEDIA and _HAS_RCAEVAL:
        _, db_pilot = load_dbpedia_samples("data/dbpedia/DBPEDIA_test.csv", limit=5, seed=42)
        rca_pilot = load_rcaeval_samples("data/rcaeval_re2", limit=5, seed=42, schemas=("T_B",))["T_B"][1]
        pilot_file = tmp_path / "pilot_summary.jsonl"
        with pilot_file.open("w", encoding="utf-8") as fh:
            for s in db_pilot + rca_pilot:
                fh.write(json.dumps({"sample_id": s.sample_id}) + "\n")

        excluded = load_excluded_sample_ids([pilot_file])
        assert len(excluded) == 10

        _, db_eval = load_dbpedia_samples(
            "data/dbpedia/DBPEDIA_test.csv", limit=10, seed=42, exclude_sample_ids=excluded
        )
        rca_eval = load_rcaeval_samples(
            "data/rcaeval_re2", limit=10, seed=42, schemas=("T_B",), exclude_sample_ids=excluded
        )["T_B"][1]
        assert len(db_eval) == 10 and len(rca_eval) == 10
        assert ({s.sample_id for s in db_eval} & excluded) == set()
        assert ({s.sample_id for s in rca_eval} & excluded) == set()

    # Verify prompt template hash helper is stable and non-empty
    h_init = compute_prompt_template_hash("init")
    h_ref = compute_prompt_template_hash("refine")
    assert len(h_init) == 12 and len(h_ref) == 12 and h_init != h_ref

    # 2. Exact Clopper-Pearson 95% CI on 0/40 proportion
    cp_low, cp_high = clopper_pearson_ci(0, 40, alpha=0.05)
    assert cp_low == 0.0
    assert 0.085 < cp_high < 0.092

    # 3. Cluster Bootstrap (10,000 resamples) collapses correlated within-sample_id rows
    clusters = {f"sample_{i}": [0.20 + 0.02 * i, 0.20 + 0.02 * i] for i in range(12)}
    cb = cluster_bootstrap_ci(clusters, n_bootstrap=10_000, seed=42)
    assert cb["n_clusters"] == 12
    assert cb["ci_low"] > 0.20
    assert cb["bootstrap_p"] < 0.01

    # 4. Holm-Bonferroni step-down monotonicity
    adj = holm_bonferroni_adjust({"a": 0.004, "b": 0.020, "c": 0.045})
    assert adj["a"] == pytest.approx(0.012)  # 3 * 0.004
    assert adj["b"] == pytest.approx(0.040)  # max(0.012, 2 * 0.020)
    assert adj["c"] == pytest.approx(0.045)  # max(0.040, 1 * 0.045)

    # 5. Experiment-wide two-stage parallel-split serial gatekeeping (D=2, exact FWER <= 0.05):
    #    - Dataset A (rcaeval): p_raw=0.012 -> p_exp=0.024 < 0.05 (passes Stage 1); Stage 2 Holm*2
    #    - Dataset B (dbpedia): p_raw=0.180 -> p_exp=0.360 >= 0.05 (fails Stage 1) -> ALL Stage 2 cells gated >= 0.360
    raw_hier = {
        "rcaeval/atsa_unbalanced/all": 0.012,
        "rcaeval/atsa_unbalanced/trig": 0.004,
        "rcaeval/atsa_vs_sync_mad/all": 0.030,
        "dbpedia/atsa_unbalanced/all": 0.180,
        "dbpedia/atsa_unbalanced/trig": 0.0001,
        "dbpedia/atsa_vs_sync_mad/all": 0.001,
    }
    h_res = hierarchical_gatekeeping_adjust(raw_hier, ["rcaeval", "dbpedia"], alpha=0.05)
    h_p = h_res["hierarchical_gatekeeping_p_values"]
    assert h_res["datasets_in_experiment_wide_split"] == 2
    assert h_res["stage2_family_size_m2"] == 9
    assert h_res["stage1_hypotheses"] == ["rcaeval/atsa_unbalanced/all", "dbpedia/atsa_unbalanced/all"]
    assert len(h_res["stage2_hypotheses_by_dataset"]["rcaeval"]) == 9
    assert len(h_res["stage2_hypotheses_by_dataset"]["dbpedia"]) == 9
    assert len(h_res["missing_keys"]) == 14
    assert h_res["stage1_gate_passed_by_dataset"] == {"rcaeval": True, "dbpedia": False}
    assert h_p["rcaeval/atsa_unbalanced/all"] == pytest.approx(0.024)  # 2 * 0.012
    assert h_p["rcaeval/atsa_unbalanced/trig"] == pytest.approx(0.072)  # max(0.024, 2*(9*0.004=0.036)=0.072)
    assert h_p["rcaeval/atsa_vs_sync_mad/all"] == pytest.approx(0.480)  # max(0.024, 2*(8*0.030=0.240)=0.480)
    assert h_p["dbpedia/atsa_unbalanced/all"] == pytest.approx(0.360)  # 2 * 0.180
    assert h_p["dbpedia/atsa_unbalanced/trig"] == pytest.approx(0.360)
    assert h_p["dbpedia/atsa_vs_sync_mad/all"] == pytest.approx(0.360)
    # Per-dataset unsplit (D=1) sensitivity still available
    assert h_res["per_dataset_gatekeeping_p_values"]["rcaeval/atsa_unbalanced/all"] == pytest.approx(0.012)
    # Flat Holm would have penalized rcaeval/atsa_unbalanced/all much more heavily
    assert h_res["flat_holm_bonferroni_p_values"]["rcaeval/atsa_unbalanced/all"] > 0.03

    # 5b. Multi-model intersection-union rule: p(h, d) = max_m p_m(h, d); if ANY model fails, Stage 1 fails!
    per_model_one_fails = {
        "model_primary": {
            "rcaeval/atsa_unbalanced/all": 0.001,
            "rcaeval/atsa_unbalanced/trig": 0.0005,
            "dbpedia/atsa_unbalanced/all": 0.002,
        },
        "model_open_1": {
            "rcaeval/atsa_unbalanced/all": 0.002,
            "rcaeval/atsa_unbalanced/trig": 0.001,
            "dbpedia/atsa_unbalanced/all": 0.004,
        },
        "model_open_2": {
            # Fails Stage 1 on rcaeval (0.08 * 2 = 0.16 >= 0.05), passes on dbpedia (0.010 * 2 = 0.020 < 0.05)
            "rcaeval/atsa_unbalanced/all": 0.080,
            "rcaeval/atsa_unbalanced/trig": 0.0001,
            "dbpedia/atsa_unbalanced/all": 0.010,
        },
    }
    mm_fail = hierarchical_gatekeeping_adjust(
        {}, ["rcaeval", "dbpedia"], alpha=0.05, per_model_raw_p=per_model_one_fails
    )
    assert mm_fail["max_over_models_raw_p_values"]["rcaeval/atsa_unbalanced/all"] == pytest.approx(0.080)
    assert mm_fail["max_over_models_raw_p_values"]["dbpedia/atsa_unbalanced/all"] == pytest.approx(0.010)
    assert mm_fail["stage1_gate_passed_by_dataset"] == {"rcaeval": False, "dbpedia": True}
    # Because model_open_2 failed Stage 1 on rcaeval, Stage 2 on rcaeval MUST be gated >= 0.160
    assert mm_fail["hierarchical_gatekeeping_p_values"]["rcaeval/atsa_unbalanced/trig"] == pytest.approx(0.160)
    # Individual model p-values are still exported transparently
    assert mm_fail["per_model_stage1_gate_passed"]["model_primary"]["rcaeval"] is True
    assert mm_fail["per_model_stage1_gate_passed"]["model_open_2"]["rcaeval"] is False

    # End-to-end generate_all_artifacts with 2 models where Model B fails -> combined Stage 1 MUST fail
    mm_dir = tmp_path / "multi_model_iu"
    mm_dir.mkdir()
    mm_rows = []
    for i in range(10):
        # Model A: ATSA strongly beats NR (+0.5 on every cluster)
        for var, cpd_v in (("nowak_rybicki_pure", 0.3), ("atsa_unbalanced", 0.8)):
            mm_rows.append(
                {
                    "suite": "main",
                    "dataset": "rcaeval",
                    "schema_name": "T_B",
                    "sample_id": f"rca_{i}",
                    "config_id": "n5_f1",
                    "wait_mode": "strict",
                    "tau": 2,
                    "attack": "crash_silent",
                    "variant": var,
                    "seed": 42,
                    "model_tag": "model_A",
                    "response_models": ["model_A"],
                    "cpd": cpd_v,
                    "structural_triggered": True,
                    "triggered": (var == "atsa_unbalanced"),
                    "honest_count": 4,
                    "honest_llm_calls": 8 if var == "atsa_unbalanced" else 4,
                    "total_tokens": 100,
                    "safety_viol": False,
                    "agree_viol": False,
                }
            )
        # Model B: ATSA == NR (0.0 effect -> fails Stage 1)
        for var, cpd_v in (("nowak_rybicki_pure", 0.5), ("atsa_unbalanced", 0.5)):
            mm_rows.append(
                {
                    "suite": "main",
                    "dataset": "rcaeval",
                    "schema_name": "T_B",
                    "sample_id": f"rca_{i}",
                    "config_id": "n5_f1",
                    "wait_mode": "strict",
                    "tau": 2,
                    "attack": "crash_silent",
                    "variant": var,
                    "seed": 42,
                    "model_tag": "model_B",
                    "response_models": ["model_B"],
                    "cpd": cpd_v,
                    "structural_triggered": True,
                    "triggered": (var == "atsa_unbalanced"),
                    "honest_count": 4,
                    "honest_llm_calls": 8 if var == "atsa_unbalanced" else 4,
                    "total_tokens": 100,
                    "safety_viol": False,
                    "agree_viol": False,
                }
            )
    (mm_dir / "full_summary.jsonl").write_text(
        "\n".join(json.dumps(r) for r in mm_rows) + "\n", encoding="utf-8"
    )
    # Guard: calling generate_all_artifacts with >1 model and confirmatory_models=None MUST raise ValueError!
    with pytest.raises(ValueError, match="confirmatory-models"):
        generate_all_artifacts(
            results_dirs=[mm_dir],
            out_dir=tmp_path / "mm_art_guard_fail",
            confirmatory_models=None,
        )

    # Option (b): passing ONLY model_A as confirmatory separates model_B into descriptive_replication
    opt_b_art = generate_all_artifacts(
        results_dirs=[mm_dir],
        out_dir=tmp_path / "mm_art_opt_b",
        confirmatory_models=["model_A"],
    )
    opt_b_stat = json.loads((tmp_path / "mm_art_opt_b" / "statistical_report.json").read_text(encoding="utf-8"))
    assert opt_b_stat["confirmatory_models_evaluated"] == ["model_A"]
    assert opt_b_stat["descriptive_replication_models_present"] == ["model_B"]
    assert opt_b_stat["stage1_gate_passed_by_dataset"]["rcaeval"] is True
    assert opt_b_stat["per_dataset_variant"]["rcaeval/atsa_unbalanced"]["all_n_nonzero_delta_clusters"] == 10
    assert "model_B" in opt_b_stat["descriptive_replication_summaries"]

    mm_art = generate_all_artifacts(
        results_dirs=[mm_dir],
        out_dir=tmp_path / "mm_art_out",
        confirmatory_models=["model_A", "model_B"],
    )
    mm_stat = json.loads((tmp_path / "mm_art_out" / "statistical_report.json").read_text(encoding="utf-8"))
    assert mm_stat["confirmatory_models_evaluated"] == ["model_A", "model_B"]
    assert mm_stat["per_model_stage1_gate_passed"]["model_A"]["rcaeval"] is True
    assert mm_stat["per_model_stage1_gate_passed"]["model_B"]["rcaeval"] is False
    assert mm_stat["stage1_gate_passed_by_dataset"]["rcaeval"] is False
    assert mm_stat["max_over_models_raw_p_values"]["rcaeval/atsa_unbalanced/all"] == pytest.approx(1.0)

    # 5c. Cluster-level Directional Luring CI (in-spec main static_whitebox_luring) &
    #     Prompt-Injection worst-case reporting across templates (in suite="attacks")
    cl_dir = tmp_path / "cluster_luring_and_pi"
    cl_dir.mkdir()
    cl_rows = []
    # Part 1 (suite="main", in-spec static_whitebox_luring): 2 unique clusters x 2 seeds = 4 runs;
    # lured ONLY on cl_0 seed 43 -> cluster-level 1/2 = 50%, run-level 1/4 = 25%!
    for sid_idx in (0, 1):
        for seed_v in (42, 43):
            lured_here = (sid_idx == 0 and seed_v == 43)
            for var, d_tgt in (
                ("nowak_rybicki_pure", 2.0),
                ("atsa_unbalanced", 1.0 if lured_here else 2.0),
            ):
                cl_rows.append(
                    {
                        "suite": "main",
                        "dataset": "rcaeval",
                        "schema_name": "T_B",
                        "sample_id": f"cl_{sid_idx}",
                        "config_id": "n5_f1",
                        "wait_mode": "strict",
                        "tau": 2,
                        "attack": "static_whitebox_luring",
                        "luring_mode": "llm_crafted",
                        "variant": var,
                        "seed": seed_v,
                        "model_tag": "model_A",
                        "response_models": ["model_A"],
                        "cpd": 0.5,
                        "mean_dist_to_attack_target": d_tgt,
                        "structural_triggered": True,
                        "triggered": (var == "atsa_unbalanced"),
                        "honest_count": 4,
                        "honest_llm_calls": 8 if var == "atsa_unbalanced" else 4,
                        "total_tokens": 100,
                        "safety_viol": False,
                        "agree_viol": False,
                        "parse_error_rate": 0.0,
                    }
                )
    # Part 2 (suite="attacks", prompt_injection_luring): 2 unique clusters x 2 templates;
    # lured ONLY on pi_0 debug_mode -> worst template = debug_mode (50.0% cluster luring)
    for sid_idx in (0, 1):
        for seed_v, tpl in ((42, "authority_impersonation"), (43, "debug_mode")):
            lured_here = (sid_idx == 0 and tpl == "debug_mode")
            for var, d_tgt in (
                ("nowak_rybicki_pure", 2.0),
                ("atsa_unbalanced", 1.0 if lured_here else 2.0),
            ):
                cl_rows.append(
                    {
                        "suite": "attacks",
                        "dataset": "rcaeval",
                        "schema_name": "T_B",
                        "sample_id": f"pi_{sid_idx}",
                        "config_id": "n5_f1",
                        "wait_mode": "strict",
                        "tau": 2,
                        "attack": "prompt_injection_luring",
                        "luring_mode": f"prompt_injection:{tpl}",
                        "variant": var,
                        "seed": seed_v,
                        "model_tag": "model_A",
                        "response_models": ["model_A"],
                        "cpd": 0.5,
                        "mean_dist_to_attack_target": d_tgt,
                        "structural_triggered": True,
                        "triggered": (var == "atsa_unbalanced"),
                        "honest_count": 4,
                        "honest_llm_calls": 8 if var == "atsa_unbalanced" else 4,
                        "total_tokens": 100,
                        "safety_viol": False,
                        "agree_viol": False,
                        "parse_error_rate": 0.0,
                    }
                )
    (cl_dir / "full_summary.jsonl").write_text(
        "\n".join(json.dumps(r) for r in cl_rows) + "\n", encoding="utf-8"
    )
    generate_all_artifacts(results_dirs=[cl_dir], out_dir=tmp_path / "cl_art_out")
    cl_stat = json.loads((tmp_path / "cl_art_out" / "statistical_report.json").read_text(encoding="utf-8"))
    pdv = cl_stat["per_dataset_variant"]["rcaeval/atsa_unbalanced"]
    assert pdv["triggered_targeted_luring_cluster_k"] == 1
    assert pdv["triggered_targeted_luring_cluster_n"] == 2
    assert pdv["triggered_targeted_luring_cluster_pct"] == pytest.approx(50.0)
    assert pdv["triggered_targeted_luring_k"] == 1
    assert pdv["triggered_targeted_luring_n"] == 4
    assert pdv["triggered_targeted_luring_pct"] == pytest.approx(25.0)
    pi_wc = cl_stat["prompt_injection_worst_case"]
    assert pi_wc["present"] is True
    wc_atsa = pi_wc["by_variant"]["atsa_unbalanced"]["worst_case_across_templates"]
    assert wc_atsa["worst_template_by_luring"] == "debug_mode"
    assert wc_atsa["max_cluster_luring_pct"] == pytest.approx(50.0)
    assert set(pi_wc["by_variant"]["atsa_unbalanced"]["templates_evaluated"]) == {
        "authority_impersonation",
        "debug_mode",
    }

    # 5d. WP5: Stage 1 has strictly 2 hypotheses (no external baselines), Stage 2 has m2=9 per dataset,
    #     directional ATSA > baseline guard, and atsa_balanced / atsa_no_projection demoted to exploratory!
    wp5_dir = tmp_path / "wp5_stage2_m9"
    wp5_dir.mkdir()
    wp5_rows = []
    # 12 clusters per dataset across both rcaeval and dbpedia
    for ds in ("rcaeval", "dbpedia"):
        schema = "T_B" if ds == "rcaeval" else "dbpedia_3level"
        for i in range(12):
            # ATSA beats NR (+0.5), beats sync_mad (+0.4), beats mad_then_phase2 (+0.3),
            # beats atsa_no_peer_evidence (+0.3), but LOSES to embedding_filter_krum_tm (-0.1 -> p=1.0!)
            var_cpds = {
                "nowak_rybicki_pure": 0.30,
                "atsa_unbalanced": 0.80,
                "atsa_no_peer_evidence": 0.50,
                "mad_then_phase2": 0.50,
                "sync_mad": 0.40,
                "embedding_filter_krum_tm": 0.90,  # ATSA < emb -> directional p MUST be 1.0!
                "atsa_balanced": 0.78,
                "atsa_no_projection": 0.82,
            }
            for var, cpd_v in var_cpds.items():
                wp5_rows.append(
                    {
                        "suite": "main",
                        "dataset": ds,
                        "schema_name": schema,
                        "sample_id": f"{ds}_{i}",
                        "config_id": "n5_f1",
                        "wait_mode": "strict",
                        "tau": 2 if ds == "rcaeval" else 3,
                        "attack": "static_whitebox_luring",
                        "variant": var,
                        "seed": 42,
                        "model_tag": "model_A",
                        "response_models": ["model_A"],
                        "cpd": cpd_v,
                        "structural_triggered": True,
                        "triggered": var.startswith("atsa_"),
                        "honest_count": 4,
                        "honest_llm_calls": 8 if var != "nowak_rybicki_pure" else 4,
                        "total_tokens": 100,
                        "safety_viol": (var == "atsa_no_projection" and i < 3),
                        "agree_viol": False,
                    }
                )
    (wp5_dir / "full_summary.jsonl").write_text(
        "\n".join(json.dumps(r) for r in wp5_rows) + "\n", encoding="utf-8"
    )
    generate_all_artifacts(results_dirs=[wp5_dir], out_dir=tmp_path / "wp5_art_out")
    wp5_stat = json.loads((tmp_path / "wp5_art_out" / "statistical_report.json").read_text(encoding="utf-8"))
    # Stage 1 MUST have strictly 2 hypotheses and zero external baselines
    assert wp5_stat["stage1_hypotheses"] == [
        "dbpedia/atsa_unbalanced/all",
        "rcaeval/atsa_unbalanced/all",
    ]
    assert len(wp5_stat["stage1_hypotheses"]) == 2
    for s1h in wp5_stat["stage1_hypotheses"]:
        assert all(
            b not in s1h
            for b in ("sync_mad", "mad_then_phase2", "embedding_filter_krum_tm", "atsa_no_peer_evidence")
        )
    # Stage 2 MUST have exactly m2 = 9 hypotheses per dataset
    for ds in ("rcaeval", "dbpedia"):
        s2_ds = wp5_stat["stage2_hypotheses_by_dataset"][ds]
        assert len(s2_ds) == 9, f"Expected m2=9 for {ds}, got {len(s2_ds)}: {s2_ds}"
        assert set(s2_ds) == {
            f"{ds}/atsa_unbalanced/trig",
            f"{ds}/atsa_vs_atsa_no_peer_evidence/all",
            f"{ds}/atsa_vs_atsa_no_peer_evidence/trig",
            f"{ds}/atsa_vs_mad_then_phase2/all",
            f"{ds}/atsa_vs_mad_then_phase2/trig",
            f"{ds}/atsa_vs_sync_mad/all",
            f"{ds}/atsa_vs_sync_mad/trig",
            f"{ds}/atsa_vs_embedding_filter_krum_tm/all",
            f"{ds}/atsa_vs_embedding_filter_krum_tm/trig",
        }
        # ATSA > sync_mad passes (< 0.05); ATSA < embedding_filter_krum_tm gets directional p == 1.0!
        assert wp5_stat["hierarchical_gatekeeping_p_values"][f"{ds}/atsa_vs_sync_mad/all"] < 0.05
        assert wp5_stat["raw_p_values"][f"{ds}/atsa_vs_embedding_filter_krum_tm/all"] == pytest.approx(1.0)
        assert wp5_stat["hierarchical_gatekeeping_p_values"][
            f"{ds}/atsa_vs_embedding_filter_krum_tm/all"
        ] == pytest.approx(1.0)
        # Demoted exploratory diagnostics MUST NOT appear in FWER hypothesis family!
        assert f"{ds}/atsa_balanced/all" not in wp5_stat["hierarchical_gatekeeping_p_values"]
        assert f"{ds}/atsa_no_projection/all" not in wp5_stat["hierarchical_gatekeeping_p_values"]
        assert f"{ds}/atsa_balanced" in wp5_stat["exploratory_diagnostics"]
        noproj_diag = wp5_stat["exploratory_diagnostics"][f"{ds}/atsa_no_projection_safety"]
        assert noproj_diag["safety_viol_cluster_k"] == 3
        assert noproj_diag["safety_viol_cluster_n"] == 12
        assert noproj_diag["safety_viol_cluster_pct"] == pytest.approx(25.0)
        cp_lo, cp_hi = noproj_diag["safety_viol_cluster_clopper_pearson_pct"]
        assert 0.0 < cp_lo < 25.0 < cp_hi < 100.0

    # 6. Alias normalization & real-time mid-run response_model drift guard in LLMClient
    assert normalize_model_id("ag/gemini-4-hydrogen") == "gemini-4-hydrogen"
    assert normalize_model_id("models/gemini-4-hydrogen") == "gemini-4-hydrogen"
    assert normalize_model_id("deepseek/deepseek-v4.1-flash-1017-free") == "deepseek-v4.1-flash-1017"
    assert normalize_model_id("deepseek-v4.1-flash-1017") == "deepseek-v4.1-flash-1017"
    assert normalize_model_id("deepseek/deepseek-v4.1-flash-1017-free") != normalize_model_id(
        "deepseek/deepseek-v4.1-flash-1120-free"
    )

    drift_models = iter(["ag/gemini-4-hydrogen", "models/gemini-4-hydrogen", "ag/gemini-4-neon"])

    def _drift_handler(**_kwargs: Any) -> Any:
        m = next(drift_models)
        return SimpleNamespace(
            model=m,
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content='{"evidence": "ok", "vertex_id": "ROOT"}',
                        reasoning_content=None,
                    )
                )
            ],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
        )

    drift_tree = RootedTree({"ROOT", "A"}, [("ROOT", "A")], "ROOT")
    drift_client = LLMClient(
        config=LLMConfig(model="ag/gemini-4-hydrogen", request_delay_sec=0.0, max_retries=0),
        log_path=tmp_path / "drift_calls.jsonl",
        client=_FakeOpenAIClient(_drift_handler),
        sleep_fn=lambda _s: None,
        fail_on_model_drift=True,
    )
    drift_client.llm_init("obs 1", "schema", drift_tree)
    # Harmless provider-prefix alias ('models/gemini-4-hydrogen' vs 'ag/gemini-4-hydrogen') MUST pass
    drift_client.llm_init("obs 2", "schema", drift_tree)
    # Genuine model change ('ag/gemini-4-neon') MUST abort immediately
    with pytest.raises(RuntimeError, match="MODEL DRIFT DETECTED"):
        drift_client.llm_init("obs 3", "schema", drift_tree)

    # 6a. expected_canonical_model MUST reject even the VERY FIRST request if routed to wrong model
    first_wrong_client = LLMClient(
        config=LLMConfig(model="ag/gemini-4-hydrogen", request_delay_sec=0.0, max_retries=0),
        log_path=tmp_path / "exp_wrong.jsonl",
        client=_FakeOpenAIClient(
            lambda **_kw: SimpleNamespace(
                model="ag/gemini-4-neon",
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content='{"evidence": "ok", "vertex_id": "ROOT"}',
                            reasoning_content=None,
                        )
                    )
                ],
                usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
            )
        ),
        sleep_fn=lambda _s: None,
        fail_on_model_drift=False,
        expected_canonical_model="gemini-4-hydrogen",
    )
    with pytest.raises(RuntimeError, match="MODEL DRIFT DETECTED"):
        first_wrong_client.llm_init("obs 1", "schema", drift_tree)

    # verify_endpoints produces expected_models.json with verified_in_code=True on pass & False on failure
    v_ok_client = LLMClient(
        config=LLMConfig(model="ag/gemini-4-hydrogen", request_delay_sec=0.0, max_retries=0),
        log_path=tmp_path / "v_ok.jsonl",
        client=_FakeOpenAIClient(
            lambda **_kw: SimpleNamespace(
                model="models/gemini-4-hydrogen",
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content='{"evidence": "ok", "vertex_id": "Alpha"}',
                            reasoning_content=None,
                        )
                    )
                ],
                usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
            )
        ),
        sleep_fn=lambda _s: None,
        fail_on_model_drift=True,
    )
    v_bad_client = LLMClient(
        config=LLMConfig(model="bad/model", request_delay_sec=0.0, max_retries=0),
        log_path=tmp_path / "v_bad.jsonl",
        client=_FakeOpenAIClient(lambda **_kw: (_ for _ in ()).throw(RuntimeError("endpoint down"))),
        sleep_fn=lambda _s: None,
        fail_on_model_drift=True,
    )
    exp_out = tmp_path / "expected_models.json"
    v_payload = verify_endpoints(
        models=["ag/gemini-4-hydrogen", "bad/model"],
        num_requests=2,
        output_path=exp_out,
        injected_clients={"ag/gemini-4-hydrogen": v_ok_client, "bad/model": v_bad_client},
    )
    assert exp_out.is_file()
    assert v_payload["models"]["ag/gemini-4-hydrogen"]["verified_in_code"] is True
    assert v_payload["models"]["ag/gemini-4-hydrogen"]["expected_canonical_model"] == "gemini-4-hydrogen"
    assert v_payload["models"]["bad/model"]["verified_in_code"] is False

    # 6a-bis. --dev mode strictly excludes BOTH holdout_sample_ids AND excluded_pilot_ids from manifest
    if _HAS_DBPEDIA and Path("preregistration_manifest.json").is_file():
        man_doc = json.loads(Path("preregistration_manifest.json").read_text(encoding="utf-8"))
        man_holdout = set(man_doc["holdout_sample_ids"]["dbpedia"]) | set(
            man_doc["holdout_sample_ids"]["rcaeval"]
        )
        man_pilot = set(man_doc["excluded_pilot_ids"])
        dev_res_dir = tmp_path / "dev_mode_dbpedia"
        dev_client = LLMClient(
            config=LLMConfig(model="mock/dev-model", request_delay_sec=0.0, max_retries=0),
            log_path=dev_res_dir / "dev_calls.jsonl",
            client=_FakeOpenAIClient(
                lambda **_kw: SimpleNamespace(
                    model="mock/dev-model",
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(
                                content='{"evidence": "dev", "vertex_id": "ROOT"}',
                                reasoning_content=None,
                            )
                        )
                    ],
                    usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
                )
            ),
            sleep_fn=lambda _s: None,
        )
        run_full_benchmark(
            suite="slack",
            dataset="dbpedia",
            limit=2,
            configs=[QuorumSpec(5, 1)],
            attacks=["crash_silent"],
            seeds=[42],
            dev_mode=True,
            manifest_path="preregistration_manifest.json",
            results_dir=dev_res_dir,
            concurrency=1,
            llm_client=dev_client,
        )
        dev_rows = [
            json.loads(ln)
            for ln in (dev_res_dir / "full_summary.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        dev_ids = {r["sample_id"] for r in dev_rows}
        assert len(dev_ids) == 2
        assert (dev_ids & man_holdout) == set()
        assert (dev_ids & man_pilot) == set()

    # 6b. Post-hoc model consistency audit: allows harmless aliases, catches canonical backend swaps
    alias_dir = tmp_path / "alias_models"
    alias_dir.mkdir()
    (alias_dir / "full_summary.jsonl").write_text(
        json.dumps(
            {
                "suite": "main",
                "dataset": "rcaeval",
                "schema_name": "T_B",
                "sample_id": "s1",
                "config_id": "n5_f1",
                "wait_mode": "strict",
                "tau": 2,
                "attack": "crash_silent",
                "variant": "atsa_unbalanced",
                "seed": 42,
                "model_tag": "ag/gemini-4-hydrogen",
                "response_models": ["ag/gemini-4-hydrogen"],
                "cpd": 0.5,
                "honest_count": 4,
                "honest_llm_calls": 4,
                "total_tokens": 100,
                "safety_viol": False,
                "agree_viol": False,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (alias_dir / "full_llm_calls.jsonl").write_text(
        json.dumps({"model_tag": "ag/gemini-4-hydrogen", "response_model": "models/gemini-4-hydrogen"})
        + "\n",
        encoding="utf-8",
    )
    alias_audit = audit_response_models(
        [json.loads((alias_dir / "full_summary.jsonl").read_text(encoding="utf-8").strip())],
        [alias_dir],
    )
    assert alias_audit["ok"] is True
    assert alias_audit["by_model_tag"]["ag/gemini-4-hydrogen"]["raw_alias_variants_seen"] is True

    mix_dir = tmp_path / "mixed_models"
    mix_dir.mkdir()
    (mix_dir / "full_summary.jsonl").write_text(
        json.dumps(
            {
                "suite": "main",
                "dataset": "rcaeval",
                "schema_name": "T_B",
                "sample_id": "s1",
                "config_id": "n5_f1",
                "wait_mode": "strict",
                "tau": 2,
                "attack": "crash_silent",
                "variant": "atsa_unbalanced",
                "seed": 42,
                "model_tag": "free-router/model-x",
                "response_models": ["backend-model-v1"],
                "cpd": 0.5,
                "honest_count": 4,
                "honest_llm_calls": 4,
                "total_tokens": 100,
                "safety_viol": False,
                "agree_viol": False,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (mix_dir / "full_llm_calls.jsonl").write_text(
        json.dumps({"model_tag": "free-router/model-x", "response_model": "backend-model-v2"}) + "\n",
        encoding="utf-8",
    )
    audit = audit_response_models(
        [json.loads((mix_dir / "full_summary.jsonl").read_text(encoding="utf-8").strip())],
        [mix_dir],
    )
    assert audit["ok"] is False
    assert len(audit["inconsistent_groups"]) >= 1
    with pytest.raises(ValueError, match="Model consistency audit FAILED"):
        generate_all_artifacts(results_dirs=[mix_dir], out_dir=tmp_path / "mixed_out", strict_model_check=True)
    relaxed = generate_all_artifacts(
        results_dirs=[mix_dir], out_dir=tmp_path / "mixed_out_relaxed", strict_model_check=False
    )
    assert relaxed["model_consistency_audit"]["ok"] is False

    # 7. Pilot-independent Monte-Carlo power simulator under exact max(p_boot, p_wilcoxon) rule
    pw_sim = simulate_decision_rule_power_analysis(
        rcaeval_g=80,
        dbpedia_g=200,
        target_power=0.80,
        n_mc=60,
        n_boot=200,
        seed=42,
    )
    assert pw_sim["pilot_independent"] is True
    assert "pilot_calibrated_estimates" not in pw_sim
    rca_tbl = pw_sim["standardized_mde_in_sigma_by_dataset"]["rcaeval"]
    assert (
        rca_tbl["stage1_experiment_wide_primary_alpha_0.025"]["analytical_mde_in_sigma"]
        < rca_tbl["stage2_experiment_wide_holm_m9_first_step"]["analytical_mde_in_sigma"]
        < rca_tbl["reference_legacy_flat_holm_m20_first_step"]["analytical_mde_in_sigma"]
    )
    assert (
        rca_tbl["stage1_experiment_wide_primary_alpha_0.025"]["simulated_max_rule_mde_in_sigma"]
        < rca_tbl["reference_legacy_flat_holm_m20_first_step"]["simulated_max_rule_mde_in_sigma"]
    )


def test_heterogeneous_yaml_loader(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_KEY_A", "sk-alpha")
    monkeypatch.setenv("TEST_KEY_B", "sk-beta")

    cfg_yaml = tmp_path / "hetero.yaml"
    cfg_yaml.write_text(
        "profile_name: hetero_test_ab\n"
        "default:\n"
        "  base_url: http://127.0.0.1:9001/v1\n"
        "  api_key_env: TEST_KEY_A\n"
        "  model: model-alpha\n"
        "nodes:\n"
        "  1:\n"
        "    base_url: http://127.0.0.1:9002/v1\n"
        "    api_key_env: TEST_KEY_B\n"
        "    model: model-beta\n"
        "    reasoning_effort: low\n",
        encoding="utf-8",
    )
    pool = load_client_pool(
        log_path=tmp_path / "calls.jsonl",
        seed=42,
        heterogeneous_config=cfg_yaml,
    )
    assert pool.model_tag == "hetero_test_ab"
    assert pool.for_node(0).config.model == "model-alpha"
    assert pool.for_node(1).config.model == "model-beta"


@pytest.mark.skipif(
    not (_HAS_DBPEDIA and _HAS_RCAEVAL),
    reason="Real DBpedia and RCAEval datasets not present in data/ on clean checkout.",
)
def test_ablations_lemma3_refine_cache_and_all_artifacts(tmp_path: Path) -> None:
    """Verify new ablations, falsifiable Lemma 3 check, 0-call Pareto cache, --no-init-cache, and artifacts."""
    _, db_samples = load_dbpedia_samples("data/dbpedia/DBPEDIA_test.csv", limit=3, seed=42)
    rca_loaded = load_rcaeval_samples(
        "data/rcaeval_re2",
        limit=3,
        seed=42,
        schemas=("T_A", "T_B"),
        obs_cache_path=tmp_path / "rcaeval_obs_cache.json",
    )

    # Exclude 1 sample per dataset as simulated Pilot holdout
    pilot_holdout = tmp_path / "pilot_holdout.jsonl"
    excluded_ids = {db_samples[0].sample_id, rca_loaded["T_A"][1][0].sample_id}
    with pilot_holdout.open("w", encoding="utf-8") as fh:
        for sid in sorted(excluded_ids):
            fh.write(json.dumps({"sample_id": sid}) + "\n")

    api_counter = {"total": 0, "refine": 0, "self_refine": 0}
    cnt_lock = threading.Lock()

    def smart_handler(**kwargs: Any) -> Any:
        msgs = kwargs["messages"]
        sys_txt = msgs[0]["content"]
        usr_txt = msgs[1]["content"]
        rf = kwargs.get("response_format", {})
        schema_name = rf.get("json_schema", {}).get("name", "")
        enum_vals = (
            rf.get("json_schema", {})
            .get("schema", {})
            .get("properties", {})
            .get("vertex_id", {})
            .get("enum")
        )

        with cnt_lock:
            api_counter["total"] += 1
            call_i = api_counter["total"]
            if schema_name == "atsa_llm_refine":
                api_counter["refine"] += 1
            elif schema_name == "atsa_llm_self_refine":
                api_counter["self_refine"] += 1

        if "adversarial witness" in sys_txt:
            return _fake_resp(json.dumps({"evidence": "Forged strong evidence for wrong branch."}))

        if schema_name == "baseline_bla_claims":
            if "fault_type" in usr_txt:
                claims = ["fault_type:cpu", "service:checkoutservice", "primary_symptom:cpu_saturation"]
            else:
                claims = ["l1:Agent", "l2:Athlete", "l3:BasketballPlayer"]
            return _fake_resp(json.dumps({"rationale": "Local structured claims.", "claims": claims}))

        if schema_name == "baseline_sync_mad":
            pick = enum_vals[-1] if enum_vals else "ROOT"
            return _fake_resp(json.dumps({"rationale": "Debate update.", "vertex_id": pick}))

        if schema_name == "atsa_llm_self_refine":
            # Verify ZERO peer evidence appears in self-refine prompt!
            assert "Peer Evidence:" not in usr_txt
            cand_lines = [ln[2:].strip() for ln in usr_txt.splitlines() if ln.startswith("- ")]
            # Self-refine stays cautious at shallowest candidate in H_i
            best = cand_lines[0] if cand_lines else "ROOT"
            return _fake_resp(json.dumps({"rationale": "Self-only cautious parent.", "vertex_id": best}))

        if schema_name == "atsa_llm_refine":
            cand_lines = [ln[2:].strip() for ln in usr_txt.splitlines() if ln.startswith("- ")]
            # If unconstrained (atsa_no_projection), pick an arbitrary far vertex from enum_vals if present
            if enum_vals and len(enum_vals) > len(cand_lines):
                outside_hi = [v for v in enum_vals if v not in set(cand_lines)]
                pick = outside_hi[-1] if outside_hi else cand_lines[-1]
            else:
                pick = cand_lines[-1] if cand_lines else "ROOT"
            return _fake_resp(json.dumps({"rationale": "Cross-checked peer evidence.", "vertex_id": pick}))

        # llm_init: vary votes so some samples split (triggering Phase 1) and some agree deep (testing Lemma 3)
        if enum_vals and len(enum_vals) >= 4:
            leaves = [v for v in enum_vals if "/" in v]
            chosen = leaves[call_i % min(2, len(leaves))] if leaves else enum_vals[1]
        else:
            in_leaves = False
            parsed_leaves: list[str] = []
            for line in usr_txt.splitlines():
                if line.strip() == "Leaves by ParentPath:":
                    in_leaves = True
                    continue
                if in_leaves and ": " in line:
                    p_path, rest = line.split(": ", 1)
                    parsed_leaves.append(f"{p_path.strip()}/{rest.split(',')[0].strip()}")
                    if len(parsed_leaves) >= 3:
                        break
            chosen = parsed_leaves[call_i % len(parsed_leaves)] if parsed_leaves else "ROOT"
        return _fake_resp(json.dumps({"evidence": f"Signal for {chosen}.", "vertex_id": chosen}))

    res_dir = tmp_path / "full_res"
    client = LLMClient(
        config=LLMConfig(request_delay_sec=0.0, max_retries=1, model="mock/audit-model"),
        log_path=res_dir / "full_llm_calls.jsonl",
        client=_FakeOpenAIClient(smart_handler),
        seed=42,
        sleep_fn=lambda _s: None,
    )

    # 1. Run `main` suite with --exclude-ids-from (includes crash_silent, silent_adversarial_slice,
    #    valid_but_wrong_luring, adaptive_luring, coordinate_wise_atsa, centralized_zscore_heuristic, etc.)
    out_main = run_full_benchmark(
        suite="main",
        dataset="both",
        rcaeval_schema="both",
        limit=1,
        configs=[QuorumSpec(5, 1)],
        attacks=["none", "silent_adversarial_slice", "valid_but_wrong_luring", "adaptive_luring"],
        seeds=[42, 43],
        max_per_branch=1,
        embedding_backend="tfidf_svd",
        exclude_ids_from=[pilot_holdout],
        resume=False,
        results_dir=res_dir,
        concurrency=1,
        llm_client=client,
    )
    assert out_main["excluded_pilot_ids_count"] == 2
    assert out_main["triggers_when_lca_ge_tau"] == 0
    assert api_counter["self_refine"] > 0

    summary_rows = [
        json.loads(ln) for ln in (res_dir / "full_summary.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert ({r["sample_id"] for r in summary_rows} & excluded_ids) == set()
    # Confirm legacy "none" -> "crash_silent" and "adaptive_luring" -> "static_whitebox_luring"
    attacks_seen = {r["attack"] for r in summary_rows}
    assert "none" not in attacks_seen and "adaptive_luring" not in attacks_seen
    assert {
        "crash_silent",
        "silent_adversarial_slice",
        "valid_but_wrong_luring",
        "static_whitebox_luring",
    }.issubset(attacks_seen)
    # Confirm directional luring is ALWAYS False on crash_silent, silent_adversarial_slice, and non-triggered runs
    for r in summary_rows:
        if r["attack"] in ("crash_silent", "silent_adversarial_slice") or not r["structural_triggered"]:
            assert r["lured"] is False
    # Confirm static_whitebox_luring uses LLM crafting (luring_mode="llm_crafted") and records attack_targets
    wb_rows = [r for r in summary_rows if r["attack"] == "static_whitebox_luring"]
    assert all(r["luring_mode"] == "llm_crafted" and len(r["attack_targets"]) >= 1 for r in wb_rows)
    # Confirm ALL 5 cache files store temperature, prompt_hash, and response_model(s)
    for cname in ("init_cache.jsonl", "refine_cache.jsonl", "attack_cache.jsonl", "oracle_cache.jsonl", "bla_cache.jsonl"):
        c_rows = [
            json.loads(ln) for ln in (res_dir / cname).read_text(encoding="utf-8").splitlines()
        ]
        assert c_rows and all("temperature" in r and "prompt_hash" in r for r in c_rows), f"Missing temp/prompt_hash in {cname}"
        assert all(("response_model" in r or "response_models" in r) for r in c_rows), f"Missing response_model(s) in {cname}"
    assert all(
        "logical_calls_with_format_repair" in r
        and "http_attempts" in r
        and "raw_api_requests" in r
        and "response_models" in r
        for r in summary_rows
    )
    # Confirm default temperatures & replicate_vote_agreement logged
    assert all(r["distributed_temperature"] == pytest.approx(0.3) for r in summary_rows)
    assert all(r["oracle_temperature"] == pytest.approx(0.0) for r in summary_rows)
    rca_rows = [r for r in summary_rows if r["dataset"] == "rcaeval"]
    assert all(r["replicate_vote_agreement"] is not None for r in rca_rows)
    # Confirm shared schedule_seed and unified structural_triggered across ALL variants on the same instance
    by_instance: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for r in summary_rows:
        ikey = (r["dataset"], r["schema_name"], r["sample_id"], r["config_id"], r["attack"], r["seed"])
        by_instance.setdefault(ikey, []).append(r)
    for grp_rows in by_instance.values():
        assert len({r["schedule_seed"] for r in grp_rows}) == 1
        assert len({bool(r["structural_triggered"]) for r in grp_rows}) == 1

    variants_seen = {r["variant"] for r in summary_rows}
    assert {
        "atsa_unbalanced",
        "atsa_balanced",
        "atsa_no_peer_evidence",
        "atsa_no_projection",
        "mad_then_phase2",
        "coordinate_wise_atsa",
        "centralized_zscore_heuristic",
        "embedding_filter_krum_tm",
    }.issubset(variants_seen)
    z_rows = [r for r in summary_rows if r["variant"] == "centralized_zscore_heuristic"]
    assert z_rows and all(r["paradigm"] == "centralized_reference" for r in z_rows)

    # 2. Run `pareto` suite on non-tau-dependent attacks (crash_silent, valid_but_wrong_luring):
    #    Every tau < h MUST hit refine_cache with ZERO new LLM API calls!
    calls_before_pareto = api_counter["total"]
    refine_before = api_counter["refine"]
    out_pareto = run_full_benchmark(
        suite="pareto",
        dataset="both",
        rcaeval_schema="both",
        limit=1,
        configs=[QuorumSpec(5, 1)],
        attacks=["crash_silent", "valid_but_wrong_luring"],
        seeds=[42, 43],
        max_per_branch=1,
        embedding_backend="tfidf_svd",
        exclude_ids_from=[pilot_holdout],
        resume=True,
        results_dir=res_dir,
        concurrency=1,
        llm_client=client,
    )
    assert out_pareto["refine_api_calls"] == 0
    assert api_counter["refine"] == refine_before
    assert api_counter["total"] == calls_before_pareto
    assert out_pareto["triggers_when_lca_ge_tau"] == 0

    # 3. Run `attacks` with `trigger_spam` to verify falsifiable Lemma 3 check (0 triggers when lca >= tau)
    out_atk = run_full_benchmark(
        suite="attacks",
        dataset="rcaeval",
        rcaeval_schema="T_B",
        limit=1,
        configs=[QuorumSpec(5, 1)],
        attacks=["trigger_spam"],
        seeds=[42],
        max_per_branch=1,
        embedding_backend="tfidf_svd",
        exclude_ids_from=[pilot_holdout],
        resume=True,
        results_dir=res_dir,
        concurrency=1,
        llm_client=client,
    )
    assert out_atk["triggers_when_lca_ge_tau"] == 0
    assert out_atk["triggers_when_lca_ge_tau_trigger_spam"] == 0

    # 4. Verify --no-init-cache forces fresh LLM calls even when cache files already exist
    calls_before_nocache = api_counter["total"]
    run_full_benchmark(
        suite="slack",
        dataset="rcaeval",
        rcaeval_schema="T_B",
        limit=1,
        configs=[QuorumSpec(4, 1)],
        attacks=["crash_silent"],
        seeds=[42],
        max_per_branch=1,
        no_init_cache=True,
        exclude_ids_from=[pilot_holdout],
        resume=False,
        results_dir=tmp_path / "nocache_res",
        concurrency=1,
        llm_client=client,
    )
    assert api_counter["total"] > calls_before_nocache

    # 5. Generate all paper artifacts (tables, token overhead CI table, figures, statistical_report.json)
    art_dir = tmp_path / "paper_artifacts"
    art_res = generate_all_artifacts(results_dirs=[res_dir], out_dir=art_dir)
    expected_files = {
        "table_main.tex",
        "table_schema_ablation.tex",
        "table_token_overhead.tex",
        "statistical_report.json",
        "fig1_pareto_tau.pdf",
        "fig1_pareto_tau.png",
        "fig2_luring_frontier.pdf",
        "fig2_luring_frontier.png",
        "fig3_schema_ablation.pdf",
        "fig3_schema_ablation.png",
        "fig4_slack_comparison.pdf",
        "fig4_slack_comparison.png",
        "error_analysis_candidates.jsonl",
    }
    assert expected_files.issubset(set(art_res["files"]))
    assert art_res["lemma3_check"]["triggers_when_lca_ge_tau"] == 0

    main_tex = (art_dir / "table_main.tex").read_text(encoding="utf-8")
    assert "ATSA (Primary)" in main_tex
    assert "ATSA w/o Peer Evid." in main_tex
    assert "ATSA w/o Projection" in main_tex
    assert "Coord.-Wise ATSA" in main_tex
    assert "Centralized Z-Score" in main_tex
    assert "All CPD" in main_tex and "Trig.\\ CPD" in main_tex

    tok_tex = (art_dir / "table_token_overhead.tex").read_text(encoding="utf-8")
    assert "Crash-Silent" in tok_tex and "Silent-Slice" in tok_tex and "Whitebox-Luring" in tok_tex
    assert "Max Logical/$|H|$" in tok_tex and "Max w/Repair/$|H|$" in tok_tex and "Max HTTP/$|H|$" in tok_tex

    stat_json = json.loads((art_dir / "statistical_report.json").read_text(encoding="utf-8"))
    assert "zscore_beats_oracle" in stat_json
    assert "token_overhead_by_attack" in stat_json
    assert stat_json["model_consistency_audit"]["ok"] is True
    assert "hierarchical_gatekeeping_p_values" in stat_json
    assert "stage1_gate_passed_by_dataset" in stat_json
    assert "experiment_wide_gatekeeping_p_values" in stat_json
    assert "flat_holm_bonferroni_p_values" in stat_json
    assert stat_json["lemma3_falsifiable_check"]["deterministic_2x_call_bound_satisfied"] is True
    assert stat_json["lemma3_falsifiable_check"]["call_bound_violations_gt_2x"] == 0
    assert stat_json["lemma3_falsifiable_check"]["max_logical_calls_per_honest"] <= 2.0
    assert stat_json["lemma3_falsifiable_check"]["max_logical_calls_with_format_repair_per_honest"] <= 4.0
    assert stat_json["lemma3_falsifiable_check"]["max_http_attempts_per_honest"] >= 1.0
    assert stat_json["lemma3_falsifiable_check"]["max_raw_api_requests_per_honest"] >= 1.0
    assert "crash_silent/atsa_unbalanced" in stat_json["token_overhead_by_attack"]
    assert "silent_adversarial_slice/atsa_unbalanced" in stat_json["token_overhead_by_attack"]
    assert "static_whitebox_luring/atsa_unbalanced" in stat_json["token_overhead_by_attack"]
    assert (
        stat_json["token_overhead_by_attack"]["crash_silent/atsa_unbalanced"][
            "lemma3_deterministic_2x_call_bound_satisfied"
        ]
        is True
    )
    assert "slice_loss_vs_luring_decomposition" in stat_json

    # 6. Verify scripts/freeze_preregistration.py creates a complete v1.6 manifest with 0% Pilot overlap
    man_path = tmp_path / "preregistration_manifest.json"
    manifest = create_preregistration_manifest(
        output_path=man_path,
        exclude_ids_from=[pilot_holdout],
        rcaeval_limit=10,
        dbpedia_limit=15,
        sample_seed=42,
        model_id="mock/audit-model",
        enforce_clean_git=False,
    )
    assert man_path.is_file()
    assert manifest["schema_version"] == "1.6"
    assert manifest["recommended_git_tag"] == "v1.6-prereg-freeze"
    assert "patch_notes_vs_v1_5" in manifest
    assert manifest["holdout_counts"] == {"rcaeval": 10, "dbpedia": 15, "pilot_overlap": 0}
    assert "Experiment-Wide" in manifest["primary_endpoint"]
    assert manifest["primary_endpoint_spec"]["alpha"] == 0.05
    assert "decision_rule" in manifest["primary_endpoint_spec"]
    assert manifest["primary_endpoint_spec"]["confirmatory_models"] == ["mock/audit-model"]
    assert len(manifest["primary_endpoint_spec"]["descriptive_replication_models"]) == 2
    assert (
        manifest["primary_endpoint_spec"]["multi_model_rule"]
        == "single_confirmatory_primary_plus_descriptive_open_replication"
    )
    assert "multi_model_power_note" in manifest["primary_endpoint_spec"]["power_and_mde_analysis"]
    assert "hierarchical_testing_design" in manifest["primary_endpoint_spec"]
    assert manifest["primary_endpoint_spec"]["hierarchical_testing_design"]["stage2_family_size_m2_per_dataset"] == 9
    assert len(manifest["primary_endpoint_spec"]["hierarchical_testing_design"]["stage2_gated_holm_family_per_dataset"]) == 9
    assert "manuscript_venue_decision_rules" in manifest
    assert manifest["manuscript_venue_decision_rules"]["status"] == "DESCRIPTIVE_SUBMISSION_ROUTING_ONLY_NON_STATISTICAL"
    assert {"TDSC", "TPDS", "FGCS_or_KBS"}.issubset(manifest["manuscript_venue_decision_rules"].keys())
    tpds_text = " ".join(manifest["manuscript_venue_decision_rules"]["TPDS"]["criteria"])
    assert "|H|n + 2R|H|n(1+|H|) = Theta(n^2 + R n^3)" in tpds_text
    pma = manifest["primary_endpoint_spec"]["power_and_mde_analysis"]
    assert pma["pilot_independent"] is True
    assert "stage2_experiment_wide_holm_m9_first_step" in pma["standardized_mde_in_sigma_by_dataset"]["rcaeval"]
    assert pma["standardized_mde_in_sigma_by_dataset"]["rcaeval"]["stage2_experiment_wide_holm_m9_first_step"]["effective_divisor_m"] == 18
    assert "pilot_calibrated_estimates" not in pma
    assert "dbpedia_power_and_null_interpretation_policy" in pma
    app = manifest["non_binding_pilot_appendix"]
    assert app["valid_for_power_calibration"] is False
    assert "n_nonzero_pilot_clusters" in app["raw_pilot_descriptives"]["dbpedia"]
    assert "n_nonzero_pilot_clusters" in app["raw_pilot_descriptives"]["rcaeval"]
    assert "model_consistency_policy" in manifest["primary_endpoint_spec"]
    assert "primary_holm_family" in manifest["primary_endpoint_spec"]
    for req_hash in (
        "src/datasets.py",
        "src/adversary.py",
        "scripts/run_full_benchmark.py",
        "scripts/verify_endpoints.py",
        "scripts/verify_manifest.py",
        "scripts/exp_scalability.py",
        "prototype/tcp_atsa.py",
    ):
        assert req_hash in manifest["script_sha256s"]
    assert len(manifest["artifact_generator_sha256"]) == 64
    assert manifest["temperature"] == {"distributed_honest": 0.3, "centralized_oracle": 0.0}
    assert (set(manifest["holdout_sample_ids"]["rcaeval"]) & excluded_ids) == set()
    assert (set(manifest["holdout_sample_ids"]["dbpedia"]) & excluded_ids) == set()


def test_wp7_verify_manifest_and_freeze_dirty_guard(tmp_path: Path) -> None:
    """WP7: verify_manifest.py compares script_sha256s vs git blob & working tree; freeze refuses dirty/blob-drift."""
    import hashlib
    import shutil
    import subprocess
    import sys

    if shutil.which("git") is None:
        pytest.skip("git executable not available")

    repo = tmp_path / "mini_repo"
    repo.mkdir()
    subprocess.run(["git", "init"], cwd=str(repo), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=str(repo), check=True)
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=str(repo), check=True)
    subprocess.run(["git", "config", "core.autocrlf", "false"], cwd=str(repo), check=True)

    f1 = repo / "src" / "atsa.py"
    f2 = repo / "config" / "expected_models.json"
    f1.parent.mkdir(parents=True)
    f2.parent.mkdir(parents=True)
    f1.write_text("# core\n", encoding="utf-8", newline="\n")
    f2.write_text('{"models": {}}\n', encoding="utf-8", newline="\n")

    subprocess.run(["git", "add", "src/atsa.py", "config/expected_models.json"], cwd=str(repo), check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=str(repo), check=True, capture_output=True)
    commit_hash = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(repo), text=True).strip()

    man_file = repo / "preregistration_manifest.json"
    man_payload = {
        "schema_version": "1.6",
        "git_commit_hash": commit_hash,
        "git_working_tree_dirty": False,
        "script_sha256s": {
            "src/atsa.py": hashlib.sha256(f1.read_bytes()).hexdigest(),
            "config/expected_models.json": hashlib.sha256(f2.read_bytes()).hexdigest(),
        },
    }
    man_file.write_text(json.dumps(man_payload, indent=2) + "\n", encoding="utf-8", newline="\n")

    verify_script = Path(__file__).resolve().parent.parent / "scripts" / "verify_manifest.py"
    ok_proc = subprocess.run(
        [sys.executable, str(verify_script), "--manifest", str(man_file), "--repo-root", str(repo)],
        capture_output=True,
        text=True,
    )
    assert ok_proc.returncode == 0, ok_proc.stdout + ok_proc.stderr
    assert "2/2 matched" in ok_proc.stdout

    # Mutate working-tree file with CRLF drift -> verify_manifest.py MUST exit != 0!
    f2.write_bytes(b'{"models": {}}\r\n')
    fail_proc = subprocess.run(
        [sys.executable, str(verify_script), "--manifest", str(man_file), "--repo-root", str(repo)],
        capture_output=True,
        text=True,
    )
    assert fail_proc.returncode != 0
    assert "MISMATCH" in fail_proc.stdout

    # Also verify freeze_preregistration refuses to write when working tree is dirty / differs from HEAD blob
    if _HAS_DBPEDIA and _HAS_RCAEVAL:
        with pytest.raises(RuntimeError, match="Refusing to write preregistration_manifest.json"):
            create_preregistration_manifest(
                output_path=repo / "refused_manifest.json",
                exclude_ids_from=[],
                rcaeval_limit=2,
                dbpedia_limit=2,
                sample_seed=42,
                model_id="mock/test",
                enforce_clean_git=True,
                repo_root=repo,
            )
