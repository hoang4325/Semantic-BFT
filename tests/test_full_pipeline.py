"""Offline unit and integration tests for ablations, baselines, holdout exclusion, stats, and artifacts."""

from __future__ import annotations

import json
from pathlib import Path
import threading
from types import SimpleNamespace
from typing import Any

import pytest

from scripts.generate_paper_artifacts import (
    clopper_pearson_ci,
    cluster_bootstrap_ci,
    generate_all_artifacts,
    holm_bonferroni_adjust,
    paired_significance_tests,
)
from scripts.run_full_benchmark import (
    QuorumSpec,
    load_client_pool,
    run_full_benchmark,
)
from src.attacks import build_attack_plan
from src.baselines import (
    embed_texts_with_backend,
    run_bla_weak_validity,
    run_centralized_oracle,
    run_embedding_filter_krum_tm,
    run_majority_vote,
    run_sync_mad,
    run_zscore_heuristic,
)
from src.datasets import (
    BenchmarkSample,
    load_dbpedia_samples,
    load_excluded_sample_ids,
    load_rcaeval_samples,
)
from src.llm_client import LLMClient, LLMConfig
from src.tree_ops import RootedTree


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

    # Verify zscore_heuristic (0 LLM calls, picks max z-score pair cpu/checkoutservice -> CPD = 1.0)
    zs_res = run_zscore_heuristic(sample)
    assert zs_res.variant == "zscore_heuristic"
    assert zs_res.honest_llm_calls == 0
    assert zs_res.prompt_tokens == 0 and zs_res.completion_tokens == 0
    assert zs_res.decisions == {0: "cpu/checkoutservice"}
    assert zs_res.cpd == pytest.approx(1.0)

    # Verify adaptive_luring selects the deepest wrong vertex inside H_i (n=7, f=1):
    # 3 honest at cpu/checkoutservice (gt), 2 honest at delay/emailservice, 1 honest at delay ->
    # when Byzantine colludes on delay/emailservice, delay/emailservice (depth 2) is inside H_i!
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
    )
    assert plan_adapt.effective_attack == "adaptive_luring"
    assert plan_adapt.phase2_targets_by_byz[6] == ("delay/emailservice", "delay/emailservice")

    plan_none = build_attack_plan("none", tree, honest_inputs, sample.ground_truth, honest_ids, byz_ids, seed=1)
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

    ora_res, _ = run_centralized_oracle(sample=sample, llm_client=client, config_id="n5_f1", seed=42)
    assert ora_res.cpd == pytest.approx(1.0)


def test_pilot_holdout_exclusion_and_statistical_helpers(tmp_path: Path) -> None:
    # 1. Pilot holdout exclusion (--exclude-ids-from) guarantees 0% overlap on both datasets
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

    # 1. Run `main` suite with --exclude-ids-from (includes atsa_no_peer_evidence, atsa_no_projection,
    #    zscore_heuristic, adaptive_luring, valid_but_wrong_luring, embedding_filter_krum_tm)
    out_main = run_full_benchmark(
        suite="main",
        dataset="both",
        rcaeval_schema="both",
        limit=1,
        configs=[QuorumSpec(5, 1)],
        attacks=["none", "valid_but_wrong_luring", "adaptive_luring"],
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
    variants_seen = {r["variant"] for r in summary_rows}
    assert {
        "atsa_unbalanced",
        "atsa_balanced",
        "atsa_no_peer_evidence",
        "atsa_no_projection",
        "zscore_heuristic",
        "embedding_filter_krum_tm",
    }.issubset(variants_seen)

    # 2. Run `pareto` suite on non-tau-dependent attacks (none, valid_but_wrong_luring):
    #    Every tau < h MUST hit refine_cache with ZERO new LLM API calls!
    calls_before_pareto = api_counter["total"]
    refine_before = api_counter["refine"]
    out_pareto = run_full_benchmark(
        suite="pareto",
        dataset="both",
        rcaeval_schema="both",
        limit=1,
        configs=[QuorumSpec(5, 1)],
        attacks=["none", "valid_but_wrong_luring"],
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
        attacks=["none"],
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

    # 5. Generate all paper artifacts (tables, figures, error analysis, statistical_report.json)
    art_dir = tmp_path / "paper_artifacts"
    art_res = generate_all_artifacts(results_dirs=[res_dir], out_dir=art_dir)
    expected_files = {
        "table_main.tex",
        "table_schema_ablation.tex",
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
    assert "Z-Score Heuristic" in main_tex
    assert "All CPD" in main_tex and "Trig.\\ CPD" in main_tex
