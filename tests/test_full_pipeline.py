"""Offline unit and integration tests for all 5 baselines, multi-suite runner, caching, and artifacts."""

from __future__ import annotations

import json
from pathlib import Path
import threading
from types import SimpleNamespace
from typing import Any

import pytest

from scripts.generate_paper_artifacts import generate_all_artifacts, paired_significance_tests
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
    run_hcsc_embedding,
    run_majority_vote,
    run_sync_mad,
)
from src.datasets import BenchmarkSample, load_dbpedia_samples, load_rcaeval_samples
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
        tree_schema_text="Root: ROOT\ncpu: checkoutservice, emailservice\ndelay: checkoutservice, emailservice\nsocket: recommendationservice",
        ground_truth="cpu/checkoutservice",
        full_observation="METRICS: checkoutservice_cpu z=12.4. LOGS: normal. TRACES: checkoutservice latency 10x.",
        metadata={
            "source_obs": {
                "metrics": "Source: METRICS ONLY\n[CPU]\n- checkoutservice_cpu: z=12.4",
                "logs": "Source: LOGS ONLY\nNo error logs observed.",
                "traces": "Source: TRACES ONLY\ncheckoutservice span latency 10x.",
            }
        },
    )


def test_five_baselines_correctness_and_fair_schemas(tmp_path: Path) -> None:
    sample = _make_small_rcaeval_sample()
    tree = sample.tree
    honest_ids = (0, 1, 2, 3)
    byz_ids = (4,)
    # Split honest votes across 4 vertices so 1 colluding out-of-hull Byzantine vote can tie/win or trigger pollution.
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

    plan_none = build_attack_plan("none", tree, honest_inputs, sample.ground_truth, honest_ids, byz_ids, seed=1)
    plan_ooh = build_attack_plan(
        "out_of_hull", tree, honest_inputs, sample.ground_truth, honest_ids, byz_ids, seed=1
    )
    plan_eq = build_attack_plan(
        "equivocation", tree, honest_inputs, sample.ground_truth, honest_ids, byz_ids, seed=1
    )

    # 1. Majority Vote: 0 extra LLM calls; safety violation when f=2 out-of-hull beats split honest votes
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
    assert mv_ooh.safety_viol is True  # 2 colluding out-of-hull votes beat 1-1-1-1 split
    assert mv_ooh.honest_llm_calls == 4

    mv_eq = run_majority_vote(
        tree=tree,
        honest_inputs=honest_inputs,
        ground_truth=sample.ground_truth,
        attack_plan=plan_eq,
        honest_ids=honest_ids,
        byzantine_ids=byz_ids,
    )
    assert mv_eq.honest_llm_calls == 4
    assert 0.0 <= mv_eq.cpd <= 1.0

    # Mock OpenAI client recording response_format schemas to verify fair reasoning-first JSON schemas.
    recorded_kwargs: list[dict[str, Any]] = []

    def baseline_handler(**kwargs: Any) -> Any:
        recorded_kwargs.append(kwargs)
        rf = kwargs.get("response_format", {})
        schema_name = rf.get("json_schema", {}).get("name", "")
        if schema_name == "baseline_sync_mad":
            # Verify reasoning-first schema order and full tree enum (9 <= 100)
            props = list(rf["json_schema"]["schema"]["properties"].keys())
            assert props == ["rationale", "vertex_id"]
            assert "enum" in rf["json_schema"]["schema"]["properties"]["vertex_id"]
            # Simulate a node lured into picking the out-of-hull Byzantine vertex!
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
        # Centralized oracle uses llm_init schema (evidence first, vertex_id last)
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

    # 2. Sync-MAD: exact 2|H| budget, detects out-of-hull Safety Violation when lured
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
    assert mad_res.parse_errors == 0

    # 3. BLA Weak Validity: 0% pollution under `none`, 100% Byzantine pollution under `out_of_hull`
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
    assert bla_none.safety_viol is False
    assert bla_none.extra["lattice_comparable"] is True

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

    # 4. H-CSC Embedding: measures Honest_Dispersion, Attack_Shift, Filter_Failure_Rate, backend logged
    hcsc_res = run_hcsc_embedding(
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
    assert hcsc_res.embedding_backend == "tfidf_svd"
    assert hcsc_res.honest_dispersion is not None and hcsc_res.honest_dispersion >= 0.0
    assert hcsc_res.attack_shift is not None and hcsc_res.attack_shift >= 0.0
    assert hcsc_res.filter_failure_rate in (0.0, 1.0)
    assert "multi_krum_honest_dropped_rate" in hcsc_res.extra

    # Explicit sentence_transformers request raises clear ImportError if not installed
    try:
        import sentence_transformers  # noqa: F401
    except ImportError:
        with pytest.raises(ImportError, match="sentence-transformers"):
            embed_texts_with_backend(["a", "b"], backend="sentence_transformers")

    # 5. Centralized Oracle: 1 LLM call, 0 messages, 0 safety violations
    ora_res, ora_entry = run_centralized_oracle(
        sample=sample, llm_client=client, config_id="n5_f1", seed=42
    )
    assert ora_res.honest_llm_calls == 1
    assert ora_res.total_messages == 0
    assert ora_res.safety_viol is False
    assert ora_res.cpd == pytest.approx(1.0)
    assert ora_entry["vertex_id"] == "cpu/checkoutservice"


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
    assert pool.for_node(0).config.api_key == "sk-alpha"
    assert pool.for_node(1).config.model == "model-beta"
    assert pool.for_node(1).config.api_key == "sk-beta"
    assert pool.for_node(1).config.reasoning_effort == "low"
    assert pool.for_node(2) is pool.for_node(0)

    with pytest.raises(FileNotFoundError, match="Heterogeneous config"):
        load_client_pool(
            log_path=tmp_path / "calls.jsonl",
            seed=42,
            heterogeneous_config=tmp_path / "missing.yaml",
        )


def test_pareto_refine_cache_zero_calls_and_all_artifacts(tmp_path: Path) -> None:
    """Verify refine_cache 0-call hit on tau < h sweep AND end-to-end generation of all paper artifacts."""
    _, db_samples = load_dbpedia_samples("data/dbpedia/DBPEDIA_test.csv", limit=2, seed=42)
    rca_loaded = load_rcaeval_samples(
        "data/rcaeval_re2",
        limit=2,
        seed=42,
        schemas=("T_A", "T_B"),
        obs_cache_path=tmp_path / "rcaeval_obs_cache.json",
    )

    gt_lookup: list[tuple[str, RootedTree, str]] = []
    for s in db_samples:
        gt_lookup.append((s.metadata["masked_text"][:25], s.tree, s.ground_truth))
        gt_lookup.append((s.full_observation[:25], s.tree, s.ground_truth))
    for sc in ("T_A", "T_B"):
        for s in rca_loaded[sc][1]:
            gt_lookup.append((s.metadata["source_obs"]["metrics"][:35], s.tree, s.ground_truth))

    api_counter = {"total": 0, "refine": 0}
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

        if "adversarial witness" in sys_txt:
            return _fake_resp(json.dumps({"evidence": "Forged strong evidence for wrong branch."}))

        if schema_name == "baseline_bla_claims":
            if "fault_type" in usr_txt:
                claims = [
                    "fault_type:delay" if call_i % 2 == 0 else "fault_type:cpu",
                    "service:checkoutservice",
                    "primary_symptom:latency_spike",
                ]
            else:
                claims = ["l1:Agent", "l2:Athlete", "l3:BasketballPlayer"]
            return _fake_resp(json.dumps({"rationale": "Local structured claims.", "claims": claims}))

        if schema_name == "baseline_sync_mad":
            # Sync-MAD gets swayed by wrong/out-of-hull peer on odd calls
            if enum_vals:
                pick = enum_vals[-1] if call_i % 2 == 1 else enum_vals[min(1, len(enum_vals) - 1)]
            else:
                pick = "Place/NaturalPlace/Glacier"
            return _fake_resp(json.dumps({"rationale": "Switched during debate.", "vertex_id": pick}))

        if schema_name == "atsa_llm_refine":
            # Choose deepest candidate in H_i (simulating accurate Phase-1 cross-check rescue)
            cand_lines = [ln[2:].strip() for ln in usr_txt.splitlines() if ln.startswith("- ")]
            best = cand_lines[-1] if cand_lines else "ROOT"
            return _fake_resp(json.dumps({"rationale": "Corroborated quantitative signals.", "vertex_id": best}))

        # llm_init (honest nodes or centralized oracle): split honest votes across branches so SafeArea triggers!
        chosen = None
        for snip, t_obj, gt in gt_lookup:
            if snip in usr_txt:
                leaves = sorted(v for v in t_obj.vertices if not t_obj.children[v])
                if call_i % 3 == 0:
                    chosen = gt
                elif call_i % 3 == 1:
                    other_branch = [
                        v for v in leaves if v.split("/")[0] != gt.split("/")[0]
                    ]
                    chosen = other_branch[0] if other_branch else leaves[0]
                else:
                    chosen = "ROOT"
                break
        if chosen is None:
            if enum_vals:
                chosen = enum_vals[call_i % len(enum_vals)]
            else:
                in_leaves = False
                for line in usr_txt.splitlines():
                    if line.strip() == "Leaves by ParentPath:":
                        in_leaves = True
                        continue
                    if in_leaves and ": " in line:
                        p_path, rest = line.split(": ", 1)
                        chosen = f"{p_path.strip()}/{rest.split(',')[0].strip()}"
                        break
                chosen = chosen or "ROOT"
        return _fake_resp(json.dumps({"evidence": f"Local signal supporting {chosen}.", "vertex_id": chosen}))

    res_dir = tmp_path / "full_res"
    client = LLMClient(
        config=LLMConfig(request_delay_sec=0.0, max_retries=1, model="mock/test-model"),
        log_path=res_dir / "full_llm_calls.jsonl",
        client=_FakeOpenAIClient(smart_handler),
        seed=42,
        sleep_fn=lambda _s: None,
    )

    # 1. Run `main` suite at tau=h (populates init_cache, refine_cache, oracle_cache, bla_cache)
    out_main = run_full_benchmark(
        suite="main",
        dataset="both",
        rcaeval_schema="both",
        limit=2,
        configs=[QuorumSpec(5, 1)],
        attacks=["none", "valid_but_wrong_luring"],
        seeds=[42, 43],
        max_per_branch=2,
        embedding_backend="tfidf_svd",
        resume=False,
        results_dir=res_dir,
        concurrency=1,
        llm_client=client,
    )
    assert out_main["new_records"] > 0
    assert (res_dir / "init_cache.jsonl").is_file()
    assert (res_dir / "refine_cache.jsonl").is_file()

    # 2. Run `pareto` suite with --resume on exact same samples/configs/attacks/seeds:
    #    Every tau in {h, h-1, ..., 1} MUST incur ZERO new LLM API calls (100% cache hit)!
    calls_before_pareto = api_counter["total"]
    refine_before_pareto = api_counter["refine"]
    out_pareto = run_full_benchmark(
        suite="pareto",
        dataset="both",
        rcaeval_schema="both",
        limit=2,
        configs=[QuorumSpec(5, 1)],
        attacks=["none", "valid_but_wrong_luring"],
        seeds=[42, 43],
        max_per_branch=2,
        embedding_backend="tfidf_svd",
        resume=True,
        results_dir=res_dir,
        concurrency=1,
        llm_client=client,
    )
    assert out_pareto["new_records"] > 0
    assert out_pareto["refine_api_calls"] == 0
    assert api_counter["refine"] == refine_before_pareto
    assert api_counter["total"] == calls_before_pareto

    # 3. Run `slack` (including tight n=4, f=1 strict vs optimistic) and `luring_frontier`
    out_slack = run_full_benchmark(
        suite="slack",
        dataset="rcaeval",
        rcaeval_schema="T_B",
        limit=2,
        configs=[QuorumSpec(4, 1), QuorumSpec(5, 1)],
        attacks=["none", "valid_but_wrong_luring"],
        seeds=[42],
        max_per_branch=2,
        embedding_backend="tfidf_svd",
        resume=True,
        results_dir=res_dir,
        concurrency=1,
        llm_client=client,
    )
    assert out_slack["new_records"] > 0

    out_lf = run_full_benchmark(
        suite="luring_frontier",
        dataset="rcaeval",
        rcaeval_schema="T_B",
        limit=2,
        configs=[QuorumSpec(5, 1), QuorumSpec(8, 2)],
        attacks=["valid_but_wrong_luring"],
        seeds=[42],
        max_per_branch=2,
        embedding_backend="tfidf_svd",
        resume=True,
        results_dir=res_dir,
        concurrency=1,
        llm_client=client,
    )
    assert out_lf["new_records"] > 0

    # 4. Generate ALL paper artifacts from the merged results directory
    art_dir = tmp_path / "paper_artifacts"
    art_res = generate_all_artifacts(results_dirs=[res_dir], out_dir=art_dir)
    expected_files = {
        "table_main.tex",
        "table_schema_ablation.tex",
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

    for tex_name in ("table_main.tex", "table_schema_ablation.tex"):
        tex = (art_dir / tex_name).read_text(encoding="utf-8")
        assert r"\toprule" in tex and r"\midrule" in tex and r"\bottomrule" in tex
        assert r"\begin{tabular}" in tex

    for fig_base in (
        "fig1_pareto_tau",
        "fig2_luring_frontier",
        "fig3_schema_ablation",
        "fig4_slack_comparison",
    ):
        pdf_bytes = (art_dir / f"{fig_base}.pdf").read_bytes()
        png_bytes = (art_dir / f"{fig_base}.png").read_bytes()
        assert pdf_bytes.startswith(b"%PDF-") and len(pdf_bytes) > 1000
        assert png_bytes.startswith(b"\x89PNG") and len(png_bytes) > 1000

    ea_lines = (art_dir / "error_analysis_candidates.jsonl").read_text(encoding="utf-8").splitlines()
    for ln in ea_lines:
        row = json.loads(ln)
        assert "category" in row and "sample_id" in row

    # Verify paired significance test helper handles positive gain cleanly
    sig = paired_significance_tests([0.2, 0.3, 0.25, 0.4, 0.15, 0.35, 0.2, 0.3])
    assert sig["mean_diff"] > 0.2
    assert sig["bootstrap_p"] < 0.01
    assert sig["wilcoxon_p"] < 0.02
