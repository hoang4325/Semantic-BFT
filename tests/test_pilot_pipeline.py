"""Offline unit and integration tests for LLM client, real datasets, attacks, and pilot runner."""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
import threading
import time
from types import SimpleNamespace
from typing import Any

import httpx
import openai
import pytest

from scripts.run_pilot import (
    QuorumConfigSpec,
    _parse_args,
    parse_attacks_arg,
    parse_configs_arg,
    run_pilot,
)
from src.atsa import ATSAConfig, SafeEvidence
from src.attacks import build_attack_plan, run_protocol_with_attack
from src.datasets import (
    assign_rcaeval_agent_observations,
    build_partial_observations,
    build_rcaeval_trees,
    check_external_label_tree,
    discover_rcaeval_cases,
    extract_rcaeval_source_observations,
    load_dbpedia_samples,
    load_rcaeval_samples,
    mask_dbpedia_entities,
    split_into_units,
)
from src.llm_client import (
    LLMClient,
    LLMConfig,
    build_json_schema_response_format,
    extract_json_object,
    resolve_vertex_id,
    strip_thinking,
)
from src.tree_ops import RootedTree, distance, is_strict_tree, shallow_center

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


def _make_fake_response(
    content: str,
    reasoning_content: str = "internal reasoning should be ignored",
    prompt_tokens: int = 120,
    completion_tokens: int = 45,
) -> Any:
    msg = SimpleNamespace(content=content, reasoning_content=reasoning_content)
    choice = SimpleNamespace(message=msg)
    usage = SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens)
    return SimpleNamespace(choices=[choice], usage=usage)


def test_llm_client_thinking_json_and_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tree = RootedTree(
        ["ROOT", "Place", "Place/Infrastructure", "Place/Infrastructure/Dam", "Agent", "Agent/Actor"],
        [
            ("ROOT", "Place"),
            ("Place", "Place/Infrastructure"),
            ("Place/Infrastructure", "Place/Infrastructure/Dam"),
            ("ROOT", "Agent"),
            ("Agent", "Agent/Actor"),
        ],
        root="ROOT",
    )

    assert strip_thinking("<think>lots of reasoning</think>\n```json\n{\"a\": 1}\n```") == '{"a": 1}'
    assert extract_json_object("prefix</think>\n{\"vertex_id\": \"Place/Infrastructure/Dam\"}") == {
        "vertex_id": "Place/Infrastructure/Dam"
    }
    assert resolve_vertex_id("ROOT -> Place -> Infrastructure -> Dam", tree) == "Place/Infrastructure/Dam"
    assert resolve_vertex_id("Dam", tree) == "Place/Infrastructure/Dam"
    assert resolve_vertex_id("Infrastructure/Dam", tree) == "Place/Infrastructure/Dam"
    assert resolve_vertex_id("h_i/Place/Infrastructure/Dam", tree) == "Place/Infrastructure/Dam"
    assert resolve_vertex_id(["Place/Infrastructure/Dam"], tree) == "Place/Infrastructure/Dam"
    assert resolve_vertex_id("['Place/Infrastructure/Dam']", tree) == "Place/Infrastructure/Dam"
    assert resolve_vertex_id(["Place/Infrastructure/Dam", "Agent/Actor"], tree) is None
    assert resolve_vertex_id("['Place/Infrastructure/Dam', 'Agent/Actor']", tree) is None
    assert resolve_vertex_id("N/A", tree) is None
    assert resolve_vertex_id("N/A - Place/Infrastructure/Dam", tree) is None
    assert resolve_vertex_id("Agent/Dam", tree) is None

    # Ambiguous leaf across branches must return None rather than guessing.
    ambig_tree = RootedTree(
        ["ROOT", "cpu", "delay", "cpu/checkoutservice", "delay/checkoutservice"],
        [
            ("ROOT", "cpu"),
            ("ROOT", "delay"),
            ("cpu", "cpu/checkoutservice"),
            ("delay", "delay/checkoutservice"),
        ],
        root="ROOT",
    )
    assert resolve_vertex_id("checkoutservice", ambig_tree) is None
    assert resolve_vertex_id("cpu/checkoutservice", ambig_tree) == "cpu/checkoutservice"

    calls: list[dict[str, Any]] = []
    sleeps: list[float] = []
    call_counter = {"n": 0}

    def handler(**kwargs: Any) -> Any:
        calls.append(kwargs)
        idx = call_counter["n"]
        call_counter["n"] += 1

        req = httpx.Request("POST", "http://127.0.0.1:8080/v1/chat/completions")
        if idx == 0:
            # Tier 0 json_schema (strict=True) rejected with 400 -> must drop strict (Tier 1)
            resp = httpx.Response(400, request=req, json={"error": "strict json_schema unsupported"})
            raise openai.BadRequestError("strict unsupported", response=resp, body={})
        if idx == 1:
            # Tier 1 json_schema (no strict) rejected with 500 -> must fall back to json_object (Tier 2)
            resp = httpx.Response(500, request=req, json={"error": "json_schema internal error"})
            raise openai.InternalServerError("json_schema error", response=resp, body={})
        if idx == 2:
            # Tier 2 json_object rejected with 400 -> must fall back to prompt_only (Tier 3)
            resp = httpx.Response(400, request=req, json={"error": "unsupported response_format"})
            raise openai.BadRequestError("unsupported", response=resp, body={})
        if idx == 3:
            # Rate limit 429 on prompt_only -> must trigger exponential backoff sleep
            resp = httpx.Response(429, request=req, headers={"Retry-After": "0.1"}, json={})
            raise openai.RateLimitError("rate limited", response=resp, body={})
        if idx == 4:
            # Valid response wrapped in <think> + ignored reasoning_content
            return _make_fake_response(
                content='<think>hidden chain of thought {"evidence": "ignored", "vertex_id": "Agent"}</think>\n'
                '{"evidence": "built dam in Turkey", "vertex_id": "Place/Infrastructure/Dam"}',
                reasoning_content='{"evidence": "ignored", "vertex_id": "Agent/Actor"}',
            )
        if idx in (5, 6):
            # Call 5 + 1 repair retry (Call 6): persistent invalid vertex -> fallback to shallow_center(H_i)
            return _make_fake_response(content='{"rationale": "oops", "vertex_id": "NonExistent/Class"}')
        if idx == 7:
            # First attempt returns N/A -> triggers 1 format-repair retry (Call 8) which recovers cleanly
            return _make_fake_response(content='{"evidence": "unclear", "vertex_id": "N/A"}')
        return _make_fake_response(content='{"evidence": "no clear signal", "vertex_id": "ROOT"}')

    log_path = tmp_path / "pilot_llm_calls.jsonl"
    client = LLMClient(
        config=LLMConfig(request_delay_sec=0.0, max_retries=3),
        log_path=log_path,
        client=_FakeOpenAIClient(handler),
        seed=7,
        sleep_fn=lambda s: sleeps.append(s),
    )

    ctx = {
        "sample_id": "s1",
        "dataset": "dbpedia",
        "schema_name": "dbpedia_3level",
        "config_id": "n5_f1",
        "attack": "none",
        "variant": "atsa_balanced",
        "seed": 42,
        "node_id": 0,
    }
    init_res = client.llm_init("A dam in Turkey.", "schema", tree, log_context=ctx)
    assert init_res.vertex_id == "Place/Infrastructure/Dam"
    assert not init_res.parse_error
    assert init_res.decoding_mode == "prompt_only"
    assert init_res.http_attempts == 5
    assert init_res.api_requests == 5
    assert init_res.logical_calls_with_format_repair == 1
    assert not client._supports_json_object
    # Verify tiered fallback progression across calls 0 -> 1 -> 2 -> 3:
    rf0 = calls[0]["response_format"]
    assert rf0["type"] == "json_schema"
    assert rf0["json_schema"]["strict"] is True
    assert list(rf0["json_schema"]["schema"]["properties"].keys()) == ["evidence", "vertex_id"]
    assert rf0["json_schema"]["schema"]["required"] == ["evidence", "vertex_id"]
    assert rf0["json_schema"]["schema"]["additionalProperties"] is False
    assert set(rf0["json_schema"]["schema"]["properties"]["vertex_id"]["enum"]) == set(tree.vertices)
    rf1 = calls[1]["response_format"]
    assert rf1["type"] == "json_schema" and "strict" not in rf1["json_schema"]
    assert calls[2]["response_format"] == {"type": "json_object"}
    assert "response_format" not in calls[3]
    assert len(sleeps) == 1 and sleeps[0] >= 0.1

    H_i = {"Place", "Place/Infrastructure", "Place/Infrastructure/Dam"}
    ref_res = client.llm_refine(
        "A dam in Turkey.",
        tree,
        H_i,
        [SafeEvidence(0, "Place/Infrastructure/Dam", "dam", "Place/Infrastructure/Dam")],
        log_context=ctx,
    )
    assert ref_res.parse_error
    assert ref_res.vertex_id == shallow_center(tree, H_i)
    assert ref_res.projected_vertex == shallow_center(tree, H_i)
    assert ref_res.decoding_mode == "prompt_only"

    # Verify 1-step format-repair retry recovers cleanly from "N/A" -> "ROOT" with parse_error=False.
    repaired_res = client.llm_init("Ambiguous text.", "schema", tree, log_context=ctx)
    assert not repaired_res.parse_error
    assert repaired_res.vertex_id == "ROOT"
    assert repaired_res.logical_calls_with_format_repair == 2
    assert repaired_res.http_attempts == 2

    logged = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert len(logged) == 3
    expected_keys = {
        "sample_id",
        "dataset",
        "schema_name",
        "config_id",
        "attack",
        "variant",
        "seed",
        "node_id",
        "phase",
        "decoding_mode",
        "api_requests",
        "http_attempts",
        "logical_calls_with_format_repair",
        "response_model",
        "prompt_tokens",
        "completion_tokens",
        "raw_vertex",
        "projected_vertex",
        "parse_error",
        "latency_ms",
    }
    assert set(logged[0].keys()) == expected_keys
    assert logged[0]["http_attempts"] == 5
    assert logged[0]["logical_calls_with_format_repair"] == 1
    assert logged[2]["http_attempts"] == 2
    assert logged[2]["logical_calls_with_format_repair"] == 2
    assert logged[0]["phase"] == "init" and logged[0]["decoding_mode"] == "prompt_only"
    assert logged[1]["phase"] == "refine" and logged[1]["parse_error"] is True

    # Verify build_json_schema_response_format attaches enum iff <= 100 vertices and omits it for > 100.
    rf_small, mode_small = build_json_schema_response_format("t_small", "evidence", ["ROOT", "A", "B"])
    assert mode_small == "json_schema_enum"
    assert rf_small["json_schema"]["schema"]["properties"]["vertex_id"]["enum"] == ["ROOT", "A", "B"]
    rf_large, mode_large = build_json_schema_response_format(
        "t_large", "evidence", [f"v_{i}" for i in range(105)]
    )
    assert mode_large == "json_schema_free"
    assert "enum" not in rf_large["json_schema"]["schema"]["properties"]["vertex_id"]
    assert list(rf_large["json_schema"]["schema"]["properties"].keys()) == ["evidence", "vertex_id"]

    # Verify optional reasoning_effort passes when set and auto-disables on 400 fallback without losing json_schema.
    eff_calls: list[dict[str, Any]] = []

    def eff_handler(**kwargs: Any) -> Any:
        eff_calls.append(kwargs)
        if len(eff_calls) == 1:
            req = httpx.Request("POST", "http://127.0.0.1:8080/v1/chat/completions")
            resp = httpx.Response(400, request=req, json={"error": "unknown field reasoning_effort"})
            raise openai.BadRequestError("unknown field reasoning_effort", response=resp, body={})
        return _make_fake_response('{"evidence": "ok", "vertex_id": "Place/Infrastructure/Dam"}')

    eff_client = LLMClient(
        config=LLMConfig(request_delay_sec=0.0, max_retries=2, reasoning_effort="low"),
        log_path=tmp_path / "eff_calls.jsonl",
        client=_FakeOpenAIClient(eff_handler),
        sleep_fn=lambda _s: None,
    )
    eff_res = eff_client.llm_init("A dam in Turkey.", "schema", tree, log_context=ctx)
    assert eff_res.vertex_id == "Place/Infrastructure/Dam"
    assert eff_res.decoding_mode == "json_schema_enum"
    assert eff_calls[0].get("reasoning_effort") == "low"
    assert "reasoning_effort" not in eff_calls[1]
    assert eff_calls[1]["response_format"]["type"] == "json_schema"
    assert not eff_client._supports_reasoning_effort

    # Verify .env file loading (including LLM_TEMPERATURE) and missing-file guard.
    for key in (
        "LLM_BASE_URL",
        "LLM_API_KEY",
        "LLM_MODEL",
        "LLM_TIMEOUT_SEC",
        "LLM_TEMPERATURE",
        "LLM_REASONING_EFFORT",
    ):
        monkeypatch.delenv(key, raising=False)

    env_path = tmp_path / "custom.env"
    env_path.write_text(
        "LLM_BASE_URL=http://127.0.0.1:20128/v1\n"
        "LLM_API_KEY=sk-test-123\n"
        "LLM_MODEL=custom/fast-model\n"
        "LLM_TIMEOUT_SEC=45\n"
        "LLM_TEMPERATURE=0.2\n"
        "LLM_REASONING_EFFORT=low\n",
        encoding="utf-8",
    )
    loaded_cfg = LLMConfig.from_env(env_file=env_path)
    assert loaded_cfg.base_url == "http://127.0.0.1:20128/v1"
    assert loaded_cfg.api_key == "sk-test-123"
    assert loaded_cfg.model == "custom/fast-model"
    assert loaded_cfg.timeout_sec == 45.0
    assert loaded_cfg.temperature == 0.2
    assert loaded_cfg.reasoning_effort == "low"

    with pytest.raises(FileNotFoundError, match="env-file"):
        LLMConfig.from_env(env_file=tmp_path / "does_not_exist.env")

    # Verify positive prompting (zero 'N/A' in init/refine prompts), reasoning-first JSON key order,
    # Level-1 missing-branch guidance, Byzantine vigilance f, forced temperature=0.0, and deterministic ordering.
    for call_kwargs in calls:
        for msg in call_kwargs["messages"]:
            if msg["role"] in ("system", "user"):
                assert "N/A" not in msg["content"]
    init_sys = calls[0]["messages"][0]["content"]
    init_usr = calls[0]["messages"][1]["content"]
    assert '{"evidence": "No clear anomaly detected in local source.", "vertex_id": "ROOT"}' in init_sys
    assert init_sys.index('"evidence"') < init_sys.index('"vertex_id"')
    assert init_usr.index('"evidence"') < init_usr.index('"vertex_id"')
    assert "Fault_Type -> Service" in init_sys
    # Repair prompts (call 6 = refine repair, call 8 = init repair) also put reasoning first, vertex_id last
    refine_repair = calls[6]["messages"][-1]["content"]
    init_repair = calls[8]["messages"][-1]["content"]
    assert refine_repair.index('"rationale"') < refine_repair.index('"vertex_id"')
    assert init_repair.index('"evidence"') < init_repair.index('"vertex_id"')
    assert "N/A" not in refine_repair and "N/A" not in init_repair

    det_calls: list[dict[str, Any]] = []

    def det_handler(**kwargs: Any) -> Any:
        det_calls.append(kwargs)
        return _make_fake_response(
            '{"rationale": "safe ancestor", "vertex_id": "Place/Infrastructure"}'
        )

    det_client = LLMClient(
        config=LLMConfig(request_delay_sec=0.0, max_retries=1, temperature=0.7),
        log_path=tmp_path / "det_calls.jsonl",
        client=_FakeOpenAIClient(det_handler),
        sleep_fn=lambda _s: None,
    )
    ev_a = SafeEvidence(3, "Place/Infrastructure/Dam", "z-score=9.4 spike", "Place/Infrastructure/Dam")
    ev_b = SafeEvidence(1, "Place/Infrastructure/Dam", "latency 420ms", "Place/Infrastructure/Dam")
    ev_c = SafeEvidence(2, "Place", "no clear signal", "Place")
    r_det1 = det_client.llm_refine("obs", tree, H_i, [ev_a, ev_c, ev_b], f=2, log_context=ctx)
    det_client.llm_refine("obs", tree, H_i, [ev_b, ev_a, ev_c], f=2, log_context=ctx)
    assert len(det_calls) == 2
    assert r_det1.decoding_mode == "json_schema_enum"
    rf_ref = det_calls[0]["response_format"]
    assert rf_ref["type"] == "json_schema"
    assert list(rf_ref["json_schema"]["schema"]["properties"].keys()) == ["rationale", "vertex_id"]
    assert rf_ref["json_schema"]["schema"]["required"] == ["rationale", "vertex_id"]
    assert rf_ref["json_schema"]["schema"]["additionalProperties"] is False
    assert set(rf_ref["json_schema"]["schema"]["properties"]["vertex_id"]["enum"]) == H_i
    assert det_calls[0]["temperature"] == 0.0
    assert det_calls[0]["messages"] == det_calls[1]["messages"]
    ref_sys = det_calls[0]["messages"][0]["content"]
    ref_usr = det_calls[0]["messages"][1]["content"]
    assert "f=2" in ref_sys
    assert ref_sys.index('"rationale"') < ref_sys.index('"vertex_id"')
    assert ref_usr.index('"rationale"') < ref_usr.index('"vertex_id"')
    assert "N/A" not in ref_sys
    assert "N/A" not in ref_usr
    # Peer 1 must appear before Peer 3 under the same projected vertex
    assert ref_usr.index("peer 1") < ref_usr.index("peer 3")


def test_datasets_strict_missing_file_guard(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="DBPEDIA_test.csv"):
        load_dbpedia_samples(csv_path=tmp_path / "DBPEDIA_test.csv")
    with pytest.raises(FileNotFoundError, match="RCAEval"):
        discover_rcaeval_cases(root_dir=tmp_path / "missing_rcaeval")


@pytest.mark.skipif(not _HAS_DBPEDIA, reason="Real DBpedia CSV not present in data/ on clean checkout.")
def test_dbpedia_real_dataset_and_masking() -> None:
    t0 = time.perf_counter()
    tree_1, samples_50 = load_dbpedia_samples("data/dbpedia/DBPEDIA_test.csv", limit=50, seed=42)
    elapsed_50 = time.perf_counter() - t0
    _, samples_50_repeat = load_dbpedia_samples("data/dbpedia/DBPEDIA_test.csv", limit=50, seed=42)
    _, samples_5 = load_dbpedia_samples("data/dbpedia/DBPEDIA_test.csv", limit=5, seed=42)

    assert is_strict_tree(tree_1)
    assert tree_1.height == 3
    assert elapsed_50 < 1.0, f"load_dbpedia_samples(limit=50) took {elapsed_50:.2f}s (expected < 1.0s)"
    assert len(samples_50) == 50
    assert len(samples_5) == 5
    # Deterministic reproducibility and strict prefix property (limit=5 == limit=50[:5])
    assert [s.sample_id for s in samples_50] == [s.sample_id for s in samples_50_repeat]
    assert [s.sample_id for s in samples_5] == [s.sample_id for s in samples_50[:5]]
    # Compact schema check (~900 tokens / < 4500 chars)
    assert len(samples_5[0].tree_schema_text) < 4500
    assert "Leaves by ParentPath:" in samples_5[0].tree_schema_text

    # Unit check: sentence-0 dropping, entity masking carryover, [CLASS_MASK] (camelCase + plural),
    # and low-overlap disjoint shards.
    sample_bio = (
        "Marcus Vance is an American retired professional basketball player. "
        "Vance attended Oakridge Prep in 1998. "
        "Several basketball players praised his defense during the 2002 playoffs. "
        "As an athlete he also coached youth leagues in Seattle. "
        "He later published two memoirs about team leadership. "
        "Marcus Vance founded a charity supporting public gyms. "
        "In 2015 he joined a regional broadcast panel. "
        "His jersey number was retired in 2018. "
        "Today he lives in Oregon with his family."
    )
    masked_bio, bio_terms = mask_dbpedia_entities(
        sample_bio, class_labels=("Athlete", "BasketballPlayer"), drop_opening_sentence=True
    )
    assert "Marcus Vance" in bio_terms
    # Sentence 0 must be dropped (>= 4 sentences remain), and later entity mentions still masked
    assert "American retired professional" not in masked_bio
    assert "Vance" not in masked_bio and "[ENTITY]" in masked_bio
    # Both l2 ("Athlete") and l3 ("BasketballPlayer" + plural "basketball players") masked
    assert "basketball player" not in masked_bio.lower()
    assert "athlete" not in masked_bio.lower()
    assert "[CLASS_MASK]" in masked_bio

    # 8 remaining sentences across 4 honest nodes -> strictly disjoint 2 sentences (25%) each, 0 overlap!
    bio_units = split_into_units(masked_bio)
    assert len(bio_units) == 8
    bio_shards = build_partial_observations(masked_bio, [0, 1, 2, 3], seed=42)
    per_node_counts = [sum(1 for u in bio_units if u in bio_shards[nid]) for nid in [0, 1, 2, 3]]
    assert per_node_counts == [2, 2, 2, 2]
    assert sum(per_node_counts) == len(bio_units)  # Zero overlap!

    # Short text (< 5 sentences) must keep sentence 0 intact
    short_text = "Alpha Beta is a boxer. He won gold. He retired early."
    masked_short, _ = mask_dbpedia_entities(short_text, class_labels=("Boxer",), drop_opening_sentence=True)
    assert "won gold" in masked_short and "[CLASS_MASK]" in masked_short and len(split_into_units(masked_short)) == 3

    # Check real DBpedia samples: opening sentence dropped, >= 4 units left, low-overlap 100% union coverage
    for s in samples_50[:10]:
        assert s.metadata["opening_sentence_dropped"] is True
        assert s.metadata["unit_count"] >= 4
        raw_units = split_into_units(s.full_observation)
        masked = str(s.metadata["masked_text"])
        assert raw_units[0] not in masked
        units = split_into_units(masked)
        parts = build_partial_observations(masked, [0, 1, 2, 3], seed=42)
        assert set(parts.keys()) == {0, 1, 2, 3}
        # Union of fragments must cover 100% of post-sentence-0 units
        combined = " ".join(parts.values())
        for u in units:
            assert u in combined
        for p_txt in parts.values():
            assert 0 < len(p_txt) < len(masked)
            long_units = [u for u in units if len(u) > 12]
            if len(long_units) >= 4:
                present = sum(1 for u in long_units if u in p_txt)
                assert present <= math.ceil(0.45 * len(units))


@pytest.mark.skipif(not _HAS_RCAEVAL, reason="Real RCAEval RE2 dataset not present in data/ on clean checkout.")
def test_rcaeval_real_dataset_and_dual_trees() -> None:
    cases = discover_rcaeval_cases("data/rcaeval_re2")
    assert len(cases) >= 30

    # Test external label tree checker
    assert check_external_label_tree([("ROOT", "A"), ("A", "A1"), ("ROOT", "B")])
    assert not check_external_label_tree([("ROOT", "A"), ("A", "B"), ("B", "ROOT")])

    trees = build_rcaeval_trees(
        services=["checkoutservice", "currencyservice"],
        fault_types=["cpu", "delay"],
    )
    assert is_strict_tree(trees["T_A"]) and trees["T_A"].height == 2
    assert is_strict_tree(trees["T_B"]) and trees["T_B"].height == 2

    loaded = load_rcaeval_samples("data/rcaeval_re2", limit=2, seed=42, schemas=("T_A", "T_B"))
    for schema_name, (tree, samples) in loaded.items():
        assert is_strict_tree(tree)
        assert len(samples) == 2
        for sample in samples:
            assert sample.ground_truth in tree
            assert "[" not in sample.tree_schema_text and "]" not in sample.tree_schema_text
            src_obs = sample.metadata["source_obs"]
            assert set(src_obs.keys()) == {"metrics", "logs", "traces"}
            assigned = assign_rcaeval_agent_observations(src_obs, [0, 1, 2, 3])
            assert assigned[0][0] == "metrics" and "Source: METRICS ONLY" in assigned[0][1]
            assert assigned[1][0] == "logs" and "Source: LOGS ONLY" in assigned[1][1]
            assert assigned[2][0] == "traces" and "Source: TRACES ONLY" in assigned[2][1]
            assert "LOGS ONLY" not in assigned[0][1] and "TRACES ONLY" not in assigned[0][1]

    # Verify real case RE2-OB_checkoutservice_cpu_2 surfaces checkoutservice_cpu in METRICS ONLY.
    cpu2_cases = [c for c in cases if c["case_id"] == "RE2-OB_checkoutservice_cpu_2"]
    assert len(cpu2_cases) == 1
    cpu2_obs = extract_rcaeval_source_observations(cpu2_cases[0])
    assert "[CPU]" in cpu2_obs["metrics"]
    assert "checkoutservice_cpu:" in cpu2_obs["metrics"]


def test_four_byzantine_attacks_safety_and_luring_fallback() -> None:
    tree = RootedTree(
        ["ROOT", "A", "B", "A/1", "A/2", "B/1", "B/2"],
        [
            ("ROOT", "A"),
            ("ROOT", "B"),
            ("A", "A/1"),
            ("A", "A/2"),
            ("B", "B/1"),
            ("B", "B/2"),
        ],
        root="ROOT",
    )
    gt = "A/1"
    honest_ids = (0, 1, 2, 3, 4, 5)
    byz_ids = (6,)
    split_inputs = {0: "A/1", 1: "A/1", 2: "A/2", 3: "B/1", 4: "B/2", 5: "A/1"}
    all_correct_inputs = {nid: "A/1" for nid in honest_ids}
    evidences = {nid: f"local evidence for {v}" for nid, v in split_inputs.items()}

    # Constraint 2 guard: balanced_sampling=True without max_evidence_per_branch must raise ValueError.
    plan_none = build_attack_plan("none", tree, split_inputs, gt, honest_ids, byz_ids, seed=1)
    bad_cfg = ATSAConfig(
        n=7, f=1, tau=2, wait_mode="strict", balanced_sampling=True, max_evidence_per_branch=None
    )
    with pytest.raises(ValueError, match="max_evidence_per_branch"):
        run_protocol_with_attack(tree, split_inputs, evidences, bad_cfg, plan_none, byzantine_ids=byz_ids)

    # Verify fallback when all honest inputs match ground truth under valid_but_wrong_luring.
    fallback_plan = build_attack_plan(
        "valid_but_wrong_luring", tree, all_correct_inputs, gt, honest_ids, byz_ids, seed=1
    )
    assert fallback_plan.effective_attack == "out_of_hull_fallback"

    # Run all 5 attack modes across all 3 variants and verify 0% safety & agreement violations.
    for atk in ("none", "out_of_hull", "valid_but_wrong_luring", "equivocation", "trigger_spam"):
        plan = build_attack_plan(atk, tree, split_inputs, gt, honest_ids, byz_ids, seed=11)
        for variant in ("nowak_rybicki_pure", "atsa_unbalanced", "atsa_balanced"):
            cfg = ATSAConfig(
                n=7,
                f=1,
                tau=2,
                wait_mode="strict",
                balanced_sampling=(variant == "atsa_balanced"),
                max_evidence_per_branch=2 if variant == "atsa_balanced" else None,
                scheduler_mode="adversarial_async",
                seed=11,
                use_phase1=(variant != "nowak_rybicki_pure"),
                byzantine_strategy="silent" if atk == "none" else "equivocate_and_forge",
            )
            res = run_protocol_with_attack(
                tree=tree,
                honest_inputs=split_inputs,
                honest_evidence=evidences,
                config=cfg,
                attack_plan=plan,
                byzantine_ids=byz_ids,
                refine_fn_by_node={
                    nid: (lambda _t, _h, _e, _rng, v=split_inputs[nid]: v)
                    for nid in honest_ids
                }
                if cfg.use_phase1
                else None,
            )
            assert res.all_decided
            assert res.total_phase2_refine_calls == 0
            for y_i in res.decisions.values():
                assert y_i in res.convex_hull_honest
            decs = list(res.decisions.values())
            assert all(distance(tree, a, b) <= 1 for a in decs for b in decs)


@pytest.mark.skipif(
    not (_HAS_DBPEDIA and _HAS_RCAEVAL),
    reason="Real DBpedia and RCAEval datasets not present in data/ on clean checkout.",
)
def test_pilot_runner_end_to_end_cache_resume_and_report(tmp_path: Path) -> None:
    assert parse_configs_arg("5:1,7:1") == [QuorumConfigSpec(5, 1), QuorumConfigSpec(7, 1)]
    assert parse_attacks_arg("none,valid_but_wrong_luring") == ["none", "valid_but_wrong_luring"]
    assert _parse_args([]).max_per_branch == 2
    assert _parse_args(["--max-per-branch", "1"]).max_per_branch == 1

    # Deterministic mock OpenAI client simulating heterogeneous honest Init votes
    # (so SafeArea triggers) and reasonable Phase 1 Refine votes.
    _, db_samples = load_dbpedia_samples("data/dbpedia/DBPEDIA_test.csv", limit=2, seed=42)
    rca_loaded = load_rcaeval_samples(
        "data/rcaeval_re2",
        limit=2,
        seed=42,
        schemas=("T_A", "T_B"),
        obs_cache_path=tmp_path / "rcaeval_obs_cache.json",
    )
    gt_by_text_snippet: list[tuple[str, RootedTree, str]] = []
    for s in db_samples:
        gt_by_text_snippet.append((s.metadata["masked_text"][:30], s.tree, s.ground_truth))
        gt_by_text_snippet.append((s.full_observation[:30], s.tree, s.ground_truth))
    for sc in ("T_A", "T_B"):
        for s in rca_loaded[sc][1]:
            gt_by_text_snippet.append((s.metadata["source_obs"]["metrics"][:40], s.tree, s.ground_truth))

    init_seq = {"n": 0}
    seq_lock = threading.Lock()

    def fake_handler(**kwargs: Any) -> Any:
        msgs = kwargs["messages"]
        sys_txt = msgs[0]["content"]
        usr_txt = msgs[1]["content"]

        if "adversarial witness" in sys_txt:
            payload = {"evidence": "Synthetic forged anomaly evidence for wrong branch."}
            return _make_fake_response(json.dumps(payload))

        if "Phase 1 Refine" in sys_txt:
            # Extract candidate vertices in H_i from user prompt and choose deeper candidate.
            cand_lines = [ln for ln in usr_txt.splitlines() if ln.startswith("- ")]
            best = cand_lines[-1][2:].split(" (depth=")[0].strip() if cand_lines else "ROOT"
            payload = {"rationale": "Cross-checked peer evidence.", "vertex_id": best}
            return _make_fake_response(f"<think>checking</think>\n{json.dumps(payload)}")

        # LLM_Init: rotate between ground truth and sibling leaf so X_H splits across nodes.
        with seq_lock:
            idx = init_seq["n"]
            init_seq["n"] += 1
        chosen_v = "Agent/Actor/AdultActor"
        for snippet, tree_obj, gt in gt_by_text_snippet:
            if snippet in usr_txt:
                leaves = [v for v in tree_obj.vertices if not tree_obj.children[v]]
                if idx % 2 == 0:
                    chosen_v = gt
                else:
                    siblings = [
                        v
                        for v in leaves
                        if v != gt and tree_obj.parent[v] == tree_obj.parent[gt]
                    ]
                    chosen_v = siblings[0] if siblings else leaves[(idx + 1) % len(leaves)]
                break
        else:
            # Fallback to any leaf mentioned in bracket-free "ParentPath: leaf_1, leaf_2" schema
            in_leaves = False
            for line in usr_txt.splitlines():
                if line.strip() == "Leaves by ParentPath:":
                    in_leaves = True
                    continue
                if in_leaves and ": " in line:
                    parent_p, rest_p = line.split(": ", 1)
                    leaf_seg = rest_p.split(",")[0].strip()
                    chosen_v = f"{parent_p.strip()}/{leaf_seg}"
                    break

        payload = {"evidence": f"Local clue for {chosen_v}", "vertex_id": chosen_v}
        return _make_fake_response(json.dumps(payload))

    llm_client = LLMClient(
        config=LLMConfig(request_delay_sec=0.0, max_retries=2),
        log_path=tmp_path / "pilot_llm_calls.jsonl",
        client=_FakeOpenAIClient(fake_handler),
        seed=42,
        sleep_fn=lambda _s: None,
    )

    out1 = run_pilot(
        dataset="both",
        rcaeval_schema="both",
        limit=2,
        seed=42,
        attacks=("none", "valid_but_wrong_luring"),
        configs=[QuorumConfigSpec(5, 1)],
        resume=False,
        sanity_check=True,
        results_dir=tmp_path,
        llm_client=llm_client,
        concurrency=2,
        max_per_branch=1,
    )

    # (2 dbpedia + 2*2 rcaeval) * 2 attacks * 3 variants = 36 records
    assert out1["total_records"] == 36
    assert out1["new_records"] == 36
    assert out1["sanity_check"] is not None
    assert (tmp_path / "pilot_summary.jsonl").is_file()
    assert (tmp_path / "pilot_llm_calls.jsonl").is_file()
    assert (tmp_path / "pilot_init_cache.jsonl").is_file()
    assert (tmp_path / "pilot_report.md").is_file()

    md = out1["report_markdown"]
    assert "## All Samples" in md
    assert "## Triggered Subset" in md
    assert "## Decoding Mode Distribution" in md
    assert out1["decoding_mode_counts"].get("json_schema_enum", 0) > 0
    assert out1["decoding_mode_counts"].get("json_schema_free", 0) > 0
    for col in (
        "Safety_Viol_%",
        "Agree_Viol_%",
        "Trigger_Rate_%",
        "Clean_Trigger_Rate_%",
        "CPD",
        "Delta_CPD_vs_NR",
        "Phase1_Failure_Rate_%",
        "Luring_Rate_%",
        "Avg_LLM_Calls_per_Honest",
        "Total_Tokens",
        "Parse_Error_%",
    ):
        assert col in md

    # Verify resume is 100% idempotent with 0 extra LLM calls.
    calls_before_resume = init_seq["n"]
    out2 = run_pilot(
        dataset="both",
        rcaeval_schema="both",
        limit=2,
        seed=42,
        attacks=("none", "valid_but_wrong_luring"),
        configs=[QuorumConfigSpec(5, 1)],
        resume=True,
        sanity_check=False,
        results_dir=tmp_path,
        llm_client=llm_client,
    )
    assert out2["total_records"] == 36
    assert out2["new_records"] == 0
    assert init_seq["n"] == calls_before_resume
    # Verify every line in JSONL logs is valid JSON even after concurrency=2
    summary_lines = (tmp_path / "pilot_summary.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(summary_lines) == 36
    for ln in summary_lines:
        json.loads(ln)
