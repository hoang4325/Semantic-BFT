"""Mục C tests (v1.6): Confirmatory filter invariance, missing-attack strict guard, mutations, manifest sync, and _build_tasks_for_suite."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import pytest

from scripts import generate_paper_artifacts as gpa
from scripts import run_full_benchmark as rfb
from scripts.generate_paper_artifacts import (
    DEFAULT_MANIFEST_PATH,
    PRIMARY_ATTACKS,
    PRIMARY_CONFIG_ID,
    PRIMARY_QUORUM_SPEC,
    PRIMARY_TAU_BY_DATASET,
    PRIMARY_WAIT_MODE,
    STAGE2_COMPARATOR_BASELINES,
    canonicalize_config_id,
    generate_all_artifacts,
    generate_table_main,
    load_primary_spec_from_manifest,
)
from scripts.run_full_benchmark import PRIMARY_MAIN_ATTACKS, QuorumSpec, _build_tasks_for_suite
from src.datasets import BenchmarkSample
from src.tree_ops import RootedTree


def _manifest_forbidden_sample_ids() -> set[str]:
    """Return the union of all frozen Holdout IDs and excluded Pilot IDs from preregistration_manifest.json."""
    manifest = json.loads(DEFAULT_MANIFEST_PATH.read_text(encoding="utf-8"))
    forbidden: set[str] = set(manifest.get("excluded_pilot_ids") or [])
    for ids in (manifest.get("holdout_sample_ids") or {}).values():
        forbidden.update(ids)
    return forbidden


def _build_synthetic_main_records(
    *,
    include_out_of_spec: bool = False,
    drop_attacks: Sequence[str] = (),
) -> list[dict[str, Any]]:
    """Build deterministic synthetic dev records (strictly disjoint from Holdout and Pilot IDs).

    In-spec records carry a moderate, non-saturated positive ATSA effect so any leaked out-of-spec
    rows (e.g. n7_f1 or out_of_hull) visibly perturb Stage 1 & Stage 2 p-values under mutation.
    """
    forbidden = _manifest_forbidden_sample_ids()
    dropped = set(drop_attacks)
    active_attacks = [a for a in PRIMARY_ATTACKS if a not in dropped]

    # 12 clusters with non-constant positive deltas (mean ~ +0.118, moderate non-saturated p ~ 0.005-0.02)
    cluster_deltas = [0.22, 0.16, 0.12, 0.08, 0.04, 0.25, -0.04, 0.10, 0.15, 0.06, 0.18, -0.02]
    all_variants = (
        "nowak_rybicki_pure",
        "atsa_unbalanced",
        *STAGE2_COMPARATOR_BASELINES,
        "atsa_balanced",
        "atsa_no_projection",
    )

    rows: list[dict[str, Any]] = []
    for ds, schema, tau in (("rcaeval", "T_B", 2), ("dbpedia", "dbpedia_3level", 3)):
        for idx, delta in enumerate(cluster_deltas):
            sid = f"dev_v16_synth_{ds}_{idx}"
            assert sid not in forbidden
            for atk in active_attacks:
                base_nr = 0.50
                var_cpds = {
                    "nowak_rybicki_pure": base_nr,
                    "atsa_unbalanced": base_nr + delta,
                    "atsa_no_peer_evidence": base_nr + 0.35 * delta,
                    "mad_then_phase2": base_nr + 0.30 * delta,
                    "sync_mad": base_nr + 0.25 * delta,
                    "embedding_filter_krum_tm": base_nr + 0.20 * delta,
                    "atsa_balanced": base_nr + 0.90 * delta,
                    "atsa_no_projection": base_nr + 0.85 * delta,
                }
                for var in all_variants:
                    rows.append(
                        {
                            "suite": "main",
                            "dataset": ds,
                            "schema_name": schema,
                            "sample_id": sid,
                            "config_id": "n5_f1",
                            "wait_mode": "strict",
                            "tau": tau,
                            "attack": atk,
                            "variant": var,
                            "seed": 42,
                            "model_tag": "model_dev_A",
                            "response_models": ["model_dev_A"],
                            "cpd": var_cpds[var],
                            "structural_triggered": True,
                            "triggered": var.startswith("atsa_"),
                            "honest_count": 4,
                            "honest_llm_calls": 8 if var.startswith("atsa_") else 4,
                            "total_tokens": 100,
                            "safety_viol": False,
                            "agree_viol": False,
                            "noise_level": 0.0,
                        }
                    )

        if include_out_of_spec:
            # 1) Out-of-spec quorum config 7:1 (n7_f1) inside suite=="main" with strong negative delta
            for idx in range(len(cluster_deltas)):
                sid = f"dev_v16_synth_{ds}_{idx}"
                assert sid not in forbidden
                for var in all_variants:
                    cpd_bad = 0.05 if var == "atsa_unbalanced" else 0.95
                    rows.append(
                        {
                            "suite": "main",
                            "dataset": ds,
                            "schema_name": schema,
                            "sample_id": sid,
                            "config_id": "n7_f1",
                            "wait_mode": "strict",
                            "tau": tau,
                            "attack": "crash_silent",
                            "variant": var,
                            "seed": 42,
                            "model_tag": "model_dev_A",
                            "response_models": ["model_dev_A"],
                            "cpd": cpd_bad,
                            "structural_triggered": True,
                            "triggered": var.startswith("atsa_"),
                            "honest_count": 6,
                            "honest_llm_calls": 12 if var.startswith("atsa_") else 6,
                            "total_tokens": 120,
                            "safety_viol": False,
                            "agree_viol": False,
                            "noise_level": 0.0,
                        }
                    )
            # 2) Out-of-spec attack out_of_hull inside suite=="main" (at 5:1) with strong negative delta
            for idx in range(len(cluster_deltas)):
                sid = f"dev_v16_synth_{ds}_{idx}"
                assert sid not in forbidden
                for var in all_variants:
                    cpd_bad = 0.05 if var == "atsa_unbalanced" else 0.95
                    rows.append(
                        {
                            "suite": "main",
                            "dataset": ds,
                            "schema_name": schema,
                            "sample_id": sid,
                            "config_id": "n5_f1",
                            "wait_mode": "strict",
                            "tau": tau,
                            "attack": "out_of_hull",
                            "variant": var,
                            "seed": 42,
                            "model_tag": "model_dev_A",
                            "response_models": ["model_dev_A"],
                            "cpd": cpd_bad,
                            "structural_triggered": True,
                            "triggered": var.startswith("atsa_"),
                            "honest_count": 4,
                            "honest_llm_calls": 8 if var.startswith("atsa_") else 4,
                            "total_tokens": 100,
                            "safety_viol": False,
                            "agree_viol": False,
                            "noise_level": 0.0,
                        }
                    )

    return rows


def _assert_out_of_spec_main_invariant(tmp_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Shared Mục C (a) assertion helper reused by mutation test (c)."""
    clean_rows = _build_synthetic_main_records(include_out_of_spec=False)
    polluted_rows = _build_synthetic_main_records(include_out_of_spec=True)

    clean_dir = tmp_path / "clean_out"
    polluted_dir = tmp_path / "polluted_out"
    clean_dir.mkdir(parents=True, exist_ok=True)
    polluted_dir.mkdir(parents=True, exist_ok=True)

    clean_sig = generate_table_main(
        clean_rows,
        clean_dir / "table_main.tex",
        confirmatory_models=["model_dev_A"],
        strict_family=True,
    )
    polluted_sig = generate_table_main(
        polluted_rows,
        polluted_dir / "table_main.tex",
        confirmatory_models=["model_dev_A"],
        strict_family=False,
    )

    assert polluted_sig["raw_p_values"] == clean_sig["raw_p_values"]
    assert (
        polluted_sig["hierarchical_gatekeeping_p_values"]
        == clean_sig["hierarchical_gatekeeping_p_values"]
    )
    assert polluted_sig["stage1_gate_passed_by_dataset"] == clean_sig["stage1_gate_passed_by_dataset"]
    assert polluted_sig["per_dataset_variant"] == clean_sig["per_dataset_variant"]
    return clean_sig, polluted_sig


def test_v16_a_out_of_spec_7_1_and_out_of_hull_in_main_do_not_change_confirmatory_p_values(
    tmp_path: Path,
) -> None:
    """Mục C (a): Extra 7:1 and out_of_hull records in suite=='main' leave confirmatory p-values identical."""
    clean_sig, polluted_sig = _assert_out_of_spec_main_invariant(tmp_path)

    # Confirm the clean in-spec data genuinely rejected Stage 1 (non-trivial, non-saturated signal)
    assert clean_sig["stage1_gate_passed_by_dataset"] == {"dbpedia": True, "rcaeval": True}
    assert 0.0 <= clean_sig["raw_p_values"]["rcaeval/atsa_unbalanced/all"] < 0.025

    # Confirm out-of-spec records were explicitly isolated as exploratory and NOT leaked into confirmatory
    expl = polluted_sig["exploratory_out_of_spec_main"]
    assert expl["excluded_from_confirmatory_family"] is True
    assert "exploratory" in expl["role"]
    assert expl["count"] > 0
    assert expl["table_path"] == "table_exploratory_out_of_spec_main.tex"
    expl_tex = (tmp_path / "polluted_out" / "table_exploratory_out_of_spec_main.tex").read_text(
        encoding="utf-8"
    )
    assert "Exploratory" in expl_tex
    assert "n7\\_f1" in expl_tex and "Out-of-Hull" in expl_tex

    # Confirm strict mode rejects out-of-spec records inside suite=="main"
    polluted_rows = _build_synthetic_main_records(include_out_of_spec=True)
    with pytest.raises(ValueError, match="out-of-spec"):
        generate_table_main(
            polluted_rows,
            tmp_path / "strict_oos" / "table_main.tex",
            confirmatory_models=["model_dev_A"],
            strict_family=True,
        )


def test_v16_b_missing_trigger_spam_raises_in_strict_mode(tmp_path: Path) -> None:
    """Mục C (b): Missing a registered attack (trigger_spam) raises ValueError in strict mode."""
    no_spam_rows = _build_synthetic_main_records(
        include_out_of_spec=False,
        drop_attacks=("trigger_spam",),
    )
    with pytest.raises(ValueError, match="trigger_spam"):
        generate_table_main(
            no_spam_rows,
            tmp_path / "missing_spam_direct" / "table_main.tex",
            confirmatory_models=["model_dev_A"],
            strict_family=True,
        )

    # Also verify end-to-end via generate_all_artifacts(..., strict_family=True)
    res_dir = tmp_path / "missing_spam_res"
    res_dir.mkdir()
    (res_dir / "full_summary.jsonl").write_text(
        "\n".join(json.dumps(r) for r in no_spam_rows) + "\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="trigger_spam"):
        generate_all_artifacts(
            results_dirs=[res_dir],
            out_dir=tmp_path / "missing_spam_out",
            confirmatory_models=["model_dev_A"],
            strict_family=True,
        )

    # Non-strict mode still surfaces missing trigger_spam transparently in metadata
    non_strict = generate_all_artifacts(
        results_dirs=[res_dir],
        out_dir=tmp_path / "missing_spam_nonstrict",
        confirmatory_models=["model_dev_A"],
        strict_family=False,
    )
    miss_map = non_strict["significance"]["primary_confirmatory_spec_enforced"][
        "missing_primary_attacks_by_dataset"
    ]
    assert miss_map == {"dbpedia": ["trigger_spam"], "rcaeval": ["trigger_spam"]}


def _make_mutated_filter(*, drop_config_filter: bool = False, drop_attack_filter: bool = False):
    """Build a mutated filter_confirmatory_main_records missing either the config or attack predicate."""

    def _mutated(
        records: Sequence[Mapping[str, Any]],
        *,
        primary_config_id: str = PRIMARY_CONFIG_ID,
        primary_attacks: Sequence[str] = PRIMARY_ATTACKS,
        primary_wait_mode: str = PRIMARY_WAIT_MODE,
        primary_tau_by_dataset: Mapping[str, int] = PRIMARY_TAU_BY_DATASET,
        strict: bool = False,
    ) -> dict[str, Any]:
        del primary_tau_by_dataset
        target_cfg = canonicalize_config_id(primary_config_id)
        target_attacks = tuple(gpa._normalize_attack_name(a) for a in primary_attacks)
        target_attack_set = set(target_attacks)
        target_wait = str(primary_wait_mode).strip()

        conf: list[dict[str, Any]] = []
        oos: list[dict[str, Any]] = []
        breakdown: Counter[str] = Counter()
        for rec in records:
            if str(rec.get("suite", "")).strip() != "main":
                continue
            cfg = canonicalize_config_id(str(rec.get("config_id", "")))
            atk = gpa._normalize_attack_name(str(rec.get("attack", "")))
            wm = str(rec.get("wait_mode", "")).strip()
            nl = float(rec.get("noise_level", 0.0))

            bad_cfg = (not drop_config_filter) and (cfg != target_cfg)
            bad_atk = (not drop_attack_filter) and (atk not in target_attack_set)
            bad_wm = wm != target_wait
            bad_nl = abs(nl) > 1e-12
            if bad_cfg or bad_atk or bad_wm or bad_nl:
                oos.append(dict(rec))
                breakdown[f"{cfg}|{atk}|{wm}"] += 1
            else:
                conf.append(dict(rec))

        if strict and oos:
            raise ValueError(f"out-of-spec: {dict(breakdown)}")
        return {
            "confirmatory_records": conf,
            "out_of_spec_main_records": oos,
            "out_of_spec_breakdown": dict(breakdown),
            "present_attacks_by_dataset": {},
            "missing_attacks_by_dataset": {},
            "tau_mismatches": 0,
        }

    return _mutated


def test_v16_c_mutation_drop_config_or_attack_filter_fails_test_a(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mục C (c) Mutation test: removing EITHER the config filter OR the attack filter MUST fail test (a)."""
    # Mutation 1: drop config_id filter -> n7_f1 leaks into confirmatory family -> test (a) MUST FAIL
    monkeypatch.setattr(
        gpa,
        "filter_confirmatory_main_records",
        _make_mutated_filter(drop_config_filter=True, drop_attack_filter=False),
    )
    with pytest.raises(AssertionError):
        _assert_out_of_spec_main_invariant(tmp_path / "mut_drop_config")

    # Mutation 2: drop attack filter -> out_of_hull leaks into confirmatory family -> test (a) MUST FAIL
    monkeypatch.setattr(
        gpa,
        "filter_confirmatory_main_records",
        _make_mutated_filter(drop_config_filter=False, drop_attack_filter=True),
    )
    with pytest.raises(AssertionError):
        _assert_out_of_spec_main_invariant(tmp_path / "mut_drop_attack")


def test_v16_d_primary_constants_match_preregistration_manifest(tmp_path: Path) -> None:
    """Mục C (d): PRIMARY_CONFIG_ID, PRIMARY_ATTACKS, wait_mode, and tau match preregistration_manifest.json."""
    manifest = json.loads(DEFAULT_MANIFEST_PATH.read_text(encoding="utf-8"))
    pp = manifest["protocol_parameters"]
    pes = manifest["primary_endpoint_spec"]

    assert PRIMARY_QUORUM_SPEC == pp["primary_quorum_config"] == pes["quorum_config"] == "5:1"
    assert PRIMARY_CONFIG_ID == canonicalize_config_id(pes["quorum_config"]) == QuorumSpec(5, 1).config_id == "n5_f1"
    assert list(PRIMARY_ATTACKS) == pp["attacks"] == pes["attacks"] == [
        "crash_silent",
        "silent_adversarial_slice",
        "static_whitebox_luring",
        "trigger_spam",
    ]
    assert PRIMARY_ATTACKS == PRIMARY_MAIN_ATTACKS
    assert PRIMARY_WAIT_MODE == pp["wait_mode"] == pes["wait_mode"] == "strict"
    assert PRIMARY_TAU_BY_DATASET == pp["tau_by_dataset"] == pes["tau_by_dataset"] == {
        "rcaeval": 2,
        "dbpedia": 3,
    }

    # Verify manifest cross-checker raises if protocol_parameters and primary_endpoint_spec disagree
    drifted = json.loads(DEFAULT_MANIFEST_PATH.read_text(encoding="utf-8"))
    drifted["primary_endpoint_spec"]["quorum_config"] = "7:1"
    bad_path = tmp_path / "drifted_manifest.json"
    bad_path.write_text(json.dumps(drifted), encoding="utf-8")
    with pytest.raises(ValueError, match="Manifest mismatch"):
        load_primary_spec_from_manifest(bad_path)


def test_v16_e_build_tasks_main_generates_exact_preregistered_config_attack_set_with_dev_ids(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mục C (e): _build_tasks_for_suite('main') emits ONLY (5:1, 4 preregistered attacks, strict) on dev IDs."""
    manifest = json.loads(DEFAULT_MANIFEST_PATH.read_text(encoding="utf-8"))
    forbidden = _manifest_forbidden_sample_ids()

    # Build tiny synthetic dev trees (depth 2 for rcaeval, depth 3 for dbpedia) with dev-only IDs
    rca_edges = [
        ("ROOT", "checkoutservice"),
        ("checkoutservice", "checkoutservice/cpu"),
        ("checkoutservice", "checkoutservice/delay"),
        ("ROOT", "emailservice"),
        ("emailservice", "emailservice/delay"),
    ]
    rca_vertices = list(dict.fromkeys([u for u, _ in rca_edges] + [v for _, v in rca_edges]))
    rca_tree = RootedTree(rca_vertices, rca_edges, "ROOT")

    db_edges = [
        ("ROOT", "Agent"),
        ("Agent", "Agent/Athlete"),
        ("Agent/Athlete", "Agent/Athlete/Swimmer"),
        ("ROOT", "Place"),
        ("Place", "Place/Building"),
        ("Place/Building", "Place/Building/Tower"),
    ]
    db_vertices = list(dict.fromkeys([u for u, _ in db_edges] + [v for _, v in db_edges]))
    db_tree = RootedTree(db_vertices, db_edges, "ROOT")
    assert rca_tree.height == 2
    assert db_tree.height == 3

    dev_samples = [
        BenchmarkSample(
            sample_id="dev_only_rca_tb_001",
            dataset="rcaeval",
            schema_name="T_B",
            tree=rca_tree,
            tree_schema_text="dev_rca_tb",
            ground_truth="checkoutservice/cpu",
            full_observation="dev obs rca tb",
            metadata={"source": "dev_unit_test"},
        ),
        BenchmarkSample(
            sample_id="dev_only_rca_ta_001",
            dataset="rcaeval",
            schema_name="T_A",
            tree=rca_tree,
            tree_schema_text="dev_rca_ta",
            ground_truth="checkoutservice/cpu",
            full_observation="dev obs rca ta",
            metadata={"source": "dev_unit_test"},
        ),
        BenchmarkSample(
            sample_id="dev_only_dbpedia_001",
            dataset="dbpedia",
            schema_name="dbpedia_3level",
            tree=db_tree,
            tree_schema_text="dev_db",
            ground_truth="Agent/Athlete/Swimmer",
            full_observation="dev obs dbpedia",
            metadata={"source": "dev_unit_test"},
        ),
    ]
    assert ({s.sample_id for s in dev_samples} & forbidden) == set()

    recorded_limits: list[tuple[int, int]] = []

    def _fake_load_samples(
        dataset: str,
        rcaeval_schema: str,
        dbpedia_limit: int,
        rcaeval_limit: int,
        sample_seed: int,
        dbpedia_path: str | Path,
        rcaeval_dir: str | Path,
        obs_cache_path: Path,
        exclude_sample_ids: set[str],
    ) -> list[BenchmarkSample]:
        del rcaeval_schema, sample_seed, dbpedia_path, rcaeval_dir, obs_cache_path, exclude_sample_ids
        recorded_limits.append((dbpedia_limit, rcaeval_limit))
        if dataset == "both":
            return list(dev_samples)
        return [s for s in dev_samples if s.dataset == dataset]

    monkeypatch.setattr(rfb, "_load_samples_for_suite", _fake_load_samples)

    main_tasks = _build_tasks_for_suite(
        suite="main",
        dataset="both",
        rcaeval_schema="both",
        limit_override=None,
        configs_override=None,
        attacks_override=None,
        seeds=[42],
        sample_seed=42,
        max_per_branch=1,
        dbpedia_path="unused",
        rcaeval_dir="unused",
        obs_cache_path=tmp_path / "obs_cache.json",
        exclude_sample_ids=forbidden,
    )

    # Default limits preserved: DBpedia 200, RCAEval 80
    assert recorded_limits == [(200, 80)]
    # Exact (config_id, attack, wait_mode) Cartesian product: ONLY 5:1 x 4 preregistered attacks x strict
    observed_triples = {(t.qcfg.config_id, t.attack, t.wait_mode) for t in main_tasks}
    expected_triples = {(PRIMARY_CONFIG_ID, a, PRIMARY_WAIT_MODE) for a in PRIMARY_ATTACKS}
    assert observed_triples == expected_triples
    assert len(main_tasks) == len(dev_samples) * len(PRIMARY_ATTACKS)
    assert all(abs(t.noise_level) < 1e-12 for t in main_tasks)
    assert all(t.tau == PRIMARY_TAU_BY_DATASET[t.sample.dataset] for t in main_tasks)
    # Every variant registered in manifest protocol_parameters.variants is emitted across main tasks
    variants_union = {v for t in main_tasks for (v, _mpb) in t.variants}
    assert variants_union == set(manifest["protocol_parameters"]["variants"])

    # Confirm out_of_hull, valid_but_wrong_luring, and 7:1 remain covered by non-main suites
    attacks_tasks = _build_tasks_for_suite(
        suite="attacks",
        dataset="both",
        rcaeval_schema="both",
        limit_override=1,
        configs_override=None,
        attacks_override=None,
        seeds=[42],
        sample_seed=42,
        max_per_branch=1,
        dbpedia_path="unused",
        rcaeval_dir="unused",
        obs_cache_path=tmp_path / "obs_cache.json",
        exclude_sample_ids=forbidden,
    )
    pareto_tasks = _build_tasks_for_suite(
        suite="pareto",
        dataset="both",
        rcaeval_schema="both",
        limit_override=1,
        configs_override=None,
        attacks_override=None,
        seeds=[42],
        sample_seed=42,
        max_per_branch=1,
        dbpedia_path="unused",
        rcaeval_dir="unused",
        obs_cache_path=tmp_path / "obs_cache.json",
        exclude_sample_ids=forbidden,
    )
    slack_tasks = _build_tasks_for_suite(
        suite="slack",
        dataset="both",
        rcaeval_schema="both",
        limit_override=1,
        configs_override=None,
        attacks_override=None,
        seeds=[42],
        sample_seed=42,
        max_per_branch=1,
        dbpedia_path="unused",
        rcaeval_dir="unused",
        obs_cache_path=tmp_path / "obs_cache.json",
        exclude_sample_ids=forbidden,
    )
    assert {"out_of_hull", "valid_but_wrong_luring"}.issubset({t.attack for t in attacks_tasks})
    assert "n7_f1" in {t.qcfg.config_id for t in pareto_tasks}
    assert "n7_f1" in {t.qcfg.config_id for t in slack_tasks}

    # Mục D default alignment checks against manifest protocol_parameters & temperature
    cli_defaults = rfb._parse_args([])
    assert cli_defaults.max_per_branch == manifest["protocol_parameters"]["max_per_branch_balanced"] == 1
    assert cli_defaults.sample_seed == manifest["sample_seed"] == 42
    assert cli_defaults.distributed_temperature == pytest.approx(manifest["temperature"]["distributed_honest"])
    assert cli_defaults.oracle_temperature == pytest.approx(manifest["temperature"]["centralized_oracle"])
