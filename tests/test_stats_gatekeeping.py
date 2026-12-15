"""Mục A tests: Fixed Stage 2 Holm family size (m2 = 9) regardless of missing keys, plus mutation test."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import pytest

from scripts.generate_paper_artifacts import (
    STAGE1_KEY_SUFFIX,
    STAGE2_FIXED_FAMILY_SIZE,
    STAGE2_FIXED_KEY_SUFFIXES,
    expected_stage1_keys,
    expected_stage2_keys_for_dataset,
    generate_all_artifacts,
    hierarchical_gatekeeping_adjust,
    holm_bonferroni_adjust,
)


def _full_two_dataset_p_values() -> dict[str, float]:
    """Build a complete 2-dataset (D=2) raw p-value dictionary: 2 Stage 1 + 18 Stage 2 keys."""
    p_map: dict[str, float] = {}
    for ds_idx, ds in enumerate(("rcaeval", "dbpedia")):
        p_map[f"{ds}/{STAGE1_KEY_SUFFIX}"] = 0.0005 if ds_idx == 0 else 0.001
        # Assign strictly increasing distinct Stage 2 raw p-values across the 9 fixed keys
        for k_idx, suf in enumerate(STAGE2_FIXED_KEY_SUFFIXES, start=1):
            p_map[f"{ds}/{suf}"] = round(0.001 * k_idx + 0.0001 * ds_idx, 6)
    return p_map


def _assert_dropped_comparator_keeps_fixed_m2_9(
    gate_fn: Any,
) -> None:
    """Assertion helper for Mục A (6b): dropping 1 comparator MUST keep m2 = 9 and NOT relax thresholds."""
    full_p = _full_two_dataset_p_values()
    # Drop sync_mad (both all & trig) on rcaeval -> 2 missing keys
    dropped_keys = ["rcaeval/atsa_vs_sync_mad/all", "rcaeval/atsa_vs_sync_mad/trig"]
    partial_p = {k: v for k, v in full_p.items() if k not in dropped_keys}

    # Test with an informative borderline p-value at rank k=1:
    # Under fixed m2=9 (D=2, alpha_stage2 = 0.025): threshold at k=1 is 0.025 / 9 = 0.002777...
    # Pick p_raw = 0.0030 -> 2 * (9 * 0.0030) = 0.054 >= 0.05 (MUST NOT reject under fixed m2=9!),
    # whereas if m2 shrank to 7, 2 * (7 * 0.0030) = 0.042 < 0.05 (falsely rejects!).
    partial_p["rcaeval/atsa_unbalanced/trig"] = 0.0030
    for k in expected_stage2_keys_for_dataset("rcaeval"):
        if k in partial_p and k != "rcaeval/atsa_unbalanced/trig":
            partial_p[k] = 0.020

    res = gate_fn(partial_p, ["rcaeval", "dbpedia"], alpha=0.05)
    assert res["stage2_family_size_m2"] == 9
    assert len(res["stage2_hypotheses_by_dataset"]["rcaeval"]) == 9
    assert sorted(res["missing_keys"]) == sorted(dropped_keys)
    for dk in dropped_keys:
        assert res["max_over_models_raw_p_values"][dk] == pytest.approx(1.0)
        assert res["hierarchical_gatekeeping_p_values"][dk] == pytest.approx(1.0)

    # Exact fixed m2=9 multiplier: 2 * (9 * 0.0030) = 0.054 (threshold NOT relaxed to 7!)
    adj_p = res["hierarchical_gatekeeping_p_values"]["rcaeval/atsa_unbalanced/trig"]
    assert adj_p == pytest.approx(0.054)
    assert adj_p >= 0.05


def test_muca_6a_full_data_fixed_m2_9_exact_holm_thresholds() -> None:
    """Mục A (6a): Full 2-dataset data uses fixed m2 = 9 with exact thresholds alpha_stage2 / (9 - k + 1)."""
    assert STAGE2_FIXED_FAMILY_SIZE == 9
    assert len(STAGE2_FIXED_KEY_SUFFIXES) == 9
    assert expected_stage1_keys(["rcaeval", "dbpedia"]) == [
        "rcaeval/atsa_unbalanced/all",
        "dbpedia/atsa_unbalanced/all",
    ]

    D = 2
    alpha = 0.05
    alpha_stage2 = alpha / D  # 0.025
    p_map: dict[str, float] = {
        "rcaeval/atsa_unbalanced/all": 0.0001,
        "dbpedia/atsa_unbalanced/all": 0.0001,
    }
    # Place each rank k in 1..9 slightly below alpha_stage2 / (9 - k + 1) on rcaeval
    # and slightly above on dbpedia to verify exact step-down boundary for every k = 1..9.
    rca_keys = expected_stage2_keys_for_dataset("rcaeval")
    db_keys = expected_stage2_keys_for_dataset("dbpedia")
    for k_idx, (rk, dk) in enumerate(zip(rca_keys, db_keys), start=1):
        thresh = alpha_stage2 / (9 - k_idx + 1)
        p_map[rk] = thresh * 0.99
        p_map[dk] = thresh * 1.01

    res = hierarchical_gatekeeping_adjust(p_map, ["rcaeval", "dbpedia"], alpha=alpha, strict=True)
    assert res["stage2_family_size_m2"] == 9
    assert res["missing_keys"] == []
    assert res["stage1_gate_passed_by_dataset"] == {"rcaeval": True, "dbpedia": True}
    hp = res["hierarchical_gatekeeping_p_values"]
    for k_idx, (rk, dk) in enumerate(zip(rca_keys, db_keys), start=1):
        mult = 9 - k_idx + 1
        assert hp[rk] == pytest.approx(min(1.0, D * mult * p_map[rk]))
        assert hp[rk] < alpha
        assert hp[dk] >= alpha


def test_muca_6b_drop_one_comparator_preserves_m2_9_and_no_threshold_relaxation() -> None:
    """Mục A (6b): Dropping 1 comparator keeps m2 = 9, pads p=1.0 in missing_keys, never relaxes Holm."""
    _assert_dropped_comparator_keeps_fixed_m2_9(hierarchical_gatekeeping_adjust)


def test_muca_6c_missing_triggered_subset_preserves_m2_9() -> None:
    """Mục A (6c): Missing all triggered keys keeps m2 = 9, pads all 5 trig keys with p=1.0 in missing_keys."""
    full_p = _full_two_dataset_p_values()
    trig_keys = [k for k in full_p if k.startswith("rcaeval/") and k.endswith("/trig")]
    assert len(trig_keys) == 5
    no_trig_p = {k: v for k, v in full_p.items() if k not in trig_keys}
    # Put borderline p=0.0030 on one remaining 'all' key: under fixed m2=9 -> 2*9*0.0030 = 0.054 (>= 0.05),
    # whereas if m2 had shrunk to 4 -> 2*4*0.0030 = 0.024 (< 0.05)!
    no_trig_p["rcaeval/atsa_vs_sync_mad/all"] = 0.0030
    for k in expected_stage2_keys_for_dataset("rcaeval"):
        if k in no_trig_p and k != "rcaeval/atsa_vs_sync_mad/all":
            no_trig_p[k] = 0.020

    res = hierarchical_gatekeeping_adjust(no_trig_p, ["rcaeval", "dbpedia"], alpha=0.05)
    assert res["stage2_family_size_m2"] == 9
    assert sorted(res["missing_keys"]) == sorted(trig_keys)
    for tk in trig_keys:
        assert res["hierarchical_gatekeeping_p_values"][tk] == pytest.approx(1.0)
    assert res["hierarchical_gatekeeping_p_values"]["rcaeval/atsa_vs_sync_mad/all"] == pytest.approx(0.054)

    # Also verify missing Stage 1 key gets p=1.0 and prevents Stage 2 from opening for that dataset!
    no_s1_p = {k: v for k, v in full_p.items() if k != "dbpedia/atsa_unbalanced/all"}
    res_s1 = hierarchical_gatekeeping_adjust(no_s1_p, ["rcaeval", "dbpedia"], alpha=0.05)
    assert "dbpedia/atsa_unbalanced/all" in res_s1["missing_keys"]
    assert res_s1["stage1_gate_passed_by_dataset"]["dbpedia"] is False
    assert res_s1["hierarchical_gatekeeping_p_values"]["dbpedia/atsa_unbalanced/all"] == pytest.approx(1.0)
    for dk in expected_stage2_keys_for_dataset("dbpedia"):
        assert res_s1["hierarchical_gatekeeping_p_values"][dk] == pytest.approx(1.0)


def test_muca_6d_strict_mode_raises_on_missing_keys(tmp_path: Path) -> None:
    """Mục A (6d): strict=True raises ValueError whenever any Stage 1 or Stage 2 key is missing."""
    full_p = _full_two_dataset_p_values()
    # Complete keys -> strict=True succeeds
    res_ok = hierarchical_gatekeeping_adjust(full_p, ["rcaeval", "dbpedia"], alpha=0.05, strict=True)
    assert res_ok["missing_keys"] == []

    # Drop 1 Stage 2 key -> strict=True raises ValueError
    missing_s2 = {k: v for k, v in full_p.items() if k != "rcaeval/atsa_vs_mad_then_phase2/trig"}
    with pytest.raises(ValueError, match="Strict confirmatory gatekeeping failed"):
        hierarchical_gatekeeping_adjust(missing_s2, ["rcaeval", "dbpedia"], alpha=0.05, strict=True)

    # Drop 1 Stage 1 key -> strict=True raises ValueError
    missing_s1 = {k: v for k, v in full_p.items() if k != "dbpedia/atsa_unbalanced/all"}
    with pytest.raises(ValueError, match="Strict confirmatory gatekeeping failed"):
        hierarchical_gatekeeping_adjust(missing_s1, ["rcaeval", "dbpedia"], alpha=0.05, strict=True)

    # End-to-end generate_all_artifacts with strict_family=True raises when a comparator is missing
    # (include all 4 preregistered primary attacks so this specifically exercises missing Stage 2 keys)
    from scripts.generate_paper_artifacts import PRIMARY_ATTACKS

    partial_dir = tmp_path / "strict_missing_comp"
    partial_dir.mkdir()
    rows = []
    for i in range(6):
        for atk in PRIMARY_ATTACKS:
            for var, cpd in (("nowak_rybicki_pure", 0.3), ("atsa_unbalanced", 0.8)):
                rows.append(
                    {
                        "suite": "main",
                        "dataset": "rcaeval",
                        "schema_name": "T_B",
                        "sample_id": f"synth_{i}",
                        "config_id": "n5_f1",
                        "wait_mode": "strict",
                        "tau": 2,
                        "attack": atk,
                        "variant": var,
                        "seed": 42,
                        "model_tag": "model_A",
                        "response_models": ["model_A"],
                        "cpd": cpd,
                        "structural_triggered": True,
                        "triggered": var == "atsa_unbalanced",
                        "honest_count": 4,
                        "honest_llm_calls": 8 if var == "atsa_unbalanced" else 4,
                        "total_tokens": 100,
                        "safety_viol": False,
                        "agree_viol": False,
                    }
                )
    (partial_dir / "full_summary.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Strict confirmatory gatekeeping failed"):
        generate_all_artifacts(
            results_dirs=[partial_dir],
            out_dir=tmp_path / "strict_fail_out",
            confirmatory_models=["model_A"],
            strict_family=True,
        )


def test_muca_6e_mutation_dynamic_stage2_family_fails_test_6b() -> None:
    """Mục A (6e) Mutation test: reverting to dynamic data-driven Stage 2 keys MUST fail test (6b)."""

    def _mutated_dynamic_gatekeeping(
        raw_p_family: Mapping[str, float],
        datasets_present: Sequence[str],
        alpha: float = 0.05,
    ) -> dict[str, Any]:
        # MUTATION: dynamically build Stage 2 family ONLY from keys present in raw_p_family (old buggy logic)
        d_count = max(1, len(datasets_present))
        exp_adj: dict[str, float] = {}
        s2_by_ds: dict[str, list[str]] = {}
        for ds in datasets_present:
            gate_key = f"{ds}/{STAGE1_KEY_SUFFIX}"
            p_gate_raw = float(raw_p_family.get(gate_key, 1.0))
            p_gate_exp = min(1.0, p_gate_raw * d_count)
            exp_adj[gate_key] = p_gate_exp
            sec_raw = {
                k: float(v)
                for k, v in raw_p_family.items()
                if k.startswith(f"{ds}/") and k != gate_key
            }
            s2_by_ds[ds] = sorted(sec_raw.keys())
            sec_holm = holm_bonferroni_adjust(sec_raw)
            for k, adj_p in sec_holm.items():
                exp_adj[k] = max(p_gate_exp, min(1.0, adj_p * d_count))
        return {
            "stage2_family_size_m2": len(s2_by_ds.get(datasets_present[0], [])),
            "stage2_hypotheses_by_dataset": s2_by_ds,
            "missing_keys": [],
            "max_over_models_raw_p_values": dict(raw_p_family),
            "hierarchical_gatekeeping_p_values": exp_adj,
        }

    # Confirm the mutated dynamic version FAILS test (6b) (shrinking m2 from 9 -> 7 and relaxing p from 0.054 -> 0.042!)
    with pytest.raises(AssertionError):
        _assert_dropped_comparator_keeps_fixed_m2_9(_mutated_dynamic_gatekeeping)

    # Explicitly verify the false rejection produced by the mutation (0.042 < 0.05 vs fixed 0.054 >= 0.05)
    full_p = _full_two_dataset_p_values()
    partial_p = {
        k: v
        for k, v in full_p.items()
        if k not in ("rcaeval/atsa_vs_sync_mad/all", "rcaeval/atsa_vs_sync_mad/trig")
    }
    partial_p["rcaeval/atsa_unbalanced/trig"] = 0.0030
    for k in expected_stage2_keys_for_dataset("rcaeval"):
        if k in partial_p and k != "rcaeval/atsa_unbalanced/trig":
            partial_p[k] = 0.020
    mut_res = _mutated_dynamic_gatekeeping(partial_p, ["rcaeval", "dbpedia"], alpha=0.05)
    assert mut_res["stage2_family_size_m2"] == 7
    assert mut_res["hierarchical_gatekeeping_p_values"]["rcaeval/atsa_unbalanced/trig"] == pytest.approx(0.042)
