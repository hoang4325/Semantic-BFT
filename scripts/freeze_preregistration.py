"""Freeze a preregistration manifest for Holdout benchmark evaluation (0% overlap with Pilot IDs)."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Any, Iterable, Sequence

import numpy as np
from scipy import stats

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.datasets import (
    discover_rcaeval_cases,
    load_dbpedia_samples,
    load_excluded_sample_ids,
    select_rcaeval_cases_stratified,
)
from src.llm_client import LLMConfig


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_info(repo_root: Path) -> tuple[str, bool]:
    commit = "unknown"
    dirty = False
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=True,
        )
        commit = res.stdout.strip()
        st = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=True,
        )
        dirty = bool(st.stdout.strip())
    except Exception:
        pass
    return commit, dirty


def discover_pilot_summary_files(results_root: Path) -> list[Path]:
    """Find all existing Pilot/smoke summary JSONL files under ``results/`` (excluding ``holdout_*`` dirs)."""
    if not results_root.exists():
        return []
    found = sorted(results_root.rglob("*summary*.jsonl"))
    return [
        p
        for p in found
        if p.is_file() and not any(part.startswith("holdout_") for part in p.parts)
    ]


def estimate_pilot_cluster_stats(source_paths: Sequence[Path]) -> dict[str, dict[str, Any]]:
    """Estimate pilot paired cluster variance (``atsa_unbalanced - nowak_rybicki_pure``) strictly from Pilot logs."""
    rows: list[dict[str, Any]] = []
    for sp in source_paths:
        if not sp.is_file():
            continue
        try:
            with sp.open("r", encoding="utf-8") as fh:
                for line in fh:
                    s = line.strip()
                    if s:
                        rows.append(json.loads(s))
        except (OSError, json.JSONDecodeError):
            continue

    by_ds: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        ds = str(r.get("dataset", "")).strip()
        if ds:
            by_ds[ds].append(r)

    out: dict[str, dict[str, Any]] = {}
    for ds in ("rcaeval", "dbpedia"):
        rs = by_ds.get(ds, [])
        nr_map: dict[tuple[Any, ...], float] = {}
        for r in rs:
            if r.get("variant") == "nowak_rybicki_pure":
                k = (
                    str(r.get("dataset")),
                    str(r.get("schema_name")),
                    str(r.get("sample_id")),
                    str(r.get("config_id")),
                    str(r.get("attack")),
                    int(r.get("seed", 0)),
                )
                nr_map[k] = float(r["cpd"])

        clusters: dict[str, list[float]] = defaultdict(list)
        trigs: list[float] = []
        for r in rs:
            if r.get("variant") == "atsa_unbalanced":
                k = (
                    str(r.get("dataset")),
                    str(r.get("schema_name")),
                    str(r.get("sample_id")),
                    str(r.get("config_id")),
                    str(r.get("attack")),
                    int(r.get("seed", 0)),
                )
                if k in nr_map:
                    clusters[str(r["sample_id"])].append(float(r["cpd"]) - nr_map[k])
                    trigs.append(1.0 if r.get("triggered") else 0.0)

        c_means = np.asarray([float(np.mean(v)) for v in clusters.values() if v], dtype=np.float64)
        if c_means.size >= 2:
            out[ds] = {
                "n_pilot_clusters": int(c_means.size),
                "pilot_mean_delta": round(float(np.mean(c_means)), 4),
                "pilot_sigma_delta": round(float(np.std(c_means, ddof=1)), 4),
                "pilot_zero_cluster_frac": round(float(np.mean(np.abs(c_means) < 1e-12)), 4),
                "pilot_trigger_rate": round(float(np.mean(trigs)), 4) if trigs else None,
            }
        else:
            out[ds] = {
                "n_pilot_clusters": int(c_means.size),
                "pilot_mean_delta": round(float(np.mean(c_means)), 4) if c_means.size else None,
                "pilot_sigma_delta": None,
                "pilot_zero_cluster_frac": None,
                "pilot_trigger_rate": None,
            }
    return out


def _build_bootstrap_weight_matrix(g: int, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """Build exact multinomial bootstrap weight matrix ``W`` of shape ``(g, n_boot)`` (columns sum to 1)."""
    boot_idx = rng.integers(0, g, size=(g, n_boot))
    w = np.zeros((g, n_boot), dtype=np.float64)
    col_idx = np.broadcast_to(np.arange(n_boot)[None, :], (g, n_boot))
    np.add.at(w, (boot_idx, col_idx), 1.0 / float(g))
    return w


def _eval_max_rule_power_mc(
    g: int,
    alpha: float,
    effect: float,
    *,
    sigma: float = 1.0,
    zero_frac: float = 0.0,
    n_mc: int = 500,
    n_boot: int = 2000,
    seed: int = 42,
    _precomputed_z: np.ndarray | None = None,
    _precomputed_mask: np.ndarray | None = None,
    _precomputed_boot_w: np.ndarray | None = None,
) -> float:
    """Estimate rejection probability of ``max(p_cluster_bootstrap, p_wilcoxon) < alpha`` via Monte Carlo."""
    rng = np.random.default_rng(seed)
    active_prob = max(0.05, 1.0 - float(zero_frac))
    z = _precomputed_z if _precomputed_z is not None else rng.standard_normal(size=(n_mc, g))
    boot_w = (
        _precomputed_boot_w
        if _precomputed_boot_w is not None
        else _build_bootstrap_weight_matrix(g, n_boot, rng)
    )

    if zero_frac > 0.0:
        mask = (
            _precomputed_mask
            if _precomputed_mask is not None
            else (rng.random(size=(n_mc, g)) < active_prob)
        )
        mu_active = effect / active_prob
        sd_active = sigma / math.sqrt(active_prob)
        vals = np.where(mask, mu_active + sd_active * z, 0.0)
    else:
        vals = effect + sigma * z

    # Exact BLAS matmul bootstrap means: (n_mc, g) @ (g, n_boot) -> (n_mc, n_boot)
    b_means = vals @ boot_w
    p_pos = np.mean(b_means <= 0.0, axis=1)
    p_neg = np.mean(b_means >= 0.0, axis=1)
    boot_p = np.minimum(1.0, 2.0 * np.minimum(p_pos, p_neg))

    # Vectorized exact scipy.stats.wilcoxon on candidate trials where boot_p < alpha.
    cand_indices = np.flatnonzero(boot_p < alpha)
    if cand_indices.size == 0:
        return 0.0
    sub_vals = vals[cand_indices]
    has_nonzero = np.any(np.abs(sub_vals) > 1e-12, axis=1)
    if not np.any(has_nonzero):
        return 0.0
    active_sub = sub_vals[has_nonzero]
    active_boot_p = boot_p[cand_indices[has_nonzero]]
    if zero_frac == 0.0:
        _, wilc_p_arr = stats.wilcoxon(
            active_sub, axis=1, zero_method="wilcox", alternative="two-sided"
        )
        wilc_p_arr = np.where(np.isnan(wilc_p_arr), 1.0, wilc_p_arr)
        rejects = int(np.sum(np.maximum(active_boot_p, wilc_p_arr) < alpha))
    else:
        rejects = 0
        for row, bp in zip(active_sub, active_boot_p):
            non_zero = row[np.abs(row) > 1e-12]
            if non_zero.size < 1:
                continue
            try:
                _, wp = stats.wilcoxon(non_zero, zero_method="wilcox", alternative="two-sided")
                wp_f = float(wp) if not math.isnan(float(wp)) else 1.0
            except ValueError:
                wp_f = 1.0
            if max(float(bp), wp_f) < alpha:
                rejects += 1
    return rejects / float(max(1, n_mc))


def simulate_decision_rule_power_analysis(
    rcaeval_g: int,
    dbpedia_g: int,
    pilot_stats: dict[str, dict[str, Any]],
    *,
    target_power: float = 0.80,
    n_mc: int = 500,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute analytical AND Monte-Carlo simulated 80%-power MDEs under ``max(p_boot, p_wilcoxon)``."""
    z_beta = float(stats.norm.ppf(target_power))
    thresholds = (
        ("stage1_primary_per_dataset_alpha_0.05", 0.05, 1),
        ("stage1_experiment_wide_holm_m2_alpha_0.025", 0.05 / 2.0, 2),
        ("stage2_secondary_holm_m7_first_step", 0.05 / 7.0, 7),
        ("reference_legacy_flat_holm_m16_first_step", 0.05 / 16.0, 16),
    )

    def _find_mde_sigma(g_val: int, alpha_val: float, run_seed: int) -> dict[str, Any]:
        z_alpha = float(stats.norm.ppf(1.0 - alpha_val / 2.0))
        analyt_factor = z_alpha + z_beta
        analyt_mde = analyt_factor / math.sqrt(max(1, g_val))

        # Common random numbers across binary search steps for smooth, deterministic convergence.
        crn_rng = np.random.default_rng(run_seed)
        pre_z = crn_rng.standard_normal(size=(n_mc, g_val))
        pre_boot_w = _build_bootstrap_weight_matrix(g_val, n_boot, crn_rng)

        lo = max(0.05, analyt_mde * 0.80)
        hi = analyt_mde * 1.60
        for _ in range(9):
            mid = 0.5 * (lo + hi)
            pw = _eval_max_rule_power_mc(
                g_val,
                alpha_val,
                mid,
                sigma=1.0,
                zero_frac=0.0,
                n_mc=n_mc,
                n_boot=n_boot,
                seed=run_seed,
                _precomputed_z=pre_z,
                _precomputed_boot_w=pre_boot_w,
            )
            if pw < target_power:
                lo = mid
            else:
                hi = mid
        sim_mde = 0.5 * (lo + hi)
        sim_factor = sim_mde * math.sqrt(max(1, g_val))
        return {
            "G": int(g_val),
            "alpha_step": round(alpha_val, 6),
            "analytical_normal_factor": round(analyt_factor, 3),
            "analytical_mde_in_sigma": round(analyt_mde, 4),
            "simulated_max_rule_factor": round(sim_factor, 3),
            "simulated_max_rule_mde_in_sigma": round(sim_mde, 4),
        }

    standardized_by_dataset: dict[str, dict[str, Any]] = {}
    for ds_idx, (ds_name, g_val) in enumerate((("rcaeval", rcaeval_g), ("dbpedia", dbpedia_g))):
        ds_table: dict[str, Any] = {}
        for t_idx, (t_name, alpha_val, m_fam) in enumerate(thresholds):
            entry = _find_mde_sigma(
                max(5, g_val),
                alpha_val,
                run_seed=seed + ds_idx * 1000 + t_idx * 100,
            )
            entry["family_size_m"] = m_fam
            ds_table[t_name] = entry
        standardized_by_dataset[ds_name] = ds_table

    pilot_calibrated: dict[str, Any] = {}
    for ds_idx, (ds_name, g_val) in enumerate((("rcaeval", rcaeval_g), ("dbpedia", dbpedia_g))):
        ps = pilot_stats.get(ds_name, {})
        sig = ps.get("pilot_sigma_delta")
        zfrac = ps.get("pilot_zero_cluster_frac")
        if sig is not None and float(sig) > 0.0:
            sig_f = float(sig)
            zf_f = float(zfrac) if zfrac is not None else 0.0
            s1_mde_sig = standardized_by_dataset[ds_name]["stage1_primary_per_dataset_alpha_0.05"][
                "simulated_max_rule_mde_in_sigma"
            ]
            s2_mde_sig = standardized_by_dataset[ds_name]["stage2_secondary_holm_m7_first_step"][
                "simulated_max_rule_mde_in_sigma"
            ]
            # Evaluate simulated power under the exact zero-inflated pilot-calibrated cluster model
            zi_power_grid = {}
            for eff_idx, eff_cpd in enumerate((0.03, 0.05, 0.08, 0.10)):
                pw_zi = _eval_max_rule_power_mc(
                    max(5, g_val),
                    0.05,
                    eff_cpd,
                    sigma=sig_f,
                    zero_frac=min(0.95, max(0.0, zf_f)),
                    n_mc=n_mc,
                    n_boot=n_boot,
                    seed=seed + 5000 + ds_idx * 100 + eff_idx * 13,
                )
                zi_power_grid[f"delta_cpd_{eff_cpd:.2f}"] = round(pw_zi, 3)
            pilot_calibrated[ds_name] = {
                **ps,
                "stage1_gaussian_mde_cpd": round(s1_mde_sig * sig_f, 4),
                "stage2_holm_first_step_gaussian_mde_cpd": round(s2_mde_sig * sig_f, 4),
                "stage1_zero_inflated_simulated_power_alpha_0.05": zi_power_grid,
                "caveat": (
                    f"Pilot estimate uses only G={ps.get('n_pilot_clusters')} clusters; "
                    "pilot_sigma_delta and pilot_zero_cluster_frac have wide sampling uncertainty "
                    "and are reported for planning calibration only (holdout sigma_delta reported post-run)."
                ),
            }
        else:
            pilot_calibrated[ds_name] = {
                **ps,
                "stage1_gaussian_mde_cpd": None,
                "stage2_holm_first_step_gaussian_mde_cpd": None,
                "stage1_zero_inflated_simulated_power_alpha_0.05": None,
                "caveat": "No pilot summary data available in source_paths to estimate pilot_sigma_delta.",
            }

    return {
        "simulation_config": {
            "decision_rule_simulated": "max(p_cluster_bootstrap, p_wilcoxon) < alpha",
            "target_power": target_power,
            "n_mc_trials": n_mc,
            "n_boot_resamples": n_boot,
            "seed": seed,
        },
        "standardized_mde_in_sigma_by_dataset": standardized_by_dataset,
        "pilot_calibrated_estimates": pilot_calibrated,
        "all_samples_dilution_note": (
            "All-Samples effect scales approximately as trigger_rate * triggered_effect and is further "
            "diluted when pooling crash_silent and silent_adversarial_slice runs where ATSA ~= NR. "
            "Placing the primary confirmatory hypothesis (atsa_unbalanced vs NR on All Samples) in Stage 1 "
            "at alpha=0.05 avoids the ~35% MDE inflation of a flat 16-hypothesis Holm family (alpha/16 = 0.003125, "
            "analytical factor ~3.80 vs ~2.80 at alpha=0.05)."
        ),
    }


def create_preregistration_manifest(
    output_path: str | Path = "preregistration_manifest.json",
    exclude_ids_from: Iterable[str | Path] | None = None,
    rcaeval_limit: int = 80,
    dbpedia_limit: int = 200,
    sample_seed: int = 42,
    distributed_temperature: float = 0.3,
    oracle_temperature: float = 0.0,
    model_id: str | None = None,
    co_primary_open_models: Sequence[str] = (
        "@cf/meta/llama-3.3-70b-instruct-fp8-fast",
        "deepseek/deepseek-v4.1-flash-1017-free",
    ),
    env_file: str | Path | None = None,
    rcaeval_dir: str | Path = "data/rcaeval_re2",
    dbpedia_path: str | Path = "data/dbpedia/DBPEDIA_test.csv",
    artifact_script_path: str | Path = "scripts/generate_paper_artifacts.py",
) -> dict[str, Any]:
    """Freeze Holdout sample IDs, git hash, model metadata, endpoints, and artifact-script SHA-256."""
    if exclude_ids_from is not None:
        source_paths = [Path(p) for p in exclude_ids_from]
    else:
        source_paths = discover_pilot_summary_files(_REPO_ROOT / "results")

    excluded_ids = load_excluded_sample_ids(source_paths) if source_paths else set()

    # Load stratified Holdout corpora with 100% exclusion of Pilot IDs (exact same deterministic
    # sampling order used by scripts/run_full_benchmark.py so --limit 5 is the exact 5-case prefix).
    _, db_samples = load_dbpedia_samples(
        csv_path=dbpedia_path,
        limit=dbpedia_limit,
        seed=sample_seed,
        exclude_sample_ids=excluded_ids,
    )
    all_rca_cases = discover_rcaeval_cases(rcaeval_dir)
    rca_chosen = select_rcaeval_cases_stratified(
        all_cases=all_rca_cases,
        limit=rcaeval_limit,
        seed=sample_seed,
        exclude_sample_ids=excluded_ids,
    )

    holdout_db_ids = [s.sample_id for s in db_samples]
    holdout_rca_ids = [str(c["case_id"]) for c in rca_chosen]

    overlap_db = sorted(set(holdout_db_ids) & excluded_ids)
    overlap_rca = sorted(set(holdout_rca_ids) & excluded_ids)
    if overlap_db or overlap_rca:
        raise AssertionError(
            f"Preregistration holdout leak detected! db={overlap_db}, rca={overlap_rca}"
        )

    art_script = Path(artifact_script_path)
    if not art_script.is_file():
        art_script = _REPO_ROOT / artifact_script_path
    if not art_script.is_file():
        raise FileNotFoundError(
            f"Artifact generator script not found at '{art_script.resolve()}'."
        )

    resolved_model = model_id
    if not resolved_model:
        try:
            resolved_model = LLMConfig.from_env(env_file=env_file).model
        except Exception:
            resolved_model = "unset"

    git_commit, git_dirty = _git_info(_REPO_ROOT)

    rel_sources: list[str] = []
    for sp in source_paths:
        try:
            rel_sources.append(sp.resolve().relative_to(_REPO_ROOT.resolve()).as_posix())
        except ValueError:
            rel_sources.append(sp.as_posix())

    tracked_scripts = (
        "requirements.txt",
        "src/tree_ops.py",
        "src/network.py",
        "src/bracha_rb.py",
        "src/atsa.py",
        "src/attacks.py",
        "src/baselines.py",
        "src/datasets.py",
        "src/llm_client.py",
        "scripts/run_full_benchmark.py",
        "scripts/generate_paper_artifacts.py",
    )
    script_sha256s: dict[str, str] = {}
    for rel_p in tracked_scripts:
        full_p = _REPO_ROOT / rel_p
        if full_p.is_file():
            script_sha256s[rel_p] = _sha256_file(full_p)

    structured_co_primary = []
    for m in co_primary_open_models:
        if m.startswith("@cf/"):
            provider = "cloudflare_workers_ai"
            rev_policy = "hosted_fp8_unpinned_record_response_model_and_date"
        elif m.endswith("-free"):
            provider = "tokenrouter_or_9router_free"
            rev_policy = "hosted_free_endpoint_may_rotate_weights_verify_before_run"
        else:
            provider = "openai_compatible_endpoint"
            rev_policy = "record_provider_model_revision_at_runtime"
        structured_co_primary.append(
            {
                "model_id": m,
                "provider": provider,
                "revision_policy": rev_policy,
                "verified_in_code": False,
            }
        )

    pilot_cluster_stats = estimate_pilot_cluster_stats(source_paths)
    power_analysis = simulate_decision_rule_power_analysis(
        rcaeval_g=len(holdout_rca_ids),
        dbpedia_g=len(holdout_db_ids),
        pilot_stats=pilot_cluster_stats,
        target_power=0.80,
        n_mc=500,
        n_boot=2000,
        seed=sample_seed,
    )

    manifest: dict[str, Any] = {
        "schema_version": "1.3",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit_hash": git_commit,
        "git_working_tree_dirty": git_dirty,
        "recommended_git_tag": "v1.3-prereg-freeze",
        "model_id": resolved_model,
        "co_primary_open_models": structured_co_primary,
        "temperature": {
            "distributed_honest": float(distributed_temperature),
            "centralized_oracle": float(oracle_temperature),
        },
        "protocol_parameters": {
            "primary_quorum_config": "5:1",
            "additional_quorum_configs": ["4:1", "7:1", "7:2", "8:2", "10:2"],
            "wait_mode": "strict",
            "tau_by_dataset": {"rcaeval": 2, "dbpedia": 3},
            "max_per_branch_balanced": 1,
            "evidence_truncation_words": 80,
            "attacks": [
                "crash_silent",
                "silent_adversarial_slice",
                "static_whitebox_luring",
                "trigger_spam",
            ],
            "additional_attacks": ["out_of_hull", "valid_but_wrong_luring", "equivocation"],
            "variants": [
                "nowak_rybicki_pure",
                "atsa_unbalanced",
                "atsa_balanced",
                "atsa_no_peer_evidence",
                "atsa_no_projection",
                "majority_vote",
                "sync_mad",
                "bla_weak_validity",
                "coordinate_wise_atsa",
                "embedding_filter_krum_tm",
                "centralized_oracle",
                "centralized_zscore_heuristic",
            ],
        },
        "primary_endpoint": "all_samples_cpd: atsa_unbalanced vs nowak_rybicki_pure @ 5:1 (Stage 1 Hierarchical Gate, alpha=0.05 per dataset)",
        "primary_endpoint_spec": {
            "comparison": "atsa_unbalanced vs nowak_rybicki_pure",
            "metric": "All Samples CPD (paired by sample_id); Triggered Subset CPD evaluated in Stage 2 (shared structural_triggered)",
            "datasets_and_schemas": ["rcaeval:T_B", "rcaeval:T_A", "dbpedia:dbpedia_3level"],
            "quorum_config": "5:1",
            "wait_mode": "strict",
            "tau_by_dataset": {"rcaeval": 2, "dbpedia": 3},
            "attacks": [
                "crash_silent",
                "silent_adversarial_slice",
                "static_whitebox_luring",
                "trigger_spam",
            ],
            "decision_rule": (
                "Two-stage fixed-sequence hierarchical gatekeeping (exact strong-sense FWER <= alpha=0.05 per dataset) "
                "using conservative per-hypothesis union-intersection p-value "
                "p_raw = max(p_cluster_bootstrap_10k, p_wilcoxon) for G >= 5 clusters (p_cluster_bootstrap_10k for G < 5), "
                "clustered by (dataset, sample_id). "
                "Stage 1 (Primary Confirmatory Gate, m_1=1 per dataset): test (dataset, atsa_unbalanced, all_samples) directly at alpha=0.05 "
                "without ablation penalty. "
                "Stage 2 (Secondary Mechanistic & Ablation Holm Family, m_2 <= 7 per dataset): tested for confirmatory rejection "
                "iff Stage 1 rejects, via step-down Holm-Bonferroni closed-testing adjusted p-value "
                "p_adj(H_2) = max(p_Stage1, p_Holm_Stage2(H_2)). "
                "Experiment-wide Stage 1 Holm across m_1=2 datasets (alpha/2=0.025, alpha=0.05) and legacy flat Holm (m<=16) "
                "are additionally exported in statistical_report.json as sensitivity checks."
            ),
            "hierarchical_testing_design": {
                "stage1_primary_gate_per_dataset": [
                    "(dataset, atsa_unbalanced, all_samples) @ alpha=0.05 (m_1=1 per dataset; m_1=2 experiment-wide sensitivity)"
                ],
                "stage2_gated_holm_family_per_dataset": [
                    "(dataset, atsa_unbalanced, triggered_subset)",
                    "(dataset, atsa_balanced, all_samples)",
                    "(dataset, atsa_balanced, triggered_subset)",
                    "(dataset, atsa_no_peer_evidence, all_samples)",
                    "(dataset, atsa_no_peer_evidence, triggered_subset)",
                    "(dataset, atsa_no_projection, all_samples)",
                    "(dataset, atsa_no_projection, triggered_subset)",
                ],
                "fwer_control": "Strong-sense FWER <= 0.05 per dataset via closed-testing serial gatekeeping.",
            },
            "primary_holm_family": (
                "Hierarchical two-stage family in table_main.tex per dataset: "
                "Stage 1 Primary Gate = {(dataset, atsa_unbalanced, all_samples)} at alpha=0.05 (m_1=1); "
                "Stage 2 Gated Holm-Bonferroni Family = {(dataset, atsa_unbalanced, triggered_subset)} U "
                "({atsa_balanced, atsa_no_peer_evidence, atsa_no_projection} x {all_samples, triggered_subset}) "
                "(m_2 <= 7 per dataset; pooled over preregistered attacks)."
            ),
            "alpha": 0.05,
            "power_and_mde_analysis": power_analysis,
            "parse_and_api_error_policy": (
                "1-step format-repair retry is tracked separately in logical_calls_with_format_repair (deterministic bound <= 4|H| for ATSA); "
                "true wire-level HTTP requests across all retries (429/5xx/timeout up to max_retries=5) and decoding-mode downgrades "
                "are counted inside _chat_completion_raw as http_attempts (no 4|H| bound claimed; measured identically for centralized baselines). "
                "Persistent invalid vertices fall back deterministically to ROOT (init) or shallow_center(H_i) (refine) and are retained "
                "(never dropped) with parse_error=True; runs exhausting retries halt and resume via --resume."
            ),
            "model_consistency_policy": (
                "Every LLM call records server-returned response_model in *_llm_calls.jsonl, all 5 cache files "
                "(init/refine/attack/oracle/bla), and full_summary.jsonl. generate_paper_artifacts.py runs audit_response_models() "
                "and aborts by default (unless --allow-mixed-models is explicitly passed) if any single non-heterogeneous run/model_tag "
                "observes >1 distinct response_model."
            ),
        },
        "secondary_endpoints": [
            "triggered_subset_cpd: atsa_unbalanced vs nowak_rybicki_pure & atsa_no_peer_evidence (Stage 2 gated Holm, shared structural_triggered)",
            "directional_luring_rate: triggered targeted-attack runs with d_T(y, v_target) < d_T(y_NR, v_target) (exact 95% Clopper-Pearson CI); net_excess_degrad_vs_crash_pct is descriptive-only (unpaired, no CI)",
            "slice_loss_isolation: crash_silent -> silent_adversarial_slice (unbiased seeded-random distinct honest-vote copy without replacement, empty evidence, silent Phase 2)",
            "luring_content_isolation: silent_adversarial_slice -> static_whitebox_luring (llm_crafted)",
            "lemma3_logical_call_regression_check: max(honest_llm_calls / |H|) <= 2.0 logical calls (structural check) + logical_calls_with_format_repair (<= 4|H|) + true wire-level http_attempts (unbounded under 429/5xx retries) + descriptive token overhead CI",
            "coordinate_wise_atsa vs bla_weak_validity (Byzantine pollution vs (b+1)f abstain trade-off)",
            "centralized_zscore_heuristic vs centralized_oracle (zscore_beats_oracle audit flag)",
        ],
        "manuscript_theory_checklist": [
            "Update Lemma 2 proof to cover Phase-1 non-trigger pass-through (x_prime = x_i, Exact Non-Degradation Fallback).",
            "Replace 'tree width w = 2' with 'clique number omega(T) = 2' (trees have treewidth 1 and clique number 2).",
            "Distinguish Lemma 3 logical protocol calls (<= 2|H|), logical_calls_with_format_repair (<= 4|H|), true wire-level http_attempts (counting 429/5xx retries & decoding downgrades), and descriptive token overhead (capped via truncate_words(80)).",
            "Describe static_whitebox_luring threat model accurately (static colluding target/evidence, content-independent delays) and report model_consistency_audit verifying single server-returned response_model per run.",
            "Report net_excess_degrad_vs_crash_pct strictly as descriptive diagnostic (unpaired, no CI) and use two-stage hierarchical gatekeeping in Table 1.",
        ],
        "artifact_generator_script": "scripts/generate_paper_artifacts.py",
        "artifact_generator_sha256": _sha256_file(art_script),
        "script_sha256s": script_sha256s,
        "sample_seed": int(sample_seed),
        "excluded_pilot_sources": sorted(rel_sources),
        "excluded_pilot_count": len(excluded_ids),
        "excluded_pilot_ids": sorted(excluded_ids),
        "holdout_counts": {
            "rcaeval": len(holdout_rca_ids),
            "dbpedia": len(holdout_db_ids),
            "pilot_overlap": 0,
        },
        "holdout_sample_ids": {
            "rcaeval": holdout_rca_ids,
            "dbpedia": holdout_db_ids,
        },
    }

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"[preregistration] Wrote '{out_p.resolve()}' | "
        f"rcaeval={len(holdout_rca_ids)} dbpedia={len(holdout_db_ids)} | "
        f"excluded_pilot={len(excluded_ids)} (overlap=0) | "
        f"model={resolved_model} | git={git_commit[:10]} (dirty={git_dirty}) | "
        f"sha256(generate_paper_artifacts.py)={manifest['artifact_generator_sha256'][:16]}...",
        flush=True,
    )
    return manifest


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Freeze Holdout sample IDs and preregistration metadata before running live benchmarks."
    )
    parser.add_argument(
        "--output",
        type=str,
        default="preregistration_manifest.json",
        help="Destination JSON manifest path (default: preregistration_manifest.json).",
    )
    parser.add_argument(
        "--exclude-ids-from",
        nargs="+",
        default=None,
        help="Optional explicit Pilot JSONL paths/dirs to exclude (defaults to all results/**/*summary*.jsonl).",
    )
    parser.add_argument(
        "--rcaeval-limit",
        type=int,
        default=80,
        help="Number of stratified Holdout RCAEval cases to freeze (default: 80).",
    )
    parser.add_argument(
        "--dbpedia-limit",
        type=int,
        default=200,
        help="Number of stratified Holdout DBpedia samples to freeze (default: 200).",
    )
    parser.add_argument(
        "--sample-seed",
        type=int,
        default=42,
        help="Deterministic stratified sampling seed (default: 42).",
    )
    parser.add_argument(
        "--distributed-temperature",
        type=float,
        default=0.3,
        help="Preregistered decoding temperature for distributed honest nodes (default: 0.3).",
    )
    parser.add_argument(
        "--oracle-temperature",
        type=float,
        default=0.0,
        help="Preregistered decoding temperature for centralized_oracle (default: 0.0).",
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default=None,
        help="Optional explicit LLM model ID override (otherwise read from env/.env).",
    )
    parser.add_argument(
        "--co-primary-open-models",
        nargs="+",
        default=[
            "@cf/meta/llama-3.3-70b-instruct-fp8-fast",
            "deepseek/deepseek-v4.1-flash-1017-free",
        ],
        help="Preregistered open-weights co-primary model ID(s) for cross-family replication.",
    )
    parser.add_argument(
        "--env-file",
        type=str,
        default=None,
        help="Optional .env path to read LLM_MODEL from.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = _parse_args(argv)
    create_preregistration_manifest(
        output_path=args.output,
        exclude_ids_from=args.exclude_ids_from,
        rcaeval_limit=args.rcaeval_limit,
        dbpedia_limit=args.dbpedia_limit,
        sample_seed=args.sample_seed,
        distributed_temperature=args.distributed_temperature,
        oracle_temperature=args.oracle_temperature,
        model_id=args.model_id,
        co_primary_open_models=args.co_primary_open_models,
        env_file=args.env_file,
    )


if __name__ == "__main__":
    main()
