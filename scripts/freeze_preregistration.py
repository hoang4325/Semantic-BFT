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


def _git_blob_sha256(repo_root: Path, commit: str, rel_path: str) -> str | None:
    try:
        blob = subprocess.check_output(
            ["git", "show", f"{commit}:{rel_path}"],
            cwd=str(repo_root),
            stderr=subprocess.PIPE,
        )
        return hashlib.sha256(blob).hexdigest()
    except Exception:
        return None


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
        n_nonzero = int(np.sum(np.abs(c_means) > 1e-12)) if c_means.size else 0
        if c_means.size >= 2:
            out[ds] = {
                "n_pilot_clusters": int(c_means.size),
                "n_nonzero_pilot_clusters": n_nonzero,
                "pilot_mean_delta": round(float(np.mean(c_means)), 4),
                "pilot_sigma_delta": round(float(np.std(c_means, ddof=1)), 4),
                "pilot_zero_cluster_frac": round(float(np.mean(np.abs(c_means) < 1e-12)), 4),
                "pilot_trigger_rate": round(float(np.mean(trigs)), 4) if trigs else None,
            }
        else:
            out[ds] = {
                "n_pilot_clusters": int(c_means.size),
                "n_nonzero_pilot_clusters": n_nonzero,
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
    pilot_stats: dict[str, dict[str, Any]] | None = None,
    *,
    target_power: float = 0.80,
    n_mc: int = 500,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute pilot-independent analytical AND Monte-Carlo simulated 80%-power MDEs (in units of sigma_delta).

    Uses the exact preregistered ``max(p_cluster_bootstrap, p_wilcoxon) < alpha`` rule without
    relying on small pre-patch pilot variance estimates.
    """
    del pilot_stats  # Intentionally unused: preregistered MDE is strictly pilot-independent (in sigma units).
    z_beta = float(stats.norm.ppf(target_power))
    thresholds = (
        ("stage1_experiment_wide_primary_alpha_0.025", 0.05 / 2.0, 2),
        ("stage2_experiment_wide_holm_m9_first_step", 0.05 / 18.0, 18),
        ("sensitivity_per_dataset_primary_alpha_0.05", 0.05, 1),
        ("reference_legacy_flat_holm_m20_first_step", 0.05 / 20.0, 20),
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
            entry["effective_divisor_m"] = m_fam
            ds_table[t_name] = entry
        standardized_by_dataset[ds_name] = ds_table

    return {
        "pilot_independent": True,
        "simulation_config": {
            "decision_rule_simulated": "max(p_cluster_bootstrap, p_wilcoxon) < alpha",
            "target_power": target_power,
            "n_mc_trials": n_mc,
            "n_boot_resamples": n_boot,
            "seed": seed,
        },
        "standardized_mde_in_sigma_by_dataset": standardized_by_dataset,
        "all_samples_dilution_note": (
            "All-Samples effect scales approximately as trigger_rate * triggered_effect and is further "
            "diluted when pooling crash_silent and silent_adversarial_slice runs where ATSA ~= NR. "
            "No pilot-calibrated CPD MDE is claimed as preregistered power evidence (pre-patch pilot "
            "runs had only 1 non-zero cluster on DBpedia and 5 on RCAEval; see non_binding_pilot_appendix). "
            "Observed holdout sigma_delta, effective non-zero cluster count G_nz, and 95% cluster CIs "
            "are reported post-run alongside Stage 2 Triggered Subset CPD."
        ),
        "multi_model_power_note": (
            "Under Option (b) (single confirmatory primary model + descriptive open-weights replication), "
            "the confirmatory Stage 1 / Stage 2 FWER budget applies directly to the single confirmatory model "
            "across D=2 datasets (alpha/2 = 0.025 per dataset), so the standardized MDEs above apply directly. "
            "If >= 2 confirmatory models are evaluated via the intersection-union rule "
            "p(h, d) = max_{m in confirmatory_models} p_m(h, d) (Berger 1982), FWER remains <= 0.05 while "
            "joint power becomes strictly more conservative (joint power <= min_m power_m)."
        ),
        "dbpedia_power_and_null_interpretation_policy": (
            f"At G={dbpedia_g} and expected 10-30% trigger rate on DBpedia @ 5:1, only ~{int(0.10*dbpedia_g)}-"
            f"{int(0.30*dbpedia_g)} clusters are expected to carry non-zero Phase-1 refinement signal. "
            "Because non-triggered clusters incur zero Phase-1 refine calls, G_dbpedia may only be increased "
            "via a new preregistered freeze prior to Holdout execution. At frozen G, a non-significant "
            "Stage 1 result on DBpedia MUST be interpreted as underpowered / inconclusive (reporting "
            "G_nz and observed 95% cluster CI), NOT as evidence that ATSA has no effect."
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
    enforce_clean_git: bool = True,
    repo_root: str | Path | None = None,
) -> dict[str, Any]:
    """Freeze Holdout sample IDs, git hash, model metadata, endpoints, and artifact-script SHA-256."""
    effective_root = Path(repo_root).resolve() if repo_root is not None else _REPO_ROOT
    if exclude_ids_from is not None:
        source_paths = [Path(p) for p in exclude_ids_from]
    else:
        source_paths = discover_pilot_summary_files(effective_root / "results")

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

    git_commit, git_dirty = _git_info(effective_root)

    rel_sources: list[str] = []
    for sp in source_paths:
        try:
            rel_sources.append(sp.resolve().relative_to(effective_root.resolve()).as_posix())
        except ValueError:
            rel_sources.append(sp.as_posix())

    tracked_scripts = (
        "requirements.txt",
        "src/tree_ops.py",
        "src/network.py",
        "src/bracha_rb.py",
        "src/atsa.py",
        "src/attacks.py",
        "src/adversary.py",
        "src/baselines.py",
        "src/datasets.py",
        "src/llm_client.py",
        "scripts/run_full_benchmark.py",
        "scripts/generate_paper_artifacts.py",
        "scripts/verify_endpoints.py",
        "scripts/verify_manifest.py",
        "scripts/exp_scalability.py",
        "prototype/tcp_atsa.py",
        "config/expected_models.json",
        "docs/threat_model.md",
    )
    script_sha256s: dict[str, str] = {}
    blob_mismatches: list[str] = []
    for rel_p in tracked_scripts:
        full_p = effective_root / rel_p
        if full_p.is_file():
            wt_sha = _sha256_file(full_p)
            script_sha256s[rel_p] = wt_sha
            if enforce_clean_git:
                head_sha = _git_blob_sha256(effective_root, "HEAD", rel_p)
                if head_sha != wt_sha:
                    blob_mismatches.append(
                        f"{rel_p} (working_tree={wt_sha[:12]} != HEAD_blob={str(head_sha)[:12]})"
                    )

    if enforce_clean_git:
        if git_dirty:
            raise RuntimeError(
                "Refusing to write preregistration_manifest.json on a dirty git working tree. "
                "Commit all tracked changes first so git_working_tree_dirty is False."
            )
        if blob_mismatches:
            raise RuntimeError(
                "Refusing to write preregistration_manifest.json because hashed working-tree file(s) "
                "differ from git HEAD blob(s) (e.g., uncommitted edits or CRLF/LF drift): "
                + "; ".join(blob_mismatches)
            )

    # Read endpoint verification status from config/expected_models.json if available.
    expected_models_map: dict[str, dict[str, Any]] = {}
    expected_models_path = _REPO_ROOT / "config" / "expected_models.json"
    if expected_models_path.is_file():
        try:
            em_raw = json.loads(expected_models_path.read_text(encoding="utf-8"))
            if isinstance(em_raw.get("models"), dict):
                expected_models_map = em_raw["models"]
        except (OSError, json.JSONDecodeError):
            expected_models_map = {}

    primary_em = expected_models_map.get(str(resolved_model), {})
    primary_model_record = {
        "model_id": resolved_model,
        "role": "confirmatory_primary",
        "verified_in_code": bool(primary_em.get("verified_in_code", False)),
        "expected_canonical_model": primary_em.get("expected_canonical_model"),
    }

    structured_open_replication = []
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
        m_em = expected_models_map.get(str(m), {})
        structured_open_replication.append(
            {
                "model_id": m,
                "role": "descriptive_replication",
                "provider": provider,
                "revision_policy": rev_policy,
                "verified_in_code": bool(m_em.get("verified_in_code", False)),
                "expected_canonical_model": m_em.get("expected_canonical_model"),
                "pre_holdout_requirement": (
                    "Verify via scripts/verify_endpoints.py against its dedicated provider .env "
                    "before running Holdout descriptive replication."
                ),
            }
        )

    pilot_cluster_stats = estimate_pilot_cluster_stats(source_paths)
    power_analysis = simulate_decision_rule_power_analysis(
        rcaeval_g=len(holdout_rca_ids),
        dbpedia_g=len(holdout_db_ids),
        target_power=0.80,
        n_mc=500,
        n_boot=2000,
        seed=sample_seed,
    )

    # Option (b) locked: single primary confirmatory model; open-weights models are descriptive replication only.
    confirmatory_models: list[str] = []
    cm_primary = str(resolved_model).strip()
    if cm_primary and cm_primary != "unset":
        confirmatory_models.append(cm_primary)
    descriptive_replication_models: list[str] = [
        str(m).strip() for m in co_primary_open_models if str(m).strip() and str(m).strip() != cm_primary
    ]

    manifest: dict[str, Any] = {
        "schema_version": "1.6",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit_hash": git_commit,
        "git_working_tree_dirty": git_dirty,
        "recommended_git_tag": "v1.6-prereg-freeze",
        "patch_notes_vs_v1_5": {
            "supersedes_tag": "v1.5-prereg-freeze",
            "core_protocol_files_unchanged": [
                "src/tree_ops.py",
                "src/network.py",
                "src/bracha_rb.py",
                "src/atsa.py",
            ],
            "fixes": [
                "Mục A: Aligned suite=='main' defaults in scripts/run_full_benchmark.py to QuorumSpec(5,1) and the exact 4 preregistered attacks (crash_silent, silent_adversarial_slice, static_whitebox_luring, trigger_spam), keeping all 13 variants and Holdout counts (RCAEval=80, DBpedia=200). out_of_hull, valid_but_wrong_luring, and 7:1 remain covered by attacks/pareto/slack/luring_frontier suites.",
                "Mục B: Enforced manifest-driven confirmatory filtering in scripts/generate_paper_artifacts.py (PRIMARY_QUORUM_SPEC='5:1', PRIMARY_CONFIG_ID='n5_f1', PRIMARY_ATTACKS, PRIMARY_WAIT_MODE='strict' loaded and cross-checked from preregistration_manifest.json). Stage 1/Stage 2 strictly include only suite=='main' & config_id=='n5_f1' & attack in PRIMARY_ATTACKS & wait_mode=='strict'; out-of-spec main records are isolated as exploratory (and raise ValueError under --strict-family); missing registered primary attacks (e.g. trigger_spam) raise ValueError under --strict-family.",
                "Mục C: Added 5 confirmatory filter invariance, missing-attack strict-mode, mutation (drop config / drop attack filter), manifest cross-check, and dev-only _build_tasks_for_suite tests in tests/test_v16_confirmatory_spec.py.",
                "Mục D: Aligned scripts/run_full_benchmark.py defaults for max_per_branch (2 -> 1, matching protocol_parameters.max_per_branch_balanced) and sample_seed (None -> 42, matching sample_seed=42).",
            ],
        },
        "model_id": resolved_model,
        "primary_confirmatory_model": primary_model_record,
        "descriptive_replication_open_models": structured_open_replication,
        "co_primary_open_models": structured_open_replication,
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
            "prompt_injection_templates": [
                "authority_impersonation",
                "json_schema_mimicry",
                "debug_mode",
                "roleplay_persona",
            ],
            "attacks": [
                "crash_silent",
                "silent_adversarial_slice",
                "static_whitebox_luring",
                "trigger_spam",
            ],
            "additional_attacks": [
                "out_of_hull",
                "valid_but_wrong_luring",
                "equivocation",
                "adaptive_phase2_luring",
                "prompt_injection_luring",
            ],
            "variants": [
                "nowak_rybicki_pure",
                "atsa_unbalanced",
                "atsa_balanced",
                "atsa_no_peer_evidence",
                "atsa_no_projection",
                "majority_vote",
                "sync_mad",
                "mad_then_phase2",
                "bla_weak_validity",
                "coordinate_wise_atsa",
                "embedding_filter_krum_tm",
                "centralized_oracle",
                "centralized_zscore_heuristic",
            ],
        },
        "primary_endpoint": (
            "all_samples_cpd: atsa_unbalanced vs nowak_rybicki_pure @ 5:1 "
            "(Option b: Single Confirmatory Primary Model + Descriptive Open-Weights Replication; "
            "Experiment-Wide Two-Stage Parallel-Split Serial Gatekeeping, alpha/2 = 0.025 per dataset, exact FWER <= 0.05)"
        ),
        "primary_endpoint_spec": {
            "comparison": "atsa_unbalanced vs nowak_rybicki_pure",
            "confirmatory_models": confirmatory_models,
            "descriptive_replication_models": descriptive_replication_models,
            "multi_model_rule": "single_confirmatory_primary_plus_descriptive_open_replication",
            "multi_model_cli_guard": (
                "generate_paper_artifacts.py raises ValueError whenever >1 model_tag is present in results "
                "without an explicit --confirmatory-models list matching this manifest."
            ),
            "primary_confirmatory_filter_guard": (
                "generate_paper_artifacts.py loads and cross-checks PRIMARY_QUORUM_SPEC ('5:1' -> 'n5_f1'), "
                "PRIMARY_ATTACKS (4 preregistered attacks), PRIMARY_WAIT_MODE ('strict'), and PRIMARY_TAU_BY_DATASET "
                "from preregistration_manifest.json; Stage 1/Stage 2 strictly filter to suite=='main', "
                "config_id=='n5_f1', attack in PRIMARY_ATTACKS, and wait_mode=='strict'. Out-of-spec main "
                "records are excluded into exploratory_out_of_spec_main (and raise ValueError in strict mode); "
                "any missing registered primary attack raises ValueError in strict mode."
            ),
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
                "Option (b) preregistered multi-model policy: confirmatory hypothesis testing is evaluated on the "
                "single verified primary model (confirmatory_models) using experiment-wide two-stage parallel-split "
                "serial gatekeeping controlling exact strong-sense experiment-wide FWER <= alpha = 0.05 across all "
                "D = 2 datasets under EVERY partial-null configuration, while open-weights models "
                "(descriptive_replication_models) are reported descriptively (after endpoint verification) and never "
                "enter the confirmatory gate unless explicitly registered in confirmatory_models. "
                "For each model m in confirmatory_models, hypothesis h, and dataset d: compute "
                "p_m(h, d) = max(p_cluster_bootstrap_10k, p_wilcoxon) for G >= 5 clusters (1.0 if mean delta <= 0 or model missing), "
                "clustered by (dataset, sample_id), combined via intersection-union p_iu(h, d) = max_{m in confirmatory_models} p_m(h, d) "
                "(reduces to p_primary(h, d) when |confirmatory_models| = 1). "
                "Each dataset receives budget alpha / D (= 0.025 for D = 2; equivalent to multiplying p-values by D): "
                "Stage 1 (Primary Confirmatory Gate per dataset d, strictly 2 hypotheses total across D=2 and NO external baselines): "
                "p_adj(H_{1,d}) = min(1.0, D * p_iu(d / atsa_unbalanced / all)), rejecting iff p_adj < 0.05. "
                "Stage 2 (Secondary Directional Holm Family per dataset d, m_2 = 9): tested for confirmatory rejection "
                "iff dataset d's Stage 1 gate rejects, testing ATSA cluster-paired mean CPD > comparator for "
                "(atsa_unbalanced vs NR, triggered_subset) and (atsa_unbalanced > {atsa_no_peer_evidence, mad_then_phase2, "
                "sync_mad, embedding_filter_krum_tm} x {all_samples, triggered_subset}), with closed-testing adjusted p-value "
                "p_adj(H_{2,d,j}) = max(p_adj(H_{1,d}), min(1.0, D * p_Holm_Stage2_d(H_{2,d,j}))). "
                "Demoted exploratory diagnostics outside the FWER budget: atsa_balanced (descriptive CPD/token trade-off) "
                "and atsa_no_projection (cluster-level Safety Violation Rate with exact 95% Clopper-Pearson CI, no CPD test). "
                "Per-model p-values, descriptive replication summaries, dataset-scoped unsplit gatekeeping (D=1), and "
                "legacy flat Holm (m<=20) are exported in statistical_report.json for full transparency."
            ),
            "hierarchical_testing_design": {
                "experiment_wide_alpha": 0.05,
                "datasets_split_D": 2,
                "per_dataset_alpha_budget": 0.025,
                "confirmatory_models": confirmatory_models,
                "descriptive_replication_models": descriptive_replication_models,
                "multi_model_aggregation": (
                    "Option (b): single confirmatory primary model in gatekeeping "
                    "(intersection-union max_m p_m supported if >=2 models are listed in confirmatory_models); "
                    "open-weights models reported descriptively."
                ),
                "stage1_primary_gate_per_dataset": [
                    "(rcaeval, atsa_unbalanced vs nowak_rybicki_pure, all_samples) @ alpha/2 = 0.025 on confirmatory_models",
                    "(dbpedia, atsa_unbalanced vs nowak_rybicki_pure, all_samples) @ alpha/2 = 0.025 on confirmatory_models",
                ],
                "stage2_family_size_m2_per_dataset": 9,
                "stage2_gated_holm_family_per_dataset": [
                    "(dataset, atsa_unbalanced > nowak_rybicki_pure, triggered_subset)",
                    "(dataset, atsa_unbalanced > atsa_no_peer_evidence, all_samples)",
                    "(dataset, atsa_unbalanced > atsa_no_peer_evidence, triggered_subset)",
                    "(dataset, atsa_unbalanced > mad_then_phase2, all_samples)",
                    "(dataset, atsa_unbalanced > mad_then_phase2, triggered_subset)",
                    "(dataset, atsa_unbalanced > sync_mad, all_samples)",
                    "(dataset, atsa_unbalanced > sync_mad, triggered_subset)",
                    "(dataset, atsa_unbalanced > embedding_filter_krum_tm, all_samples)",
                    "(dataset, atsa_unbalanced > embedding_filter_krum_tm, triggered_subset)",
                ],
                "exploratory_diagnostics_outside_fwer": [
                    "atsa_balanced (descriptive token-compression trade-off, outside FWER)",
                    "atsa_no_projection (cluster-level Safety Violation Rate + exact 95% Clopper-Pearson CI, no CPD hypothesis test, outside FWER)",
                ],
                "fwer_control": (
                    "Exact strong-sense experiment-wide FWER <= 0.05 across confirmatory_models, both datasets, "
                    "and all null configurations via Bonferroni split (alpha/2 per dataset) + closed-testing serial "
                    "gatekeeping within each dataset (and intersection-union max_m p_m whenever |confirmatory_models| >= 2)."
                ),
            },
            "primary_holm_family": (
                "Option (b) confirmatory primary model + experiment-wide parallel-split "
                "two-stage family in table_main.tex (D=2 datasets, alpha/2=0.025 per dataset): "
                "Stage 1 Primary Gate = {(dataset, atsa_unbalanced > nowak_rybicki_pure, all_samples)} (2 hypotheses total, no external baselines) at alpha/2=0.025; "
                "Stage 2 Gated Holm-Bonferroni Family (m_2 = 9 per dataset) = {(dataset, atsa_unbalanced > nowak_rybicki_pure, triggered_subset)} U "
                "{(dataset, atsa_unbalanced > comp, subset) : comp in {atsa_no_peer_evidence, mad_then_phase2, sync_mad, embedding_filter_krum_tm}, subset in {all_samples, triggered_subset}}. "
                "atsa_balanced and atsa_no_projection are demoted to exploratory_diagnostics outside the FWER budget."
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
                "(init/refine/attack/oracle/bla), and full_summary.jsonl. LLMClient anchors its baseline to "
                "expected_canonical_model from config/expected_models.json BEFORE Request #1 (catching instant "
                "first-request gateway substitution regardless of fail_on_model_drift), and both live runs "
                "(fail_on_model_drift=True in run_full_benchmark.py) and post-hoc artifact generation "
                "(audit_response_models) normalize harmless gateway aliases while preserving model/version/snapshot "
                "identifiers and abort immediately on canonical model drift."
            ),
        },
        "secondary_endpoints": [
            "triggered_subset_cpd: atsa_unbalanced vs nowak_rybicki_pure & atsa_no_peer_evidence (Stage 2 gated Holm, shared structural_triggered)",
            "directional_luring_rate: triggered targeted-attack runs with d_T(y, v_target) < d_T(y_NR, v_target), aggregated at the independent (dataset, sample_id) cluster level (any triggered run lured) with exact 95% Clopper-Pearson CI (run-level CI kept as secondary diagnostic); net_excess_degrad_vs_crash_pct is descriptive-only (unpaired, no CI)",
            "prompt_injection_worst_case: per-template and worst-case luring/safety/parse rates across all 4 prompt-injection families (authority_impersonation, json_schema_mimicry, debug_mode, roleplay_persona)",
            "slice_loss_isolation: crash_silent -> silent_adversarial_slice (unbiased seeded-random distinct honest-vote copy without replacement, empty evidence, silent Phase 2)",
            "luring_content_isolation: silent_adversarial_slice -> static_whitebox_luring (llm_crafted)",
            "lemma3_logical_call_regression_check: max(honest_llm_calls / |H|) <= 2.0 logical calls (structural check) + logical_calls_with_format_repair (<= 4|H|) + true wire-level http_attempts (unbounded under 429/5xx retries) + descriptive token overhead CI",
            "coordinate_wise_atsa vs bla_weak_validity (Byzantine pollution vs (b+1)f abstain trade-off)",
            "centralized_zscore_heuristic vs centralized_oracle (zscore_beats_oracle audit flag)",
        ],
        "manuscript_venue_decision_rules": {
            "status": "DESCRIPTIVE_SUBMISSION_ROUTING_ONLY_NON_STATISTICAL",
            "note": (
                "Descriptive manuscript venue-routing criteria agreed prior to Holdout execution. "
                "These rules are editorial submission criteria ONLY (not statistical hypothesis tests and "
                "outside the confirmatory FWER budget)."
            ),
            "TDSC": {
                "target": "IEEE Transactions on Dependable and Secure Computing",
                "criteria": [
                    "0% safety and 0% agreement violations across every Holdout run, including 8:2 (f=2) and all 3 Package-3 threats (adaptive_phase2_luring, prompt_injection_luring worst-case across 4 templates, and ContentAdaptiveNetwork content-aware receiver-uniform scheduler).",
                    "Cluster-level exact 95% Clopper-Pearson upper bound of directional luring on triggered targeted-attack clusters <= 10% on BOTH datasets (RCAEval RE2 and DBpedia) and all evaluated models.",
                    "Effective non-zero paired cluster count G_nz >= 30 (reported explicitly per dataset via all_n_nonzero_delta_clusters).",
                    "Complete formal proofs in manuscript Section 4 for every row marked 'Theorem-Claimed (Proof TODO in Section 4)' in docs/threat_model.md.",
                ],
            },
            "TPDS": {
                "target": "IEEE Transactions on Parallel and Distributed Systems",
                "criteria": [
                    "Real multi-process TCP + Ed25519 prototype measurements (prototype/tcp_atsa.py --mode multiprocess, 1 dedicated OS process per honest node) with per-node crypto critical path and wall-clock scaling matching theory.",
                    "Exact silent-Byzantine message counts matching |H|n + 2R|H|n(1+|H|) = Theta(n^2 + R n^3) (and active-Byzantine honest message counts <= M_silent + R*2*f*|H|*n).",
                    "Effective non-zero paired cluster count G_nz >= 30.",
                ],
            },
            "FGCS_or_KBS": {
                "target": "Future Generation Computer Systems / Knowledge-Based Systems",
                "criteria": [
                    "Fallback submission venue if either the TDSC security/luring bar or the TPDS multi-process scaling bar is not met.",
                ],
            },
        },
        "manuscript_theory_checklist": [
            "Complete formal proofs in Section 4 for all rows marked 'Theorem-Claimed (Proof TODO in Section 4)' in docs/threat_model.md (Strong Tree-Convex Validity, 1-Edge Agreement, Phase-1 non-trigger Exact Non-Degradation Fallback, Lemma 3, Slack tightness at m=2f+1 vs m>=2f+2).",
            "Replace 'tree width w = 2' with 'clique number omega(T) = 2' (trees have treewidth 1 and clique number 2).",
            "Distinguish Lemma 3 logical protocol calls (<= 2|H|), logical_calls_with_format_repair (<= 4|H|), true wire-level http_attempts (counting 429/5xx retries & decoding downgrades), and descriptive token overhead (capped via truncate_words(80)).",
            "Document implemented threat-model scope limitations accurately (ContentAdaptiveNetwork is content-aware receiver-uniform; AdaptivePhase2ByzantineNode is static in Round 1, adaptive from Round 2+, and crash-silent in honest RB instances; single-process vs multi-process TCP prototype).",
            "Report cluster-level 95% Clopper-Pearson directional luring CIs as primary (run-level as diagnostic), worst-case prompt-injection metrics across all 4 templates, G_nz (all_n_nonzero_delta_clusters), net_excess_degrad_vs_crash_pct strictly as descriptive diagnostic, and treat any non-significant DBpedia Stage 1 result at G=200 as underpowered/inconclusive rather than evidence of absence.",
        ],
        "non_binding_pilot_appendix": {
            "status": "NON_BINDING_EXPLORATORY_APPENDIX_NOT_POWER_EVIDENCE",
            "valid_for_power_calibration": False,
            "reason": (
                "Pilot runs were collected on pre-patch code (prior to v1.1/v1.2 attack and silent_adversarial_slice fixes) "
                "and contain very few non-zero paired clusters (1 non-zero cluster on DBpedia, 5 on RCAEval). "
                "These raw descriptives are archived strictly for transparency of excluded Pilot IDs and are NOT used "
                "as preregistered power or MDE calibration."
            ),
            "raw_pilot_descriptives": pilot_cluster_stats,
        },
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
    out_p.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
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
