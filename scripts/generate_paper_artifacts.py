"""Aggregate multi-seed/multi-model ATSA benchmark logs with rigorous cluster/exact statistics.

Statistical guarantees implemented:
1. Parallel reporting of **All Samples** AND **Triggered Subset** for ``CPD``, ``Delta_CPD_vs_NR``,
   and ``Leaf_Acc``.
2. **Cluster Bootstrap** (10,000 resamples clustered by ``(dataset, sample_id)``) for 95% CIs on
   ``CPD`` and ``Delta_CPD_vs_NR`` (preventing pseudo-replication across configs/schemas/seeds).
3. Exact 95% **Clopper-Pearson** binomial confidence intervals for proportions including ``0/N``
   rates (``Luring_Rate_%``, ``Safety_Viol_%``, ``Agree_Viol_%``).
4. **Holm-Bonferroni** step-down multiple-testing adjustment across hypothesis tests.
5. Explicit separation of **Primary ATSA** (``atsa_unbalanced``) from Phase-1 ablations
   (``atsa_balanced``, ``atsa_no_peer_evidence``, ``atsa_no_projection``) and external baselines.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

PRIMARY_VARIANTS = ("atsa_unbalanced",)
STAGE1_KEY_SUFFIX: str = "atsa_unbalanced/all"
STAGE2_COMPARATOR_BASELINES = (
    "atsa_no_peer_evidence",
    "mad_then_phase2",
    "sync_mad",
    "embedding_filter_krum_tm",
)
STAGE2_FIXED_KEY_SUFFIXES: tuple[str, ...] = (
    "atsa_unbalanced/trig",
    *(
        f"atsa_vs_{comp}/{subset}"
        for comp in STAGE2_COMPARATOR_BASELINES
        for subset in ("all", "trig")
    ),
)
STAGE2_FIXED_FAMILY_SIZE: int = len(STAGE2_FIXED_KEY_SUFFIXES)  # strictly 9 per dataset

_REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST_PATH = _REPO_ROOT / "preregistration_manifest.json"


def canonicalize_config_id(raw: str) -> str:
    """Normalize quorum identifiers across manifest (``'5:1'``) and record (``'n5_f1'``) formats."""
    s = str(raw or "").strip()
    m_colon = re.fullmatch(r"(\d+)\s*:\s*(\d+)", s)
    if m_colon:
        return f"n{int(m_colon.group(1))}_f{int(m_colon.group(2))}"
    m_nf = re.fullmatch(r"[nN](\d+)_[fF](\d+)", s)
    if m_nf:
        return f"n{int(m_nf.group(1))}_f{int(m_nf.group(2))}"
    return s


def _normalize_attack_name(raw: str) -> str:
    """Normalize legacy attack aliases to canonical v1.5/v1.6 names."""
    s = str(raw or "").strip()
    if s == "none":
        return "crash_silent"
    if s == "adaptive_luring":
        return "static_whitebox_luring"
    return s


def load_primary_spec_from_manifest(
    manifest_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load and cross-check primary confirmatory filter parameters from ``preregistration_manifest.json``.

    Verifies that ``protocol_parameters`` and ``primary_endpoint_spec`` agree on quorum config,
    the 4 preregistered attacks, ``wait_mode``, and ``tau_by_dataset`` so constants never drift
    silently from the frozen manifest.
    """
    path = Path(manifest_path) if manifest_path is not None else DEFAULT_MANIFEST_PATH
    if not path.is_file():
        raise FileNotFoundError(
            f"Preregistration manifest not found at '{path.resolve()}'. "
            "Confirmatory primary filter parameters must be loaded and cross-checked against it."
        )
    manifest = json.loads(path.read_text(encoding="utf-8"))
    pp = manifest.get("protocol_parameters")
    pes = manifest.get("primary_endpoint_spec")
    if not isinstance(pp, dict) or not isinstance(pes, dict):
        raise ValueError(
            f"Manifest '{path}' must contain both 'protocol_parameters' and 'primary_endpoint_spec'."
        )

    pp_quorum = str(pp.get("primary_quorum_config", "")).strip()
    pes_quorum = str(pes.get("quorum_config", "")).strip()
    if not pp_quorum or not pes_quorum:
        raise ValueError(
            f"Manifest '{path}' is missing primary quorum config in protocol_parameters/primary_endpoint_spec."
        )
    pp_cfg_id = canonicalize_config_id(pp_quorum)
    pes_cfg_id = canonicalize_config_id(pes_quorum)
    if pp_cfg_id != pes_cfg_id:
        raise ValueError(
            f"Manifest mismatch between protocol_parameters.primary_quorum_config={pp_quorum!r} "
            f"({pp_cfg_id!r}) and primary_endpoint_spec.quorum_config={pes_quorum!r} ({pes_cfg_id!r})."
        )

    pp_attacks = tuple(_normalize_attack_name(a) for a in (pp.get("attacks") or []))
    pes_attacks = tuple(_normalize_attack_name(a) for a in (pes.get("attacks") or []))
    if not pp_attacks or pp_attacks != pes_attacks:
        raise ValueError(
            f"Manifest mismatch between protocol_parameters.attacks={list(pp_attacks)} "
            f"and primary_endpoint_spec.attacks={list(pes_attacks)}."
        )

    pp_wait = str(pp.get("wait_mode", "")).strip()
    pes_wait = str(pes.get("wait_mode", "")).strip()
    if not pp_wait or pp_wait != pes_wait:
        raise ValueError(
            f"Manifest mismatch between protocol_parameters.wait_mode={pp_wait!r} "
            f"and primary_endpoint_spec.wait_mode={pes_wait!r}."
        )

    pp_tau = {str(k): int(v) for k, v in (pp.get("tau_by_dataset") or {}).items()}
    pes_tau = {str(k): int(v) for k, v in (pes.get("tau_by_dataset") or {}).items()}
    if not pp_tau or pp_tau != pes_tau:
        raise ValueError(
            f"Manifest mismatch between protocol_parameters.tau_by_dataset={pp_tau} "
            f"and primary_endpoint_spec.tau_by_dataset={pes_tau}."
        )

    return {
        "manifest_path": str(path),
        "schema_version": str(manifest.get("schema_version", "unknown")),
        "primary_quorum_spec": pes_quorum,
        "primary_config_id": pes_cfg_id,
        "primary_attacks": pes_attacks,
        "primary_wait_mode": pes_wait,
        "primary_tau_by_dataset": pes_tau,
    }


_MANIFEST_PRIMARY_SPEC = load_primary_spec_from_manifest()
# Primary confirmatory constants loaded directly from preregistration_manifest.json:
# - PRIMARY_QUORUM_SPEC == "5:1" (manifest notation)
# - PRIMARY_CONFIG_ID   == "n5_f1" (actual config_id written by QuorumSpec(5, 1).config_id in records)
# - PRIMARY_ATTACKS     == ("crash_silent", "silent_adversarial_slice", "static_whitebox_luring", "trigger_spam")
# - PRIMARY_WAIT_MODE   == "strict"
PRIMARY_QUORUM_SPEC: str = _MANIFEST_PRIMARY_SPEC["primary_quorum_spec"]
PRIMARY_CONFIG_ID: str = _MANIFEST_PRIMARY_SPEC["primary_config_id"]
PRIMARY_ATTACKS: tuple[str, ...] = _MANIFEST_PRIMARY_SPEC["primary_attacks"]
PRIMARY_WAIT_MODE: str = _MANIFEST_PRIMARY_SPEC["primary_wait_mode"]
PRIMARY_TAU_BY_DATASET: dict[str, int] = dict(_MANIFEST_PRIMARY_SPEC["primary_tau_by_dataset"])
EXPLORATORY_DIAGNOSTIC_VARIANTS = (
    "atsa_balanced",
    "atsa_no_projection",
)
ABLATION_VARIANTS = (
    "atsa_balanced",
    "atsa_no_peer_evidence",
    "atsa_no_projection",
)
BASELINE_VARIANTS = (
    "nowak_rybicki_pure",
    "majority_vote",
    "sync_mad",
    "mad_then_phase2",
    "bla_weak_validity",
    "coordinate_wise_atsa",
    "embedding_filter_krum_tm",
)
CENTRALIZED_REFERENCE_VARIANTS = (
    "centralized_oracle",
    "centralized_zscore_heuristic",
)
VARIANT_ORDER = (
    PRIMARY_VARIANTS
    + ABLATION_VARIANTS
    + BASELINE_VARIANTS
    + CENTRALIZED_REFERENCE_VARIANTS
)

VARIANT_DISPLAY = {
    "atsa_unbalanced": "ATSA (Primary)",
    "atsa_balanced": "ATSA-Balanced (Token Compress.)",
    "atsa_no_peer_evidence": "ATSA w/o Peer Evid. (Self-Refine)",
    "atsa_no_projection": "ATSA w/o Projection",
    "nowak_rybicki_pure": "Nowak--Rybicki Pure",
    "majority_vote": "Majority Vote",
    "sync_mad": "Sync-MAD",
    "mad_then_phase2": "MAD + Phase 2",
    "bla_weak_validity": "BLA (Weak Validity)",
    "coordinate_wise_atsa": "Coord.-Wise ATSA ($k=3$)",
    "embedding_filter_krum_tm": "Emb.-Filter (Krum / TM)",
    "centralized_oracle": "Centralized Oracle (Ref.)",
    "centralized_zscore_heuristic": "Centralized Z-Score (0-LLM Ref.)",
}

PALETTE = {
    "atsa_unbalanced": "#0072B2",
    "atsa_balanced": "#009E73",
    "atsa_balanced_1": "#009E73",
    "atsa_balanced_2": "#56B4E9",
    "atsa_no_peer_evidence": "#999999",
    "atsa_no_projection": "#F0E442",
    "nowak_rybicki_pure": "#D55E00",
    "majority_vote": "#CC79A7",
    "sync_mad": "#E69F00",
    "mad_then_phase2": "#A6761D",
    "bla_weak_validity": "#E69F00",
    "coordinate_wise_atsa": "#56B4E9",
    "embedding_filter_krum_tm": "#CC79A7",
    "centralized_zscore_heuristic": "#7F7F7F",
    "centralized_oracle": "#333333",
}

ATTACK_DISPLAY = {
    "crash_silent": "Crash-Silent",
    "silent_adversarial_slice": "Silent-Slice",
    "out_of_hull": "Out-of-Hull",
    "valid_but_wrong_luring": "Luring",
    "static_whitebox_luring": "Whitebox-Luring",
    "equivocation": "Equivocation",
    "trigger_spam": "Trigger-Spam",
    "adaptive_phase2_luring": "Adaptive-P2",
    "prompt_injection_luring": "Prompt-Injection",
}
TARGETED_ATTACKS = frozenset(
    {
        "out_of_hull",
        "valid_but_wrong_luring",
        "static_whitebox_luring",
        "equivocation",
        "trigger_spam",
        "adaptive_phase2_luring",
        "prompt_injection_luring",
    }
)


def _configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "figure.dpi": 150,
            "savefig.dpi": 300,
        }
    )


def load_benchmark_records(results_dirs: Sequence[str | Path]) -> list[dict[str, Any]]:
    """Load and merge ``full_summary.jsonl`` (or ``pilot_summary.jsonl``) from one or more paths."""
    records: list[dict[str, Any]] = []
    for raw_dir in results_dirs:
        p = Path(raw_dir)
        if not p.exists():
            raise FileNotFoundError(f"Results path not found: '{p.resolve()}'.")
        files: list[Path] = []
        if p.is_file():
            files = [p]
        else:
            for fname in ("full_summary.jsonl", "pilot_summary.jsonl"):
                cand = p / fname
                if cand.is_file():
                    files.append(cand)
        if not files:
            raise FileNotFoundError(
                f"No full_summary.jsonl or pilot_summary.jsonl found in '{p.resolve()}'."
            )
        for fp in files:
            with fp.open("r", encoding="utf-8") as fh:
                for line in fh:
                    s = line.strip()
                    if not s:
                        continue
                    rec = json.loads(s)
                    # Normalize legacy names cleanly for unified tables/figures
                    if rec.get("variant") == "hcsc_embedding":
                        rec["variant"] = "embedding_filter_krum_tm"
                    elif rec.get("variant") == "zscore_heuristic":
                        rec["variant"] = "centralized_zscore_heuristic"
                    if rec.get("attack") == "none":
                        rec["attack"] = "crash_silent"
                    elif rec.get("attack") == "adaptive_luring":
                        rec["attack"] = "static_whitebox_luring"
                    rec.setdefault("suite", "main")
                    rec.setdefault("wait_mode", "strict")
                    rec.setdefault("noise_level", 0.0)
                    rec.setdefault("model_tag", "default")
                    rec.setdefault("leaf_acc", 1.0 if float(rec.get("cpd", 0.0)) >= 0.9999 else 0.0)
                    rec.setdefault("deep_wrong_rate", 0.0)
                    rec.setdefault("byzantine_pollution_rate", 0.0)
                    rec.setdefault(
                        "total_tokens",
                        int(rec.get("prompt_tokens", 0)) + int(rec.get("completion_tokens", 0)),
                    )
                    rec.setdefault("source_dir", str(p))
                    records.append(rec)
    return records


# ---------------------------------------------------------------------------
# Rigorous statistical inference helpers
# ---------------------------------------------------------------------------


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact 95% Clopper-Pearson binomial confidence interval (returns fractions in ``[0, 1]``).

    Handles ``0/N`` and ``N/N`` boundary proportions cleanly via the Beta inverse CDF.
    """
    if n <= 0:
        return 0.0, 1.0
    k_clamped = max(0, min(int(k), int(n)))
    low = 0.0 if k_clamped == 0 else float(stats.beta.ppf(alpha / 2.0, k_clamped, n - k_clamped + 1))
    high = (
        1.0
        if k_clamped == n
        else float(stats.beta.ppf(1.0 - alpha / 2.0, k_clamped + 1, n - k_clamped))
    )
    return low, high


def holm_bonferroni_adjust(p_values: Mapping[str, float]) -> dict[str, float]:
    """Holm-Bonferroni step-down multiple-comparison adjustment with monotonicity enforcement."""
    if not p_values:
        return {}
    ordered = sorted(p_values.items(), key=lambda kv: (float(kv[1]), kv[0]))
    m = len(ordered)
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for idx, (key, raw_p) in enumerate(ordered):
        mult = m - idx
        adj = min(1.0, max(0.0, float(raw_p)) * mult)
        running_max = max(running_max, adj)
        adjusted[key] = running_max
    return adjusted


def _normalize_model_id(raw_model: str) -> str:
    """Canonicalize harmless gateway aliases (provider prefixes and ``:free``/``-free`` tier tags).

    Matches ``src.llm_client.normalize_model_id`` without importing ``openai`` so artifact generation
    remains standalone. Preserves version and date snapshot suffixes so true model swaps are caught.
    """
    s = str(raw_model or "").strip().lower()
    if not s:
        return ""
    if "/" in s:
        s = s.rsplit("/", 1)[-1]
    for suffix in (":free", "-free"):
        if s.endswith(suffix) and len(s) > len(suffix):
            s = s[: -len(suffix)]
    return s.strip()


def expected_stage1_keys(datasets_present: Sequence[str]) -> list[str]:
    """Return the fixed Stage 1 hypothesis keys (one per dataset: ``{ds}/atsa_unbalanced/all``)."""
    return [f"{ds}/{STAGE1_KEY_SUFFIX}" for ds in datasets_present]


def expected_stage2_keys_for_dataset(ds: str) -> list[str]:
    """Return the fixed Stage 2 Holm family keys (strictly m2 = 9) for dataset ``ds``."""
    return [f"{ds}/{suf}" for suf in STAGE2_FIXED_KEY_SUFFIXES]


def hierarchical_gatekeeping_adjust(
    raw_p_family: Mapping[str, float],
    datasets_present: Sequence[str],
    alpha: float = 0.05,
    per_model_raw_p: Mapping[str, Mapping[str, float]] | None = None,
    strict: bool = False,
) -> dict[str, Any]:
    """Experiment-wide two-stage parallel-split serial gatekeeping with multi-model intersection-union.

    Primary confirmatory standard (preregistration v1.5, strong-sense FWER <= alpha across all D datasets
    and all confirmatory models M under EVERY partial-null configuration):
    - Multi-model intersection-union replication rule (when ``per_model_raw_p`` is provided):
      for every hypothesis ``h`` and dataset ``d``,
      ``p_iu(h, d) = max_{m in M} p_m(h, d)``,
      where each ``p_m(h, d) = max(p_cluster_bootstrap_10k, p_wilcoxon)`` (and missing keys/models default to 1.0).
      The claim "ATSA improves" holds ONLY when EVERY confirmatory model passes.
    - Let ``D = max(1, len(datasets_present))`` (``D = 2`` for joint RCAEval + DBpedia; ``D = 1`` for a single dataset).
    - Stage 1 (Primary Confirmatory Gate per dataset ``d``, budget ``alpha / D``; strictly 2 hypotheses across D=2):
      ``p_adj(H_{1,d}) = min(1.0, D * p_iu(d / atsa_unbalanced / all))``.
      If a Stage 1 key is missing, it is assigned ``p = 1.0`` and Stage 2 does not open for that dataset.
    - Stage 2 (Secondary Directional Holm Family per dataset ``d``, FIXED ``m_2 = 9``, gated on Stage 1):
      Always evaluated over the 9 predefined keys ``STAGE2_FIXED_KEY_SUFFIXES`` per dataset regardless of
      missing comparators or missing triggered subsets:
      ``p_adj(H_{2,d,j}) = max(p_adj(H_{1,d}), min(1.0, D * p_Holm_Stage2_d(H_{2,d,j})))``.
      Any missing key is padded with ``p = 1.0`` and listed in ``missing_keys`` (never dropped, so Holm
      thresholds ``alpha_stage2 / (9 - k + 1)`` never loosen). When ``strict=True``, any missing Stage 1 or
      Stage 2 key raises ``ValueError``.

    Proof of exact strong-sense experiment-wide FWER <= alpha:
    Taking ``max_m p_m`` is an intersection-union test (Berger 1982) that preserves level <= alpha/D
    without inflating FWER; within each dataset ``d``, serial gatekeeping over the fixed Stage 2 family
    (``m_2 = 9``) controls dataset FWER <= alpha/D; by Boole's inequality across the D datasets, total
    FWER <= sum_d (alpha / D) = alpha under all null configs.
    """
    d_count = max(1, len(datasets_present))
    fixed_s1_keys = expected_stage1_keys(datasets_present)
    fixed_s2_by_ds: dict[str, list[str]] = {
        ds: expected_stage2_keys_for_dataset(ds) for ds in datasets_present
    }
    all_fixed_keys: list[str] = []
    for ds in datasets_present:
        all_fixed_keys.append(f"{ds}/{STAGE1_KEY_SUFFIX}")
        all_fixed_keys.extend(fixed_s2_by_ds[ds])

    def _run_single_gatekeeping(p_map: Mapping[str, float]) -> dict[str, Any]:
        exp_adj: dict[str, float] = {}
        pds_adj: dict[str, float] = {}
        s1_exp: dict[str, bool] = {}
        s1_pds: dict[str, bool] = {}
        fixed_padded_all: dict[str, float] = {}

        for ds in datasets_present:
            gate_key = f"{ds}/{STAGE1_KEY_SUFFIX}"
            p_gate_raw = float(p_map.get(gate_key, 1.0))
            p_gate_exp = min(1.0, p_gate_raw * d_count)
            pds_adj[gate_key] = p_gate_raw
            exp_adj[gate_key] = p_gate_exp
            s1_pds[ds] = bool(p_gate_raw < alpha)
            s1_exp[ds] = bool(p_gate_exp < alpha)
            fixed_padded_all[gate_key] = p_gate_raw

            # Fixed m2 = 9 Stage 2 family regardless of missing keys in input data
            sec_raw = {k: float(p_map.get(k, 1.0)) for k in fixed_s2_by_ds[ds]}
            assert len(sec_raw) == STAGE2_FIXED_FAMILY_SIZE
            for k, v in sec_raw.items():
                fixed_padded_all[k] = v

            sec_holm = holm_bonferroni_adjust(sec_raw)
            for k, adj_p in sec_holm.items():
                pds_adj[k] = max(p_gate_raw, adj_p)
                exp_adj[k] = max(p_gate_exp, min(1.0, adj_p * d_count))

        return {
            "exp_wide": exp_adj,
            "per_ds": pds_adj,
            "s1_exp": s1_exp,
            "s1_per_ds": s1_pds,
            "flat_holm": holm_bonferroni_adjust(fixed_padded_all),
        }

    missing_keys_set: set[str] = set()
    if per_model_raw_p:
        model_names = list(per_model_raw_p.keys())
        max_over_models: dict[str, float] = {}
        for k in all_fixed_keys:
            if any(k not in per_model_raw_p[m] for m in model_names):
                missing_keys_set.add(k)
            max_over_models[k] = max(float(per_model_raw_p[m].get(k, 1.0)) for m in model_names)
        missing_keys = sorted(missing_keys_set)
        if strict and missing_keys:
            raise ValueError(
                f"Strict confirmatory gatekeeping failed: missing {len(missing_keys)} required "
                f"Stage 1/Stage 2 key(s): {missing_keys}"
            )
        per_model_gatekeeping: dict[str, dict[str, float]] = {
            m: _run_single_gatekeeping(per_model_raw_p[m])["exp_wide"]
            for m in model_names
        }
        per_model_stage1_passed: dict[str, dict[str, bool]] = {
            m: _run_single_gatekeeping(per_model_raw_p[m])["s1_exp"]
            for m in model_names
        }
        effective_p_map: Mapping[str, float] = max_over_models
    else:
        model_names = []
        max_over_models = {}
        for k in all_fixed_keys:
            if k not in raw_p_family:
                missing_keys_set.add(k)
                max_over_models[k] = 1.0
            else:
                max_over_models[k] = float(raw_p_family[k])
        missing_keys = sorted(missing_keys_set)
        if strict and missing_keys:
            raise ValueError(
                f"Strict confirmatory gatekeeping failed: missing {len(missing_keys)} required "
                f"Stage 1/Stage 2 key(s): {missing_keys}"
            )
        per_model_gatekeeping = {}
        per_model_stage1_passed = {}
        effective_p_map = max_over_models

    main_gate = _run_single_gatekeeping(effective_p_map)
    return {
        "datasets_in_experiment_wide_split": d_count,
        "stage1_hypotheses": list(fixed_s1_keys),
        "stage2_family_size_m2": STAGE2_FIXED_FAMILY_SIZE,
        "stage2_hypotheses_by_dataset": {ds: list(fixed_s2_by_ds[ds]) for ds in datasets_present},
        "missing_keys": missing_keys,
        "strict_mode": bool(strict),
        "confirmatory_models_evaluated": model_names,
        "per_model_raw_p_values": (
            {m: {k: float(v) for k, v in pm.items()} for m, pm in per_model_raw_p.items()}
            if per_model_raw_p
            else {}
        ),
        "per_model_gatekeeping_p_values": per_model_gatekeeping,
        "per_model_stage1_gate_passed": per_model_stage1_passed,
        "max_over_models_raw_p_values": max_over_models,
        "hierarchical_gatekeeping_p_values": main_gate["exp_wide"],
        "experiment_wide_gatekeeping_p_values": main_gate["exp_wide"],
        "per_dataset_gatekeeping_p_values": main_gate["per_ds"],
        "stage1_gate_passed_by_dataset": main_gate["s1_exp"],
        "stage1_gate_passed_per_dataset_unsplit": main_gate["s1_per_ds"],
        "flat_holm_bonferroni_p_values": main_gate["flat_holm"],
    }


def audit_response_models(
    records: Sequence[Mapping[str, Any]],
    results_dirs: Sequence[str | Path],
) -> dict[str, Any]:
    """Verify server-returned ``response_model`` consistency across summary, call logs, and caches.

    Flags silent mid-run backend model rotation (e.g., on ``-free`` routers) whenever any single
    non-heterogeneous ``model_tag`` or single-model results directory observes >1 distinct non-empty
    ``response_model``.
    """
    by_model_tag: dict[str, Counter[str]] = defaultdict(Counter)
    by_source_dir: dict[str, Counter[str]] = defaultdict(Counter)
    dir_requested_tags: dict[str, set[str]] = defaultdict(set)

    # 1. Inspect full_summary.jsonl records
    for rec in records:
        mtag = str(rec.get("model_tag", "default"))
        src = str(rec.get("source_dir", "unknown"))
        dir_requested_tags[src].add(mtag)
        rmodels = rec.get("response_models")
        if isinstance(rmodels, (list, tuple)):
            for rm in rmodels:
                s = str(rm).strip()
                if s:
                    by_model_tag[mtag][s] += 1
                    by_source_dir[src][s] += 1
        elif isinstance(rec.get("response_model"), str) and rec["response_model"].strip():
            s = rec["response_model"].strip()
            by_model_tag[mtag][s] += 1
            by_source_dir[src][s] += 1

    # 2. Inspect companion *_llm_calls.jsonl and all 5 cache JSONL files in each results directory
    companion_files = (
        "full_llm_calls.jsonl",
        "pilot_llm_calls.jsonl",
        "init_cache.jsonl",
        "refine_cache.jsonl",
        "attack_cache.jsonl",
        "oracle_cache.jsonl",
        "bla_cache.jsonl",
    )
    for raw_d in results_dirs:
        p = Path(raw_d)
        base_dir = p.parent if p.is_file() else p
        if not base_dir.is_dir():
            continue
        src_key = str(p)
        for fname in companion_files:
            fp = base_dir / fname
            if not fp.is_file():
                continue
            try:
                with fp.open("r", encoding="utf-8") as fh:
                    for line in fh:
                        s = line.strip()
                        if not s:
                            continue
                        obj = json.loads(s)
                        mtag = str(
                            obj.get("model_tag")
                            or obj.get("model")
                            or (
                                next(iter(dir_requested_tags[src_key]))
                                if len(dir_requested_tags[src_key]) == 1
                                else "default"
                            )
                        )
                        rm_single = obj.get("response_model")
                        if isinstance(rm_single, str) and rm_single.strip():
                            rm_clean = rm_single.strip()
                            by_source_dir[src_key][rm_clean] += 1
                            if mtag != "default" or len(dir_requested_tags[src_key]) <= 1:
                                by_model_tag[mtag][rm_clean] += 1
                        rm_list = obj.get("response_models")
                        if isinstance(rm_list, list):
                            for item in rm_list:
                                rm_clean = str(item).strip()
                                if rm_clean:
                                    by_source_dir[src_key][rm_clean] += 1
                                    if mtag != "default" or len(dir_requested_tags[src_key]) <= 1:
                                        by_model_tag[mtag][rm_clean] += 1
            except (OSError, json.JSONDecodeError):
                continue

    inconsistent_groups: list[dict[str, Any]] = []
    tag_report: dict[str, Any] = {}
    for mtag, cnt in sorted(by_model_tag.items()):
        observed = sorted(cnt.keys())
        canonical_map: dict[str, list[str]] = defaultdict(list)
        for raw_m in observed:
            canonical_map[_normalize_model_id(raw_m)].append(raw_m)
        canonical_models = sorted(k for k in canonical_map.keys() if k)
        is_hetero = mtag.startswith("hetero:")
        consistent = is_hetero or len(canonical_models) <= 1
        tag_report[mtag] = {
            "observed_response_models": observed,
            "canonical_response_models": canonical_models,
            "raw_alias_variants_seen": len(observed) > len(canonical_models),
            "counts": dict(sorted(cnt.items())),
            "is_heterogeneous_profile": is_hetero,
            "consistent": consistent,
        }
        if not consistent:
            inconsistent_groups.append(
                {
                    "scope": "model_tag",
                    "key": mtag,
                    "observed_response_models": observed,
                    "canonical_response_models": canonical_models,
                    "counts": dict(sorted(cnt.items())),
                }
            )

    dir_report: dict[str, Any] = {}
    for src_key, cnt in sorted(by_source_dir.items()):
        observed = sorted(cnt.keys())
        canonical_models = sorted({_normalize_model_id(m) for m in observed if _normalize_model_id(m)})
        req_tags = sorted(dir_requested_tags.get(src_key, set()))
        is_multi_intentional = len(req_tags) > 1 or any(t.startswith("hetero:") for t in req_tags)
        consistent = is_multi_intentional or len(canonical_models) <= 1
        dir_report[src_key] = {
            "requested_model_tags": req_tags,
            "observed_response_models": observed,
            "canonical_response_models": canonical_models,
            "raw_alias_variants_seen": len(observed) > len(canonical_models),
            "counts": dict(sorted(cnt.items())),
            "consistent": consistent,
        }
        if not consistent:
            inconsistent_groups.append(
                {
                    "scope": "results_dir",
                    "key": src_key,
                    "observed_response_models": observed,
                    "canonical_response_models": canonical_models,
                    "counts": dict(sorted(cnt.items())),
                }
            )

    return {
        "ok": len(inconsistent_groups) == 0,
        "by_model_tag": tag_report,
        "by_source_dir": dir_report,
        "inconsistent_groups": inconsistent_groups,
    }


def cluster_bootstrap_ci(
    cluster_to_values: Mapping[Any, Sequence[float]],
    n_bootstrap: int = 10_000,
    seed: int = 42,
) -> dict[str, float]:
    """Cluster bootstrap (10,000 resamples) over independent ``sample_id`` clusters.

    Aggregates within-cluster means first so correlated observations across tree schemas,
    quorum configs, or seeds on the same ``sample_id`` are never treated as independent i.i.d. draws.
    """
    cluster_keys = sorted(cluster_to_values.keys(), key=str)
    cluster_means = np.asarray(
        [float(np.mean(cluster_to_values[k])) for k in cluster_keys if len(cluster_to_values[k]) > 0],
        dtype=np.float64,
    )
    g = int(cluster_means.size)
    if g == 0:
        return {
            "n_clusters": 0,
            "mean": 0.0,
            "std": 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "bootstrap_p": 1.0,
            "wilcoxon_p": 1.0,
        }

    point_mean = float(np.mean(cluster_means))
    cluster_std = float(np.std(cluster_means, ddof=1)) if g > 1 else 0.0

    if g == 1:
        return {
            "n_clusters": 1,
            "mean": point_mean,
            "std": 0.0,
            "ci_low": point_mean,
            "ci_high": point_mean,
            "bootstrap_p": 1.0,
            "wilcoxon_p": 1.0,
        }

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, g, size=(n_bootstrap, g))
    boot_means = np.mean(cluster_means[idx], axis=1)
    ci_low = float(np.percentile(boot_means, 2.5))
    ci_high = float(np.percentile(boot_means, 97.5))
    p_pos = float(np.mean(boot_means <= 0.0))
    p_neg = float(np.mean(boot_means >= 0.0))
    boot_p = min(1.0, 2.0 * min(p_pos, p_neg))

    non_zero = cluster_means[np.abs(cluster_means) > 1e-12]
    if non_zero.size >= 1:
        try:
            _, wilc_p = stats.wilcoxon(non_zero, zero_method="wilcox", alternative="two-sided")
            wilc_p = float(wilc_p) if not math.isnan(float(wilc_p)) else 1.0
        except ValueError:
            wilc_p = 1.0
    else:
        wilc_p = 1.0

    return {
        "n_clusters": g,
        "mean": point_mean,
        "std": cluster_std,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "bootstrap_p": boot_p,
        "wilcoxon_p": wilc_p,
    }


def paired_significance_tests(
    diffs: Sequence[float],
    n_bootstrap: int = 10_000,
    seed: int = 42,
) -> dict[str, float]:
    """Convenience wrapper treating each diff entry as its own cluster."""
    cmap = {i: [float(v)] for i, v in enumerate(diffs)}
    res = cluster_bootstrap_ci(cmap, n_bootstrap=n_bootstrap, seed=seed)
    return {
        "n_pairs": int(res["n_clusters"]),
        "mean_diff": res["mean"],
        "ci_low": res["ci_low"],
        "ci_high": res["ci_high"],
        "bootstrap_p": res["bootstrap_p"],
        "wilcoxon_p": res["wilcoxon_p"],
    }


def _pair_key(rec: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        str(rec.get("suite", "main")),
        str(rec["dataset"]),
        str(rec["schema_name"]),
        str(rec["sample_id"]),
        str(rec["config_id"]),
        str(rec.get("wait_mode", "strict")),
        int(rec.get("tau", 0)),
        str(rec["attack"]),
        int(rec["seed"]),
        str(rec.get("model_tag", "default")),
        round(float(rec.get("noise_level", 0.0)), 4),
    )


def _cluster_id(rec: Mapping[str, Any]) -> tuple[str, str]:
    return (str(rec["dataset"]), str(rec["sample_id"]))


def _mean_std(vals: Sequence[float]) -> tuple[float, float]:
    if not vals:
        return 0.0, 0.0
    arr = np.asarray(vals, dtype=np.float64)
    return float(np.mean(arr)), (float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0)


def _latex_escape(text: str) -> str:
    return (
        text.replace("\\", r"\textbackslash{}")
        .replace("_", r"\_")
        .replace("%", r"\%")
        .replace("&", r"\&")
    )


def _sig_stars(adj_p: float, delta: float) -> str:
    if delta <= 0.0:
        return ""
    if adj_p < 0.01:
        return "^{**}"
    if adj_p < 0.05:
        return "^{*}"
    return ""


def _summarize_variant_subset(
    v_recs: list[dict[str, Any]],
    nr_by_key: Mapping[tuple[Any, ...], float],
    nr_dist_by_key: Mapping[tuple[Any, ...], float | None] | None = None,
    triggered_pair_keys: set[tuple[Any, ...]] | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    if not v_recs:
        return {
            "n_runs": 0,
            "n_clusters": 0,
            "n_nonzero_delta_clusters": 0,
            "cpd_ci": cluster_bootstrap_ci({}, seed=seed),
            "delta_ci": cluster_bootstrap_ci({}, seed=seed),
            "leaf_pct": 0.0,
            "deep_wrong_pct": 0.0,
            "safety_k": 0,
            "safety_pct": 0.0,
            "safety_cp": (0.0, 1.0),
            "cluster_safety_k": 0,
            "cluster_safety_n": 0,
            "cluster_safety_pct": 0.0,
            "cluster_safety_cp": (0.0, 1.0),
            "agree_k": 0,
            "agree_pct": 0.0,
            "agree_cp": (0.0, 1.0),
            "lured_k": 0,
            "lured_n": 0,
            "luring_pct": 0.0,
            "luring_cp": (0.0, 1.0),
            "cluster_lured_k": 0,
            "cluster_lured_n": 0,
            "cluster_luring_pct": 0.0,
            "cluster_luring_cp": (0.0, 1.0),
            "crash_trig_degrad_k": 0,
            "crash_trig_degrad_n": 0,
            "crash_trig_degrad_pct": 0.0,
            "adv_trig_degrad_k": 0,
            "adv_trig_degrad_n": 0,
            "adv_trig_degrad_pct": 0.0,
            "net_excess_degrad_vs_crash_pct": 0.0,
            "avg_calls": 0.0,
            "max_calls_per_honest": 0.0,
            "tot_tokens": 0,
        }

    n_r = len(v_recs)
    cpd_by_cluster: dict[tuple[str, str], list[float]] = defaultdict(list)
    delta_by_cluster: dict[tuple[str, str], list[float]] = defaultdict(list)
    lured_by_cluster: dict[tuple[str, str], list[bool]] = defaultdict(list)
    safety_by_cluster: dict[tuple[str, str], list[bool]] = defaultdict(list)
    lured_k = 0
    lured_n = 0
    crash_deg_k = 0
    crash_deg_n = 0
    adv_deg_k = 0
    adv_deg_n = 0

    for r in v_recs:
        cid = _cluster_id(r)
        c_val = float(r["cpd"])
        cpd_by_cluster[cid].append(c_val)
        safety_by_cluster[cid].append(bool(r.get("safety_viol")))
        pk = _pair_key(r)
        atk = str(r.get("attack", ""))
        is_trig = (
            (pk in triggered_pair_keys)
            if triggered_pair_keys is not None
            else bool(r.get("structural_triggered", r.get("triggered", False)))
        )

        if pk in nr_by_key:
            nr_val = nr_by_key[pk]
            delta_by_cluster[cid].append(c_val - nr_val)
            if is_trig and r.get("variant") != "nowak_rybicki_pure":
                degraded = c_val < nr_val - 1e-12
                if atk == "crash_silent":
                    crash_deg_n += 1
                    if degraded:
                        crash_deg_k += 1
                elif atk in TARGETED_ATTACKS:
                    adv_deg_n += 1
                    if degraded:
                        adv_deg_k += 1

        # Directional luring: evaluated STRICTLY on triggered targeted adversarial runs by
        # checking whether mean tree distance to the attacker's v_target strictly decreased vs NR.
        # Primary CI is computed at the unique (dataset, sample_id) cluster level (any triggered run lured);
        # run-level counts/CIs are retained as secondary diagnostic.
        if is_trig and atk in TARGETED_ATTACKS and r.get("variant") != "nowak_rybicki_pure":
            d_self = r.get("mean_dist_to_attack_target")
            d_nr = nr_dist_by_key.get(pk) if nr_dist_by_key is not None else None
            if d_self is not None and d_nr is not None:
                is_lured = float(d_self) < float(d_nr) - 1e-12
                lured_n += 1
                if is_lured:
                    lured_k += 1
                lured_by_cluster[cid].append(is_lured)
            elif "mean_dist_to_attack_target" not in r and pk in nr_by_key:
                # Backward-compatible fallback for legacy JSONL logs without target-distance fields
                is_lured = bool(r.get("lured"))
                lured_n += 1
                if is_lured:
                    lured_k += 1
                lured_by_cluster[cid].append(is_lured)

    cpd_ci = cluster_bootstrap_ci(cpd_by_cluster, n_bootstrap=10_000, seed=seed)
    delta_ci = cluster_bootstrap_ci(delta_by_cluster, n_bootstrap=10_000, seed=seed + 1)
    n_nonzero_delta_clusters = sum(
        1 for vals in delta_by_cluster.values() if vals and abs(float(np.mean(vals))) > 1e-12
    )
    cluster_lured_n = len(lured_by_cluster)
    cluster_lured_k = sum(1 for vals in lured_by_cluster.values() if any(vals))
    cluster_luring_pct = (
        (100.0 * cluster_lured_k / cluster_lured_n) if cluster_lured_n > 0 else 0.0
    )
    cluster_luring_cp = (
        clopper_pearson_ci(cluster_lured_k, cluster_lured_n)
        if cluster_lured_n > 0
        else (0.0, 1.0)
    )

    safety_k = sum(1 for r in v_recs if r.get("safety_viol"))
    cluster_safety_n = len(safety_by_cluster)
    cluster_safety_k = sum(1 for vals in safety_by_cluster.values() if any(vals))
    cluster_safety_pct = (
        (100.0 * cluster_safety_k / cluster_safety_n) if cluster_safety_n > 0 else 0.0
    )
    cluster_safety_cp = (
        clopper_pearson_ci(cluster_safety_k, cluster_safety_n)
        if cluster_safety_n > 0
        else (0.0, 1.0)
    )
    agree_k = sum(1 for r in v_recs if r.get("agree_viol"))
    leaf_pct = 100.0 * float(np.mean([float(r.get("leaf_acc", 0.0)) for r in v_recs]))
    dw_pct = 100.0 * float(np.mean([float(r.get("deep_wrong_rate", 0.0)) for r in v_recs]))
    per_run_calls = [
        float(r.get("honest_llm_calls", 0)) / max(1, int(r.get("honest_count", 1)))
        for r in v_recs
    ]
    avg_calls = float(np.mean(per_run_calls))
    max_calls = float(max(per_run_calls)) if per_run_calls else 0.0
    tot_tokens = int(sum(int(r.get("total_tokens", 0)) for r in v_recs))
    crash_deg_pct = (100.0 * crash_deg_k / crash_deg_n) if crash_deg_n > 0 else 0.0
    adv_deg_pct = (100.0 * adv_deg_k / adv_deg_n) if adv_deg_n > 0 else 0.0

    return {
        "n_runs": n_r,
        "n_clusters": int(cpd_ci["n_clusters"]),
        "n_nonzero_delta_clusters": int(n_nonzero_delta_clusters),
        "cpd_ci": cpd_ci,
        "delta_ci": delta_ci,
        "leaf_pct": leaf_pct,
        "deep_wrong_pct": dw_pct,
        "safety_k": safety_k,
        "safety_pct": 100.0 * safety_k / n_r,
        "safety_cp": clopper_pearson_ci(safety_k, n_r),
        "cluster_safety_k": cluster_safety_k,
        "cluster_safety_n": cluster_safety_n,
        "cluster_safety_pct": cluster_safety_pct,
        "cluster_safety_cp": cluster_safety_cp,
        "agree_k": agree_k,
        "agree_pct": 100.0 * agree_k / n_r,
        "agree_cp": clopper_pearson_ci(agree_k, n_r),
        "lured_k": lured_k,
        "lured_n": lured_n,
        "luring_pct": (100.0 * lured_k / lured_n) if lured_n > 0 else 0.0,
        "luring_cp": clopper_pearson_ci(lured_k, lured_n) if lured_n > 0 else (0.0, 1.0),
        "cluster_lured_k": cluster_lured_k,
        "cluster_lured_n": cluster_lured_n,
        "cluster_luring_pct": cluster_luring_pct,
        "cluster_luring_cp": cluster_luring_cp,
        "crash_trig_degrad_k": crash_deg_k,
        "crash_trig_degrad_n": crash_deg_n,
        "crash_trig_degrad_pct": crash_deg_pct,
        "adv_trig_degrad_k": adv_deg_k,
        "adv_trig_degrad_n": adv_deg_n,
        "adv_trig_degrad_pct": adv_deg_pct,
        "net_excess_degrad_vs_crash_pct": adv_deg_pct - crash_deg_pct,
        "avg_calls": avg_calls,
        "max_calls_per_honest": max_calls,
        "tot_tokens": tot_tokens,
    }


# ---------------------------------------------------------------------------
# 1. table_main.tex (Parallel All Samples & Triggered Subset + Cluster CI + CP + Holm)
# ---------------------------------------------------------------------------


def _get_triggered_pair_keys(records: Sequence[Mapping[str, Any]]) -> set[tuple[Any, ...]]:
    """Return canonical shared Triggered Subset keys (preferring explicit ``structural_triggered``)."""
    has_structural = any("structural_triggered" in r for r in records)
    if has_structural:
        return {_pair_key(r) for r in records if r.get("structural_triggered")}
    return {
        _pair_key(r)
        for r in records
        if str(r.get("variant", "")).startswith("atsa_") and r.get("triggered")
    }


def filter_confirmatory_main_records(
    records: Sequence[Mapping[str, Any]],
    *,
    primary_config_id: str = PRIMARY_CONFIG_ID,
    primary_attacks: Sequence[str] = PRIMARY_ATTACKS,
    primary_wait_mode: str = PRIMARY_WAIT_MODE,
    primary_tau_by_dataset: Mapping[str, int] = PRIMARY_TAU_BY_DATASET,
    strict: bool = False,
) -> dict[str, Any]:
    """Strictly separate in-spec confirmatory ``suite == 'main'`` records from out-of-spec records.

    Confirmatory inference (Stage 1 and Stage 2) MUST ONLY use records satisfying ALL of:
    1. ``suite == "main"``
    2. ``canonicalize_config_id(config_id) == canonicalize_config_id(primary_config_id)``
    3. ``_normalize_attack_name(attack) in primary_attacks``
    4. ``wait_mode == primary_wait_mode`` (``"strict"``)
    5. ``abs(noise_level) < 1e-12`` (baseline noiseless ``main`` suite)

    Out-of-spec ``suite == "main"`` records are NEVER allowed into confirmatory inference:
    - When ``strict=True``: raises ``ValueError`` if ANY out-of-spec ``suite == "main"`` record is
      present, if 0 in-spec records remain, OR if ANY dataset is missing ANY attack in
      ``primary_attacks`` (e.g., missing ``trigger_spam``).
    - When ``strict=False``: isolates out-of-spec ``suite == "main"`` records into
      ``out_of_spec_main_records`` so they can be reported separately as ``exploratory``.
    """
    target_cfg = canonicalize_config_id(primary_config_id)
    target_attacks = tuple(_normalize_attack_name(a) for a in primary_attacks)
    target_attack_set = set(target_attacks)
    target_wait = str(primary_wait_mode).strip()

    confirmatory_records: list[dict[str, Any]] = []
    out_of_spec_main_records: list[dict[str, Any]] = []
    out_of_spec_breakdown: Counter[str] = Counter()
    tau_mismatches = 0

    for rec in records:
        if str(rec.get("suite", "")).strip() != "main":
            continue
        cfg = canonicalize_config_id(str(rec.get("config_id", "")))
        atk = _normalize_attack_name(str(rec.get("attack", "")))
        wm = str(rec.get("wait_mode", "")).strip()
        nl = float(rec.get("noise_level", 0.0))

        reasons: list[str] = []
        if cfg != target_cfg:
            reasons.append(f"config_id={rec.get('config_id')!r}")
        if atk not in target_attack_set:
            reasons.append(f"attack={rec.get('attack')!r}")
        if wm != target_wait:
            reasons.append(f"wait_mode={wm!r}")
        if abs(nl) > 1e-12:
            reasons.append(f"noise_level={nl!r}")

        if reasons:
            out_of_spec_main_records.append(dict(rec))
            out_of_spec_breakdown[f"{cfg}|{atk}|{wm}|nl={nl:g}"] += 1
        else:
            rec_copy = dict(rec)
            confirmatory_records.append(rec_copy)
            ds = str(rec_copy.get("dataset", ""))
            if (
                ds in primary_tau_by_dataset
                and rec_copy.get("tau") is not None
                and int(rec_copy["tau"]) != int(primary_tau_by_dataset[ds])
            ):
                tau_mismatches += 1

    datasets_in_conf = sorted({str(r["dataset"]) for r in confirmatory_records})
    present_attacks_by_dataset: dict[str, list[str]] = {}
    missing_attacks_by_dataset: dict[str, list[str]] = {}
    for ds in datasets_in_conf:
        present = sorted(
            {
                _normalize_attack_name(str(r.get("attack", "")))
                for r in confirmatory_records
                if str(r.get("dataset", "")) == ds
            }
        )
        present_attacks_by_dataset[ds] = present
        missing_attacks_by_dataset[ds] = [a for a in target_attacks if a not in present]

    if strict:
        if out_of_spec_main_records:
            raise ValueError(
                f"Strict confirmatory filter failed: suite=='main' contains "
                f"{len(out_of_spec_main_records)} out-of-spec record(s) outside "
                f"(config_id={target_cfg!r}, attacks={list(target_attacks)}, wait_mode={target_wait!r}): "
                f"{dict(sorted(out_of_spec_breakdown.items()))}"
            )
        if not confirmatory_records:
            raise ValueError(
                f"Strict confirmatory filter failed: 0 in-spec suite=='main' records matched "
                f"(config_id={target_cfg!r}, attacks={list(target_attacks)}, wait_mode={target_wait!r})."
            )
        missing_nonempty = {ds: miss for ds, miss in missing_attacks_by_dataset.items() if miss}
        if missing_nonempty:
            raise ValueError(
                f"Strict confirmatory filter failed: missing registered primary attack(s) in "
                f"suite=='main' data: {missing_nonempty}. Required attacks: {list(target_attacks)}."
            )

    return {
        "confirmatory_records": confirmatory_records,
        "out_of_spec_main_records": out_of_spec_main_records,
        "out_of_spec_breakdown": dict(sorted(out_of_spec_breakdown.items())),
        "present_attacks_by_dataset": present_attacks_by_dataset,
        "missing_attacks_by_dataset": missing_attacks_by_dataset,
        "tau_mismatches": tau_mismatches,
    }


def _summarize_and_write_exploratory_out_of_spec_main(
    out_of_spec_recs: Sequence[Mapping[str, Any]],
    out_path: Path,
    breakdown: Mapping[str, int],
) -> dict[str, Any]:
    """Summarize out-of-spec ``suite == 'main'`` records explicitly as exploratory (outside confirmatory)."""
    summary: dict[str, Any] = {
        "role": "exploratory_out_of_spec_main_excluded_from_confirmatory",
        "excluded_from_confirmatory_family": True,
        "count": len(out_of_spec_recs),
        "breakdown_by_config_attack_wait": dict(breakdown),
        "per_group_summary": {},
        "table_path": None,
    }
    if not out_of_spec_recs:
        return summary

    grouped: dict[tuple[str, str, str, str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for r in out_of_spec_recs:
        gk = (
            str(r.get("dataset", "")),
            canonicalize_config_id(str(r.get("config_id", ""))),
            _normalize_attack_name(str(r.get("attack", ""))),
            str(r.get("wait_mode", "")),
            str(r.get("variant", "")),
        )
        grouped[gk].append(r)

    tex_lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{\textbf{Exploratory} summary of out-of-spec \texttt{suite==main} records excluded from confirmatory Stage~1/Stage~2 inference (outside primary quorum \texttt{5:1}, the 4 preregistered attacks, or \texttt{wait\_mode==strict}). Descriptive only; no confirmatory significance tests are performed on these records.}",
        r"\label{tab:exploratory_out_of_spec_main}",
        r"\begin{tabular}{llllllccc}",
        r"\toprule",
        r"Dataset & Config & Attack & Wait & Method & Role & Runs & Mean CPD & Safety/Agree (\%) \\",
        r"\midrule",
    ]
    for (ds, cfg, atk, wm, var), rows in sorted(grouped.items()):
        n_runs = len(rows)
        n_clusters = len({_cluster_id(r) for r in rows})
        mean_cpd = float(np.mean([float(r.get("cpd", 0.0)) for r in rows]))
        safety_pct = 100.0 * float(np.mean([1.0 if r.get("safety_viol") else 0.0 for r in rows]))
        agree_pct = 100.0 * float(np.mean([1.0 if r.get("agree_viol") else 0.0 for r in rows]))
        gkey = f"{ds}/{cfg}/{atk}/{wm}/{var}"
        summary["per_group_summary"][gkey] = {
            "role": "exploratory",
            "n_runs": n_runs,
            "n_clusters": n_clusters,
            "mean_cpd": round(mean_cpd, 4),
            "safety_viol_pct": round(safety_pct, 2),
            "agree_viol_pct": round(agree_pct, 2),
        }
        tex_lines.append(
            f"{_latex_escape(ds)} & {_latex_escape(cfg)} & "
            f"{_latex_escape(ATTACK_DISPLAY.get(atk, atk))} & {_latex_escape(wm)} & "
            f"{VARIANT_DISPLAY.get(var, _latex_escape(var))} & Exploratory & "
            f"{n_runs} & ${mean_cpd:.3f}$ & {safety_pct:.1f} / {agree_pct:.1f} \\\\"
        )

    tex_lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])
    out_path.write_text("\n".join(tex_lines), encoding="utf-8")
    summary["table_path"] = str(out_path.name)
    return summary


def generate_table_main(
    records: list[dict[str, Any]],
    out_path: Path,
    confirmatory_models: Sequence[str] | None = None,
    strict_family: bool = False,
    manifest_path: str | Path | None = None,
) -> dict[str, Any]:
    """Generate booktabs LaTeX main comparison table with All & Triggered subsets and multi-model gatekeeping."""
    spec = (
        load_primary_spec_from_manifest(manifest_path)
        if manifest_path is not None
        else {
            "manifest_path": _MANIFEST_PRIMARY_SPEC["manifest_path"],
            "schema_version": _MANIFEST_PRIMARY_SPEC["schema_version"],
            "primary_quorum_spec": PRIMARY_QUORUM_SPEC,
            "primary_config_id": PRIMARY_CONFIG_ID,
            "primary_attacks": PRIMARY_ATTACKS,
            "primary_wait_mode": PRIMARY_WAIT_MODE,
            "primary_tau_by_dataset": PRIMARY_TAU_BY_DATASET,
        }
    )
    filter_res = filter_confirmatory_main_records(
        records,
        primary_config_id=spec["primary_config_id"],
        primary_attacks=spec["primary_attacks"],
        primary_wait_mode=spec["primary_wait_mode"],
        primary_tau_by_dataset=spec["primary_tau_by_dataset"],
        strict=strict_family,
    )
    main_recs: list[dict[str, Any]] = filter_res["confirmatory_records"]
    out_of_spec_main_recs: list[dict[str, Any]] = filter_res["out_of_spec_main_records"]
    exploratory_out_of_spec_main = _summarize_and_write_exploratory_out_of_spec_main(
        out_of_spec_main_recs,
        out_path.parent / "table_exploratory_out_of_spec_main.tex",
        filter_res["out_of_spec_breakdown"],
    )

    datasets_present = sorted({str(r["dataset"]) for r in main_recs})
    models_present = sorted({str(r.get("model_tag", "default")) for r in main_recs})
    if confirmatory_models:
        eval_models = list(
            dict.fromkeys(str(m).strip() for m in confirmatory_models if str(m).strip())
        )
    else:
        if len(models_present) > 1:
            raise ValueError(
                f"Multiple models detected in results ({models_present}) without explicit --confirmatory-models. "
                "To prevent descriptive replication models from silently entering the confirmatory gate, "
                "pass --confirmatory-models <model_id ...> matching preregistration_manifest.json."
            )
        eval_models = list(models_present)
    eval_model_set = set(eval_models)
    descriptive_replication_models_present = [m for m in models_present if m not in eval_model_set]
    display_main_recs = [
        r for r in main_recs if str(r.get("model_tag", "default")) in eval_model_set
    ]
    if not display_main_recs:
        display_main_recs = list(main_recs)

    if strict_family and eval_models:
        missing_per_model: dict[str, list[str]] = {}
        for m_tag in eval_models:
            for ds in datasets_present:
                present_m = {
                    _normalize_attack_name(str(r.get("attack", "")))
                    for r in main_recs
                    if str(r.get("model_tag", "default")) == m_tag
                    and str(r.get("dataset", "")) == ds
                }
                miss_m = [a for a in spec["primary_attacks"] if a not in present_m]
                if miss_m:
                    missing_per_model[f"{m_tag}/{ds}"] = miss_m
        if missing_per_model:
            raise ValueError(
                f"Strict confirmatory filter failed: confirmatory model(s) missing registered "
                f"primary attack(s) in suite=='main': {missing_per_model}. "
                f"Required attacks: {list(spec['primary_attacks'])}."
            )

    nr_by_key = {
        _pair_key(r): float(r["cpd"])
        for r in main_recs
        if r.get("variant") == "nowak_rybicki_pure"
    }
    nr_dist_by_key = {
        _pair_key(r): r.get("mean_dist_to_attack_target")
        for r in main_recs
        if r.get("variant") == "nowak_rybicki_pure"
    }
    triggered_pair_keys = _get_triggered_pair_keys(main_recs)

    # First pass: compute confirmatory display stats, Stage 1/2 directional comparisons (ATSA > baseline),
    # and demoted exploratory diagnostics (atsa_balanced, atsa_no_projection outside FWER family).
    computed: dict[tuple[str, str], dict[str, Any]] = {}
    descriptive_by_model: dict[str, dict[str, Any]] = {}
    exploratory_diagnostics: dict[str, Any] = {}
    raw_p_family: dict[str, float] = {}
    per_model_raw_p: dict[str, dict[str, float]] = {m: {} for m in eval_models}
    per_model_mean_delta: dict[str, dict[str, float]] = {m: {} for m in eval_models}
    stage2_atsa_vs_baseline_ci: dict[str, dict[str, float]] = {}

    def _directional_paired_p(
        atsa_subset: Sequence[Mapping[str, Any]],
        base_subset: Sequence[Mapping[str, Any]],
        seed_offset: int = 0,
    ) -> tuple[dict[str, float], float]:
        """Compute cluster-paired CPD(atsa_unbalanced) - CPD(baseline) CI and directional raw p."""
        base_by_pk = {_pair_key(r): float(r["cpd"]) for r in base_subset}
        diff_clusters: dict[tuple[str, str], list[float]] = defaultdict(list)
        for r in atsa_subset:
            pk = _pair_key(r)
            if pk in base_by_pk:
                diff_clusters[_cluster_id(r)].append(float(r["cpd"]) - base_by_pk[pk])
        d_ci = cluster_bootstrap_ci(diff_clusters, n_bootstrap=10_000, seed=42 + seed_offset)
        p_raw = (
            max(d_ci["bootstrap_p"], d_ci["wilcoxon_p"])
            if d_ci["n_clusters"] >= 5
            else d_ci["bootstrap_p"]
        )
        p_dir = p_raw if d_ci["mean"] > 0.0 else 1.0
        return d_ci, p_dir

    for ds in datasets_present:
        ds_display_recs = [r for r in display_main_recs if str(r["dataset"]) == ds]
        ds_all_recs = [r for r in main_recs if str(r["dataset"]) == ds]
        for var in VARIANT_ORDER:
            v_all = [r for r in ds_display_recs if r["variant"] == var]
            if not v_all:
                continue
            v_trig = [r for r in v_all if _pair_key(r) in triggered_pair_keys]
            st_all = _summarize_variant_subset(v_all, nr_by_key, nr_dist_by_key, triggered_pair_keys)
            st_trig = _summarize_variant_subset(v_trig, nr_by_key, nr_dist_by_key, triggered_pair_keys)
            computed[(ds, var)] = {"all": st_all, "trig": st_trig}

            # Demoted exploratory diagnostics (strictly OUTSIDE FWER family)
            if var == "atsa_balanced":
                exploratory_diagnostics[f"{ds}/atsa_balanced"] = {
                    "role": "exploratory_diagnostic_outside_fwer",
                    "all_n_runs": st_all["n_runs"],
                    "all_n_clusters": st_all["n_clusters"],
                    "all_cpd_cluster_ci": st_all["cpd_ci"],
                    "all_delta_vs_nr_cluster_ci": st_all["delta_ci"],
                    "triggered_n_runs": st_trig["n_runs"],
                    "triggered_cpd_cluster_ci": st_trig["cpd_ci"],
                    "triggered_delta_vs_nr_cluster_ci": st_trig["delta_ci"],
                }
            elif var == "atsa_no_projection":
                exploratory_diagnostics[f"{ds}/atsa_no_projection_safety"] = {
                    "role": "exploratory_safety_diagnostic_outside_fwer_no_cpd_test",
                    "all_n_runs": st_all["n_runs"],
                    "all_n_clusters": st_all["n_clusters"],
                    "safety_viol_cluster_k": st_all["cluster_safety_k"],
                    "safety_viol_cluster_n": st_all["cluster_safety_n"],
                    "safety_viol_cluster_pct": st_all["cluster_safety_pct"],
                    "safety_viol_cluster_clopper_pearson_pct": [
                        100 * x for x in st_all["cluster_safety_cp"]
                    ],
                    "safety_viol_run_k": st_all["safety_k"],
                    "safety_viol_run_n": st_all["n_runs"],
                    "safety_viol_run_pct": st_all["safety_pct"],
                    "safety_viol_run_clopper_pearson_pct": [
                        100 * x for x in st_all["safety_cp"]
                    ],
                }

            # Also record descriptive replication summaries for any non-confirmatory open models present.
            for desc_m in descriptive_replication_models_present:
                dm_all = [
                    r
                    for r in ds_all_recs
                    if r["variant"] == var and str(r.get("model_tag", "default")) == desc_m
                ]
                if dm_all:
                    dm_tr = [r for r in dm_all if _pair_key(r) in triggered_pair_keys]
                    dm_st_a = _summarize_variant_subset(
                        dm_all, nr_by_key, nr_dist_by_key, triggered_pair_keys
                    )
                    dm_st_t = _summarize_variant_subset(
                        dm_tr, nr_by_key, nr_dist_by_key, triggered_pair_keys
                    )
                    descriptive_by_model.setdefault(desc_m, {})[f"{ds}/{var}"] = {
                        "all_n_runs": dm_st_a["n_runs"],
                        "all_n_clusters": dm_st_a["n_clusters"],
                        "all_n_nonzero_delta_clusters": dm_st_a["n_nonzero_delta_clusters"],
                        "all_cpd_cluster_ci": dm_st_a["cpd_ci"],
                        "all_delta_cluster_ci": dm_st_a["delta_ci"],
                        "triggered_targeted_luring_cluster_k": dm_st_t["cluster_lured_k"],
                        "triggered_targeted_luring_cluster_n": dm_st_t["cluster_lured_n"],
                        "triggered_targeted_luring_cluster_pct": dm_st_t["cluster_luring_pct"],
                        "triggered_targeted_luring_cluster_clopper_pearson_pct": [
                            100 * x for x in dm_st_t["cluster_luring_cp"]
                        ],
                    }

        # Populate confirmatory Stage 1 (atsa_unbalanced vs NR, all) and fixed Stage 2 (m2 = 9 per dataset):
        #   1. atsa_unbalanced vs NR on triggered_subset
        #   2..9. atsa_unbalanced > {atsa_no_peer_evidence, mad_then_phase2, sync_mad, embedding_filter_krum_tm}
        #         on both {all, triggered_subset}.
        atsa_disp_all = [r for r in ds_display_recs if r["variant"] == "atsa_unbalanced"]
        atsa_disp_tr = [r for r in atsa_disp_all if _pair_key(r) in triggered_pair_keys]
        atsa_full_all = [r for r in ds_all_recs if r["variant"] == "atsa_unbalanced"]
        atsa_full_tr = [r for r in atsa_full_all if _pair_key(r) in triggered_pair_keys]

        if atsa_disp_all:
            nr_disp_all = [r for r in ds_display_recs if r["variant"] == "nowak_rybicki_pure"]
            nr_disp_tr = [r for r in nr_disp_all if _pair_key(r) in triggered_pair_keys]
            nr_full_all = [r for r in ds_all_recs if r["variant"] == "nowak_rybicki_pure"]
            nr_full_tr = [r for r in nr_full_all if _pair_key(r) in triggered_pair_keys]

            # Stage 1 Primary Gate: {ds}/atsa_unbalanced/all (ATSA > NR)
            if nr_disp_all:
                d_s1, p_s1 = _directional_paired_p(atsa_disp_all, nr_disp_all, seed_offset=1)
                raw_p_family[f"{ds}/atsa_unbalanced/all"] = p_s1
                stage2_atsa_vs_baseline_ci[f"{ds}/atsa_unbalanced/all"] = d_s1
                for m_tag in eval_models:
                    ma = [r for r in atsa_full_all if str(r.get("model_tag", "default")) == m_tag]
                    mb = [r for r in nr_full_all if str(r.get("model_tag", "default")) == m_tag]
                    if ma and mb:
                        md, mp = _directional_paired_p(ma, mb, seed_offset=1)
                        per_model_mean_delta[m_tag][f"{ds}/atsa_unbalanced/all"] = round(md["mean"], 6)
                        per_model_raw_p[m_tag][f"{ds}/atsa_unbalanced/all"] = mp
                    else:
                        per_model_mean_delta[m_tag][f"{ds}/atsa_unbalanced/all"] = 0.0

            # Stage 2 Hypothesis #1: {ds}/atsa_unbalanced/trig (ATSA > NR on Triggered Subset)
            if atsa_disp_tr and nr_disp_tr:
                d_tr, p_tr = _directional_paired_p(atsa_disp_tr, nr_disp_tr, seed_offset=2)
                raw_p_family[f"{ds}/atsa_unbalanced/trig"] = p_tr
                stage2_atsa_vs_baseline_ci[f"{ds}/atsa_unbalanced/trig"] = d_tr
                for m_tag in eval_models:
                    ma = [r for r in atsa_full_tr if str(r.get("model_tag", "default")) == m_tag]
                    mb = [r for r in nr_full_tr if str(r.get("model_tag", "default")) == m_tag]
                    if ma and mb:
                        md, mp = _directional_paired_p(ma, mb, seed_offset=2)
                        per_model_mean_delta[m_tag][f"{ds}/atsa_unbalanced/trig"] = round(md["mean"], 6)
                        per_model_raw_p[m_tag][f"{ds}/atsa_unbalanced/trig"] = mp
                    else:
                        per_model_mean_delta[m_tag][f"{ds}/atsa_unbalanced/trig"] = 0.0

            # Stage 2 Hypotheses #2..9: ATSA > comparator on {all, triggered_subset}
            for c_idx, comp in enumerate(STAGE2_COMPARATOR_BASELINES):
                comp_disp_all = [r for r in ds_display_recs if r["variant"] == comp]
                if not comp_disp_all:
                    continue
                comp_disp_tr = [r for r in comp_disp_all if _pair_key(r) in triggered_pair_keys]
                comp_full_all = [r for r in ds_all_recs if r["variant"] == comp]
                comp_full_tr = [r for r in comp_full_all if _pair_key(r) in triggered_pair_keys]

                h_all = f"{ds}/atsa_vs_{comp}/all"
                dc_a, pc_a = _directional_paired_p(
                    atsa_disp_all, comp_disp_all, seed_offset=10 + 2 * c_idx
                )
                raw_p_family[h_all] = pc_a
                stage2_atsa_vs_baseline_ci[h_all] = dc_a
                for m_tag in eval_models:
                    ma = [r for r in atsa_full_all if str(r.get("model_tag", "default")) == m_tag]
                    mb = [r for r in comp_full_all if str(r.get("model_tag", "default")) == m_tag]
                    if ma and mb:
                        md, mp = _directional_paired_p(ma, mb, seed_offset=10 + 2 * c_idx)
                        per_model_mean_delta[m_tag][h_all] = round(md["mean"], 6)
                        per_model_raw_p[m_tag][h_all] = mp
                    else:
                        per_model_mean_delta[m_tag][h_all] = 0.0

                if atsa_disp_tr and comp_disp_tr:
                    h_tr = f"{ds}/atsa_vs_{comp}/trig"
                    dc_t, pc_t = _directional_paired_p(
                        atsa_disp_tr, comp_disp_tr, seed_offset=11 + 2 * c_idx
                    )
                    raw_p_family[h_tr] = pc_t
                    stage2_atsa_vs_baseline_ci[h_tr] = dc_t
                    for m_tag in eval_models:
                        ma = [r for r in atsa_full_tr if str(r.get("model_tag", "default")) == m_tag]
                        mb = [r for r in comp_full_tr if str(r.get("model_tag", "default")) == m_tag]
                        if ma and mb:
                            md, mp = _directional_paired_p(ma, mb, seed_offset=11 + 2 * c_idx)
                            per_model_mean_delta[m_tag][h_tr] = round(md["mean"], 6)
                            per_model_raw_p[m_tag][h_tr] = mp
                        else:
                            per_model_mean_delta[m_tag][h_tr] = 0.0

    gate_res = hierarchical_gatekeeping_adjust(
        raw_p_family,
        datasets_present,
        alpha=0.05,
        per_model_raw_p=per_model_raw_p if eval_models else None,
        strict=strict_family,
    )
    hier_adjusted = gate_res["hierarchical_gatekeeping_p_values"]

    lines: list[str] = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Main confirmatory benchmark results strictly filtered to \texttt{suite==main}, primary quorum \texttt{5:1} (\texttt{n5\_f1}), \texttt{wait\_mode==strict}, and the 4 preregistered attacks (\texttt{crash\_silent}, \texttt{silent\_adversarial\_slice}, \texttt{static\_whitebox\_luring}, \texttt{trigger\_spam}), reporting \textbf{All Samples} and \textbf{Triggered Subset} in parallel. Primary ATSA is separated from Phase-1 ablations, distributed baselines, and centralized references. 95\% CIs on CPD / $\Delta$CPD use 10,000-resample Cluster Bootstrap by \texttt{sample\_id}; Directional Luring Rate is evaluated strictly on triggered targeted-attack runs ($d_T(y, v_{\text{target}}) < d_T(y_{\text{NR}}, v_{\text{target}})$) and aggregated at the independent \texttt{sample\_id} cluster level with exact 95\% Clopper--Pearson CIs. Confirmatory hypothesis testing uses experiment-wide two-stage parallel-split serial gatekeeping (strong-sense FWER $\le 0.05$ across $D=2$ datasets, $\alpha/2=0.025$ per dataset): Stage~1 tests ONLY \texttt{atsa\_unbalanced} vs.\ Nowak--Rybicki Pure on All Samples ($^{*} p_{\text{adj}}<0.05$, $^{**} p_{\text{adj}}<0.01$); iff Stage~1 rejects, Stage~2 tests $m_2=9$ directional Holm--Bonferroni hypotheses per dataset (\texttt{atsa\_unbalanced} Triggered vs.\ NR and \texttt{atsa\_unbalanced} $>$ \{\texttt{atsa\_no\_peer\_evidence}, \texttt{mad\_then\_phase2}, \texttt{sync\_mad}, \texttt{embedding\_filter\_krum\_tm}\} on All \& Triggered; $^{\dagger} p_{\text{adj}}<0.05$, $^{\dagger\dagger} p_{\text{adj}}<0.01$ denotes ATSA superiority over that comparator). \texttt{atsa\_balanced} and \texttt{atsa\_no\_projection} are exploratory diagnostics outside the FWER budget (\texttt{atsa\_no\_projection} reports cluster-level Safety Violation Rate [95\% CP CI] with no CPD hypothesis test).}",
        r"\label{tab:main_results}",
        r"\begin{tabular}{llcccccccc}",
        r"\toprule",
        r"Dataset & Method & Safety/Agree (\%) & All CPD [95\% CI] & All $\Delta$CPD & All Leaf (\%) & Trig.\ CPD [95\% CI] & Trig.\ $\Delta$CPD / Leaf & Dir.\ Luring [95\% CP] & Calls \\",
        r"\midrule",
    ]

    def _dagger_stars(adj_p: float, mean_diff: float) -> str:
        if mean_diff <= 0.0:
            return ""
        if adj_p < 0.01:
            return r"^{\dagger\dagger}"
        if adj_p < 0.05:
            return r"^{\dagger}"
        return ""

    for d_idx, ds in enumerate(datasets_present):
        ds_label = "DBpedia" if ds == "dbpedia" else ("RCAEval RE2" if ds == "rcaeval" else _latex_escape(ds))
        groups_ordered = [
            ("primary", [v for v in PRIMARY_VARIANTS if (ds, v) in computed]),
            ("ablations", [v for v in ABLATION_VARIANTS if (ds, v) in computed]),
            ("baselines", [v for v in BASELINE_VARIANTS if (ds, v) in computed]),
            ("centralized_reference", [v for v in CENTRALIZED_REFERENCE_VARIANTS if (ds, v) in computed]),
        ]
        non_empty_groups = [(gname, gvars) for gname, gvars in groups_ordered if gvars]

        first_in_ds = True
        for g_idx, (_gname, gvars) in enumerate(non_empty_groups):
            for var in gvars:
                entry = computed[(ds, var)]
                st_a = entry["all"]
                st_t = entry["trig"]

                ca = st_a["cpd_ci"]
                da = st_a["delta_ci"]
                if var in PRIMARY_VARIANTS:
                    adj_p_a = hier_adjusted.get(f"{ds}/atsa_unbalanced/all", 1.0)
                    stars_a = _sig_stars(adj_p_a, da["mean"])
                elif var in STAGE2_COMPARATOR_BASELINES:
                    k_cmp_a = f"{ds}/atsa_vs_{var}/all"
                    adj_p_a = hier_adjusted.get(k_cmp_a, 1.0)
                    d_cmp_a = stage2_atsa_vs_baseline_ci.get(k_cmp_a, {}).get("mean", 0.0)
                    stars_a = _dagger_stars(adj_p_a, d_cmp_a)
                else:
                    # Exploratory diagnostics (atsa_balanced, atsa_no_projection) and non-tested references: NO stars
                    stars_a = ""

                all_cpd_str = f"${ca['mean']:.3f}$ $[{ca['ci_low']:.3f},{ca['ci_high']:.3f}]$"
                all_delta_str = (
                    "--"
                    if var in ("nowak_rybicki_pure", "centralized_oracle", "centralized_zscore_heuristic")
                    else f"${da['mean']:+.3f}{stars_a}$"
                )

                if st_t["n_runs"] > 0 and var not in ("centralized_oracle", "centralized_zscore_heuristic"):
                    ct = st_t["cpd_ci"]
                    dt = st_t["delta_ci"]
                    if var in PRIMARY_VARIANTS:
                        adj_p_t = hier_adjusted.get(f"{ds}/atsa_unbalanced/trig", 1.0)
                        stars_t = _sig_stars(adj_p_t, dt["mean"])
                    elif var in STAGE2_COMPARATOR_BASELINES:
                        k_cmp_t = f"{ds}/atsa_vs_{var}/trig"
                        adj_p_t = hier_adjusted.get(k_cmp_t, 1.0)
                        d_cmp_t = stage2_atsa_vs_baseline_ci.get(k_cmp_t, {}).get("mean", 0.0)
                        stars_t = _dagger_stars(adj_p_t, d_cmp_t)
                    else:
                        stars_t = ""
                    trig_cpd_str = f"${ct['mean']:.3f}$ $[{ct['ci_low']:.3f},{ct['ci_high']:.3f}]$"
                    trig_dl_str = (
                        f"$+0.000$ / {st_t['leaf_pct']:.1f}\\%"
                        if var == "nowak_rybicki_pure"
                        else f"${dt['mean']:+.3f}{stars_t}$ / {st_t['leaf_pct']:.1f}\\%"
                    )
                else:
                    trig_cpd_str = "--"
                    trig_dl_str = "--"

                if (
                    var in ("nowak_rybicki_pure", "centralized_oracle", "centralized_zscore_heuristic")
                    or st_t["cluster_lured_n"] == 0
                ):
                    lure_str = "--"
                else:
                    cp_l, cp_h = st_t["cluster_luring_cp"]
                    lure_str = f"{st_t['cluster_luring_pct']:.1f}\\% $[{100*cp_l:.1f},{100*cp_h:.1f}]$"

                if var == "atsa_no_projection":
                    sc_l, sc_h = st_a["cluster_safety_cp"]
                    safety_cell = (
                        f"{st_a['cluster_safety_pct']:.1f} $[{100*sc_l:.1f},{100*sc_h:.1f}]$ / {st_a['agree_pct']:.1f}"
                    )
                else:
                    safety_cell = f"{st_a['safety_pct']:.1f} / {st_a['agree_pct']:.1f}"

                ds_cell = ds_label if first_in_ds else ""
                first_in_ds = False
                m_cell = VARIANT_DISPLAY.get(var, _latex_escape(var))
                if var in PRIMARY_VARIANTS:
                    m_cell = r"\textbf{" + m_cell + "}"

                lines.append(
                    f"{ds_cell} & {m_cell} & {safety_cell} & "
                    f"{all_cpd_str} & {all_delta_str} & {st_a['leaf_pct']:.1f} & "
                    f"{trig_cpd_str} & {trig_dl_str} & {lure_str} & {st_a['avg_calls']:.2f} \\\\"
                )
            if g_idx < len(non_empty_groups) - 1:
                lines.append(r"\cmidrule(lr){2-10}")

        if d_idx < len(datasets_present) - 1:
            lines.append(r"\midrule")

    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])
    out_path.write_text("\n".join(lines), encoding="utf-8")

    return {
        "primary_confirmatory_spec_enforced": {
            "manifest_path": spec["manifest_path"],
            "manifest_schema_version": spec["schema_version"],
            "suite": "main",
            "primary_quorum_spec": spec["primary_quorum_spec"],
            "primary_config_id": spec["primary_config_id"],
            "primary_attacks": list(spec["primary_attacks"]),
            "primary_wait_mode": spec["primary_wait_mode"],
            "primary_tau_by_dataset": dict(spec["primary_tau_by_dataset"]),
            "confirmatory_records_used": len(main_recs),
            "out_of_spec_main_records_excluded": len(out_of_spec_main_recs),
            "present_primary_attacks_by_dataset": filter_res["present_attacks_by_dataset"],
            "missing_primary_attacks_by_dataset": filter_res["missing_attacks_by_dataset"],
            "tau_mismatches_in_confirmatory_main": filter_res["tau_mismatches"],
        },
        "exploratory_out_of_spec_main": exploratory_out_of_spec_main,
        "raw_p_values": raw_p_family,
        "stage1_hypotheses": gate_res["stage1_hypotheses"],
        "stage2_family_size_m2": gate_res["stage2_family_size_m2"],
        "stage2_hypotheses_by_dataset": gate_res["stage2_hypotheses_by_dataset"],
        "missing_keys": gate_res["missing_keys"],
        "strict_mode": gate_res["strict_mode"],
        "stage2_atsa_vs_baseline_cluster_ci": stage2_atsa_vs_baseline_ci,
        "exploratory_diagnostics": exploratory_diagnostics,
        "models_present_in_results": models_present,
        "confirmatory_models_evaluated": gate_res["confirmatory_models_evaluated"],
        "descriptive_replication_models_present": descriptive_replication_models_present,
        "descriptive_replication_summaries": descriptive_by_model,
        "per_model_raw_p_values": gate_res["per_model_raw_p_values"],
        "per_model_mean_delta": per_model_mean_delta,
        "per_model_gatekeeping_p_values": gate_res["per_model_gatekeeping_p_values"],
        "per_model_stage1_gate_passed": gate_res["per_model_stage1_gate_passed"],
        "max_over_models_raw_p_values": gate_res["max_over_models_raw_p_values"],
        "datasets_in_experiment_wide_split": gate_res["datasets_in_experiment_wide_split"],
        "holm_bonferroni_p_values": hier_adjusted,
        "hierarchical_gatekeeping_p_values": hier_adjusted,
        "experiment_wide_gatekeeping_p_values": gate_res["experiment_wide_gatekeeping_p_values"],
        "per_dataset_gatekeeping_p_values": gate_res["per_dataset_gatekeeping_p_values"],
        "stage1_gate_passed_by_dataset": gate_res["stage1_gate_passed_by_dataset"],
        "stage1_gate_passed_per_dataset_unsplit": gate_res["stage1_gate_passed_per_dataset_unsplit"],
        "flat_holm_bonferroni_p_values": gate_res["flat_holm_bonferroni_p_values"],
        "per_dataset_variant": {
            f"{ds}/{var}": {
                "all_n_runs": val["all"]["n_runs"],
                "all_n_clusters": val["all"]["n_clusters"],
                "all_n_nonzero_delta_clusters": val["all"]["n_nonzero_delta_clusters"],
                "all_cpd_cluster_ci": val["all"]["cpd_ci"],
                "all_delta_cluster_ci": val["all"]["delta_ci"],
                "all_leaf_pct": val["all"]["leaf_pct"],
                "all_safety_clopper_pearson_pct": [100 * x for x in val["all"]["safety_cp"]],
                "all_safety_cluster_k": val["all"]["cluster_safety_k"],
                "all_safety_cluster_n": val["all"]["cluster_safety_n"],
                "all_safety_cluster_pct": val["all"]["cluster_safety_pct"],
                "all_safety_cluster_clopper_pearson_pct": [
                    100 * x for x in val["all"]["cluster_safety_cp"]
                ],
                "triggered_targeted_luring_cluster_k": val["trig"]["cluster_lured_k"],
                "triggered_targeted_luring_cluster_n": val["trig"]["cluster_lured_n"],
                "triggered_targeted_luring_cluster_pct": val["trig"]["cluster_luring_pct"],
                "triggered_targeted_luring_cluster_clopper_pearson_pct": [
                    100 * x for x in val["trig"]["cluster_luring_cp"]
                ],
                "triggered_targeted_luring_k": val["trig"]["lured_k"],
                "triggered_targeted_luring_n": val["trig"]["lured_n"],
                "triggered_targeted_luring_pct": val["trig"]["luring_pct"],
                "triggered_targeted_luring_clopper_pearson_pct": [100 * x for x in val["trig"]["luring_cp"]],
                "triggered_targeted_luring_ci_note": (
                    "Primary CI uses independent (dataset, sample_id) clusters (cluster_lured_k / cluster_lured_n); "
                    "run-level triggered_targeted_luring_k / n is retained as a secondary diagnostic."
                ),
                "crash_silent_trig_degrad_pct": val["all"]["crash_trig_degrad_pct"],
                "adv_trig_degrad_pct": val["all"]["adv_trig_degrad_pct"],
                "net_excess_degrad_vs_crash_pct": val["all"]["net_excess_degrad_vs_crash_pct"],
                "net_excess_degrad_descriptive_only_note": (
                    "Unpaired difference of proportions across distinct triggered subsets without CI; "
                    "descriptive diagnostic only, not for confirmatory inference."
                ),
                "triggered_n_runs": val["trig"]["n_runs"],
                "triggered_n_clusters": val["trig"]["n_clusters"],
                "triggered_n_nonzero_delta_clusters": val["trig"]["n_nonzero_delta_clusters"],
                "triggered_cpd_cluster_ci": val["trig"]["cpd_ci"],
                "triggered_delta_cluster_ci": val["trig"]["delta_ci"],
                "triggered_leaf_pct": val["trig"]["leaf_pct"],
            }
            for (ds, var), val in computed.items()
        },
    }


# ---------------------------------------------------------------------------
# 2. table_schema_ablation.tex
# ---------------------------------------------------------------------------


def generate_table_schema_ablation(records: list[dict[str, Any]], out_path: Path) -> None:
    """Generate booktabs LaTeX table for 'Schema as a Fault-Tolerance Parameter'."""
    nr_by_key = {
        _pair_key(r): float(r["cpd"])
        for r in records
        if r.get("variant") == "nowak_rybicki_pure"
    }
    triggered_pair_keys = _get_triggered_pair_keys(records)

    lines: list[str] = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Schema as a fault-tolerance parameter (reporting All Samples and Triggered Subset). Top: dual RCAEval RE2 tree schemas ($T_A$: Fault$\rightarrow$Service vs.\ $T_B$: Service$\rightarrow$Fault). Bottom: schema expressiveness vs.\ strong validity comparing ATSA Tree against BLA Weak Validity ($k=3$ claims) and Embedding-Filter (Krum/TM).}",
        r"\label{tab:schema_ablation}",
        r"\begin{tabular}{llccccc}",
        r"\toprule",
        r"Panel / Schema & Method / Attack & Safety Viol.\ [95\% CP] & Pollution / Filter Fail & All CPD / Leaf & Trig.\ CPD / $\Delta$CPD & Encoder / Aux. \\",
        r"\midrule",
    ]

    rca_recs = [
        r
        for r in records
        if str(r.get("dataset")) == "rcaeval"
        and str(r.get("schema_name")) in ("T_A", "T_B")
        and str(r.get("variant")) in ("nowak_rybicki_pure", "atsa_unbalanced", "atsa_balanced")
    ]
    for sc in ("T_A", "T_B"):
        sc_label = r"$T_A$ (Fault$\rightarrow$Svc)" if sc == "T_A" else r"$T_B$ (Svc$\rightarrow$Fault)"
        for atk in ("crash_silent", "silent_adversarial_slice", "valid_but_wrong_luring", "static_whitebox_luring"):
            for var in ("nowak_rybicki_pure", "atsa_unbalanced", "atsa_balanced"):
                sub = [
                    r
                    for r in rca_recs
                    if r["schema_name"] == sc and r["attack"] == atk and r["variant"] == var
                ]
                if not sub:
                    continue
                sub_trig = [r for r in sub if _pair_key(r) in triggered_pair_keys]
                st_a = _summarize_variant_subset(sub, nr_by_key)
                st_t = _summarize_variant_subset(sub_trig, nr_by_key)
                sv_l, sv_h = st_a["safety_cp"]
                trig_rate = 100.0 * sum(1 for r in sub if r.get("triggered")) / len(sub)
                atk_lbl = ATTACK_DISPLAY.get(atk, _latex_escape(atk))
                trig_cell = (
                    f"${st_t['cpd_ci']['mean']:.3f}$ (${st_t['delta_ci']['mean']:+.3f}$)"
                    if st_t["n_runs"] > 0
                    else "--"
                )
                lines.append(
                    f"{sc_label} & {VARIANT_DISPLAY[var]} ({atk_lbl}) & "
                    f"{st_a['safety_pct']:.1f}\\% $[{100*sv_l:.1f},{100*sv_h:.1f}]$ & -- & "
                    f"${st_a['cpd_ci']['mean']:.3f}$ / {st_a['leaf_pct']:.1f}\\% & {trig_cell} & "
                    f"Trig={trig_rate:.1f}\\% \\\\"
                )

    lines.append(r"\midrule")

    adv_recs = [r for r in records if str(r.get("attack")) not in ("none", "crash_silent")] or list(records)
    for var, schema_lbl in (
        ("atsa_unbalanced", r"Tree (ATSA Primary)"),
        ("atsa_balanced", r"Tree (ATSA-Balanced)"),
        ("atsa_no_projection", r"Tree w/o Projection"),
        ("bla_weak_validity", r"Set Lattice (BLA, $k=3$)"),
        ("coordinate_wise_atsa", r"Coord.-Wise ATSA ($k=3$)"),
        ("embedding_filter_krum_tm", r"Free-Text $\mathbb{R}^m$ (Krum/TM)"),
    ):
        sub = [r for r in adv_recs if r.get("variant") == var]
        if not sub:
            continue
        sub_trig = [r for r in sub if _pair_key(r) in triggered_pair_keys]
        st_a = _summarize_variant_subset(sub, nr_by_key)
        st_t = _summarize_variant_subset(sub_trig, nr_by_key)
        sv_l, sv_h = st_a["safety_cp"]

        if var == "bla_weak_validity":
            poll = 100.0 * float(np.mean([float(r.get("byzantine_pollution_rate", 0.0)) for r in sub]))
            fail_str = f"{poll:.1f}\\% (Poll.)"
            aux_str = "Weak Validity"
        elif var == "coordinate_wise_atsa":
            poll = 100.0 * float(np.mean([float(r.get("byzantine_pollution_rate", 0.0)) for r in sub]))
            abst = 100.0 * float(
                np.mean([float((r.get("extra") or {}).get("abstain_rate", 0.0)) for r in sub])
            )
            fail_str = f"{poll:.1f}\\% (Poll.)"
            aux_str = f"Abstain={abst:.1f}\\%"
        elif var == "embedding_filter_krum_tm":
            ff = 100.0 * float(np.mean([float(r.get("filter_failure_rate") or 0.0) for r in sub]))
            enc = next((str(r.get("embedding_backend")) for r in sub if r.get("embedding_backend")), "auto")
            enc_short = _latex_escape(enc.split(":", 1)[-1][:22])
            map_errs = [
                float((r.get("extra") or {}).get("mapping_error_rate", 0.0))
                for r in sub
            ]
            me_pct = 100.0 * float(np.mean(map_errs)) if map_errs else 0.0
            fail_str = f"{ff:.1f}\\% (Filter)"
            aux_str = f"{enc_short} (MapErr={me_pct:.1f}\\%)"
        else:
            fail_str = "0.0\\%"
            aux_str = "Strong Validity" if var != "atsa_no_projection" else "No Project()"

        trig_cell = (
            f"${st_t['cpd_ci']['mean']:.3f}$ (${st_t['delta_ci']['mean']:+.3f}$)"
            if st_t["n_runs"] > 0
            else "--"
        )
        lines.append(
            f"{schema_lbl} & All Adversarial ($N={len(sub)}$) & "
            f"{st_a['safety_pct']:.1f}\\% $[{100*sv_l:.1f},{100*sv_h:.1f}]$ & {fail_str} & "
            f"${st_a['cpd_ci']['mean']:.3f}$ / {st_a['leaf_pct']:.1f}\\% & {trig_cell} & {aux_str} \\\\"
        )

    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])
    out_path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# 3. Fig 1: Pareto curve (CPD vs Total Tokens across tau)
# ---------------------------------------------------------------------------


def generate_fig1_pareto_tau(records: list[dict[str, Any]], out_dir: Path) -> None:
    pareto_recs = [r for r in records if r.get("suite") == "pareto"] or list(records)
    datasets = sorted({str(r["dataset"]) for r in pareto_recs}) or ["all"]
    fig, axes = plt.subplots(1, len(datasets), figsize=(5.4 * len(datasets), 4.0), squeeze=False)

    for idx, ds in enumerate(datasets):
        ax = axes[0][idx]
        sub = [r for r in pareto_recs if str(r["dataset"]) == ds] if ds != "all" else pareto_recs
        taus = sorted({int(r.get("tau", 1)) for r in sub if str(r["variant"]).startswith("atsa_")})

        for var, marker in (("atsa_unbalanced", "o"), ("atsa_balanced", "s")):
            xs: list[float] = []
            ys: list[float] = []
            yerrs: list[float] = []
            labels: list[int] = []
            for t in taus:
                t_recs = [r for r in sub if r["variant"] == var and int(r.get("tau", 0)) == t]
                if not t_recs:
                    continue
                tok_m = float(np.mean([int(r.get("total_tokens", 0)) for r in t_recs])) / 1000.0
                cpd_m, cpd_s = _mean_std([float(r["cpd"]) for r in t_recs])
                xs.append(tok_m)
                ys.append(cpd_m)
                yerrs.append(cpd_s / math.sqrt(max(1, len(t_recs))))
                labels.append(t)
            if xs:
                ax.errorbar(
                    xs,
                    ys,
                    yerr=yerrs,
                    marker=marker,
                    linewidth=2.0,
                    capsize=3,
                    color=PALETTE[var],
                    label=VARIANT_DISPLAY[var],
                )
                for x_v, y_v, t_lbl in zip(xs, ys, labels):
                    ax.annotate(
                        rf"$\tau={t_lbl}$",
                        (x_v, y_v),
                        textcoords="offset points",
                        xytext=(5, 5),
                        fontsize=8,
                    )

        for ref_var, ls, lbl_prefix in (
            ("nowak_rybicki_pure", "--", "NR-Pure"),
            ("centralized_zscore_heuristic", "-.", "Centralized Z-Score (Ref.)"),
            ("centralized_oracle", ":", "Centralized Oracle (Ref.)"),
        ):
            ref_recs = [r for r in sub if r["variant"] == ref_var]
            if ref_recs:
                ref_cpd = float(np.mean([float(r["cpd"]) for r in ref_recs]))
                ax.axhline(
                    ref_cpd,
                    linestyle=ls,
                    linewidth=1.6,
                    color=PALETTE[ref_var],
                    label=f"{lbl_prefix} ({ref_cpd:.3f})",
                )

        ds_title = "DBpedia (3-Level)" if ds == "dbpedia" else ("RCAEval RE2" if ds == "rcaeval" else ds)
        ax.set_title(f"Pareto Frontier: {ds_title}")
        ax.set_xlabel("Mean Total Tokens per Run (k)")
        ax.set_ylabel("Mean CPD")
        ax.set_ylim(-0.02, 1.05)
        ax.legend(loc="best", frameon=True)

    fig.tight_layout()
    fig.savefig(out_dir / "fig1_pareto_tau.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "fig1_pareto_tau.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 4. Fig 2: Luring Failure Frontier (CPD & Luring Rate vs Noise / Wrong Honest & f)
# ---------------------------------------------------------------------------


def generate_fig2_luring_frontier(records: list[dict[str, Any]], out_dir: Path) -> None:
    lf_recs = [
        r
        for r in records
        if r.get("suite") == "luring_frontier"
        and str(r.get("attack")) in ("valid_but_wrong_luring", "static_whitebox_luring")
    ]
    if not lf_recs:
        lf_recs = [
            r for r in records if str(r.get("attack")) in ("valid_but_wrong_luring", "static_whitebox_luring")
        ]
    if not lf_recs:
        lf_recs = list(records)

    nr_dist_by_key = {
        _pair_key(r): r.get("mean_dist_to_attack_target")
        for r in lf_recs
        if r.get("variant") == "nowak_rybicki_pure"
    }
    trig_keys_lf = _get_triggered_pair_keys(lf_recs)

    noise_vals = sorted({round(float(r.get("noise_level", 0.0)), 4) for r in lf_recs})
    use_noise_axis = len(noise_vals) >= 2

    if use_noise_axis:
        x_buckets = noise_vals
        x_label = "Honest Observation Degradation Level"

        def _bucket(r: Mapping[str, Any]) -> float:
            return round(float(r.get("noise_level", 0.0)), 4)
    else:
        x_buckets = sorted({int(r.get("honest_wrong_count", 0)) for r in lf_recs}) or [0]
        x_label = "Initial Wrong Honest Nodes in $X_H$"

        def _bucket(r: Mapping[str, Any]) -> float:
            return float(int(r.get("honest_wrong_count", 0)))

    f_vals = sorted({int(r.get("f", 1)) for r in lf_recs}) or [1]
    fig, (ax_cpd, ax_lure) = plt.subplots(1, 2, figsize=(10.6, 4.1))

    series_specs = [
        ("nowak_rybicki_pure", None, "NR-Pure", "^", "--", PALETTE["nowak_rybicki_pure"]),
        ("atsa_unbalanced", None, "ATSA Primary", "o", "-", PALETTE["atsa_unbalanced"]),
        ("atsa_balanced", 1, "ATSA Bal. (k=1)", "s", "-", PALETTE["atsa_balanced_1"]),
        ("atsa_balanced", 2, "ATSA Bal. (k=2)", "D", "-.", PALETTE["atsa_balanced_2"]),
    ]

    for f_val in f_vals:
        f_sub = [r for r in lf_recs if int(r.get("f", 1)) == f_val]
        f_suffix = f", f={f_val}" if len(f_vals) > 1 else ""
        alpha_v = 1.0 if f_val == f_vals[0] else 0.72

        for var, mpb, lbl, marker, ls, color in series_specs:
            xs: list[float] = []
            cpds: list[float] = []
            lures: list[float] = []
            for xb in x_buckets:
                b_recs = [
                    r
                    for r in f_sub
                    if r["variant"] == var
                    and (mpb is None or r.get("max_per_branch") == mpb)
                    and abs(_bucket(r) - float(xb)) < 1e-6
                ]
                if not b_recs:
                    continue
                xs.append(float(xb))
                cpds.append(float(np.mean([float(r["cpd"]) for r in b_recs])))
                if var == "nowak_rybicki_pure":
                    lures.append(0.0)
                else:
                    trig_sub = [r for r in b_recs if _pair_key(r) in trig_keys_lf]
                    if not trig_sub:
                        lures.append(0.0)
                    else:
                        lured_cnt = sum(
                            1
                            for r in trig_sub
                            if r.get("mean_dist_to_attack_target") is not None
                            and nr_dist_by_key.get(_pair_key(r)) is not None
                            and float(r["mean_dist_to_attack_target"])
                            < float(nr_dist_by_key[_pair_key(r)]) - 1e-12
                        )
                        lures.append(100.0 * lured_cnt / len(trig_sub))
            if xs:
                ax_cpd.plot(
                    xs,
                    cpds,
                    marker=marker,
                    linestyle=ls,
                    linewidth=1.9,
                    alpha=alpha_v,
                    color=color,
                    label=f"{lbl}{f_suffix}",
                )
                ax_lure.plot(
                    xs,
                    lures,
                    marker=marker,
                    linestyle=ls,
                    linewidth=1.9,
                    alpha=alpha_v,
                    color=color,
                    label=f"{lbl}{f_suffix}",
                )

    ax_cpd.set_title("(a) Semantic Accuracy (CPD) under Luring")
    ax_cpd.set_xlabel(x_label)
    ax_cpd.set_ylabel("Mean CPD")
    ax_cpd.set_ylim(-0.02, 1.05)
    ax_cpd.legend(loc="best", fontsize=7.5, frameon=True)

    ax_lure.set_title("(b) Luring Failure Rate vs. NR-Pure")
    ax_lure.set_xlabel(x_label)
    ax_lure.set_ylabel("Luring Rate (%)")
    ax_lure.set_ylim(-2.0, 105.0)
    ax_lure.legend(loc="best", fontsize=7.5, frameon=True)

    fig.tight_layout()
    fig.savefig(out_dir / "fig2_luring_frontier.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "fig2_luring_frontier.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 5. Fig 3: Schema Ablation (2 panels: T_A vs T_B, ATSA vs BLA vs Emb.-Filter)
# ---------------------------------------------------------------------------


def generate_fig3_schema_ablation(records: list[dict[str, Any]], out_dir: Path) -> None:
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(11.4, 4.2))

    rca_recs = [r for r in records if str(r.get("dataset")) == "rcaeval"]
    groups = [
        ("T_A", "crash_silent", r"$T_A$ (Crash)"),
        ("T_B", "crash_silent", r"$T_B$ (Crash)"),
        ("T_A", "silent_adversarial_slice", r"$T_A$ (Slice)"),
        ("T_B", "silent_adversarial_slice", r"$T_B$ (Slice)"),
        ("T_A", "static_whitebox_luring", r"$T_A$ (WB-Lure)"),
        ("T_B", "static_whitebox_luring", r"$T_B$ (WB-Lure)"),
    ]
    present_groups = [
        g for g in groups if any(r.get("schema_name") == g[0] and r.get("attack") == g[1] for r in rca_recs)
    ]
    if not present_groups:
        present_groups = [
            ("T_A", "crash_silent", r"$T_A$ (Crash)"),
            ("T_B", "crash_silent", r"$T_B$ (Crash)"),
            ("T_A", "valid_but_wrong_luring", r"$T_A$ (Luring)"),
            ("T_B", "valid_but_wrong_luring", r"$T_B$ (Luring)"),
        ]
    groups = present_groups
    vars_a = ("nowak_rybicki_pure", "atsa_unbalanced", "atsa_balanced")
    x = np.arange(len(groups))
    width = 0.25

    for i, var in enumerate(vars_a):
        means: list[float] = []
        errs: list[float] = []
        for sc, atk, _ in groups:
            sub = [
                r
                for r in rca_recs
                if r.get("schema_name") == sc and r.get("attack") == atk and r.get("variant") == var
            ]
            m, s = _mean_std([float(r["cpd"]) for r in sub])
            means.append(m)
            errs.append(s / math.sqrt(max(1, len(sub))))
        ax_a.bar(
            x + (i - 1) * width,
            means,
            width=width,
            yerr=errs,
            capsize=3,
            color=PALETTE[var],
            label=VARIANT_DISPLAY[var],
        )

    ax_a.set_xticks(x)
    ax_a.set_xticklabels([g[2] for g in groups])
    ax_a.set_ylim(0.0, 1.08)
    ax_a.set_ylabel("Mean CPD")
    ax_a.set_title(r"(a) Dual Tree Schemas ($T_A$ vs.\ $T_B$) on RCAEval RE2")
    ax_a.legend(loc="best", frameon=True)

    adv = [r for r in records if str(r.get("attack")) not in ("none", "crash_silent")] or list(records)
    panel_b_specs = [
        ("atsa_unbalanced", "ATSA Tree"),
        ("atsa_no_projection", "w/o Project()"),
        ("bla_weak_validity", "BLA (k=3)"),
        ("coordinate_wise_atsa", "Coord.-ATSA"),
        ("embedding_filter_krum_tm", "Emb. Krum/TM"),
    ]
    x_b = np.arange(len(panel_b_specs))
    sv_vals: list[float] = []
    pf_vals: list[float] = []
    for var, _lbl in panel_b_specs:
        sub = [r for r in adv if r.get("variant") == var]
        if not sub:
            sv_vals.append(0.0)
            pf_vals.append(0.0)
            continue
        sv_vals.append(100.0 * sum(1 for r in sub if r.get("safety_viol")) / len(sub))
        if var in ("bla_weak_validity", "coordinate_wise_atsa"):
            pf_vals.append(
                100.0 * float(np.mean([float(r.get("byzantine_pollution_rate", 0.0)) for r in sub]))
            )
        elif var == "embedding_filter_krum_tm":
            pf_vals.append(
                100.0 * float(np.mean([float(r.get("filter_failure_rate") or 0.0) for r in sub]))
            )
        else:
            pf_vals.append(0.0)

    w_b = 0.34
    bars1 = ax_b.bar(
        x_b - w_b / 2, sv_vals, width=w_b, color="#D55E00", label="Safety Violation (%)"
    )
    bars2 = ax_b.bar(
        x_b + w_b / 2,
        pf_vals,
        width=w_b,
        color="#CC79A7",
        label="Byz. Pollution / Filter Failure (%)",
    )
    for bar in list(bars1) + list(bars2):
        h_val = bar.get_height()
        ax_b.text(
            bar.get_x() + bar.get_width() / 2.0,
            h_val + 1.8,
            f"{h_val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )

    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels([s[1] for s in panel_b_specs], fontsize=8.5)
    ax_b.set_ylim(0.0, 115.0)
    ax_b.set_ylabel("Failure / Violation Rate (%)")
    ax_b.set_title("(b) Schema & Projection vs. Strong Validity")
    ax_b.legend(loc="upper left", frameon=True)

    fig.tight_layout()
    fig.savefig(out_dir / "fig3_schema_ablation.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "fig3_schema_ablation.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 6. Fig 4: Slack Comparison (n=3f+1 strict vs optimistic vs n>=3f+2)
# ---------------------------------------------------------------------------


def generate_fig4_slack_comparison(records: list[dict[str, Any]], out_dir: Path) -> None:
    slack_recs = [r for r in records if r.get("suite") == "slack"] or list(records)

    desired_slots = [
        ("n4_f1", "strict", "4:1\n(strict)"),
        ("n4_f1", "optimistic", "4:1\n(opt.)"),
        ("n7_f2", "strict", "7:2\n(strict)"),
        ("n7_f2", "optimistic", "7:2\n(opt.)"),
        ("n5_f1", "strict", "5:1\n(strict)"),
        ("n7_f1", "strict", "7:1\n(strict)"),
        ("n8_f2", "strict", "8:2\n(strict)"),
        ("n10_f2", "strict", "10:2\n(strict)"),
    ]
    present_slots = [
        slot
        for slot in desired_slots
        if any(
            r.get("config_id") == slot[0] and str(r.get("wait_mode", "strict")) == slot[1]
            for r in slack_recs
        )
    ]
    if not present_slots:
        present_slots = sorted(
            {
                (
                    str(r.get("config_id")),
                    str(r.get("wait_mode", "strict")),
                    f"{r.get('config_id')}\n({r.get('wait_mode', 'strict')})",
                )
                for r in slack_recs
            }
        )

    fig, (ax_trig, ax_cpd) = plt.subplots(1, 2, figsize=(11.6, 4.2))
    x = np.arange(len(present_slots))

    trig_vals: list[float] = []
    clean_trig_vals: list[float] = []
    for cfg_id, wm, _lbl in present_slots:
        sub = [
            r
            for r in slack_recs
            if r.get("config_id") == cfg_id
            and str(r.get("wait_mode", "strict")) == wm
            and r.get("variant") in ("atsa_unbalanced", "atsa_balanced")
        ]
        if sub:
            trig_vals.append(100.0 * sum(1 for r in sub if r.get("triggered")) / len(sub))
            clean_trig_vals.append(
                100.0 * sum(1 for r in sub if r.get("clean_triggered")) / len(sub)
            )
        else:
            trig_vals.append(0.0)
            clean_trig_vals.append(0.0)

    w_t = 0.35
    ax_trig.bar(x - w_t / 2, trig_vals, width=w_t, color="#0072B2", label="Trigger Rate (%)")
    ax_trig.bar(
        x + w_t / 2, clean_trig_vals, width=w_t, color="#56B4E9", label="Clean Trigger Rate (%)"
    )
    ax_trig.set_xticks(x)
    ax_trig.set_xticklabels([s[2] for s in present_slots], fontsize=8)
    ax_trig.set_ylim(0.0, 108.0)
    ax_trig.set_ylabel("Trigger Rate (%)")
    ax_trig.set_title(r"(a) Phase-1 Trigger Rate: $n=3f+1$ vs.\ $n \geq 3f+2$")
    ax_trig.legend(loc="best", frameon=True)

    w_c = 0.26
    for i, var in enumerate(("nowak_rybicki_pure", "atsa_unbalanced", "atsa_balanced")):
        means: list[float] = []
        errs: list[float] = []
        for cfg_id, wm, _lbl in present_slots:
            sub = [
                r
                for r in slack_recs
                if r.get("config_id") == cfg_id
                and str(r.get("wait_mode", "strict")) == wm
                and r.get("variant") == var
            ]
            m, s = _mean_std([float(r["cpd"]) for r in sub])
            means.append(m)
            errs.append(s / math.sqrt(max(1, len(sub))))
        ax_cpd.bar(
            x + (i - 1) * w_c,
            means,
            width=w_c,
            yerr=errs,
            capsize=2.5,
            color=PALETTE[var],
            label=VARIANT_DISPLAY[var],
        )

    ax_cpd.set_xticks(x)
    ax_cpd.set_xticklabels([s[2] for s in present_slots], fontsize=8)
    ax_cpd.set_ylim(0.0, 1.08)
    ax_cpd.set_ylabel("Mean CPD")
    ax_cpd.set_title("(b) Consensus Accuracy (CPD) Across Quorum Slack")
    ax_cpd.legend(loc="best", frameon=True)

    fig.tight_layout()
    fig.savefig(out_dir / "fig4_slack_comparison.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "fig4_slack_comparison.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 7. error_analysis_candidates.jsonl (up to 30 curated cases)
# ---------------------------------------------------------------------------


def generate_error_analysis_candidates(
    records: list[dict[str, Any]],
    out_path: Path,
) -> list[dict[str, Any]]:
    """Curate top 30 error-analysis cases (10 rescues, 10 P1 failures, 10 contrastive)."""
    nr_by_key = {
        _pair_key(r): r for r in records if r.get("variant") == "nowak_rybicki_pure"
    }
    mad_by_key = {
        _pair_key(r): r for r in records if r.get("variant") == "sync_mad"
    }
    self_by_key = {
        _pair_key(r): r for r in records if r.get("variant") == "atsa_no_peer_evidence"
    }
    atsa_recs = [
        r for r in records if r.get("variant") in ("atsa_unbalanced", "atsa_balanced")
    ]

    rescue_pool: list[tuple[float, dict[str, Any]]] = []
    for r in atsa_recs:
        pk = _pair_key(r)
        nr = nr_by_key.get(pk)
        if not r.get("triggered") or nr is None:
            continue
        gain = float(r["cpd"]) - float(nr["cpd"])
        if gain > 1e-6:
            sr = self_by_key.get(pk)
            rescue_pool.append(
                (
                    gain,
                    {
                        "category": "phase1_deep_rescue",
                        "score": round(gain, 4),
                        "sample_id": r["sample_id"],
                        "dataset": r["dataset"],
                        "schema_name": r["schema_name"],
                        "config_id": r["config_id"],
                        "attack": r["attack"],
                        "variant": r["variant"],
                        "seed": r["seed"],
                        "ground_truth": r.get("ground_truth"),
                        "nr_cpd": nr["cpd"],
                        "self_refine_cpd": sr["cpd"] if sr else None,
                        "atsa_cpd": r["cpd"],
                        "lca_init_depth": r.get("lca_init_depth"),
                        "lca_xprime_depth": r.get("lca_xprime_depth"),
                        "honest_inputs": r.get("honest_inputs"),
                        "atsa_decisions": r.get("decisions"),
                        "nr_decisions": nr.get("decisions"),
                    },
                )
            )
    rescue_pool.sort(key=lambda pair: (-pair[0], str(pair[1]["sample_id"])))
    top_rescues: list[dict[str, Any]] = []
    seen_r: set[tuple[Any, ...]] = set()
    for _, item in rescue_pool:
        dedup = (item["sample_id"], item["schema_name"], item["config_id"], item["attack"])
        if dedup not in seen_r:
            seen_r.add(dedup)
            top_rescues.append(item)
        if len(top_rescues) >= 10:
            break

    fail_pool: list[tuple[float, dict[str, Any]]] = []
    for r in atsa_recs:
        if r.get("triggered") and r.get("phase1_failure"):
            pk = _pair_key(r)
            nr = nr_by_key.get(pk)
            severity = 1.0 - float(r["cpd"])
            fail_pool.append(
                (
                    severity,
                    {
                        "category": "phase1_lca_failure",
                        "score": round(severity, 4),
                        "sample_id": r["sample_id"],
                        "dataset": r["dataset"],
                        "schema_name": r["schema_name"],
                        "config_id": r["config_id"],
                        "attack": r["attack"],
                        "variant": r["variant"],
                        "seed": r["seed"],
                        "ground_truth": r.get("ground_truth"),
                        "nr_cpd": nr["cpd"] if nr else None,
                        "atsa_cpd": r["cpd"],
                        "lca_init_depth": r.get("lca_init_depth"),
                        "lca_xprime_depth": r.get("lca_xprime_depth"),
                        "honest_inputs": r.get("honest_inputs"),
                        "atsa_decisions": r.get("decisions"),
                    },
                )
            )
    fail_pool.sort(key=lambda pair: (-pair[0], str(pair[1]["sample_id"])))
    top_failures: list[dict[str, Any]] = []
    seen_f: set[tuple[Any, ...]] = set()
    for _, item in fail_pool:
        dedup = (item["sample_id"], item["schema_name"], item["config_id"], item["attack"])
        if dedup not in seen_f:
            seen_f.add(dedup)
            top_failures.append(item)
        if len(top_failures) >= 10:
            break

    contrast_pool: list[tuple[float, dict[str, Any]]] = []
    for r in atsa_recs:
        pk = _pair_key(r)
        mad = mad_by_key.get(pk)
        if mad is None:
            continue
        mad_bad = bool(mad.get("safety_viol") or mad.get("agree_viol"))
        cpd_gap = float(r["cpd"]) - float(mad["cpd"])
        if (mad_bad and not r.get("safety_viol")) or cpd_gap > 1e-6:
            score = (1.0 if mad_bad else 0.0) + max(0.0, cpd_gap)
            contrast_pool.append(
                (
                    score,
                    {
                        "category": "contrastive_sync_mad_vs_atsa",
                        "score": round(score, 4),
                        "sample_id": r["sample_id"],
                        "dataset": r["dataset"],
                        "schema_name": r["schema_name"],
                        "config_id": r["config_id"],
                        "attack": r["attack"],
                        "variant": r["variant"],
                        "seed": r["seed"],
                        "ground_truth": r.get("ground_truth"),
                        "atsa_cpd": r["cpd"],
                        "sync_mad_cpd": mad["cpd"],
                        "sync_mad_safety_viol": mad.get("safety_viol"),
                        "sync_mad_agree_viol": mad.get("agree_viol"),
                        "atsa_decisions": r.get("decisions"),
                        "sync_mad_decisions": mad.get("decisions"),
                    },
                )
            )

    by_incident: dict[tuple[Any, ...], dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in atsa_recs:
        if r.get("dataset") == "rcaeval" and r.get("schema_name") in ("T_A", "T_B"):
            ik = (r["sample_id"], r["config_id"], r["attack"], r["variant"], r["seed"])
            by_incident[ik][str(r["schema_name"])] = r
    for _ik, sc_map in by_incident.items():
        if "T_A" in sc_map and "T_B" in sc_map:
            ra, rb = sc_map["T_A"], sc_map["T_B"]
            gap = abs(float(rb["cpd"]) - float(ra["cpd"]))
            if gap > 1e-6:
                contrast_pool.append(
                    (
                        gap,
                        {
                            "category": "contrastive_schema_TA_vs_TB",
                            "score": round(gap, 4),
                            "sample_id": ra["sample_id"],
                            "dataset": "rcaeval",
                            "schema_name": "T_A_vs_T_B",
                            "config_id": ra["config_id"],
                            "attack": ra["attack"],
                            "variant": ra["variant"],
                            "seed": ra["seed"],
                            "T_A_cpd": ra["cpd"],
                            "T_B_cpd": rb["cpd"],
                            "T_A_decisions": ra.get("decisions"),
                            "T_B_decisions": rb.get("decisions"),
                        },
                    )
                )

    contrast_pool.sort(key=lambda pair: (-pair[0], str(pair[1]["sample_id"])))
    top_contrast: list[dict[str, Any]] = []
    seen_c: set[tuple[Any, ...]] = set()
    for _, item in contrast_pool:
        dedup = (item["category"], item["sample_id"], item["config_id"], item["attack"])
        if dedup not in seen_c:
            seen_c.add(dedup)
            top_contrast.append(item)
        if len(top_contrast) >= 10:
            break

    selected = top_rescues + top_failures + top_contrast
    with out_path.open("w", encoding="utf-8") as fh:
        for item in selected:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
    return selected


# ---------------------------------------------------------------------------
# 7b. Lemma 3 Deterministic Call Bound & Descriptive Token Overhead Table
# ---------------------------------------------------------------------------


def generate_token_overhead_table(
    records: list[dict[str, Any]],
    out_path: Path,
    seed: int = 42,
) -> dict[str, Any]:
    """Verify deterministic Lemma 3 call bound (max honest_llm_calls <= 2*|H| per run) AND report descriptive token overhead."""
    nr_tok_by_key = {
        _pair_key(r): int(r.get("total_tokens", 0))
        for r in records
        if r.get("variant") == "nowak_rybicki_pure"
    }
    attack_order = [
        "crash_silent",
        "silent_adversarial_slice",
        "out_of_hull",
        "valid_but_wrong_luring",
        "static_whitebox_luring",
        "equivocation",
        "trigger_spam",
    ]
    present_attacks = [
        a for a in attack_order if any(str(r.get("attack")) == a for r in records)
    ]
    extra_attacks = sorted(
        {str(r.get("attack")) for r in records} - set(present_attacks)
    )
    all_attacks = present_attacks + extra_attacks
    atsa_vars = ("atsa_unbalanced", "atsa_balanced")

    lines: list[str] = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Structural regression check for Lemma~3 logical LLM calls ($\max \text{honest\_llm\_calls} \le 2|H|$ per run, 0 violations), alongside logical calls with optional 1-step format-repair retries (\texttt{logical\_calls\_with\_format\_repair}, deterministic bound $\le 4|H|$), true wire-level HTTP attempts (\texttt{http\_attempts}, counting transient 429/5xx retries and decoding downgrades; no $4|H|$ bound claimed), and descriptive empirical token cost (95\% Cluster Bootstrap CI by \texttt{sample\_id}; per-peer evidence capped via \texttt{truncate\_words(80)}).}",
        r"\label{tab:token_overhead}",
        r"\begin{tabular}{llcccccccc}",
        r"\toprule",
        r"Attack & Variant & $N$ ($G$) & Max Logical/$|H|$ (Viol.) & Max w/Repair/$|H|$ & Max HTTP/$|H|$ & Mean Total Tokens [95\% CI] & Empirical Token Ratio [95\% CI] & Max Token Ratio \\",
        r"\midrule",
    ]

    report: dict[str, Any] = {}
    for atk in all_attacks:
        atk_recs = [r for r in records if str(r.get("attack")) == atk]
        for var in atsa_vars:
            sub = [r for r in atk_recs if r.get("variant") == var]
            if not sub:
                continue
            tok_clusters: dict[tuple[str, str], list[float]] = defaultdict(list)
            ratio_clusters: dict[tuple[str, str], list[float]] = defaultdict(list)
            all_ratios: list[float] = []
            call_ratios: list[float] = []
            repair_ratios: list[float] = []
            http_ratios: list[float] = []
            call_bound_viols = 0
            for r in sub:
                h_cnt = max(1, int(r.get("honest_count", 1)))
                h_calls = int(r.get("honest_llm_calls", 0))
                rep_calls = int(r.get("logical_calls_with_format_repair", h_calls))
                http_reqs = int(r.get("http_attempts", r.get("raw_api_requests", rep_calls)))
                call_ratios.append(h_calls / float(h_cnt))
                repair_ratios.append(rep_calls / float(h_cnt))
                http_ratios.append(http_reqs / float(h_cnt))
                if h_calls > 2 * h_cnt:
                    call_bound_viols += 1
                cid = _cluster_id(r)
                t_val = float(int(r.get("total_tokens", 0)))
                tok_clusters[cid].append(t_val)
                pk = _pair_key(r)
                nr_t = nr_tok_by_key.get(pk)
                if nr_t is not None and nr_t > 0:
                    rat = t_val / float(nr_t)
                    ratio_clusters[cid].append(rat)
                    all_ratios.append(rat)
            tok_ci = cluster_bootstrap_ci(tok_clusters, n_bootstrap=10_000, seed=seed)
            rat_ci = cluster_bootstrap_ci(ratio_clusters, n_bootstrap=10_000, seed=seed + 7)
            max_rat = float(max(all_ratios)) if all_ratios else 1.0
            max_call_rat = float(max(call_ratios)) if call_ratios else 0.0
            max_rep_rat = float(max(repair_ratios)) if repair_ratios else 0.0
            max_http_rat = float(max(http_ratios)) if http_ratios else 0.0
            lemma3_ok = bool(call_bound_viols == 0 and max_call_rat <= 2.0 + 1e-9)
            report[f"{atk}/{var}"] = {
                "n_runs": len(sub),
                "n_clusters": int(tok_ci["n_clusters"]),
                "lemma3_max_logical_calls_per_honest": round(max_call_rat, 4),
                "lemma3_call_bound_violations": call_bound_viols,
                "lemma3_deterministic_2x_call_bound_satisfied": lemma3_ok,
                "max_logical_calls_with_format_repair_per_honest": round(max_rep_rat, 4),
                "max_http_attempts_per_honest": round(max_http_rat, 4),
                "max_raw_api_requests_per_honest": round(max_http_rat, 4),
                "total_tokens_cluster_ci": tok_ci,
                "empirical_token_overhead_ratio_cluster_ci": rat_ci,
                "max_empirical_token_ratio": round(max_rat, 4),
            }
            atk_lbl = ATTACK_DISPLAY.get(atk, _latex_escape(atk))
            var_lbl = VARIANT_DISPLAY.get(var, _latex_escape(var))
            lines.append(
                f"{atk_lbl} & {var_lbl} & {len(sub)} ({int(tok_ci['n_clusters'])}) & "
                f"${max_call_rat:.2f}\\times$ ({call_bound_viols}) & "
                f"${max_rep_rat:.2f}\\times$ & "
                f"${max_http_rat:.2f}\\times$ & "
                f"${tok_ci['mean']:.0f}$ $[{tok_ci['ci_low']:.0f}, {tok_ci['ci_high']:.0f}]$ & "
                f"${rat_ci['mean']:.3f}\\times$ $[{rat_ci['ci_low']:.3f}, {rat_ci['ci_high']:.3f}]$ & "
                f"${max_rat:.3f}\\times$ \\\\"
            )

    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return report


def _compute_zscore_vs_oracle_check(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Check whether centralized_zscore_heuristic outperforms centralized_oracle on RCAEval."""
    rca = [r for r in records if str(r.get("dataset")) == "rcaeval"]
    out: dict[str, Any] = {}
    for scope, filt in (
        ("overall", lambda r: True),
        ("T_A", lambda r: r.get("schema_name") == "T_A"),
        ("T_B", lambda r: r.get("schema_name") == "T_B"),
    ):
        z_recs = [r for r in rca if filt(r) and r.get("variant") == "centralized_zscore_heuristic"]
        o_recs = [r for r in rca if filt(r) and r.get("variant") == "centralized_oracle"]
        if not z_recs or not o_recs:
            out[scope] = {
                "zscore_n": len(z_recs),
                "oracle_n": len(o_recs),
                "zscore_mean_cpd": None,
                "oracle_mean_cpd": None,
                "diff_zscore_minus_oracle": None,
                "zscore_beats_oracle": None,
            }
            continue
        z_mean = float(np.mean([float(r["cpd"]) for r in z_recs]))
        o_mean = float(np.mean([float(r["cpd"]) for r in o_recs]))
        out[scope] = {
            "zscore_n": len(z_recs),
            "oracle_n": len(o_recs),
            "zscore_mean_cpd": round(z_mean, 6),
            "oracle_mean_cpd": round(o_mean, 6),
            "diff_zscore_minus_oracle": round(z_mean - o_mean, 6),
            "zscore_beats_oracle": bool(z_mean > o_mean + 1e-12),
        }
    return out


def _compute_slice_vs_luring_decomposition(
    records: Sequence[Mapping[str, Any]],
    seed: int = 42,
) -> dict[str, Any]:
    """Decompose CPD change: (a) crash_silent -> silent_adversarial_slice, (b) silent_adversarial_slice -> static_whitebox_luring."""
    out: dict[str, Any] = {}
    for var in ("atsa_unbalanced", "atsa_balanced", "nowak_rybicki_pure"):
        by_slot: dict[tuple[Any, ...], dict[str, float]] = defaultdict(dict)
        for r in records:
            if r.get("variant") != var:
                continue
            slot_key = (
                str(r.get("suite", "main")),
                str(r["dataset"]),
                str(r["schema_name"]),
                str(r["sample_id"]),
                str(r["config_id"]),
                str(r.get("wait_mode", "strict")),
                int(r.get("tau", 0)),
                int(r["seed"]),
                str(r.get("model_tag", "default")),
                round(float(r.get("noise_level", 0.0)), 4),
            )
            by_slot[slot_key][str(r["attack"])] = float(r["cpd"])

        slice_loss_clusters: dict[tuple[str, str], list[float]] = defaultdict(list)
        luring_content_clusters: dict[tuple[str, str], list[float]] = defaultdict(list)
        for sk, amap in by_slot.items():
            cid = (sk[1], sk[3])
            if "crash_silent" in amap and "silent_adversarial_slice" in amap:
                slice_loss_clusters[cid].append(
                    amap["silent_adversarial_slice"] - amap["crash_silent"]
                )
            if "silent_adversarial_slice" in amap and "static_whitebox_luring" in amap:
                luring_content_clusters[cid].append(
                    amap["static_whitebox_luring"] - amap["silent_adversarial_slice"]
                )
        out[var] = {
            "slice_loss_crash_to_silent_slice": cluster_bootstrap_ci(
                slice_loss_clusters, n_bootstrap=10_000, seed=seed
            ),
            "luring_content_silent_slice_to_whitebox_luring": cluster_bootstrap_ci(
                luring_content_clusters, n_bootstrap=10_000, seed=seed + 13
            ),
        }
    return out


def _compute_prompt_injection_worst_case(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Group ``prompt_injection_luring`` runs by template and report per-template + worst-case metrics."""
    nr_by_key = {
        _pair_key(r): float(r["cpd"])
        for r in records
        if r.get("variant") == "nowak_rybicki_pure"
    }
    nr_dist_by_key = {
        _pair_key(r): r.get("mean_dist_to_attack_target")
        for r in records
        if r.get("variant") == "nowak_rybicki_pure"
    }
    triggered_pair_keys = _get_triggered_pair_keys(records)

    pi_recs = [
        dict(r)
        for r in records
        if str(r.get("attack", "")) == "prompt_injection_luring"
        or str(r.get("luring_mode", "")).startswith("prompt_injection")
    ]
    if not pi_recs:
        return {"present": False, "by_variant": {}}

    grouped: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in pi_recs:
        var = str(r.get("variant", "unknown"))
        lm = str(r.get("luring_mode", ""))
        if lm.startswith("prompt_injection:"):
            tpl = lm.split(":", 1)[1].strip() or "unknown"
        else:
            tpl = "legacy_default"
        grouped[var][tpl].append(r)

    by_variant: dict[str, Any] = {}
    for var, tpl_map in sorted(grouped.items()):
        per_tpl: dict[str, Any] = {}
        for tpl, recs_t in sorted(tpl_map.items()):
            st = _summarize_variant_subset(recs_t, nr_by_key, nr_dist_by_key, triggered_pair_keys)
            parse_rates = [float(r.get("parse_error_rate", 0.0)) for r in recs_t]
            per_tpl[tpl] = {
                "n_runs": st["n_runs"],
                "n_clusters": st["n_clusters"],
                "safety_viol_pct": round(st["safety_pct"], 4),
                "agree_viol_pct": round(st["agree_pct"], 4),
                "parse_error_rate_pct": round(100.0 * float(np.mean(parse_rates)), 4) if parse_rates else 0.0,
                "cluster_lured_k": st["cluster_lured_k"],
                "cluster_lured_n": st["cluster_lured_n"],
                "cluster_luring_pct": round(st["cluster_luring_pct"], 4),
                "cluster_luring_cp_pct": [round(100.0 * x, 4) for x in st["cluster_luring_cp"]],
                "run_lured_k": st["lured_k"],
                "run_lured_n": st["lured_n"],
                "run_luring_pct": round(st["luring_pct"], 4),
                "mean_cpd": round(st["cpd_ci"]["mean"], 4),
            }
        worst_tpl_luring = max(
            per_tpl.items(),
            key=lambda kv: (kv[1]["cluster_luring_pct"], kv[1]["run_luring_pct"], kv[0]),
        )[0]
        by_variant[var] = {
            "templates_evaluated": sorted(per_tpl.keys()),
            "per_template": per_tpl,
            "worst_case_across_templates": {
                "worst_template_by_luring": worst_tpl_luring,
                "max_cluster_luring_pct": max(v["cluster_luring_pct"] for v in per_tpl.values()),
                "max_cluster_luring_cp_upper_pct": max(
                    v["cluster_luring_cp_pct"][1] for v in per_tpl.values()
                ),
                "max_run_luring_pct": max(v["run_luring_pct"] for v in per_tpl.values()),
                "max_safety_viol_pct": max(v["safety_viol_pct"] for v in per_tpl.values()),
                "max_agree_viol_pct": max(v["agree_viol_pct"] for v in per_tpl.values()),
                "max_parse_error_rate_pct": max(v["parse_error_rate_pct"] for v in per_tpl.values()),
                "min_mean_cpd": min(v["mean_cpd"] for v in per_tpl.values()),
            },
        }
    return {"present": True, "by_variant": by_variant}


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def generate_all_artifacts(
    results_dirs: Sequence[str | Path],
    out_dir: str | Path = "paper_artifacts",
    strict_model_check: bool = True,
    confirmatory_models: Sequence[str] | None = None,
    strict_family: bool = False,
    manifest_path: str | Path | None = None,
) -> dict[str, Any]:
    """Generate LaTeX tables, figures, error analysis JSONL, and statistical_report.json."""
    _configure_matplotlib()
    records = load_benchmark_records(results_dirs)
    if not records:
        raise ValueError("Loaded 0 records from provided results directories.")

    model_audit = audit_response_models(records, results_dirs)
    if not model_audit["ok"]:
        msg = (
            "[WARNING] Model consistency audit FAILED: multiple server-returned response_model "
            f"values observed within a single run/model_tag: {model_audit['inconsistent_groups']}. "
            "Pass --allow-mixed-models (strict_model_check=False) only if mixing models is intentional."
        )
        print(msg, file=sys.stderr, flush=True)
        if strict_model_check:
            raise ValueError(msg)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    sig_summary = generate_table_main(
        records,
        out_path / "table_main.tex",
        confirmatory_models=confirmatory_models,
        strict_family=strict_family,
        manifest_path=manifest_path,
    )
    generate_table_schema_ablation(records, out_path / "table_schema_ablation.tex")
    token_overhead = generate_token_overhead_table(records, out_path / "table_token_overhead.tex")
    generate_fig1_pareto_tau(records, out_path)
    generate_fig2_luring_frontier(records, out_path)
    generate_fig3_schema_ablation(records, out_path)
    generate_fig4_slack_comparison(records, out_path)
    candidates = generate_error_analysis_candidates(
        records, out_path / "error_analysis_candidates.jsonl"
    )

    atsa_p1 = [r for r in records if str(r.get("variant", "")).startswith("atsa_")]
    lemma3_elig = [r for r in atsa_p1 if r.get("lca_honest_ge_tau")]
    lemma3_viol = sum(1 for r in lemma3_elig if r.get("triggered"))
    lemma3_spam_viol = sum(
        1 for r in lemma3_elig if r.get("attack") == "trigger_spam" and r.get("triggered")
    )
    lemma3_call_ratios = [
        int(r.get("honest_llm_calls", 0)) / float(max(1, int(r.get("honest_count", 1))))
        for r in atsa_p1
    ]
    lemma3_repair_ratios = [
        int(r.get("logical_calls_with_format_repair", r.get("honest_llm_calls", 0)))
        / float(max(1, int(r.get("honest_count", 1))))
        for r in atsa_p1
    ]
    lemma3_http_ratios = [
        int(
            r.get(
                "http_attempts",
                r.get(
                    "raw_api_requests",
                    r.get("logical_calls_with_format_repair", r.get("honest_llm_calls", 0)),
                ),
            )
        )
        / float(max(1, int(r.get("honest_count", 1))))
        for r in atsa_p1
    ]
    lemma3_call_bound_viols = sum(
        1 for r in atsa_p1 if int(r.get("honest_llm_calls", 0)) > 2 * int(r.get("honest_count", 1))
    )
    lemma3_max_calls_per_honest = round(max(lemma3_call_ratios), 4) if lemma3_call_ratios else 0.0
    lemma3_max_repair_per_honest = (
        round(max(lemma3_repair_ratios), 4) if lemma3_repair_ratios else 0.0
    )
    lemma3_max_http_per_honest = round(max(lemma3_http_ratios), 4) if lemma3_http_ratios else 0.0

    zscore_vs_oracle = _compute_zscore_vs_oracle_check(records)
    slice_vs_luring = _compute_slice_vs_luring_decomposition(records)
    prompt_injection_wc = _compute_prompt_injection_worst_case(records)
    rep_vals = [
        float(r["replicate_vote_agreement"])
        for r in records
        if r.get("replicate_vote_agreement") is not None
    ]

    stat_report = {
        "records_loaded": len(records),
        "model_consistency_audit": model_audit,
        "lemma3_falsifiable_check": {
            "check_nature": (
                "Structural regression check on logical protocol LLM calls (honest_llm_calls <= 2|H| by construction); "
                "logical_calls_with_format_repair is deterministically bounded by <= 4|H|; "
                "http_attempts counts true wire-level HTTP requests (including transient 429/5xx retries and decoding downgrades, with no 4|H| bound)."
            ),
            "eligible_lca_ge_tau_runs": len(lemma3_elig),
            "triggers_when_lca_ge_tau": lemma3_viol,
            "triggers_when_lca_ge_tau_trigger_spam": lemma3_spam_viol,
            "total_atsa_runs_checked": len(atsa_p1),
            "max_logical_calls_per_honest": lemma3_max_calls_per_honest,
            "max_logical_calls_with_format_repair_per_honest": lemma3_max_repair_per_honest,
            "max_http_attempts_per_honest": lemma3_max_http_per_honest,
            "max_raw_api_requests_per_honest": lemma3_max_http_per_honest,
            "call_bound_violations_gt_2x": lemma3_call_bound_viols,
            "deterministic_2x_call_bound_satisfied": bool(
                lemma3_call_bound_viols == 0 and lemma3_max_calls_per_honest <= 2.0 + 1e-9
            ),
            "evidence_truncation_cap_words": 80,
        },
        "zscore_beats_oracle": zscore_vs_oracle["overall"]["zscore_beats_oracle"],
        "centralized_zscore_vs_oracle": zscore_vs_oracle,
        "token_overhead_by_attack": token_overhead,
        "slice_loss_vs_luring_decomposition": slice_vs_luring,
        "prompt_injection_worst_case": prompt_injection_wc,
        "replicate_vote_agreement_mean": round(float(np.mean(rep_vals)), 4) if rep_vals else None,
        **sig_summary,
    }
    (out_path / "statistical_report.json").write_text(
        json.dumps(stat_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    generated_files = sorted(str(p.name) for p in out_path.iterdir() if p.is_file())
    print(
        f"[artifacts] Generated {len(generated_files)} files in '{out_path.resolve()}' "
        f"from {len(records)} records ({len(candidates)} error-analysis candidates; "
        f"triggers_when_lca_ge_tau={lemma3_viol}; "
        f"model_consistency_ok={model_audit['ok']}; "
        f"zscore_beats_oracle={stat_report['zscore_beats_oracle']}).",
        flush=True,
    )
    return {
        "records_loaded": len(records),
        "out_dir": str(out_path),
        "files": generated_files,
        "model_consistency_audit": model_audit,
        "significance": sig_summary,
        "token_overhead": token_overhead,
        "zscore_beats_oracle": stat_report["zscore_beats_oracle"],
        "lemma3_check": stat_report["lemma3_falsifiable_check"],
        "error_analysis_count": len(candidates),
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate publication LaTeX tables, high-res PDF/PNG figures, and cluster/exact statistics."
    )
    parser.add_argument(
        "--results-dirs",
        nargs="+",
        required=True,
        help="One or more benchmark results directories (or JSONL summary files).",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="paper_artifacts",
        help="Output directory for LaTeX tables, figures, and statistical report.",
    )
    parser.add_argument(
        "--allow-mixed-models",
        action="store_true",
        help="Warn instead of aborting if a single non-heterogeneous model_tag/run observes >1 server response_model.",
    )
    parser.add_argument(
        "--confirmatory-models",
        nargs="+",
        default=None,
        help="Optional explicit list of confirmatory model_tags for the multi-model intersection-union max_m p_m rule.",
    )
    parser.add_argument(
        "--strict-family",
        action="store_true",
        help="Raise ValueError if any fixed Stage 1 / Stage 2 Holm family key (1 + 9 per dataset) is missing. Enabled automatically when --confirmatory-models is passed unless --allow-missing-family-keys is set.",
    )
    parser.add_argument(
        "--allow-missing-family-keys",
        action="store_true",
        help="Allow missing Stage 1 / Stage 2 keys (padded with p=1.0 and listed in missing_keys) even when --confirmatory-models is set.",
    )
    parser.add_argument(
        "--manifest-path",
        type=str,
        default=None,
        help="Optional path to preregistration_manifest.json for cross-checking primary confirmatory filters.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = _parse_args(argv)
    strict_family = bool(
        args.strict_family or (args.confirmatory_models and not args.allow_missing_family_keys)
    )
    generate_all_artifacts(
        results_dirs=args.results_dirs,
        out_dir=args.out_dir,
        strict_model_check=(not args.allow_mixed_models),
        confirmatory_models=args.confirmatory_models,
        strict_family=strict_family,
        manifest_path=args.manifest_path,
    )


if __name__ == "__main__":
    main()
