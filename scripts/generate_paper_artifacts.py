"""Aggregate multi-seed/multi-model ATSA benchmark logs and generate paper tables & figures.

Outputs written to ``--out-dir`` (default ``paper_artifacts/``):
1. ``table_main.tex``: Booktabs LaTeX main comparison table (mean +- std + paired p-values).
2. ``table_schema_ablation.tex``: Booktabs LaTeX table for "Schema as a Fault-Tolerance Parameter".
3. ``fig1_pareto_tau.pdf`` & ``.png``: Pareto curve of CPD vs Total Tokens across tau.
4. ``fig2_luring_frontier.pdf`` & ``.png``: Failure frontier (CPD & Luring Rate) by noise / wrong honest count & f.
5. ``fig3_schema_ablation.pdf`` & ``.png``: Two-panel (a) T_A vs T_B and (b) ATSA vs BLA vs H-CSC.
6. ``fig4_slack_comparison.pdf`` & ``.png``: Tight boundary n=3f+1 (strict vs optimistic) vs slack n>=3f+2.
7. ``error_analysis_candidates.jsonl``: Top 30 curated cases (10 rescues, 10 P1 failures, 10 contrastive).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

VARIANT_ORDER = (
    "atsa_unbalanced",
    "atsa_balanced",
    "nowak_rybicki_pure",
    "majority_vote",
    "sync_mad",
    "bla_weak_validity",
    "hcsc_embedding",
    "centralized_oracle",
)

VARIANT_DISPLAY = {
    "atsa_unbalanced": "ATSA (Unbalanced)",
    "atsa_balanced": "ATSA (Balanced)",
    "nowak_rybicki_pure": "Nowak--Rybicki Pure",
    "majority_vote": "Majority Vote",
    "sync_mad": "Sync-MAD",
    "bla_weak_validity": "BLA (Weak Validity)",
    "hcsc_embedding": "H-CSC (Embedding)",
    "centralized_oracle": "Centralized Oracle",
}

# Okabe-Ito colorblind-safe palette
PALETTE = {
    "atsa_unbalanced": "#0072B2",
    "atsa_balanced": "#009E73",
    "atsa_balanced_1": "#009E73",
    "atsa_balanced_2": "#56B4E9",
    "nowak_rybicki_pure": "#D55E00",
    "majority_vote": "#CC79A7",
    "sync_mad": "#E69F00",
    "bla_weak_validity": "#E69F00",
    "hcsc_embedding": "#CC79A7",
    "centralized_oracle": "#333333",
}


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
    """Load and merge ``full_summary.jsonl`` (or ``pilot_summary.jsonl``) from one or more directories."""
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
                    rec.setdefault("suite", "main")
                    rec.setdefault("wait_mode", "strict")
                    rec.setdefault("noise_level", 0.0)
                    rec.setdefault("model_tag", "default")
                    rec.setdefault("leaf_acc", 1.0 if float(rec.get("cpd", 0.0)) >= 0.9999 else 0.0)
                    rec.setdefault("deep_wrong_rate", 0.0)
                    rec.setdefault("byzantine_pollution_rate", 0.0)
                    rec.setdefault("total_tokens", int(rec.get("prompt_tokens", 0)) + int(rec.get("completion_tokens", 0)))
                    rec.setdefault("source_dir", str(p))
                    records.append(rec)
    return records


def paired_significance_tests(
    diffs: Sequence[float],
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Compute paired bootstrap two-sided p-value, 95% CI, and Wilcoxon signed-rank p-value."""
    arr = np.asarray(list(diffs), dtype=np.float64)
    if arr.size == 0:
        return {
            "n_pairs": 0,
            "mean_diff": 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "bootstrap_p": 1.0,
            "wilcoxon_p": 1.0,
        }

    mean_diff = float(np.mean(arr))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_bootstrap, arr.size))
    boot_means = np.mean(arr[idx], axis=1)
    ci_low = float(np.percentile(boot_means, 2.5))
    ci_high = float(np.percentile(boot_means, 97.5))
    # Two-sided bootstrap p-value around null hypothesis mean_diff == 0
    p_pos = float(np.mean(boot_means <= 0.0))
    p_neg = float(np.mean(boot_means >= 0.0))
    boot_p = min(1.0, 2.0 * min(p_pos, p_neg))

    non_zero = arr[np.abs(arr) > 1e-12]
    if non_zero.size >= 1:
        try:
            _, wilc_p = stats.wilcoxon(non_zero, zero_method="wilcox", alternative="two-sided")
            wilc_p = float(wilc_p) if not math.isnan(float(wilc_p)) else 1.0
        except ValueError:
            wilc_p = 1.0
    else:
        wilc_p = 1.0

    return {
        "n_pairs": int(arr.size),
        "mean_diff": mean_diff,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "bootstrap_p": boot_p,
        "wilcoxon_p": wilc_p,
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


def _sig_stars(p_val: float, delta: float) -> str:
    if delta <= 0.0:
        return ""
    if p_val < 0.01:
        return "^{**}"
    if p_val < 0.05:
        return "^{*}"
    return ""


# ---------------------------------------------------------------------------
# 1. table_main.tex
# ---------------------------------------------------------------------------


def generate_table_main(records: list[dict[str, Any]], out_path: Path) -> dict[str, Any]:
    """Generate booktabs LaTeX main comparison table across all baselines & ATSA."""
    main_recs = [r for r in records if r.get("suite") == "main"]
    if not main_recs:
        main_recs = list(records)

    datasets_present = sorted({str(r["dataset"]) for r in main_recs})
    nr_by_key = {
        _pair_key(r): float(r["cpd"])
        for r in main_recs
        if r.get("variant") == "nowak_rybicki_pure"
    }

    lines: list[str] = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\caption{Main benchmark comparison across safety, agreement, semantic accuracy (CPD $\text{mean} \pm \text{std}$), leaf accuracy, deep-wrong rate, LLM call budget, and total tokens. Stars denote paired significance vs.\ Nowak--Rybicki Pure ($^{*} p<0.05$, $^{**} p<0.01$, paired bootstrap / Wilcoxon).}",
        r"\label{tab:main_results}",
        r"\begin{tabular}{llccccccc}",
        r"\toprule",
        r"Dataset & Method & Safety Viol. (\%) & Agree Viol. (\%) & CPD ($\uparrow$) & Leaf Acc. (\%) & Deep Wrong (\%) & LLM Calls & Total Tokens \\",
        r"\midrule",
    ]

    sig_summary: dict[str, Any] = {}
    for d_idx, ds in enumerate(datasets_present):
        ds_recs = [r for r in main_recs if str(r["dataset"]) == ds]
        ds_label = "DBpedia" if ds == "dbpedia" else ("RCAEval RE2" if ds == "rcaeval" else _latex_escape(ds))
        variants_here = [v for v in VARIANT_ORDER if any(r["variant"] == v for r in ds_recs)]

        for v_idx, var in enumerate(variants_here):
            v_recs = [r for r in ds_recs if r["variant"] == var]
            if not v_recs:
                continue
            n_r = len(v_recs)
            safety_pct = 100.0 * sum(1 for r in v_recs if r.get("safety_viol")) / n_r
            agree_pct = 100.0 * sum(1 for r in v_recs if r.get("agree_viol")) / n_r

            # Compute mean +- std across seeds when multiple seeds exist, else across runs.
            by_seed: dict[int, list[float]] = defaultdict(list)
            for r in v_recs:
                by_seed[int(r["seed"])].append(float(r["cpd"]))
            if len(by_seed) >= 2:
                seed_means = [float(np.mean(vs)) for vs in by_seed.values()]
                cpd_mean, cpd_std = _mean_std(seed_means)
            else:
                cpd_mean, cpd_std = _mean_std([float(r["cpd"]) for r in v_recs])

            leaf_pct = 100.0 * float(np.mean([float(r.get("leaf_acc", 0.0)) for r in v_recs]))
            dw_pct = 100.0 * float(np.mean([float(r.get("deep_wrong_rate", 0.0)) for r in v_recs]))
            avg_calls = float(
                np.mean(
                    [
                        float(r.get("honest_llm_calls", 0)) / max(1, int(r.get("honest_count", 1)))
                        for r in v_recs
                    ]
                )
            )
            tot_tokens = int(sum(int(r.get("total_tokens", 0)) for r in v_recs))

            stars = ""
            if var in ("atsa_unbalanced", "atsa_balanced"):
                diffs = [
                    float(r["cpd"]) - nr_by_key[_pair_key(r)]
                    for r in v_recs
                    if _pair_key(r) in nr_by_key
                ]
                sig = paired_significance_tests(diffs)
                sig_summary[f"{ds}/{var}"] = sig
                p_eff = max(sig["bootstrap_p"], sig["wilcoxon_p"]) if sig["n_pairs"] >= 5 else sig["bootstrap_p"]
                stars = _sig_stars(p_eff, sig["mean_diff"])

            ds_cell = ds_label if v_idx == 0 else ""
            method_cell = VARIANT_DISPLAY.get(var, _latex_escape(var))
            if var.startswith("atsa_"):
                method_cell = r"\textbf{" + method_cell + "}"
            lines.append(
                f"{ds_cell} & {method_cell} & {safety_pct:.1f} & {agree_pct:.1f} & "
                f"${cpd_mean:.3f} \\pm {cpd_std:.3f}{stars}$ & {leaf_pct:.1f} & {dw_pct:.1f} & "
                f"{avg_calls:.2f} & {tot_tokens:,} \\\\"
            )
        if d_idx < len(datasets_present) - 1:
            lines.append(r"\midrule")

    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return sig_summary


# ---------------------------------------------------------------------------
# 2. table_schema_ablation.tex
# ---------------------------------------------------------------------------


def generate_table_schema_ablation(records: list[dict[str, Any]], out_path: Path) -> None:
    """Generate booktabs LaTeX table for 'Schema as a Fault-Tolerance Parameter'."""
    lines: list[str] = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\caption{Schema as a fault-tolerance parameter. Top: dual RCAEval RE2 tree parameterizations ($T_A$: Fault$\rightarrow$Service vs.\ $T_B$: Service$\rightarrow$Fault). Bottom: schema expressiveness vs.\ strong validity comparing ATSA Tree against BLA Weak Validity ($k=3$ claims) and H-CSC Embedding filtering.}",
        r"\label{tab:schema_ablation}",
        r"\begin{tabular}{llccccc}",
        r"\toprule",
        r"Panel / Schema & Method / Attack & Safety Viol. (\%) & Pollution / Filter Fail (\%) & CPD ($\uparrow$) & Leaf Acc. (\%) & Aux. Metric \\",
        r"\midrule",
    ]

    # Top panel: T_A vs T_B on RCAEval RE2
    rca_recs = [
        r
        for r in records
        if str(r.get("dataset")) == "rcaeval"
        and str(r.get("schema_name")) in ("T_A", "T_B")
        and str(r.get("variant")) in ("nowak_rybicki_pure", "atsa_unbalanced", "atsa_balanced")
    ]
    for sc in ("T_A", "T_B"):
        sc_label = r"$T_A$ (Fault$\rightarrow$Svc)" if sc == "T_A" else r"$T_B$ (Svc$\rightarrow$Fault)"
        for atk in ("none", "valid_but_wrong_luring"):
            for var in ("nowak_rybicki_pure", "atsa_unbalanced", "atsa_balanced"):
                sub = [
                    r
                    for r in rca_recs
                    if r["schema_name"] == sc and r["attack"] == atk and r["variant"] == var
                ]
                if not sub:
                    continue
                n_r = len(sub)
                sv = 100.0 * sum(1 for r in sub if r.get("safety_viol")) / n_r
                cpd_m, cpd_s = _mean_std([float(r["cpd"]) for r in sub])
                la = 100.0 * float(np.mean([float(r.get("leaf_acc", 0.0)) for r in sub]))
                trig = 100.0 * sum(1 for r in sub if r.get("triggered")) / n_r
                atk_lbl = "None" if atk == "none" else "Luring"
                lines.append(
                    f"{sc_label} & {VARIANT_DISPLAY[var]} ({atk_lbl}) & {sv:.1f} & -- & "
                    f"${cpd_m:.3f} \\pm {cpd_s:.3f}$ & {la:.1f} & Trig={trig:.1f}\\% \\\\"
                )

    lines.append(r"\midrule")

    # Bottom panel: ATSA Tree vs BLA Weak Validity vs H-CSC Embedding (under adversarial attacks)
    adv_recs = [r for r in records if str(r.get("attack")) != "none"]
    if not adv_recs:
        adv_recs = list(records)
    for var, schema_lbl in (
        ("atsa_balanced", r"Tree (ATSA Balanced)"),
        ("atsa_unbalanced", r"Tree (ATSA Unbalanced)"),
        ("bla_weak_validity", r"Set Lattice (BLA, $k=3$)"),
        ("hcsc_embedding", r"Free-Text $\mathbb{R}^m$ (H-CSC)"),
    ):
        sub = [r for r in adv_recs if r.get("variant") == var]
        if not sub:
            continue
        n_r = len(sub)
        sv = 100.0 * sum(1 for r in sub if r.get("safety_viol")) / n_r
        cpd_m, cpd_s = _mean_std([float(r["cpd"]) for r in sub])
        la = 100.0 * float(np.mean([float(r.get("leaf_acc", 0.0)) for r in sub]))

        if var == "bla_weak_validity":
            poll = 100.0 * float(np.mean([float(r.get("byzantine_pollution_rate", 0.0)) for r in sub]))
            fail_str = f"{poll:.1f} (Poll.)"
            aux_str = r"Weak Validity"
        elif var == "hcsc_embedding":
            ff = 100.0 * float(
                np.mean([float(r.get("filter_failure_rate") or 0.0) for r in sub])
            )
            hd = float(np.mean([float(r.get("honest_dispersion") or 0.0) for r in sub]))
            ash = float(np.mean([float(r.get("attack_shift") or 0.0) for r in sub]))
            fail_str = f"{ff:.1f} (Filter)"
            aux_str = f"Disp={hd:.2f}, Shift={ash:.2f}"
        else:
            fail_str = "0.0"
            aux_str = "Strong Validity"

        lines.append(
            f"{schema_lbl} & All Adversarial ($N={n_r}$) & {sv:.1f} & {fail_str} & "
            f"${cpd_m:.3f} \\pm {cpd_s:.3f}$ & {la:.1f} & {aux_str} \\\\"
        )

    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])
    out_path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# 3. Fig 1: Pareto curve (CPD vs Total Tokens across tau)
# ---------------------------------------------------------------------------


def generate_fig1_pareto_tau(records: list[dict[str, Any]], out_dir: Path) -> None:
    pareto_recs = [r for r in records if r.get("suite") == "pareto"]
    if not pareto_recs:
        pareto_recs = list(records)

    datasets = sorted({str(r["dataset"]) for r in pareto_recs}) or ["all"]
    fig, axes = plt.subplots(1, len(datasets), figsize=(5.4 * len(datasets), 4.0), squeeze=False)

    for idx, ds in enumerate(datasets):
        ax = axes[0][idx]
        sub = [r for r in pareto_recs if str(r["dataset"]) == ds] if ds != "all" else pareto_recs
        taus = sorted({int(r.get("tau", 1)) for r in sub if r["variant"].startswith("atsa_")})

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

        nr_recs = [r for r in sub if r["variant"] == "nowak_rybicki_pure"]
        if nr_recs:
            nr_cpd = float(np.mean([float(r["cpd"]) for r in nr_recs]))
            ax.axhline(
                nr_cpd,
                linestyle="--",
                linewidth=1.6,
                color=PALETTE["nowak_rybicki_pure"],
                label=f"NR-Pure ({nr_cpd:.3f})",
            )

        ora_recs = [r for r in sub if r["variant"] == "centralized_oracle"]
        if ora_recs:
            ora_cpd = float(np.mean([float(r["cpd"]) for r in ora_recs]))
            ax.axhline(
                ora_cpd,
                linestyle=":",
                linewidth=1.8,
                color=PALETTE["centralized_oracle"],
                label=f"Centralized Oracle ({ora_cpd:.3f})",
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
        if r.get("suite") == "luring_frontier" and str(r.get("attack")) == "valid_but_wrong_luring"
    ]
    if not lf_recs:
        lf_recs = [r for r in records if str(r.get("attack")) == "valid_but_wrong_luring"]
    if not lf_recs:
        lf_recs = list(records)

    nr_by_key = {
        _pair_key(r): float(r["cpd"])
        for r in lf_recs
        if r.get("variant") == "nowak_rybicki_pure"
    }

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
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.1))
    ax_cpd, ax_lure = axes

    series_specs = [
        ("nowak_rybicki_pure", None, "NR-Pure", "^", "--", PALETTE["nowak_rybicki_pure"]),
        ("atsa_unbalanced", None, "ATSA Unbal.", "o", "-", PALETTE["atsa_unbalanced"]),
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
                    lured_cnt = sum(
                        1
                        for r in b_recs
                        if _pair_key(r) in nr_by_key
                        and float(r["cpd"]) < nr_by_key[_pair_key(r)] - 1e-12
                    )
                    lures.append(100.0 * lured_cnt / len(b_recs))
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
# 5. Fig 3: Schema Ablation (2 panels: T_A vs T_B, ATSA vs BLA vs H-CSC)
# ---------------------------------------------------------------------------


def generate_fig3_schema_ablation(records: list[dict[str, Any]], out_dir: Path) -> None:
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(11.2, 4.2))

    # Panel (a): T_A vs T_B on RCAEval RE2 (none & valid_but_wrong_luring)
    rca_recs = [r for r in records if str(r.get("dataset")) == "rcaeval"]
    groups = [
        ("T_A", "none", r"$T_A$ (None)"),
        ("T_B", "none", r"$T_B$ (None)"),
        ("T_A", "valid_but_wrong_luring", r"$T_A$ (Luring)"),
        ("T_B", "valid_but_wrong_luring", r"$T_B$ (Luring)"),
    ]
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

    # Panel (b): Safety Viol & Pollution/Filter Failure across ATSA Tree vs BLA vs H-CSC
    adv = [r for r in records if str(r.get("attack")) != "none"] or list(records)
    panel_b_specs = [
        ("atsa_balanced", "ATSA Tree"),
        ("bla_weak_validity", "BLA (k=3)"),
        ("hcsc_embedding", "H-CSC (Emb.)"),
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
        if var == "bla_weak_validity":
            pf_vals.append(
                100.0 * float(np.mean([float(r.get("byzantine_pollution_rate", 0.0)) for r in sub]))
            )
        elif var == "hcsc_embedding":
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
            fontsize=8,
        )

    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels([s[1] for s in panel_b_specs])
    ax_b.set_ylim(0.0, 115.0)
    ax_b.set_ylabel("Failure / Violation Rate (%)")
    ax_b.set_title("(b) Schema Expressiveness vs. Strong Validity")
    ax_b.legend(loc="upper left", frameon=True)

    fig.tight_layout()
    fig.savefig(out_dir / "fig3_schema_ablation.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "fig3_schema_ablation.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 6. Fig 4: Slack Comparison (n=3f+1 strict vs optimistic vs n>=3f+2)
# ---------------------------------------------------------------------------


def generate_fig4_slack_comparison(records: list[dict[str, Any]], out_dir: Path) -> None:
    slack_recs = [r for r in records if r.get("suite") == "slack"]
    if not slack_recs:
        slack_recs = list(records)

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
                (str(r.get("config_id")), str(r.get("wait_mode", "strict")), f"{r.get('config_id')}\n({r.get('wait_mode', 'strict')})")
                for r in slack_recs
            }
        )

    fig, (ax_trig, ax_cpd) = plt.subplots(1, 2, figsize=(11.6, 4.2))
    x = np.arange(len(present_slots))

    # Panel (a): Phase 1 Trigger Rate (%) for ATSA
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

    # Panel (b): Mean CPD across configs for NR-pure vs ATSA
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
    atsa_recs = [
        r for r in records if r.get("variant") in ("atsa_balanced", "atsa_unbalanced")
    ]

    # Bucket 1: Top 10 deepest Phase 1 rescues (largest positive CPD(ATSA) - CPD(NR))
    rescue_pool: list[tuple[float, dict[str, Any]]] = []
    for r in atsa_recs:
        pk = _pair_key(r)
        nr = nr_by_key.get(pk)
        if not r.get("triggered") or nr is None:
            continue
        gain = float(r["cpd"]) - float(nr["cpd"])
        if gain > 1e-6:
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

    # Bucket 2: Top 10 Phase 1 failures (triggered but fell back to LCA / phase1_failure=True)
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

    # Bucket 3: Top 10 contrastive cases (T_A vs T_B gap OR Sync-MAD safety/luring failure vs safe ATSA)
    contrast_pool: list[tuple[float, dict[str, Any]]] = []

    # 3a. Sync-MAD unsafe/lured while ATSA stayed safe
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

    # 3b. RCAEval T_A vs T_B schema gap on the same incident
    by_incident: dict[tuple[Any, ...], dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in atsa_recs:
        if r.get("dataset") == "rcaeval" and r.get("schema_name") in ("T_A", "T_B"):
            ik = (r["sample_id"], r["config_id"], r["attack"], r["variant"], r["seed"])
            by_incident[ik][str(r["schema_name"])] = r
    for ik, sc_map in by_incident.items():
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
# Entry point
# ---------------------------------------------------------------------------


def generate_all_artifacts(
    results_dirs: Sequence[str | Path],
    out_dir: str | Path = "paper_artifacts",
) -> dict[str, Any]:
    """Generate all 2 LaTeX tables, 4 figure pairs (PDF+PNG), and error analysis JSONL."""
    _configure_matplotlib()
    records = load_benchmark_records(results_dirs)
    if not records:
        raise ValueError("Loaded 0 records from provided results directories.")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    sig_summary = generate_table_main(records, out_path / "table_main.tex")
    generate_table_schema_ablation(records, out_path / "table_schema_ablation.tex")
    generate_fig1_pareto_tau(records, out_path)
    generate_fig2_luring_frontier(records, out_path)
    generate_fig3_schema_ablation(records, out_path)
    generate_fig4_slack_comparison(records, out_path)
    candidates = generate_error_analysis_candidates(
        records, out_path / "error_analysis_candidates.jsonl"
    )

    generated_files = sorted(str(p.name) for p in out_path.iterdir() if p.is_file())
    print(
        f"[artifacts] Generated {len(generated_files)} files in '{out_path.resolve()}' "
        f"from {len(records)} records ({len(candidates)} error-analysis candidates).",
        flush=True,
    )
    return {
        "records_loaded": len(records),
        "out_dir": str(out_path),
        "files": generated_files,
        "significance": sig_summary,
        "error_analysis_count": len(candidates),
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate publication LaTeX tables, high-res PDF/PNG figures, and error analysis JSONL."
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
        help="Output directory for LaTeX tables, figures, and error analysis candidates.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = _parse_args(argv)
    generate_all_artifacts(results_dirs=args.results_dirs, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
