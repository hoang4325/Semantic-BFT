"""EXPLORATORY (non-preregistered) scalability benchmark for ATSA message, byte, and simulation overhead.

Strictly subclasses ``AsyncNetwork`` without modifying any core file (``src/network.py``,
``src/tree_ops.py``, ``src/bracha_rb.py``, ``src/atsa.py``).

Wire byte encoding specification (documented in CSV/JSON/figure):
- Compact UTF-8 JSON payload (``separators=(",", ":")``) + 64-byte Ed25519 signature +
  16-byte framing header (``80 + len(json_utf8)`` bytes per sent point-to-point message).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any, Iterable, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.atsa import ATSAConfig, InitMessage, WitnessMessage, compute_phase2_rounds
from src.attacks import build_attack_plan, run_protocol_with_attack
from src.bracha_rb import KIND_ECHO, KIND_READY, KIND_VAL, RBMessage
from src.network import AsyncNetwork
from src.tree_ops import RootedTree, distance, shallow_center

MSG_KINDS: tuple[str, ...] = ("INIT", "VAL", "ECHO", "READY", "WITNESS")
WIRE_HEADER_AND_SIG_BYTES = 80  # 16-byte frame header + 64-byte Ed25519 signature
ENCODING_SPEC = "compact_utf8_json_plus_16B_header_64B_ed25519_sig"


def _classify_and_size_message(msg: Any) -> tuple[str, str, int]:
    """Return ``(phase, msg_kind, encoded_bytes)`` for an ATSA protocol message."""
    if isinstance(msg, InitMessage):
        payload_obj: Any = {"t": "INIT", "v": str(msg.vertex), "e": str(msg.evidence)}
        phase = "phase1"
        kind = "INIT"
    elif isinstance(msg, RBMessage):
        payload_obj = {
            "t": str(msg.kind),
            "r": int(msg.tag),
            "b": int(msg.broadcaster),
            "v": str(msg.value),
        }
        phase = "phase2"
        kind = str(msg.kind) if str(msg.kind) in (KIND_VAL, KIND_ECHO, KIND_READY) else "VAL"
    elif isinstance(msg, WitnessMessage):
        payload_obj = {
            "t": "WITNESS",
            "r": int(msg.round_idx),
            "w": [[int(s), str(v)] for s, v in msg.witness],
        }
        phase = "phase2"
        kind = "WITNESS"
    else:
        payload_obj = {"t": "OTHER", "p": str(msg)}
        phase = "phase2"
        kind = "OTHER"

    raw_bytes = len(
        json.dumps(payload_obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    )
    return phase, kind, WIRE_HEADER_AND_SIG_BYTES + raw_bytes


class InstrumentedNetwork(AsyncNetwork):
    """Subclass of ``AsyncNetwork`` counting messages and encoded bytes by kind and phase."""

    def __init__(
        self,
        num_nodes: int,
        seed: int = 0,
        scheduler_mode: str = "adversarial_async",
        byzantine_ids: Iterable[int] = (),
    ) -> None:
        super().__init__(
            num_nodes=num_nodes,
            seed=seed,
            scheduler_mode="adversarial_async" if scheduler_mode == "adversarial_async" else "random_async",
            byzantine_ids=byzantine_ids,
        )
        self.msg_counts_by_kind: dict[str, int] = {k: 0 for k in MSG_KINDS}
        self.byte_counts_by_kind: dict[str, int] = {k: 0 for k in MSG_KINDS}
        self.msg_counts_by_phase: dict[str, int] = {"phase1": 0, "phase2": 0}
        self.byte_counts_by_phase: dict[str, int] = {"phase1": 0, "phase2": 0}

    def send(self, sender: int, receiver: int, msg: Any) -> float:
        phase, kind, nbytes = _classify_and_size_message(msg)
        self.msg_counts_by_kind[kind] = self.msg_counts_by_kind.get(kind, 0) + 1
        self.byte_counts_by_kind[kind] = self.byte_counts_by_kind.get(kind, 0) + nbytes
        self.msg_counts_by_phase[phase] = self.msg_counts_by_phase.get(phase, 0) + 1
        self.byte_counts_by_phase[phase] = self.byte_counts_by_phase.get(phase, 0) + nbytes
        return super().send(sender, receiver, msg)


def _build_scalability_tree() -> RootedTree:
    """Fixed 3-level taxonomy tree (height=3, diameter=6, R=3) matching DBpedia depth."""
    verts = {"ROOT"}
    edges: list[tuple[str, str]] = []
    for i in range(4):
        l1 = f"L1_{i}"
        verts.add(l1)
        edges.append(("ROOT", l1))
        for j in range(3):
            l2 = f"{l1}/L2_{j}"
            verts.add(l2)
            edges.append((l1, l2))
            for k in range(2):
                l3 = f"{l2}/L3_{k}"
                verts.add(l3)
                edges.append((l2, l3))
    return RootedTree(vertices=verts, edges=edges, root="ROOT")


def fit_log_log_exponent(
    ns: Sequence[int],
    ys: Sequence[float],
    *,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Estimate scaling exponent ``beta`` in ``Y ~ C * n^beta`` via log-log OLS with 95% bootstrap CI."""
    x_arr = np.asarray([math.log(float(n)) for n, y in zip(ns, ys) if n > 0 and y > 0.0], dtype=np.float64)
    y_arr = np.asarray([math.log(float(y)) for n, y in zip(ns, ys) if n > 0 and y > 0.0], dtype=np.float64)
    if x_arr.size < 2 or np.std(x_arr) < 1e-12:
        return {"exponent": 0.0, "ci_low": 0.0, "ci_high": 0.0, "r2": 0.0}

    slope, intercept = np.polyfit(x_arr, y_arr, 1)
    y_pred = slope * x_arr + intercept
    ss_res = float(np.sum((y_arr - y_pred) ** 2))
    ss_tot = float(np.sum((y_arr - np.mean(y_arr)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 1.0

    # Cluster/pair bootstrap over observations
    rng = np.random.default_rng(seed)
    n_obs = x_arr.size
    boot_slopes: list[float] = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n_obs, size=n_obs)
        xb = x_arr[idx]
        if np.std(xb) < 1e-12:
            continue
        yb = y_arr[idx]
        cov = float(np.mean((xb - np.mean(xb)) * (yb - np.mean(yb))))
        var = float(np.var(xb))
        if var > 1e-12:
            boot_slopes.append(cov / var)
    if boot_slopes:
        ci_low = float(np.percentile(boot_slopes, 2.5))
        ci_high = float(np.percentile(boot_slopes, 97.5))
    else:
        ci_low = float(slope)
        ci_high = float(slope)

    return {
        "exponent": round(float(slope), 4),
        "ci_low": round(ci_low, 4),
        "ci_high": round(ci_high, 4),
        "r2": round(r2, 4),
    }


def run_scalability_experiment(
    n_values: Sequence[int] = (4, 7, 10, 13, 16),
    num_seeds: int = 30,
    attacks: Sequence[str] = ("crash_silent", "equivocation"),
    out_dir: str | Path = "results/exploratory_scalability",
    base_seed: int = 1000,
) -> dict[str, Any]:
    """Run EXPLORATORY mock-refine scalability sweep across ``n`` and both fault regimes."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    tree = _build_scalability_tree()
    leaves = sorted(v for v in tree.vertices if v != tree.root and not tree.children[v])
    gt = leaves[0]
    rounds_r = compute_phase2_rounds(tree)

    regimes = (
        ("slack_n_ge_3f_plus_2", lambda n_v: max(0, (n_v - 2) // 3)),
        ("tight_n_eq_3f_plus_1", lambda n_v: max(0, (n_v - 1) // 3)),
    )

    rows: list[dict[str, Any]] = []
    for regime_name, f_fn in regimes:
        for attack in attacks:
            for n in n_values:
                f = int(f_fn(n))
                honest_ids = tuple(range(n - f))
                byz_ids = tuple(range(n - f, n))

                for s_idx in range(num_seeds):
                    seed = base_seed + s_idx * 17 + n * 3
                    rng = random.Random(seed)
                    # Split honest inputs across branches so Phase 1 triggers when slack allows
                    honest_inputs = {
                        hid: (leaves[0] if i % 2 == 0 else leaves[min(len(leaves) - 1, 6 + (i % 4))])
                        for i, hid in enumerate(honest_ids)
                    }
                    honest_evidence = {
                        hid: f"Synthetic exploratory evidence for node {hid} voting {v} with z=4.2"
                        for hid, v in honest_inputs.items()
                    }
                    plan = build_attack_plan(
                        attack=attack,
                        tree=tree,
                        honest_inputs=honest_inputs,
                        ground_truth=gt,
                        honest_ids=honest_ids,
                        byzantine_ids=byz_ids,
                        seed=seed,
                        tau=tree.height,
                    )
                    cfg = ATSAConfig(
                        n=n,
                        f=f,
                        tau=tree.height,
                        wait_mode="strict",
                        scheduler_mode="adversarial_async",
                        seed=seed,
                        use_phase1=True,
                        enable_projection=True,
                        byzantine_strategy="silent" if attack == "crash_silent" else "equivocate_and_forge",
                    )

                    net_box: list[InstrumentedNetwork] = []

                    def _make_inst_net(**kwargs: Any) -> InstrumentedNetwork:
                        inst = InstrumentedNetwork(**kwargs)
                        net_box.append(inst)
                        return inst

                    mock_refine = {
                        hid: (lambda t_obj, H_i, _E, _rng: shallow_center(t_obj, H_i))
                        for hid in honest_ids
                    }
                    t0 = time.perf_counter()
                    sim = run_protocol_with_attack(
                        tree=tree,
                        honest_inputs=honest_inputs,
                        honest_evidence=honest_evidence,
                        config=cfg,
                        attack_plan=plan,
                        byzantine_ids=byz_ids,
                        refine_fn_by_node=mock_refine,
                        network_factory=_make_inst_net,
                    )
                    cpu_sec = time.perf_counter() - t0
                    inst_net = net_box[0]

                    hull = sim.convex_hull_honest
                    decs = list(sim.decisions.values())
                    safety_viol = any(y not in hull for y in decs)
                    agree_viol = (not sim.all_decided) or any(
                        distance(tree, y1, y2) > 1 for y1 in decs for y2 in decs
                    )
                    if safety_viol or agree_viol:
                        raise AssertionError(
                            f"Invariant violation during scalability run: regime={regime_name} "
                            f"n={n} f={f} attack={attack} seed={seed}"
                        )

                    m_k = inst_net.msg_counts_by_kind
                    b_k = inst_net.byte_counts_by_kind
                    m_p = inst_net.msg_counts_by_phase
                    b_p = inst_net.byte_counts_by_phase
                    rows.append(
                        {
                            "label": "EXPLORATORY_NOT_PREREGISTERED",
                            "encoding_spec": ENCODING_SPEC,
                            "regime": regime_name,
                            "attack": attack,
                            "n": n,
                            "f": f,
                            "seed": seed,
                            "rounds_R": rounds_r,
                            "messages_total": sum(m_p.values()),
                            "messages_phase1": m_p["phase1"],
                            "messages_phase2": m_p["phase2"],
                            "msg_INIT": m_k["INIT"],
                            "msg_VAL": m_k["VAL"],
                            "msg_ECHO": m_k["ECHO"],
                            "msg_READY": m_k["READY"],
                            "msg_WITNESS": m_k["WITNESS"],
                            "bytes_total": sum(b_p.values()),
                            "bytes_phase1": b_p["phase1"],
                            "bytes_phase2": b_p["phase2"],
                            "bytes_INIT": b_k["INIT"],
                            "bytes_VAL": b_k["VAL"],
                            "bytes_ECHO": b_k["ECHO"],
                            "bytes_READY": b_k["READY"],
                            "bytes_WITNESS": b_k["WITNESS"],
                            "virtual_time_units": round(float(sim.virtual_time), 6),
                            "sim_cpu_time_sec": round(float(cpu_sec), 6),
                            "triggered": any(nd.triggered for nd in sim.nodes.values()),
                            "safety_viol": safety_viol,
                            "agree_viol": agree_viol,
                        }
                    )

    # Write CSV
    csv_path = out_path / "scalability_exploratory.csv"
    fieldnames = list(rows[0].keys())
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    # Fit log-log scaling exponents per (regime, attack)
    exponents: dict[str, dict[str, Any]] = {}
    grouped_means: dict[str, dict[int, dict[str, float]]] = {}
    for regime_name, _ in regimes:
        for attack in attacks:
            key = f"{regime_name}/{attack}"
            sub = [r for r in rows if r["regime"] == regime_name and r["attack"] == attack]
            exponents[key] = {
                "messages_total": fit_log_log_exponent(
                    [r["n"] for r in sub], [r["messages_total"] for r in sub], seed=42
                ),
                "bytes_total": fit_log_log_exponent(
                    [r["n"] for r in sub], [r["bytes_total"] for r in sub], seed=43
                ),
                "messages_phase2": fit_log_log_exponent(
                    [r["n"] for r in sub], [r["messages_phase2"] for r in sub], seed=44
                ),
                "sim_cpu_time_sec": fit_log_log_exponent(
                    [r["n"] for r in sub], [r["sim_cpu_time_sec"] for r in sub], seed=45
                ),
            }
            by_n: dict[int, dict[str, float]] = {}
            for n in n_values:
                sn = [r for r in sub if r["n"] == n]
                by_n[n] = {
                    "f": int(sn[0]["f"]),
                    "mean_messages_total": round(float(np.mean([r["messages_total"] for r in sn])), 2),
                    "mean_bytes_total": round(float(np.mean([r["bytes_total"] for r in sn])), 2),
                    "mean_virtual_time_units": round(
                        float(np.mean([r["virtual_time_units"] for r in sn])), 4
                    ),
                    "mean_sim_cpu_time_sec": round(
                        float(np.mean([r["sim_cpu_time_sec"] for r in sn])), 5
                    ),
                }
            grouped_means[key] = by_n

    # Generate exploratory figure (PDF + PNG)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
    styles = {
        "slack_n_ge_3f_plus_2/crash_silent": ("-o", "#0072B2", "Slack f=floor((n-2)/3), Crash-Silent"),
        "slack_n_ge_3f_plus_2/equivocation": ("--s", "#D55E00", "Slack f=floor((n-2)/3), Equivocation"),
        "tight_n_eq_3f_plus_1/crash_silent": ("-^", "#009E73", "Tight f=floor((n-1)/3), Crash-Silent"),
        "tight_n_eq_3f_plus_1/equivocation": (":D", "#CC79A7", "Tight f=floor((n-1)/3), Equivocation"),
    }
    ns_list = list(n_values)
    for key, (fmt, col, lbl) in styles.items():
        if key not in grouped_means:
            continue
        gm = grouped_means[key]
        exp_m = exponents[key]["messages_total"]["exponent"]
        exp_b = exponents[key]["bytes_total"]["exponent"]
        axes[0].loglog(
            ns_list,
            [gm[n]["mean_messages_total"] for n in ns_list],
            fmt,
            color=col,
            label=f"{lbl} (beta={exp_m:.2f})",
        )
        axes[1].loglog(
            ns_list,
            [gm[n]["mean_bytes_total"] / 1024.0 for n in ns_list],
            fmt,
            color=col,
            label=f"{lbl} (beta={exp_b:.2f})",
        )
        axes[2].plot(
            ns_list,
            [gm[n]["mean_sim_cpu_time_sec"] * 1000.0 for n in ns_list],
            fmt,
            color=col,
            label=lbl,
        )

    axes[0].set_title("Total Messages vs n (log-log)")
    axes[0].set_xlabel("Nodes n")
    axes[0].set_ylabel("Messages (count)")
    axes[0].grid(True, which="both", alpha=0.3)
    axes[0].legend(fontsize=6.5)

    axes[1].set_title("Encoded Wire Volume vs n (log-log)")
    axes[1].set_xlabel("Nodes n")
    axes[1].set_ylabel("Encoded Volume (KiB)")
    axes[1].grid(True, which="both", alpha=0.3)

    axes[2].set_title("Simulator CPU Time vs n (not wall-clock)")
    axes[2].set_xlabel("Nodes n")
    axes[2].set_ylabel("Sim CPU Time (ms)")
    axes[2].grid(True, alpha=0.3)

    fig.suptitle(
        f"[EXPLORATORY — NOT PREREGISTERED] ATSA Scalability (30 seeds, R={rounds_r}, mock refine; "
        f"encoding={ENCODING_SPEC})",
        fontsize=9.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path / "fig_scalability_exploratory.pdf", dpi=300)
    fig.savefig(out_path / "fig_scalability_exploratory.png", dpi=300)
    plt.close(fig)

    summary = {
        "label": "EXPLORATORY_NOT_PREREGISTERED",
        "encoding_spec": ENCODING_SPEC,
        "wire_header_and_sig_bytes": WIRE_HEADER_AND_SIG_BYTES,
        "n_values": list(n_values),
        "num_seeds": int(num_seeds),
        "attacks": list(attacks),
        "rounds_R": rounds_r,
        "total_runs": len(rows),
        "safety_violations": 0,
        "agreement_violations": 0,
        "scaling_exponents_log_log": exponents,
        "means_by_group": grouped_means,
        "csv_path": str(csv_path),
        "figure_pdf": str(out_path / "fig_scalability_exploratory.pdf"),
        "figure_png": str(out_path / "fig_scalability_exploratory.png"),
    }
    (out_path / "scalability_exploratory_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"[exp_scalability] EXPLORATORY completed {len(rows)} runs (0 safety/agree viols) -> '{out_path}'",
        flush=True,
    )
    for k, ex in exponents.items():
        m_ex = ex["messages_total"]
        b_ex = ex["bytes_total"]
        print(
            f"  {k:42s} | msg_beta={m_ex['exponent']:.3f} [{m_ex['ci_low']:.3f},{m_ex['ci_high']:.3f}] "
            f"| byte_beta={b_ex['exponent']:.3f} [{b_ex['ci_low']:.3f},{b_ex['ci_high']:.3f}]",
            flush=True,
        )
    return summary


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="EXPLORATORY (non-preregistered) ATSA scalability sweep."
    )
    parser.add_argument("--n-values", type=str, default="4,7,10,13,16")
    parser.add_argument("--num-seeds", type=int, default=30)
    parser.add_argument("--out-dir", type=str, default="results/exploratory_scalability")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = _parse_args(argv)
    n_vals = [int(x.strip()) for x in args.n_values.split(",") if x.strip()]
    run_scalability_experiment(n_values=n_vals, num_seeds=args.num_seeds, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
