"""Render the numeric rows in RESULTS.md and check them against the archived aggregate."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAMES = {
    "anchored": "Anchored",
    "safe": "Original S",
    "pass": "INIT pass-through",
    "nr": "Direct NR",
    "center": "Shallow center",
    "medoid": "Minimum sum distance",
    "support": "Exact support then depth",
    "self": "Self-only mock",
    "sac_batch": "SAC adapted, one update",
    "sac_projected": "SAC adapted, projected then NR",
    "no_projection": "Projection removed, diagnostic",
}


def decimal(x, digits):
    s = f"{x:.{digits}f}"
    return s[1:] if s.startswith("0.") else s


def times(values):
    return " / ".join(f"{values[p]:.2f}" for p in ("p50", "p95", "p99"))


def rows(data):
    arms = data["screen"]["arms"]
    if arms.keys() != NAMES.keys():
        raise ValueError("arm roster changed")
    for key, name in NAMES.items():
        r = arms[key]
        if r["rows"] != 395:
            raise ValueError("denominator changed")
        yield (
            f"| {name} | {decimal(r['mean_cpd'], 4)} | {decimal(r['exact'], 4)} "
            f"| {r['extra_calls']:.2f} | {r['invalid']} | {r['disagree']} |"
        )
    for n, f in (("4", 1), ("8", 2), ("16", 5)):
        r = data["tcp"][n]
        yield (
            f"| {n},{f} | {times(r['latency'])} | {r['drain']['p50']:.2f} "
            f"| {r['mean_throughput']:.2f} | {decimal(r['mean_cpu_s'], 3)} "
            f"| {r['mean_peak_mib']:.0f} | {decimal(r['mean_wall_s'], 3)} |"
        )
    for n in ("4", "8", "16"):
        r = data["timing_repeat"][n]
        yield (
            f"| {n} | {times(r['first'])} | {times(r['latency'])} "
            f"| {r['drain']['p50']:.2f} |"
        )


if __name__ == "__main__":
    summary = json.loads((ROOT / "evidence/research/summary.json").read_bytes())
    generated = list(rows(summary))
    if "--check" in sys.argv:
        report = (ROOT / "docs/research/RESULTS.md").read_text(encoding="utf8")
        actual = [
            line
            for line in report.splitlines()
            if line.startswith("| ") and not line.startswith(("| Arm ", "| n,", "| n "))
        ]
        if actual != generated:
            raise SystemExit(
                "table mismatch, regenerate with python -m research.tables"
            )
        print(f"Checked {len(generated)} numeric rows")
    else:
        print(*generated, sep="\n")
