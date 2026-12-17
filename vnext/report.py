"""Validate experiment cells, summarize paired seeds and optionally replay traces."""

import argparse
import gzip
import json
from dataclasses import asdict
from pathlib import Path
from random import Random
from statistics import mean

from .bench import simulate
from .run import cases
from .semantic import Oracle, semantic
from .tcp import replay_tcp

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / "evidence"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(name, replay=False):
    cfg = json.loads((ROOT / "experiments" / (name + ".json")).read_text())
    rows = [json.loads(s) for s in (E / (name + ".jsonl")).read_text().splitlines()]
    if name in {"force", "semantic"}:
        oracle = Oracle(E / ("force.json" if name == "force" else "local.json"))
    for c, r in zip(cases(cfg), rows, strict=True):
        check(asdict(c) == r["case"], "cell mismatch")
        check(r["drain"]["delivered"] == r["drain"]["sent"], "not drained")
        check(
            r["terminated"] and r["cutoff"]["sent"] <= r["drain"]["sent"],
            "termination/cut",
        )
        if c.variant in {
            "anchored",
            "safe",
            "center",
            "medoid",
            "no_evidence",
            "no_trigger",
            "nr",
        }:
            check(
                r["valid"] and r["agreement"] and r["refine"] <= c.h,
                "safety/agreement/call count",
            )
            rounds = (max(1, c.diameter) - 1).bit_length()
            m = c.h * c.n * ((c.variant != "nr") + 2 * rounds * (1 + c.n))
            check(r["drain"]["honest"] <= m, "message bound")
            if c.fault == "silent":
                check(
                    r["drain"]["honest"] == m - 2 * rounds * c.h * c.n * c.f,
                    "silent formula",
                )
        if not replay:
            continue
        if cfg["mode"] == "tcp":
            with gzip.open(E / r["trace"], "rt") as f:
                nodes = replay_tcp(c, json.load(f))
            check(nodes == r["nodes"] and r["bad_frames"] == 0, "TCP replay")
        elif cfg["mode"] == "semantic":
            result = semantic(c, oracle)
            check(
                result["decisions"] == r["decisions"] and result["api_calls"] == 0,
                "semantic replay",
            )
            check(
                [s["key"] for s in result["requests"]]
                == [s["key"] for s in r["requests"]],
                "prompt drift",
            )
        else:
            result = simulate(c)
            for key in ("nodes", "drain", "cutoff", "cpd", "inputs", "latency_ms"):
                check(result[key] == r[key], f"DES replay {key}")
    return rows


def interval(deltas):
    if len(deltas) < 5:
        return None
    rng = Random(179)
    samples = sorted(
        sum(rng.choices(deltas, k=len(deltas))) / len(deltas) for _ in range(10000)
    )
    return [round(samples[i], 4) for i in (249, 9749)]


def paired(rows):
    groups = {}
    matched = {}
    for row in rows:
        c = row["case"]
        key = (c["seed"], c["fault"])
        inputs = (row["inputs"], row["truth"])
        check(matched.setdefault(key, inputs) == inputs, "input mismatch")
        group = groups.setdefault(c["variant"], {})
        check(key not in group, "duplicate cell")
        group[key] = row
    ref = groups["anchored"]
    result = {}
    for name, group in groups.items():
        check(group.keys() == ref.keys(), "unpaired")
        seeds = sorted({key[0] for key in group})
        deltas = [
            mean(ref[k]["cpd"] - r["cpd"] for k, r in group.items() if k[0] == s)
            for s in seeds
        ]
        result[name] = {
            "n": len(group),
            "invalid": sum(not r["valid"] for r in group.values()),
            "disagree": sum(not r["agreement"] for r in group.values()),
            "mean_cpd": round(mean(r["cpd"] for r in group.values()), 4),
            "anchored_minus": round(mean(deltas), 4),
            "ci95": interval(deltas),
            "mean_mock_queries": round(
                mean(r["score"] + r["refine"] for r in group.values()), 3
            ),
            "mean_honest_sends": round(
                mean(r["drain"]["honest"] for r in group.values()), 2
            ),
        }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    counts = {}
    for name in ("paired", "scale", "tcp", "tcp_large", "semantic", "force"):
        rows = read(name, args.replay)
        counts[name] = len(rows)
        if name == "paired":
            table = paired(rows)
    print(json.dumps({"counts": counts, "paired": table}, indent=2))


if __name__ == "__main__":
    main()
