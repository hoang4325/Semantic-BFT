"""Fail closed on missing or duplicated trials. All comparisons descriptive."""

import gzip
import json
import sys
from collections import defaultdict
from dataclasses import asdict
from hashlib import sha256
from itertools import product
from pathlib import Path
from statistics import mean

from vnext.bench import percentiles
from vnext.core import Case
from vnext.tcp import replay_tcp

from .screen import design, fixture, run, utility
from .tcp import profile

ROOT = Path(__file__).resolve().parents[1] / "evidence/research"


def require(ok, why):
    if not ok:
        raise ValueError(why)


def average(nums):
    seq = list(nums)
    return round(mean(seq), 6) if seq else None


def tcp(path, *, observations=False):
    data = [json.loads(x) for x in (path / "tcp.jsonl").read_text().splitlines()]
    output = {}
    for ((n, f), seed), r in zip(
        product(((4, 1), (8, 2), (16, 5)), range(100, 120)), data, strict=True
    ):
        c = Case(n=n, f=f, diameter=4, fault="split", seed=seed)
        require(r["case"] == asdict(c), "wrong TCP cell")
        if not r["terminated"]:
            continue
        if observations:
            times = r["observation_ms"]
            require(
                len(times) == c.h
                and times == sorted(times)
                and 0 <= times[0] == r["first_ms"]
                and times[-1]
                == r["decision_ms"]
                <= r["cutoff"]["ms"]
                <= r["drain"]["ms"]
                and percentiles(times) == r["latency_ms"],
                "relay observations",
            )
        blob = (path / f"n{n}-{seed}.json.gz").read_bytes()
        require(sha256(blob).hexdigest() == r["sha256"], "trace digest")
        trace = json.loads(gzip.decompress(blob))
        require(replay_tcp(c, trace) == r["nodes"], "node replay")
        for k, v in profile(trace, c.h).items():
            require(v == r[k], k)
        require(
            len(trace) == r["drain"]["sent"] == r["drain"]["delivered"]
            and r["drain"]["bytes"] == r["signed_bytes"],
            "accounting",
        )
    for n in (4, 8, 16):
        group = [r for r in data if r["case"]["n"] == n and r["terminated"]]
        output[n] = {
            "planned": 20,
            "completed": len(group),
            "invalid": sum(not r["valid"] for r in group),
            "disagree": sum(not r["agreement"] for r in group),
            "signature_rejections": sum(r["bad_frames"] for r in group),
            "latency": percentiles([r["decision_ms"] for r in group]),
            "drain": percentiles([r["drain"]["ms"] for r in group]),
            "mean_cpu_s": average(r["cpu_s"] for r in group),
            "mean_wall_s": average(r["wall_s"] for r in group),
            "mean_peak_mib": average(r["peak_rss_bytes"] / 2**20 for r in group),
            "mean_throughput": average(r["decisions_per_s"] for r in group),
            "mean_payload": average(r["payload_bytes"] for r in group),
            "mean_signed": average(r["signed_bytes"] for r in group),
        }
        if observations:
            output[n]["first"] = percentiles([r["first_ms"] for r in group])
    return output


def validate(c, arm, row):
    require(
        row["terminated"] and row["cutoff"]["honest"] <= row["drain"]["honest"], "cut"
    )
    require(row["drain"]["sent"] == row["drain"]["delivered"], "drain")
    if arm not in {"sac_batch", "no_projection"}:
        require(row["valid"] and row["agreement"], "protocol violation")
    if arm == "sac_batch":
        require(row["drain"]["honest"] == c.h * c.n, "unexpected RB")
    else:
        rounds = (max(1, c.diameter) - 1).bit_length()
        silent = c.h * c.n * ((arm != "nr") + 2 * rounds * (c.h + 1))
        honest = row["drain"]["honest"]
        require(
            silent <= honest <= silent + 2 * rounds * c.b * c.h * c.n, "message bounds"
        )
        if row["attack"] == "silent":
            require(honest == silent, "silent")
    t, xs, g = fixture(c)
    require(row["inputs"] == xs and row["truth"] == g, "fixture drift")
    require(row["oracle"] == max(utility(t, v, g) for v in xs), "global CPD range")
    if arm != "nr":
        for x, node in zip(xs, row["nodes"], strict=True):
            require(
                node["A"]["best"] == max(utility(t, x, g), node["S"]["best"]),
                "local CPD range",
            )
    if row["valid"]:
        require(row["cpd"] <= row["oracle"] + 1e-12, "oracle")
    if row["agreement"] and t.depth(g):
        u = [s["cpd"] for s in row["nodes"]]
        require(max(u) - min(u) <= 1 / t.depth(g) + 1e-12, "Lipschitz")


def screen(path, rerun=False):
    groups = defaultdict(dict)
    by_arm = defaultdict(list)
    with gzip.open(path, "rt", encoding="utf8") as stream:
        for (c, attack, arm), line in zip(design(), stream, strict=True):
            row = json.loads(line)
            require(
                (asdict(c), attack, arm) == (row["case"], row["attack"], row["arm"]),
                "cell order",
            )
            validate(c, arm, row)
            if rerun:
                require(
                    json.loads(json.dumps(run(c, attack, arm))) == row,
                    "deterministic replay",
                )
            key = (c.n, c.f, c.b, c.shape, c.diameter, c.seed)
            require(arm not in groups[key, attack], "duplicate")
            groups[key, attack][arm] = row
            by_arm[arm].append(row)
    table = {}
    for name, runs in by_arm.items():
        nodes = [n for r in runs for n in r["nodes"]]
        table[name] = dict(
            rows=len(runs),
            invalid=sum(not r["valid"] for r in runs),
            disagree=sum(not r["agreement"] for r in runs),
            mean_cpd=average(r["cpd"] for r in runs),
            extra_calls=average(r["score"] + r["refine"] for r in runs),
            **{
                k: average(mean(z[k] for z in r["nodes"]) for r in runs)
                for k in (
                    "exact",
                    "distance",
                    "depth_error",
                    "deep_wrong",
                    "precision",
                    "recall",
                    "f1",
                    "phase2_loss",
                )
            },
            outside_attempts=sum(n.get("outside_A") is True for n in nodes),
        )
    eligible = []
    expanded = []
    for (key, attack), arms in groups.items():
        a = arms["anchored"]
        nr = arms["nr"]
        view = [n["view"] for n in a["nodes"]]
        require(
            all(
                [n["view"] for n in row["nodes"]] == view
                for arm, row in arms.items()
                if arm != "nr"
            ),
            "unmatched views",
        )
        for n in a["nodes"]:
            expanded.append((key[0] == 3 * key[1] + 1, n))
        if (
            attack == "targeted"
            and a["target"] is not None
            and any(n["gate"] for n in a["nodes"])
        ):
            crash = groups[key, "silent"]["anchored"]
            eligible.append(
                {
                    "seed": key[-1],
                    "lured": a["target_distance"] < nr["target_distance"],
                    "saturated": nr["target_distance"] == 0,
                    "hit": a["target"] in a["decisions"],
                    "drop": crash["cpd"] - a["cpd"],
                    "extra": a["refine"] - crash["refine"],
                }
            )

    def gains(nodes):
        return {
            "n": len(nodes),
            "area_expanded": sum(n["A"]["edges"] > n["S"]["edges"] for n in nodes),
            "higher_ceiling": sum(n["A"]["best"] > n["S"]["best"] for n in nodes),
            "anchor_regret": average(n["anchor_regret"] for n in nodes),
            "gates": sum(n["gate"] for n in nodes),
            "singletons": sum(n["S"]["edges"] == 0 for n in nodes),
        }

    return {
        "arms": table,
        "total": sum(len(v) for v in by_arm.values()),
        "paired_cells": len(groups),
        "pass_nr_differences": sum(
            v["pass"]["decisions"] != v["nr"]["decisions"] for v in groups.values()
        ),
        "all_views": gains([n for _, n in expanded]),
        "tight": gains([n for tight, n in expanded if tight]),
        "security": dict(
            eligible=len(eligible),
            targeted=sum(a == "targeted" for _, a in groups),
            seed_groups=len({e["seed"] for e in eligible}),
            seeds_any_lured=len({e["seed"] for e in eligible if e["lured"]}),
            mean_cpd_drop=average(e["drop"] for e in eligible),
            mean_call_delta=average(e["extra"] for e in eligible),
            **{k: sum(e[k] for e in eligible) for k in ("lured", "saturated", "hit")},
        ),
    }


if __name__ == "__main__":
    print(
        json.dumps(
            {
                "screen": screen(ROOT / "screen.jsonl.gz", "--replay" in sys.argv),
                "tcp": tcp(ROOT / "loopback"),
                "timing_repeat": tcp(ROOT / "timing", observations=True),
            },
            indent=2,
        )
    )
