"""Read-only metadata inventory. Never import labels, predictions or scores into reports."""

import argparse
import json
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
from pathlib import Path

from src.llm_client import normalize_model_id

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = json.loads(
    (ROOT / "preregistration_manifest.json").read_text(encoding="utf8")
)
FIELDS = (
    "suite",
    "dataset",
    "schema_name",
    "sample_id",
    "config_id",
    "wait_mode",
    "tau",
    "attack",
    "variant",
    "max_per_branch",
    "seed",
    "model_tag",
    "noise_level",
)
AUX = (
    "n",
    "f",
    "sample_seed",
    "distributed_temperature",
    "oracle_temperature",
    "response_models",
    "schedule_seed",
)
OLD = ("holdout_full_m1", "holdout_smoke_5")
RUNS = ("holdout_v16_main", "holdout_v16_main_rca_TA", "holdout_v16_main_rca_TB")


def grid():
    m = MANIFEST
    p = m["protocol_parameters"]
    for ds, ids in m["holdout_sample_ids"].items():
        if (
            len(ids) != len(set(ids))
            or len(ids) != m["holdout_counts"][ds]
            or set(ids).intersection(m["excluded_pilot_ids"])
        ):
            raise ValueError("inconsistent split")
        schemas = ("T_A", "T_B") if ds == "rcaeval" else ("dbpedia_3level",)
        variants = [
            v
            for v in p["variants"]
            if ds == "rcaeval" or v != "centralized_zscore_heuristic"
        ]
        # Protocol seeds are runner defaults. The manifest fixes the distinct sampling seed.
        for schema, i, attack, v, seed in product(
            schemas, ids, p["attacks"], variants, (42, 43, 44)
        ):
            cap = p["max_per_branch_balanced"] if v == "atsa_balanced" else None
            yield (
                "main",
                ds,
                schema,
                i,
                "n5_f1",
                "strict",
                p["tau_by_dataset"][ds],
                attack,
                v,
                cap,
                seed,
                m["model_id"],
                0.0,
            )


def snapshot(root, folders):
    files = {}
    records = []
    for folder in folders:
        path = root / folder / "full_summary.jsonl"
        if not path.exists():
            files[folder] = {"missing": True}
            continue
        before = path.stat()
        digest = sha256()
        count = bad = 0
        with path.open("rb") as fh:
            for line in fh:
                digest.update(line)
                try:
                    raw = json.loads(line)
                    if type(raw) is not dict:
                        raise ValueError()
                except (ValueError, RecursionError):
                    bad += 1
                    continue
                records.append(
                    {k: raw[k] for k in FIELDS + AUX if k in raw} | {"source": folder}
                )
                count += 1
        after = path.stat()
        files[folder] = {
            "rows": count,
            "malformed": bad,
            "sha256": digest.hexdigest(),
            "stable": (before.st_size, before.st_mtime_ns)
            == (after.st_size, after.st_mtime_ns),
        }
    return files, records


def historical(rows):
    by_id = defaultdict(list)
    for r in rows:
        by_id[r["sample_id"]].append(r)
    hold = set(MANIFEST["holdout_sample_ids"]["rcaeval"])
    pilot = set(MANIFEST["excluded_pilot_ids"])
    return [
        {
            "id_hash": sha256(i.encode()).hexdigest(),
            "rca_holdout": i in hold,
            "pilot": i in pilot,
            "sources": dict(Counter(r["source"] for r in group)),
            "schemas": sorted({r["schema_name"] for r in group}),
            "attacks": sorted({r["attack"] for r in group}),
            "variants": sorted({r["variant"] for r in group}),
            "review_history": "unknown",
            "design_influence": "unknown",
            "run_revision": "unknown",
        }
        for i, group in sorted(by_id.items())
    ]


def audit(rows, expected=None):
    want = set(grid()) if expected is None else set(expected)
    counts = Counter()
    errors = Counter()
    schedules = defaultdict(set)
    model = MANIFEST["primary_confirmatory_model"]["expected_canonical_model"]
    for r in rows:
        if not all(k in r for k in FIELDS + AUX):
            errors["missing_field"] += 1
            continue
        key = tuple(r[k] for k in FIELDS)
        if (
            not all(
                type(r[k]) is int
                for k in ("seed", "tau", "n", "f", "sample_seed", "schedule_seed")
            )
            or not all(
                type(r[k]) in (int, float)
                for k in (
                    "noise_level",
                    "distributed_temperature",
                    "oracle_temperature",
                )
            )
            or (
                r["max_per_branch"] is not None and type(r["max_per_branch"]) is not int
            )
            or not all(
                type(r[k]) is str
                for k in (
                    "suite",
                    "dataset",
                    "schema_name",
                    "sample_id",
                    "config_id",
                    "wait_mode",
                    "attack",
                    "variant",
                    "model_tag",
                )
            )
        ):
            errors["types"] += 1
            continue
        if key not in want:
            errors["unexpected"] += 1
            continue
        counts[key] += 1
        schedules[key[:8] + key[10:]].add(r["schedule_seed"])
        if (
            r["n"],
            r["f"],
            r["sample_seed"],
            r["distributed_temperature"],
            r["oracle_temperature"],
        ) != (5, 1, 42, 0.3, 0):
            errors["configuration"] += 1
        models = r["response_models"]
        if type(models) is not list or any(
            type(v) is not str or normalize_model_id(v) != model for v in models
        ):
            errors["model_drift"] += 1
        elif not models and r["variant"] != "centralized_zscore_heuristic":
            errors["missing_response_id"] += 1
    errors["ambiguous_duplicates"] = sum(v - 1 for v in counts.values())
    errors["schedule_mismatch"] = sum(len(v) > 1 for v in schedules.values())

    def strata(keys):
        return dict(sorted(Counter("/".join((k[1], k[2], k[8])) for k in keys).items()))

    missing = want - counts.keys()
    return {
        "expected": len(want),
        "observed_unique": len(counts),
        "missing": len(missing),
        "expected_strata": strata(want),
        "observed_strata": strata(counts),
        "errors": dict(errors),
        "grid_ok": bool(want) and not missing and not any(errors.values()),
    }


def inventory(root):
    old, historical_rows = snapshot(root, OLD)
    current, rows = snapshot(root, RUNS)
    report = audit(rows)
    if not all(d.get("stable") and not d.get("malformed") for d in current.values()):
        report["grid_ok"] = False
    return {
        "old": old,
        "current": current,
        "ledger": historical(historical_rows),
        "grid": report,
        "scope": "metadata only, provisional, no blinding or outcome certification",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("results_root", type=Path)
    print(json.dumps(inventory(p.parse_args().results_root), indent=2, sort_keys=True))
