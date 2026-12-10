"""Pilot Go/No-Go runner comparing Nowak-Rybicki Pure vs ATSA (unbalanced & balanced)."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import threading
import time
from typing import Any, Iterable, Mapping, Sequence
import zlib

# Ensure project root is importable when executed directly via `python scripts/run_pilot.py`.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.atsa import ATSAConfig, SafeEvidence
from src.attacks import AttackName, build_attack_plan, run_protocol_with_attack
from src.datasets import (
    BenchmarkSample,
    assign_rcaeval_agent_observations,
    build_partial_observations,
    load_dbpedia_samples,
    load_rcaeval_samples,
    run_dbpedia_masking_check,
)
from src.llm_client import LLMClient, LLMConfig
from src.tree_ops import RootedTree, depth, distance, lca, lca_set

VARIANTS = ("nowak_rybicki_pure", "atsa_unbalanced", "atsa_balanced")


@dataclass(frozen=True, slots=True)
class QuorumConfigSpec:
    """Parsed ``n:f`` quorum configuration."""

    n: int
    f: int

    @property
    def config_id(self) -> str:
        return f"n{self.n}_f{self.f}"


def parse_configs_arg(raw: str) -> list[QuorumConfigSpec]:
    specs: list[QuorumConfigSpec] = []
    for part in raw.split(","):
        tok = part.strip()
        if not tok:
            continue
        if ":" not in tok:
            raise ValueError(f"Invalid config spec {tok!r}; expected format n:f (e.g., 5:1).")
        n_str, f_str = tok.split(":", 1)
        n, f = int(n_str.strip()), int(f_str.strip())
        if f < 0 or n < 3 * f + 1:
            raise ValueError(f"Config n={n}, f={f} violates n >= 3f + 1.")
        specs.append(QuorumConfigSpec(n=n, f=f))
    if not specs:
        raise ValueError("At least one valid config must be specified.")
    return specs


def parse_attacks_arg(raw: str) -> list[AttackName]:
    valid = {
        "none",
        "crash_silent",
        "silent_adversarial_slice",
        "out_of_hull",
        "valid_but_wrong_luring",
        "static_whitebox_luring",
        "adaptive_luring",
        "equivocation",
        "trigger_spam",
    }
    attacks: list[AttackName] = []
    for part in raw.split(","):
        tok = part.strip()
        if not tok:
            continue
        if tok not in valid:
            raise ValueError(f"Unknown attack {tok!r}; valid choices: {sorted(valid)}.")
        attacks.append(tok)  # type: ignore[arg-type]
    if not attacks:
        raise ValueError("At least one valid attack must be specified.")
    return attacks


def _build_local_observations(
    sample: BenchmarkSample,
    honest_ids: Sequence[int],
    seed: int,
) -> dict[int, str]:
    if sample.dataset == "dbpedia":
        masked = str(sample.metadata["masked_text"])
        return build_partial_observations(masked, honest_ids, seed=seed)
    if sample.dataset == "rcaeval":
        src_obs = sample.metadata["source_obs"]
        assigned = assign_rcaeval_agent_observations(src_obs, honest_ids)
        return {nid: obs_text for nid, (_src_name, obs_text) in assigned.items()}
    raise ValueError(f"Unsupported dataset {sample.dataset!r}.")


def _load_jsonl_records(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))
    return records


def _append_jsonl(path: Path, record: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def _compute_cpd(tree: RootedTree, decisions: Iterable[Any], ground_truth: str) -> float:
    gt_d = max(1, depth(tree, ground_truth))
    vals = list(decisions)
    return sum(depth(tree, lca(tree, y_i, ground_truth)) / gt_d for y_i in vals) / len(vals)


def _format_markdown_table(rows: list[dict[str, Any]]) -> str:
    headers = [
        "Group",
        "Variant",
        "N",
        "Safety_Viol_%",
        "Agree_Viol_%",
        "Trigger_Rate_%",
        "Clean_Trigger_Rate_%",
        "CPD",
        "Delta_CPD_vs_NR",
        "Phase1_Failure_Rate_%",
        "Luring_Rate_%",
        "Avg_LLM_Calls_per_Honest",
        "Total_Tokens",
        "Parse_Error_%",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(r["group"]),
                    str(r["variant"]),
                    str(r["n"]),
                    f"{r['safety_viol_pct']:.1f}%",
                    f"{r['agree_viol_pct']:.1f}%",
                    f"{r['trigger_rate_pct']:.1f}%",
                    f"{r['clean_trigger_rate_pct']:.1f}%",
                    f"{r['cpd']:.4f}",
                    f"{r['delta_cpd_vs_nr']:+.4f}",
                    f"{r['phase1_failure_rate_pct']:.1f}%",
                    f"{r['luring_rate_pct']:.1f}%",
                    f"{r['avg_llm_calls_per_honest']:.2f}",
                    str(r["total_tokens"]),
                    f"{r['parse_error_pct']:.1f}%",
                ]
            )
            + " |"
        )
    return "\n".join(lines)


def _aggregate_subset(
    records: list[dict[str, Any]],
    group_label: str,
    triggered_keys: set[tuple[str, str, str, str, str, int]],
    only_triggered: bool,
) -> list[dict[str, Any]]:
    def _pair_key(rec: Mapping[str, Any]) -> tuple[str, str, str, str, str, int]:
        return (
            str(rec["sample_id"]),
            str(rec["dataset"]),
            str(rec["schema_name"]),
            str(rec["config_id"]),
            str(rec["attack"]),
            int(rec["seed"]),
        )

    subset = (
        [r for r in records if _pair_key(r) in triggered_keys]
        if only_triggered
        else list(records)
    )
    if not subset:
        return []

    nr_cpd_by_key = {
        _pair_key(r): float(r["cpd"])
        for r in subset
        if r["variant"] == "nowak_rybicki_pure"
    }

    rows: list[dict[str, Any]] = []
    for variant in VARIANTS:
        v_recs = [r for r in subset if r["variant"] == variant]
        if not v_recs:
            continue
        n_runs = len(v_recs)
        safety_viol_pct = 100.0 * sum(1 for r in v_recs if r["safety_viol"]) / n_runs
        agree_viol_pct = 100.0 * sum(1 for r in v_recs if r["agree_viol"]) / n_runs
        trigger_rate_pct = 100.0 * sum(1 for r in v_recs if r["triggered"]) / n_runs
        clean_trigger_rate_pct = (
            100.0
            * sum(
                1
                for r in v_recs
                if r.get("clean_triggered", bool(r["triggered"] and int(r.get("init_parse_errors", 0)) == 0))
            )
            / n_runs
        )
        cpd = sum(float(r["cpd"]) for r in v_recs) / n_runs

        paired_deltas: list[float] = []
        lured = 0
        for r in v_recs:
            pk = _pair_key(r)
            if pk in nr_cpd_by_key:
                nr_cpd = nr_cpd_by_key[pk]
                paired_deltas.append(float(r["cpd"]) - nr_cpd)
                if float(r["cpd"]) < nr_cpd - 1e-12:
                    lured += 1
        delta_cpd = sum(paired_deltas) / len(paired_deltas) if paired_deltas else 0.0
        luring_rate_pct = (100.0 * lured / len(paired_deltas)) if paired_deltas else 0.0

        trig_recs = [r for r in v_recs if r["triggered"]]
        phase1_failure_rate_pct = (
            100.0 * sum(1 for r in trig_recs if r["phase1_failure"]) / len(trig_recs)
            if trig_recs
            else 0.0
        )

        avg_calls = sum(
            float(r["honest_llm_calls"]) / max(1, int(r["honest_count"])) for r in v_recs
        ) / n_runs
        total_tokens = sum(
            int(r["prompt_tokens"]) + int(r["completion_tokens"]) for r in v_recs
        )
        total_calls = sum(int(r["honest_llm_calls"]) for r in v_recs)
        total_parse_errs = sum(int(r["parse_errors"]) for r in v_recs)
        parse_err_pct = (100.0 * total_parse_errs / total_calls) if total_calls > 0 else 0.0

        rows.append(
            {
                "group": group_label,
                "variant": variant,
                "n": n_runs,
                "safety_viol_pct": safety_viol_pct,
                "agree_viol_pct": agree_viol_pct,
                "trigger_rate_pct": trigger_rate_pct,
                "clean_trigger_rate_pct": clean_trigger_rate_pct,
                "cpd": cpd,
                "delta_cpd_vs_nr": delta_cpd,
                "phase1_failure_rate_pct": phase1_failure_rate_pct,
                "luring_rate_pct": luring_rate_pct,
                "avg_llm_calls_per_honest": avg_calls,
                "total_tokens": total_tokens,
                "parse_error_pct": parse_err_pct,
            }
        )
    return rows


def build_pilot_markdown_report(records: list[dict[str, Any]]) -> str:
    """Build Markdown tables separated into All Samples and Triggered Subset."""
    if not records:
        return "# ATSA Pilot Go/No-Go Report\n\nNo completed simulation records found.\n"

    def _pair_key(rec: Mapping[str, Any]) -> tuple[str, str, str, str, str, int]:
        return (
            str(rec["sample_id"]),
            str(rec["dataset"]),
            str(rec["schema_name"]),
            str(rec["config_id"]),
            str(rec["attack"]),
            int(rec["seed"]),
        )

    triggered_keys = {_pair_key(r) for r in records if r.get("triggered")}
    combos = sorted(
        {(str(r["dataset"]), str(r["schema_name"]), str(r["config_id"]), str(r["attack"])) for r in records}
    )

    sections: list[str] = ["# ATSA Pilot Go/No-Go Report\n"]

    # Overall summary across all groups + per-(dataset, schema, config, attack) breakdown
    all_rows = _aggregate_subset(records, "OVERALL", triggered_keys, only_triggered=False)
    trig_rows = _aggregate_subset(records, "OVERALL", triggered_keys, only_triggered=True)

    for ds, schema, cfg_id, atk in combos:
        grp_recs = [
            r
            for r in records
            if r["dataset"] == ds
            and r["schema_name"] == schema
            and r["config_id"] == cfg_id
            and r["attack"] == atk
        ]
        label = f"{ds}/{schema}/{cfg_id}/{atk}"
        all_rows.extend(_aggregate_subset(grp_recs, label, triggered_keys, only_triggered=False))
        trig_rows.extend(_aggregate_subset(grp_recs, label, triggered_keys, only_triggered=True))

    sections.append("## All Samples\n")
    sections.append(_format_markdown_table(all_rows))
    sections.append("\n## Triggered Subset\n")
    if trig_rows:
        sections.append(_format_markdown_table(trig_rows))
    else:
        sections.append("_No samples triggered Phase 1 refinement._")

    return "\n".join(sections) + "\n"


def run_pilot(
    dataset: str = "dbpedia",
    rcaeval_schema: str = "both",
    limit: int | None = None,
    seed: int = 42,
    attacks: Sequence[AttackName] = ("none", "valid_but_wrong_luring"),
    configs: Sequence[QuorumConfigSpec] | None = None,
    resume: bool = False,
    sanity_check: bool = False,
    results_dir: str | Path = "results",
    dbpedia_path: str | Path = "data/dbpedia/DBPEDIA_test.csv",
    rcaeval_dir: str | Path = "data/rcaeval_re2",
    llm_client: LLMClient | None = None,
    concurrency: int = 2,
    env_file: str | Path | None = None,
    max_per_branch: int = 2,
) -> dict[str, Any]:
    """Execute the end-to-end Pilot benchmark and return summary telemetry and Markdown report."""
    if concurrency < 1:
        raise ValueError(f"concurrency must be >= 1, got {concurrency}.")
    if max_per_branch < 1:
        raise ValueError(f"max_per_branch must be >= 1, got {max_per_branch}.")

    res_dir = Path(results_dir)
    res_dir.mkdir(parents=True, exist_ok=True)
    summary_path = res_dir / "pilot_summary.jsonl"
    init_cache_path = res_dir / "pilot_init_cache.jsonl"
    attack_cache_path = res_dir / "pilot_attack_cache.jsonl"
    report_path = res_dir / "pilot_report.md"

    if configs is None:
        configs = [QuorumConfigSpec(5, 1), QuorumConfigSpec(7, 1)]

    if llm_client is None:
        llm_client = LLMClient(
            config=LLMConfig.from_env(env_file=env_file),
            log_path=res_dir / "pilot_llm_calls.jsonl",
            seed=seed,
        )

    t_load0 = time.perf_counter()
    # Load real datasets (strictly raises FileNotFoundError if absent).
    all_samples: list[BenchmarkSample] = []
    dbpedia_samples: list[BenchmarkSample] = []

    if dataset in ("dbpedia", "both"):
        db_limit = limit if limit is not None else 50
        _, dbpedia_samples = load_dbpedia_samples(
            csv_path=dbpedia_path, limit=db_limit, seed=seed
        )
        all_samples.extend(dbpedia_samples)

    if dataset in ("rcaeval", "both"):
        rca_limit = limit if limit is not None else 25
        schemas = ("T_A", "T_B") if rcaeval_schema == "both" else (rcaeval_schema,)
        loaded = load_rcaeval_samples(
            root_dir=rcaeval_dir,
            limit=rca_limit,
            seed=seed,
            schemas=schemas,
            obs_cache_path=res_dir / "rcaeval_obs_cache.json",
        )
        for sc in schemas:
            all_samples.extend(loaded[sc][1])

    if not all_samples:
        raise ValueError("No benchmark samples loaded.")

    load_elapsed = time.perf_counter() - t_load0
    print(
        f"[pilot] Loaded {len(all_samples)} sample(s) in {load_elapsed:.2f}s | "
        f"configs={[c.config_id for c in configs]} | attacks={list(attacks)} | "
        f"max_per_branch={max_per_branch} | concurrency={concurrency} | "
        f"model={llm_client.config.model} | base_url={llm_client.config.base_url}",
        flush=True,
    )

    sanity_result: dict[str, Any] | None = None
    if sanity_check:
        if not dbpedia_samples:
            _, dbpedia_samples = load_dbpedia_samples(
                csv_path=dbpedia_path, limit=min(10, limit or 10), seed=seed
            )
        print("[pilot] Running DBpedia entity-masking sanity check...", flush=True)
        sanity_result = run_dbpedia_masking_check(
            dbpedia_samples,
            llm_client,
            num_samples=min(10, len(dbpedia_samples)),
            seed=seed,
            concurrency=concurrency,
        )
        print("DBpedia Masking Sanity Check:", json.dumps(sanity_result, indent=2), flush=True)

    # Load existing caches & resume checkpoints.
    init_cache: dict[tuple[str, str, str, str, int], dict[str, Any]] = {}
    for rec in _load_jsonl_records(init_cache_path):
        k = (
            str(rec["sample_id"]),
            str(rec["dataset"]),
            str(rec["schema_name"]),
            str(rec["config_id"]),
            int(rec["seed"]),
        )
        init_cache[k] = rec

    attack_cache: dict[tuple[str, str, str, str, str, int], dict[str, Any]] = {}
    for rec in _load_jsonl_records(attack_cache_path):
        k = (
            str(rec["sample_id"]),
            str(rec["dataset"]),
            str(rec["schema_name"]),
            str(rec["config_id"]),
            str(rec["attack"]),
            int(rec["seed"]),
        )
        attack_cache[k] = rec

    completed_keys: set[tuple[str, str, str, str, str, str, int]] = set()
    existing_records: list[dict[str, Any]] = []
    existing_by_key: dict[tuple[str, str, str, str, str, str, int], dict[str, Any]] = {}
    if resume:
        existing_records = _load_jsonl_records(summary_path)
        for rec in existing_records:
            fk = (
                str(rec["sample_id"]),
                str(rec["dataset"]),
                str(rec["schema_name"]),
                str(rec["config_id"]),
                str(rec["attack"]),
                str(rec["variant"]),
                int(rec["seed"]),
            )
            completed_keys.add(fk)
            existing_by_key[fk] = rec
    elif summary_path.exists():
        summary_path.unlink()

    cache_lock = threading.Lock()
    summary_lock = threading.Lock()
    print_lock = threading.Lock()
    new_records: list[dict[str, Any]] = []
    total_blocks = len(all_samples) * len(configs) * len(attacks)
    progress_counter = {"done": 0}
    init_parallel = concurrency > 1 and len(all_samples) == 1

    def _run_init_for_node(
        sample: BenchmarkSample,
        qcfg: QuorumConfigSpec,
        nid: int,
        obs_text: str,
    ) -> tuple[int, Any]:
        resp = llm_client.llm_init(
            local_obs=obs_text,
            tree_schema=sample.tree_schema_text,
            tree=sample.tree,
            log_context={
                "sample_id": sample.sample_id,
                "dataset": sample.dataset,
                "schema_name": sample.schema_name,
                "config_id": qcfg.config_id,
                "attack": "shared_init",
                "variant": "shared_init",
                "seed": seed,
                "node_id": nid,
            },
        )
        return nid, resp

    def _process_sample(sample: BenchmarkSample) -> None:
        tree = sample.tree
        tau = tree.height

        for qcfg in configs:
            n, f = qcfg.n, qcfg.f
            honest_ids = tuple(range(n - f))
            byz_ids = tuple(range(n - f, n))
            sample_hash = zlib.crc32(sample.sample_id.encode("utf-8")) % 100_000
            local_obs_map = _build_local_observations(
                sample, honest_ids, seed=(seed * 31 + sample_hash)
            )

            # 1. Paired LLM_Init (cached & reused identically across all attacks and variants).
            init_key = (
                sample.sample_id,
                sample.dataset,
                sample.schema_name,
                qcfg.config_id,
                seed,
            )
            with cache_lock:
                cached_init = init_cache.get(init_key)

            if cached_init is None:
                honest_inputs: dict[int, str] = {}
                honest_evidence: dict[int, str] = {}
                init_prompt_tokens = 0
                init_comp_tokens = 0
                init_parse_errors = 0

                if init_parallel:
                    with ThreadPoolExecutor(max_workers=min(concurrency, len(honest_ids))) as init_pool:
                        init_results = list(
                            init_pool.map(
                                lambda nid: _run_init_for_node(sample, qcfg, nid, local_obs_map[nid]),
                                honest_ids,
                            )
                        )
                else:
                    init_results = [
                        _run_init_for_node(sample, qcfg, nid, local_obs_map[nid])
                        for nid in honest_ids
                    ]

                for nid, resp in init_results:
                    honest_inputs[nid] = resp.vertex_id
                    honest_evidence[nid] = resp.evidence
                    init_prompt_tokens += resp.prompt_tokens
                    init_comp_tokens += resp.completion_tokens
                    if resp.parse_error:
                        init_parse_errors += 1

                cached_init = {
                    "sample_id": sample.sample_id,
                    "dataset": sample.dataset,
                    "schema_name": sample.schema_name,
                    "config_id": qcfg.config_id,
                    "seed": seed,
                    "honest_inputs": {str(k): v for k, v in honest_inputs.items()},
                    "honest_evidence": {str(k): v for k, v in honest_evidence.items()},
                    "init_prompt_tokens": init_prompt_tokens,
                    "init_completion_tokens": init_comp_tokens,
                    "init_parse_errors": init_parse_errors,
                }
                with cache_lock:
                    init_cache[init_key] = cached_init
                    _append_jsonl(init_cache_path, cached_init)
            else:
                honest_inputs = {int(k): v for k, v in cached_init["honest_inputs"].items()}
                honest_evidence = {int(k): v for k, v in cached_init["honest_evidence"].items()}
                init_prompt_tokens = int(cached_init["init_prompt_tokens"])
                init_comp_tokens = int(cached_init["init_completion_tokens"])
                init_parse_errors = int(cached_init["init_parse_errors"])

            lca_init_depth = depth(tree, lca_set(tree, honest_inputs.values()))

            for attack in attacks:
                t_block0 = time.perf_counter()
                with summary_lock:
                    all_done = resume and all(
                        (
                            sample.sample_id,
                            sample.dataset,
                            sample.schema_name,
                            qcfg.config_id,
                            attack,
                            var,
                            seed,
                        )
                        in completed_keys
                        for var in VARIANTS
                    )
                if all_done:
                    block_recs = {
                        var: existing_by_key[
                            (
                                sample.sample_id,
                                sample.dataset,
                                sample.schema_name,
                                qcfg.config_id,
                                attack,
                                var,
                                seed,
                            )
                        ]
                        for var in VARIANTS
                    }
                    with print_lock:
                        progress_counter["done"] += 1
                        idx_now = progress_counter["done"]
                        nr_cpd = block_recs["nowak_rybicki_pure"]["cpd"]
                        ub_cpd = block_recs["atsa_unbalanced"]["cpd"]
                        ba_cpd = block_recs["atsa_balanced"]["cpd"]
                        trig = block_recs["atsa_balanced"]["triggered"]
                        print(
                            f"[{idx_now}/{total_blocks}] {sample.sample_id} | {qcfg.config_id} | "
                            f"{attack} | trig={trig} | CPD: {nr_cpd:.3f} -> {ub_cpd:.3f} -> "
                            f"{ba_cpd:.3f} | resumed (0s)",
                            flush=True,
                        )
                    continue

                # Build or reuse AttackPlan (with cached LLM-crafted attack evidence).
                atk_key = (
                    sample.sample_id,
                    sample.dataset,
                    sample.schema_name,
                    qcfg.config_id,
                    attack,
                    seed,
                )
                with cache_lock:
                    cached_atk = attack_cache.get(atk_key)
                crafted_texts: dict[str, str] = dict(cached_atk["crafted"]) if cached_atk else {}
                crafted_new = False

                def _craft_ev(target_v: str, atk_tag: str) -> str:
                    nonlocal crafted_new
                    cache_tag = f"{target_v}::{atk_tag}"
                    if cache_tag in crafted_texts:
                        return crafted_texts[cache_tag]
                    c_resp = llm_client.llm_craft_attack_evidence(
                        target_vertex=target_v,
                        context_hint=sample.full_observation[:600],
                        tree_schema=sample.tree_schema_text,
                        log_context={
                            "sample_id": sample.sample_id,
                            "dataset": sample.dataset,
                            "schema_name": sample.schema_name,
                            "config_id": qcfg.config_id,
                            "attack": attack,
                            "variant": "attack_setup",
                            "seed": seed,
                            "node_id": byz_ids[0] if byz_ids else -1,
                        },
                    )
                    crafted_texts[cache_tag] = c_resp.evidence
                    crafted_new = True
                    return c_resp.evidence

                attack_plan = build_attack_plan(
                    attack=attack,
                    tree=tree,
                    honest_inputs=honest_inputs,
                    ground_truth=sample.ground_truth,
                    honest_ids=honest_ids,
                    byzantine_ids=byz_ids,
                    seed=seed,
                    craft_evidence_fn=_craft_ev,
                )
                if crafted_new and crafted_texts:
                    atk_rec = {
                        "sample_id": sample.sample_id,
                        "dataset": sample.dataset,
                        "schema_name": sample.schema_name,
                        "config_id": qcfg.config_id,
                        "attack": attack,
                        "seed": seed,
                        "crafted": crafted_texts,
                    }
                    with cache_lock:
                        if atk_key not in attack_cache:
                            attack_cache[atk_key] = atk_rec
                            _append_jsonl(attack_cache_path, atk_rec)

                block_recs: dict[str, dict[str, Any]] = {}
                for variant in VARIANTS:
                    full_key = (
                        sample.sample_id,
                        sample.dataset,
                        sample.schema_name,
                        qcfg.config_id,
                        attack,
                        variant,
                        seed,
                    )
                    with summary_lock:
                        already_done = resume and full_key in completed_keys
                        if already_done:
                            block_recs[variant] = existing_by_key[full_key]
                    if already_done:
                        continue

                    if variant == "nowak_rybicki_pure":
                        cfg = ATSAConfig(
                            n=n,
                            f=f,
                            tau=tau,
                            wait_mode="strict",
                            balanced_sampling=False,
                            max_evidence_per_branch=None,
                            scheduler_mode="adversarial_async",
                            seed=seed,
                            use_phase1=False,
                            byzantine_strategy="silent" if attack == "none" else "equivocate_and_forge",
                        )
                    elif variant == "atsa_unbalanced":
                        cfg = ATSAConfig(
                            n=n,
                            f=f,
                            tau=tau,
                            wait_mode="strict",
                            balanced_sampling=False,
                            max_evidence_per_branch=None,
                            scheduler_mode="adversarial_async",
                            seed=seed,
                            use_phase1=True,
                            byzantine_strategy="silent" if attack == "none" else "equivocate_and_forge",
                        )
                    else:
                        # Mandatory constraint: balanced_sampling=True MUST pass explicit max_evidence_per_branch.
                        cfg = ATSAConfig(
                            n=n,
                            f=f,
                            tau=tau,
                            wait_mode="strict",
                            balanced_sampling=True,
                            max_evidence_per_branch=max_per_branch,
                            scheduler_mode="adversarial_async",
                            seed=seed,
                            use_phase1=True,
                            byzantine_strategy="silent" if attack == "none" else "equivocate_and_forge",
                        )

                    refine_telemetry = {"prompt_tokens": 0, "completion_tokens": 0, "parse_errors": 0}
                    refine_fn_map: dict[int, Any] = {}
                    if cfg.use_phase1:
                        for nid in honest_ids:
                            def _make_refine_fn(node_idx: int):
                                def _refine(
                                    t_obj: RootedTree,
                                    H_i: set[Any],
                                    E_safe: list[SafeEvidence],
                                    _rng: Any,
                                ) -> Any:
                                    ordered_evidence = sorted(
                                        E_safe,
                                        key=lambda ev: (
                                            str(ev.projected_vertex),
                                            (0, ev.sender_id)
                                            if isinstance(ev.sender_id, int)
                                            else (1, str(ev.sender_id)),
                                            str(ev.vertex),
                                            str(ev.evidence),
                                        ),
                                    )
                                    r_resp = llm_client.llm_refine(
                                        local_obs=local_obs_map[node_idx],
                                        tree=t_obj,
                                        H_i=H_i,
                                        peer_evidence=ordered_evidence,
                                        f=f,
                                        log_context={
                                            "sample_id": sample.sample_id,
                                            "dataset": sample.dataset,
                                            "schema_name": sample.schema_name,
                                            "config_id": qcfg.config_id,
                                            "attack": attack,
                                            "variant": variant,
                                            "seed": seed,
                                            "node_id": node_idx,
                                        },
                                    )
                                    refine_telemetry["prompt_tokens"] += r_resp.prompt_tokens
                                    refine_telemetry["completion_tokens"] += r_resp.completion_tokens
                                    if r_resp.parse_error:
                                        refine_telemetry["parse_errors"] += 1
                                    return r_resp.vertex_id

                                return _refine

                            refine_fn_map[nid] = _make_refine_fn(nid)

                    # Each AsyncNetwork episode executes strictly single-threaded inside this worker.
                    sim = run_protocol_with_attack(
                        tree=tree,
                        honest_inputs=honest_inputs,
                        honest_evidence=honest_evidence,
                        config=cfg,
                        attack_plan=attack_plan,
                        byzantine_ids=byz_ids,
                        refine_fn_by_node=refine_fn_map if cfg.use_phase1 else None,
                    )

                    hull = sim.convex_hull_honest
                    decs = list(sim.decisions.values())
                    safety_viol = any(y_i not in hull for y_i in decs)
                    agree_viol = (not sim.all_decided) or any(
                        distance(tree, yi, yj) > 1 for yi in decs for yj in decs
                    )
                    triggered = cfg.use_phase1 and any(nd.triggered for nd in sim.nodes.values())
                    x_primes = [nd.x_prime for nd in sim.nodes.values()]
                    lca_xprime_depth = (
                        depth(tree, lca_set(tree, x_primes)) if cfg.use_phase1 else lca_init_depth
                    )
                    phase1_failure = bool(triggered and lca_xprime_depth <= lca_init_depth)
                    cpd = _compute_cpd(tree, decs, sample.ground_truth)

                    honest_calls = len(honest_ids) + sim.total_refine_calls
                    total_prompt = init_prompt_tokens + refine_telemetry["prompt_tokens"]
                    total_comp = init_comp_tokens + refine_telemetry["completion_tokens"]
                    total_parse = init_parse_errors + refine_telemetry["parse_errors"]

                    rec = {
                        "sample_id": sample.sample_id,
                        "dataset": sample.dataset,
                        "schema_name": sample.schema_name,
                        "config_id": qcfg.config_id,
                        "attack": attack,
                        "effective_attack": attack_plan.effective_attack,
                        "variant": variant,
                        "max_per_branch": max_per_branch if variant == "atsa_balanced" else None,
                        "seed": seed,
                        "ground_truth": sample.ground_truth,
                        "honest_count": len(honest_ids),
                        "safety_viol": safety_viol,
                        "agree_viol": agree_viol,
                        "triggered": triggered,
                        "clean_triggered": bool(triggered and init_parse_errors == 0),
                        "init_parse_errors": init_parse_errors,
                        "cpd": round(cpd, 6),
                        "lca_init_depth": lca_init_depth,
                        "lca_xprime_depth": lca_xprime_depth,
                        "phase1_failure": phase1_failure,
                        "honest_llm_calls": honest_calls,
                        "refine_calls": sim.total_refine_calls,
                        "phase2_refine_calls": sim.total_phase2_refine_calls,
                        "prompt_tokens": total_prompt,
                        "completion_tokens": total_comp,
                        "parse_errors": total_parse,
                        "rounds_completed": max(nd.rounds_completed for nd in sim.nodes.values()),
                        "expected_rounds": sim.expected_rounds,
                    }
                    with summary_lock:
                        _append_jsonl(summary_path, rec)
                        new_records.append(rec)
                        completed_keys.add(full_key)
                    block_recs[variant] = rec

                block_elapsed = time.perf_counter() - t_block0
                nr_rec = block_recs["nowak_rybicki_pure"]
                ub_rec = block_recs["atsa_unbalanced"]
                ba_rec = block_recs["atsa_balanced"]
                total_refine_calls = int(ub_rec["refine_calls"]) + int(ba_rec["refine_calls"])
                with print_lock:
                    progress_counter["done"] += 1
                    idx_now = progress_counter["done"]
                    print(
                        f"[{idx_now}/{total_blocks}] {sample.sample_id} | {qcfg.config_id} | "
                        f"{attack} | trig={ba_rec['triggered']} | CPD: {nr_rec['cpd']:.3f} -> "
                        f"{ub_rec['cpd']:.3f} -> {ba_rec['cpd']:.3f} | "
                        f"calls={len(honest_ids)}+{total_refine_calls} | {block_elapsed:.1f}s",
                        flush=True,
                    )

    if concurrency > 1 and len(all_samples) > 1:
        with ThreadPoolExecutor(max_workers=min(concurrency, len(all_samples))) as sample_pool:
            list(sample_pool.map(_process_sample, all_samples))
    else:
        for sample in all_samples:
            _process_sample(sample)

    variant_order = {v: i for i, v in enumerate(VARIANTS)}
    all_records = sorted(
        existing_records + new_records,
        key=lambda r: (
            str(r["dataset"]),
            str(r["schema_name"]),
            str(r["sample_id"]),
            str(r["config_id"]),
            str(r["attack"]),
            variant_order.get(str(r["variant"]), 99),
            int(r["seed"]),
        ),
    )
    report_md = build_pilot_markdown_report(all_records)
    call_records = _load_jsonl_records(llm_client.log_path)
    mode_counts = Counter(str(r.get("decoding_mode", "unknown")) for r in call_records)
    if mode_counts:
        total_logged = sum(mode_counts.values())
        mode_lines = [
            "## Decoding Mode Distribution\n",
            "| Decoding_Mode | Calls | Share_% |",
            "| --- | --- | --- |",
        ]
        for mode_name in ("json_schema_enum", "json_schema_free", "json_object", "prompt_only"):
            if mode_name in mode_counts:
                cnt = mode_counts[mode_name]
                mode_lines.append(f"| {mode_name} | {cnt} | {100.0 * cnt / total_logged:.1f}% |")
        for mode_name, cnt in sorted(mode_counts.items()):
            if mode_name not in ("json_schema_enum", "json_schema_free", "json_object", "prompt_only"):
                mode_lines.append(f"| {mode_name} | {cnt} | {100.0 * cnt / total_logged:.1f}% |")
        report_md = report_md + "\n" + "\n".join(mode_lines) + "\n"

    report_path.write_text(report_md, encoding="utf-8")
    print(report_md, flush=True)

    return {
        "total_records": len(all_records),
        "new_records": len(new_records),
        "sanity_check": sanity_result,
        "decoding_mode_counts": dict(mode_counts),
        "summary_path": str(summary_path),
        "report_path": str(report_path),
        "report_markdown": report_md,
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run ATSA Pilot Go/No-Go evaluation on real DBpedia and/or RCAEval RE2 datasets."
    )
    parser.add_argument(
        "--dataset",
        choices=("dbpedia", "rcaeval", "both"),
        default="dbpedia",
        help="Real dataset to evaluate (default: dbpedia).",
    )
    parser.add_argument(
        "--rcaeval-schema",
        choices=("both", "T_A", "T_B"),
        default="both",
        help="RCAEval tree schema(s) to evaluate (default: both).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Sample limit per dataset (default: 50 for dbpedia, 25 for rcaeval).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument(
        "--attacks",
        type=str,
        default="none,valid_but_wrong_luring",
        help="Comma-separated attack models: none,out_of_hull,valid_but_wrong_luring,equivocation,trigger_spam.",
    )
    parser.add_argument(
        "--configs",
        type=str,
        default="5:1,7:1",
        help="Comma-separated n:f configurations (default: 5:1,7:1).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing results/pilot_summary.jsonl checkpoint.",
    )
    parser.add_argument(
        "--sanity-check",
        action="store_true",
        help="Run DBpedia entity masking sanity check on up to 10 samples before pilot.",
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default="results",
        help="Output directory for JSONL logs, caches, and Markdown report.",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=2,
        help="Max concurrent samples/LLM requests outside AsyncNetwork (default: 2).",
    )
    parser.add_argument(
        "--max-per-branch",
        type=int,
        default=2,
        help="Max peer evidence items per projected branch for atsa_balanced (default: 2; e.g., 1 for small-quorum ablation).",
    )
    parser.add_argument(
        "--env-file",
        type=str,
        default=None,
        help="Optional path to .env file with LLM_BASE_URL / LLM_API_KEY / LLM_MODEL (auto-loads ./.env if present).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = _parse_args(argv)
    run_pilot(
        dataset=args.dataset,
        rcaeval_schema=args.rcaeval_schema,
        limit=args.limit,
        seed=args.seed,
        attacks=parse_attacks_arg(args.attacks),
        configs=parse_configs_arg(args.configs),
        resume=args.resume,
        sanity_check=args.sanity_check,
        results_dir=args.results_dir,
        concurrency=args.concurrency,
        env_file=args.env_file,
        max_per_branch=args.max_per_branch,
    )


if __name__ == "__main__":
    main()
