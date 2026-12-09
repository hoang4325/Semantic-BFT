"""Freeze a preregistration manifest for Holdout benchmark evaluation (0% overlap with Pilot IDs)."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from typing import Any, Iterable, Sequence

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

    manifest: dict[str, Any] = {
        "schema_version": "1.0",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit_hash": git_commit,
        "git_working_tree_dirty": git_dirty,
        "model_id": resolved_model,
        "co_primary_open_models": list(co_primary_open_models),
        "temperature": {
            "distributed_honest": float(distributed_temperature),
            "centralized_oracle": float(oracle_temperature),
        },
        "primary_endpoint": "all_samples_cpd: atsa_unbalanced vs nowak_rybicki_pure @ 5:1",
        "secondary_endpoints": [
            "triggered_subset_cpd: atsa_unbalanced vs nowak_rybicki_pure & atsa_no_peer_evidence (shared structural_triggered)",
            "slice_loss_isolation: crash_silent -> silent_adversarial_slice",
            "luring_content_isolation: silent_adversarial_slice -> adaptive_luring (llm_crafted)",
            "lemma3_token_overhead_ratio <= 2.0 (95% cluster bootstrap CI)",
            "coordinate_wise_atsa vs bla_weak_validity (Byzantine pollution vs (b+1)f abstain trade-off)",
            "centralized_zscore_heuristic vs centralized_oracle (zscore_beats_oracle audit flag)",
        ],
        "artifact_generator_script": "scripts/generate_paper_artifacts.py",
        "artifact_generator_sha256": _sha256_file(art_script),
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
