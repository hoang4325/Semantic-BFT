"""WP7: Verify preregistration manifest integrity against BOTH git commit blobs and working tree."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from typing import Any, Sequence


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_manifest(
    manifest_path: str | Path = "preregistration_manifest.json",
    repo_root: str | Path | None = None,
) -> dict[str, Any]:
    """Compare every ``script_sha256s`` entry against:
    (1) ``git show <git_commit_hash>:<path>`` blob, and
    (2) the working-tree file on disk.
    """
    m_path = Path(manifest_path).resolve()
    if not m_path.is_file():
        raise FileNotFoundError(f"Manifest not found at '{m_path}'.")
    root = Path(repo_root).resolve() if repo_root is not None else m_path.parent

    manifest = json.loads(m_path.read_text(encoding="utf-8"))
    commit_hash = str(manifest.get("git_commit_hash", "")).strip()
    if not commit_hash or commit_hash == "unknown":
        return {
            "ok": False,
            "error": "Manifest has missing or 'unknown' git_commit_hash.",
            "matched": 0,
            "total": 0,
            "git_blob_matched": 0,
            "working_tree_matched": 0,
            "results": [],
        }

    script_hashes: dict[str, str] = dict(manifest.get("script_sha256s") or {})
    if not script_hashes:
        return {
            "ok": False,
            "error": "Manifest has empty script_sha256s.",
            "matched": 0,
            "total": 0,
            "git_blob_matched": 0,
            "working_tree_matched": 0,
            "results": [],
        }

    results: list[dict[str, Any]] = []
    git_blob_ok_cnt = 0
    wt_ok_cnt = 0
    both_ok_cnt = 0

    for rel_path, expected in script_hashes.items():
        # (1) git show <git_commit_hash>:<rel_path>
        git_blob_hash: str | None = None
        git_err: str | None = None
        try:
            blob = subprocess.check_output(
                ["git", "show", f"{commit_hash}:{rel_path}"],
                cwd=str(root),
                stderr=subprocess.PIPE,
            )
            git_blob_hash = _sha256_bytes(blob)
        except Exception as exc:
            git_err = str(exc)

        # (2) working tree file on disk
        wt_file = root / rel_path
        wt_hash: str | None = None
        wt_err: str | None = None
        if wt_file.is_file():
            wt_hash = _sha256_file(wt_file)
        else:
            wt_err = f"Missing working-tree file: {wt_file}"

        blob_match = git_blob_hash == expected
        wt_match = wt_hash == expected
        if blob_match:
            git_blob_ok_cnt += 1
        if wt_match:
            wt_ok_cnt += 1
        if blob_match and wt_match:
            both_ok_cnt += 1

        results.append(
            {
                "path": rel_path,
                "expected_sha256": expected,
                "git_blob_sha256": git_blob_hash,
                "working_tree_sha256": wt_hash,
                "git_blob_match": blob_match,
                "working_tree_match": wt_match,
                "ok": bool(blob_match and wt_match),
                "git_error": git_err,
                "working_tree_error": wt_err,
            }
        )

    # Also verify artifact_generator_sha256 consistency if present
    art_gen_ok = True
    art_gen_path = str(manifest.get("artifact_generator_script", "scripts/generate_paper_artifacts.py"))
    art_gen_sha = manifest.get("artifact_generator_sha256")
    if art_gen_sha and art_gen_path in script_hashes:
        art_gen_ok = str(art_gen_sha) == str(script_hashes[art_gen_path])

    total = len(script_hashes)
    all_ok = bool(both_ok_cnt == total and art_gen_ok and not manifest.get("git_working_tree_dirty", False))
    return {
        "ok": all_ok,
        "manifest_path": str(m_path),
        "git_commit_hash": commit_hash,
        "git_working_tree_dirty": bool(manifest.get("git_working_tree_dirty", False)),
        "artifact_generator_sha256_consistent": art_gen_ok,
        "matched": both_ok_cnt,
        "total": total,
        "git_blob_matched": git_blob_ok_cnt,
        "working_tree_matched": wt_ok_cnt,
        "results": results,
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify every script_sha256s entry in preregistration_manifest.json against git commit blobs and working tree."
    )
    parser.add_argument(
        "--manifest",
        type=str,
        default="preregistration_manifest.json",
        help="Path to preregistration manifest JSON (default: preregistration_manifest.json).",
    )
    parser.add_argument(
        "--repo-root",
        type=str,
        default=None,
        help="Optional git repository root (defaults to manifest parent directory).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    report = verify_manifest(manifest_path=args.manifest, repo_root=args.repo_root)
    for row in report["results"]:
        status = "OK" if row["ok"] else "MISMATCH"
        print(
            f"[verify_manifest] {status:8s} | {row['path']} | "
            f"git_blob={'OK' if row['git_blob_match'] else 'DIFF'} | "
            f"working_tree={'OK' if row['working_tree_match'] else 'DIFF'}",
            flush=True,
        )
    if report.get("error"):
        print(f"[verify_manifest] ERROR: {report['error']}", file=sys.stderr, flush=True)
    if report.get("git_working_tree_dirty"):
        print("[verify_manifest] ERROR: Manifest records git_working_tree_dirty=True.", file=sys.stderr, flush=True)
    if not report.get("artifact_generator_sha256_consistent", True):
        print("[verify_manifest] ERROR: artifact_generator_sha256 disagrees with script_sha256s.", file=sys.stderr, flush=True)
    print(
        f"[verify_manifest] SUMMARY: {report['matched']}/{report['total']} matched "
        f"(git_blob={report['git_blob_matched']}/{report['total']}, "
        f"working_tree={report['working_tree_matched']}/{report['total']}) | "
        f"commit={str(report.get('git_commit_hash', ''))[:10]} | ok={report['ok']}",
        flush=True,
    )
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
