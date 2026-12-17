"""Verify the research bundle against an independent SHA-256 manifest."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    manifest = json.loads((ROOT / "research_manifest.json").read_text(encoding="utf8"))
    files = manifest["sha256"]
    errors = []
    for name, digest in files.items():
        path = ROOT / name
        if (
            not path.is_file()
            or hashlib.sha256(path.read_bytes()).hexdigest() != digest
        ):
            errors.append(name)
    if errors:
        raise SystemExit("missing or changed files: " + ", ".join(errors))
    print(f"Verified {len(files)} SHA-256 entries")


if __name__ == "__main__":
    main()
