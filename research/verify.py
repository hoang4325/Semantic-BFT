"""Check the post-report snapshot independently of the frozen manifests."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "evidence/research/sha256.json"


def verify(root, index):
    entries = json.loads(index.read_text(encoding="utf8"))["files"]
    if not entries:
        raise ValueError("empty digest list")
    for name, digest in entries.items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f"missing or invalid path {name}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"digest mismatch for {name}")
    return len(entries)


if __name__ == "__main__":
    print(f"Verified {verify(ROOT, INDEX)} post-report SHA-256 entries")
