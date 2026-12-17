"""Small replayable loopback series, including censored attempts."""

import gzip
import hashlib
import json
import sys
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import vnext.tcp as transport
from vnext.core import Case
from vnext.tcp import HEADER, replay_tcp, run_tcp


def profile(trace, h):
    counts = Counter()
    total = 0
    for i, _, payload in trace:
        obj = json.loads(payload)
        label = {"I": "INIT", "W": "WITNESS", "R": obj[1]}[obj[0]]
        counts[("honest." if i < h else "faulty.") + label] += 1
        total += len(payload.encode())
    return {
        "by_kind": dict(counts),
        "payload_bytes": total,
        "signed_bytes": total + (4 + 64 + HEADER.size) * len(trace),
    }


def timed(c, trace):
    """Observe relay return before run_tcp consumes times. Single coordinator only."""
    original = transport.relay
    observations = []

    def observe(*args, **kwargs):
        result = original(*args, **kwargs)
        observations.extend(result["times"])
        return result

    with patch.object(transport, "relay", observe):
        row = run_tcp(c, timeout=90, trace=trace)
    if (
        len(observations) != c.h
        or observations != sorted(observations)
        or observations[-1] != row["decision_ms"]
        or observations[-1] > row["cutoff"]["ms"]
    ):
        raise AssertionError("relay observation mismatch")
    row.update(first_ms=observations[0], observation_ms=observations)
    return row


def collect(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / "tcp.jsonl").open("x", encoding="utf8", newline="\n") as out:
        for n, f in ((4, 1), (8, 2), (16, 5)):
            for seed in range(100, 120):
                c = Case(n=n, f=f, diameter=4, fault="split", seed=seed)
                trace = []
                start = time.perf_counter()
                try:
                    row = timed(c, trace)
                    row.update(profile(trace, c.h))
                    row["replayed"] = replay_tcp(c, trace) == row["nodes"]
                    if (
                        row["signed_bytes"] != row["drain"]["bytes"]
                        or not row["replayed"]
                    ):
                        raise AssertionError("accounting or replay")
                    path = root / f"n{n}-{seed}.json.gz"
                    with path.open("xb") as fh:
                        fh.write(
                            gzip.compress(
                                json.dumps(trace, separators=(",", ":")).encode(),
                                mtime=0,
                            )
                        )
                    row.update(
                        trace=path.name,
                        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    )
                except (
                    OSError,
                    EOFError,
                    RuntimeError,
                    ValueError,
                    AssertionError,
                ) as exc:
                    row = {
                        "case": asdict(c),
                        "error": type(exc).__name__,
                        "terminated": False,
                        "wall_s": time.perf_counter() - start,
                    }
                print(json.dumps(row, sort_keys=True), file=out, flush=True)
            print(n, "finished", flush=True)


if __name__ == "__main__":
    collect(Path(sys.argv[1]))
