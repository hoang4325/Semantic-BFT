"""Run exploratory profiles only, write new files, never resume into frozen artifacts."""

import argparse
import gzip
import json
from itertools import product
from pathlib import Path

import psutil

from .bench import simulate
from .core import Case
from .semantic import Oracle, semantic
from .tcp import replay_tcp, run_tcp


def cases(config):
    if config.get("suite") != "vnext-exploratory":
        raise ValueError("exploratory configs only")
    for (n, f), d, seed, fault, variant in product(
        *(config[k] for k in ("sizes", "diameters", "seeds", "faults", "variants"))
    ):
        yield Case(
            n,
            f,
            d,
            seed,
            config["delay"],
            config["jitter"],
            fault,
            variant,
            config["tau"],
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("config", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--cache", type=Path)
    p.add_argument("--port", type=int)
    p.add_argument("--timeout", type=float, default=90)
    args = p.parse_args()
    cfg = json.loads(args.config.read_text())
    mode = cfg["mode"]
    if mode not in {"tcp", "des", "semantic"}:
        p.error("mode")
    if mode == "semantic" and not args.cache:
        p.error("semantic mode requires a replay cache or fresh cache path with --port")
    if args.port and args.cache and args.cache.exists():
        p.error("use a fresh cache for a new live run")
    oracle = Oracle(args.cache, args.port, args.timeout) if mode == "semantic" else None
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8", newline="\n") as out:
        for k, c in enumerate(cases(cfg)):
            if psutil.virtual_memory().available < 4 * 1024**3:
                raise MemoryError("less than 4 GiB headroom")
            if mode == "tcp":
                trace = []
                row = run_tcp(c, args.timeout, trace)
                if replay_tcp(c, trace) != row["nodes"]:
                    raise RuntimeError("TCP replay mismatch")
                path = args.out.with_suffix(f".{k}.json.gz")
                with gzip.open(path, "xt", encoding="utf8") as file:
                    json.dump(trace, file, separators=(",", ":"))
                row.update(trace=path.name, replayed=True)
            elif mode == "semantic":
                row = semantic(c, oracle)
            else:
                row = simulate(c)
            print(
                json.dumps(row, sort_keys=True, allow_nan=False), file=out, flush=True
            )
            print(
                k,
                c.variant,
                c.n,
                row["terminated"],
                row["valid"],
                row["agreement"],
                flush=True,
            )


if __name__ == "__main__":
    main()
