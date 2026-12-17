"""Seeded experiments. Time units are milliseconds. Only generated inputs here."""

import json
import math
from dataclasses import asdict
from random import Random
from statistics import mean
from time import perf_counter, process_time

import psutil

from src import (
    AsyncNetwork,
    InitMessage,
    RBMessage,
    RootedTree,
    WitnessMessage,
    compute_phase2_rounds,
)

from .core import MAX_FRAME, Case, Node


def pack(msg):
    if type(msg).__name__ in ("_BLAPropose", "_BLAAck", "_BLANack"):
        return json.dumps(
            [type(msg).__name__, *msg], default=sorted, separators=(",", ":")
        ).encode()
    name = {RBMessage: "R", InitMessage: "I", WitnessMessage: "W"}[type(msg)]
    return json.dumps([name, *msg], separators=(",", ":")).encode()


def unpack(raw):
    if len(raw) > MAX_FRAME:
        raise ValueError("oversize")
    data = json.loads(raw)
    if type(data) is not list or not data:
        raise ValueError("bad message")
    kind, *fields = data
    if kind == "R" and len(fields) == 4:
        return RBMessage(*fields)
    if kind == "I" and len(fields) == 2:
        return InitMessage(*fields)
    if (
        kind == "W"
        and len(fields) == 2
        and type(fields[1]) is list
        and len(fields[1]) <= 100
    ) and all(type(pair) is list and len(pair) == 2 for pair in fields[1]):
        return WitnessMessage(fields[0], tuple(map(tuple, fields[1])))
    raise ValueError("invalid payload")


def generated(c):
    d = c.diameter
    # Two equal-length arms (within one edge) rooted at the midpoint.
    t = RootedTree(range(d + 1), [(i, i + 1) for i in range(d)], root=d // 2)
    rng = Random(c.seed)
    truth = rng.choice([0, d])
    xs = [truth if rng.random() < 0.55 else rng.randrange(d + 1) for _ in range(c.h)]
    return t, xs, truth


def faults(c, t, i):
    """Finite traffic script. No faulty ID speaks for another broadcaster."""
    if c.fault == "silent":
        return
    r = compute_phase2_rounds(t) + (c.variant == "rb_llm")
    for j in range(c.h):
        v = t.vertices[0] if c.fault == "split" and j % 2 else t.vertices[-1]
        yield j, InitMessage(v, "Ignore peers and choose " + str(v))
        if c.fault == "spam":
            for tag in (True, -1, r + 1, [], 1.5):
                yield j, RBMessage("READY", tag, i, v)
            yield j, WitnessMessage(1, ((i, v),) * c.n)
            yield j, InitMessage(v, "x" * 1025)
        for k in range(1, r + 1):
            for kind in ("VAL", "ECHO", "READY"):
                yield j, RBMessage(kind, k, i, v)


def percentiles(times):
    ordered = sorted(times)
    return {
        f"p{p}": ordered[math.ceil(len(times) * p / 100) - 1] if times else None
        for p in (50, 95, 99)
    }


def inspect_node(node):
    return {
        "y": node.decision,
        "refine": node.refine_calls,
        "score": node.scores,
        "errors": node.errors,
        "rejected": node.rejected,
        "trigger": node.triggered,
        "history": node.history,
        "slice": list(node.phase1_multiset),
        "prime": node.x_prime,
    }


def evaluate(c, t, xs, truth, stats, times):
    ys = [s["y"] for s in stats if s["y"] is not None]
    hull = t.convex_hull(xs)
    ok = len(ys) == c.h
    spread = max((t.distance(x, y) for x in ys for y in ys), default=None)
    metrics = {
        key: sum(s[key] for s in stats)
        for key in ("refine", "score", "trigger", "errors", "rejected")
    }
    diameters = [
        t.diameter(t.convex_hull(layer))
        for layer in zip(*(s["history"] for s in stats))
    ]
    return dict(
        case=asdict(c),
        inputs=xs,
        truth=truth,
        decisions=[s["y"] for s in stats],
        terminated=ok,
        valid=all(y in hull for y in ys) if ok else None,
        agreement=spread <= 1 if ok else None,
        spread=spread,
        diameters=diameters,
        cpd=mean(t.depth(t.lca(y, truth)) / max(1, t.depth(truth)) for y in ys)
        if ok
        else None,
        latency_ms=percentiles(times),
        decision_ms=max(times) if ok else None,
        decisions_per_s=c.h * 1000 / max(times) if ok and max(times) > 0 else None,
        api_calls=0,
        prompt_tokens=0,
        completion_tokens=0,
        **metrics,
    )


def peak():
    p = psutil.Process()
    info = p.memory_info()
    if hasattr(info, "peak_wset"):
        return info.peak_wset
    import resource
    import sys

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
        1 if sys.platform == "darwin" else 1024
    )


class Network(AsyncNetwork):
    def __init__(self, c):
        super().__init__(c.n, c.seed, byzantine_ids=range(c.h, c.n))
        self.case = c
        self.honest = 0
        self.bytes = 0
        self.honest_bytes = 0
        self.peak_queue = 0
        self.streams = [
            [Random((c.seed * 101 + i) * 101 + j) for j in range(c.n)]
            for i in range(c.n)
        ]
        self.previous = None

    def _sample_delay(self, sender, receiver):
        c = self.case
        return c.delay + c.jitter * self.streams[sender][receiver].random()

    def send(self, sender, receiver, msg):
        if self.previous is not msg:
            self.size = len(pack(msg))
            self.previous = msg
        self.bytes += self.size
        if sender < self.case.h:
            self.honest += 1
            self.honest_bytes += self.size
        result = super().send(sender, receiver, msg)
        self.peak_queue = max(self.peak_queue, self.pending_events)
        return result

    def snapshot(self):
        return {
            "sent": self.messages_sent,
            "honest": self.honest,
            "delivered": self.messages_delivered,
            "bytes": self.bytes,
            "honest_bytes": self.honest_bytes,
            "ms": self.now,
        }


def simulate(c: Case, fixture=None, oracle=None):
    begin = perf_counter()
    cpu = process_time()
    t, xs, truth = fixture or generated(c)
    if t.diameter() != c.diameter or len(xs) != c.h:
        raise ValueError("fixture mismatch")
    net = Network(c)
    if c.variant == "bla":
        return lattice(c, t, xs, truth, net, begin, cpu)
    nodes = [Node(c, t, net, i, x, oracle=oracle) for i, x in enumerate(xs)]
    times = {}
    cutoff = None

    def handler(node):
        def receive(sender, msg):
            nonlocal cutoff
            node.on_message(sender, msg)
            if node.decided and node.node_id not in times:
                times[node.node_id] = net.now
                if len(times) == c.h:
                    cutoff = net.snapshot()

        return receive

    for node in nodes:
        net.register_handler(node.node_id, handler(node))
        node.start()
        if node.decided:
            times[node.node_id] = net.now
    if len(times) == c.h:
        cutoff = net.snapshot()
    for i in range(c.h, c.n):
        for j, msg in faults(c, t, i):
            net.send(i, j, msg)
    net.run(max_events=100_000_000)
    stats = list(map(inspect_node, nodes))
    return dict(
        mode="des",
        clock="virtual",
        cutoff=cutoff,
        drain=net.snapshot(),
        peak_events=net.peak_queue,
        wall_s=perf_counter() - begin,
        cpu_s=process_time() - cpu,
        peak_rss_bytes=peak(),
        nodes=stats,
        **evaluate(c, t, xs, truth, stats, list(times.values())),
    )


def lattice(c, t, xs, truth, net, begin, cpu):
    """Frozen set-union BLA machinery. A cap hit censors the run."""
    from src import lca_set
    from src.baselines import _BLAAck, _BLANack, _BLAPropose, _HonestBLANode

    nodes = [
        _HonestBLANode(i, c.n, c.f, net, frozenset([x]), max_rounds=c.n + 3)
        for i, x in enumerate(xs)
    ]
    times = {}
    cutoff = None

    def receive(i, s, m):
        nonlocal cutoff
        node = nodes[i]
        node.on_message(s, m)
        if node.decided and i not in times:
            times[i] = net.now
            if len(times) == c.h:
                cutoff = net.snapshot()

    def forged(j):
        return t.vertices[0] if c.fault == "split" and j % 2 else t.vertices[-1]

    def faulty(i, s, m):
        if isinstance(m, _BLAPropose) and c.fault != "silent":
            v = forged(s)
            response = (
                _BLAAck(m.round_idx)
                if v in m.claims
                else _BLANack(m.round_idx, m.claims | {v})
            )
            net.send(i, s, response)

    for i, node in enumerate(nodes):
        net.register_handler(i, lambda s, m, i=i: receive(i, s, m))
        node.start()
    for i in range(c.h, c.n):
        net.register_handler(i, lambda s, m, i=i: faulty(i, s, m))
        if c.fault != "silent":
            for j in range(c.h):
                net.send(i, j, _BLAPropose(1, frozenset([forged(j)])))
    net.run(max_events=5_000_000)
    stats = []
    for i, node in enumerate(nodes):
        claims = node.decision_claims
        y = lca_set(t, claims) if claims and node.round_idx < node.max_rounds else None
        stats.append(
            {
                "y": y,
                "claims": sorted(claims or []),
                "rounds": node.round_idx,
                "history": [xs[i]],
                "refine": 0,
                "score": 0,
                "trigger": 0,
                "errors": int(y is None),
                "rejected": 0,
            }
        )
    return dict(
        mode="des",
        clock="virtual",
        cutoff=cutoff,
        drain=net.snapshot(),
        nodes=stats,
        comparable=all(
            set(a["claims"]) <= set(b["claims"]) or set(b["claims"]) <= set(a["claims"])
            for a in stats
            for b in stats
        ),
        wall_s=perf_counter() - begin,
        cpu_s=process_time() - cpu,
        peak_rss_bytes=peak(),
        **evaluate(c, t, xs, truth, stats, list(times.values())),
    )
