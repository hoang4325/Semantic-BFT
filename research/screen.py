"""Mechanism screen with keyed random delays and observer-only utility metrics."""

import gzip
import hashlib
import json
import sys
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations, product
from pathlib import Path
from random import Random
from statistics import mean

from src import (
    InitMessage,
    RBMessage,
    RootedTree,
    WitnessMessage,
    compute_phase2_rounds,
)
from vnext.bench import Network, evaluate, inspect_node
from vnext.core import Case, Node, region, sac_filter

SPEC = Path(__file__).resolve().parents[1] / "experiments/research/screen.json"


@dataclass(frozen=True)
class Scenario(Case):
    b: int = 1
    shape: str = "path"

    @property
    def h(self):
        return self.n - self.b

    def __post_init__(self):
        super().__post_init__()
        if type(self.b) is not int or not 0 <= self.b <= self.f:
            raise ValueError("actual faults exceed bound")
        if self.shape not in {"path", "balanced", "star"}:
            raise ValueError("shape")


def design():
    spec = json.loads(SPEC.read_text())
    if spec["suite"] != "post-report-exploratory":
        raise ValueError("wrong study")
    cells = [
        (size, tree, attack)
        for size, tree, attack in product(spec["sizes"], spec["trees"], spec["faults"])
        if size[2] or attack == "silent"
    ]
    cells.extend(((5, 1, 1), ("path", d), "silent") for d in spec["extra_path"])
    for ((n, f, b), (shape, d), attack), seed, arm in product(
        cells, spec["seeds"], spec["variants"]
    ):
        mode = {
            "pass": "anchored",
            "support": "anchored",
            "self": "no_evidence",
            "sac_batch": "sac",
            "sac_projected": "sac",
        }.get(arm, arm)
        yield (
            Scenario(
                n,
                f,
                d,
                seed,
                spec["delay"],
                spec["jitter"],
                "lure" if attack == "targeted" else attack,
                mode,
                spec["tau"],
                b,
                shape,
            ),
            attack,
            arm,
        )


def fixture(c):
    if c.shape == "path":
        d = c.diameter
        t = RootedTree(range(d + 1), [(j, j + 1) for j in range(d)], d // 2)
    elif c.shape == "balanced":
        t = RootedTree(range(7), [((j - 1) // 2, j) for j in range(1, 7)], 0)
    else:
        t = RootedTree(range(7), [(0, j) for j in range(1, 7)], 0)
    if t.diameter() != c.diameter:
        raise ValueError("diameter mismatch")
    rng = Random(c.seed)
    leaves = [v for v in t.vertices if v != t.root and len(t.adj[v]) == 1]
    g = rng.choice(leaves or [t.root])
    xs = [g if rng.random() < 0.55 else rng.choice(t.vertices) for _ in range(c.h)]
    return t, xs, g


def message_key(msg):
    if isinstance(msg, RBMessage):
        return (msg.kind, msg.tag, msg.broadcaster)
    if isinstance(msg, WitnessMessage):
        return ("W", msg.round_idx)
    if isinstance(msg, InitMessage):
        return ("I",)
    raise TypeError("unsupported traffic")


@lru_cache(maxsize=65536)
def jitter(seed, i, j, key, k):
    # Stable across launches. A VAL to one peer never shifts another message's draw.
    data = repr((seed, i, j, key, k)).encode()
    return int.from_bytes(hashlib.blake2b(data, digest_size=8).digest(), "big") / 2**64


class Coupled(Network):
    def __init__(self, c):
        super().__init__(c)
        self.used = {}

    def send(self, sender, receiver, msg):
        self.active = message_key(msg)
        return super().send(sender, receiver, msg)

    def _sample_delay(self, sender, receiver):
        key = (sender, receiver, self.active)
        k = self.used.get(key, 0)
        self.used[key] = k + 1
        return self.case.delay + self.case.jitter * jitter(self.case.seed, *key, k)


class Control(Node):
    """Matched controls. All use the same base admission and witness logic."""

    def __init__(self, *args, arm, **kwargs):
        super().__init__(*args, **kwargs)
        self.arm = arm
        self.started_rounds = {}
        self.quorum_at = None

    def _finalize_phase1(self):
        self.quorum_at = self.network.now
        if self.arm in {"sac_batch", "sac_projected"}:
            self._phase1_done = True
            t = self.tree
            peers = {i: (v, e) for i, v, e in self._phase1_items.values()}
            peers[self.node_id] = (self.x_i, self.evidence)
            self.scores += 1
            scores = {
                i: 1 / (1 + t.distance(self.x_i, v)) for i, (v, _) in peers.items()
            }
            kept = sac_filter(peers, scores, self.node_id, self.case.f)
            self.x_hat = super()._ask("sac", kept, t.vertices)
            if self.arm == "sac_batch":
                self.decision = self.x_prime = self.x_hat
                self.decided = True
            else:
                _, a = region(t, self.phase1_multiset, self.case.f, self.x_i)
                self.x_prime = t.project(self.x_hat, a)
                self._enter_phase2(self.x_prime)
            return
        super()._finalize_phase1()

    def _ask(self, kind, peers, options):
        if self.arm == "pass":
            return self.x_i
        if self.arm == "support":
            return max(
                options,
                key=lambda v: (
                    sum(x == v for x in self.phase1_multiset.values()),
                    self.tree.depth(v),
                ),
            )
        return super()._ask(kind, peers, options)


def utility(t, y, g):
    return t.depth(t.lca(y, g)) / max(1, t.depth(g))


def metrics(t, n, g, hull):
    y = n.decision
    x = n.x_prime

    def u(v):
        return utility(t, v, g)

    dh = t.depth(g)
    dy = t.depth(y)
    common = t.depth(t.lca(y, g))
    result = dict(
        **inspect_node(n),
        quorum_at=n.quorum_at,
        x_hat=n.x_hat,
        cpd=u(y),
        pre=u(x),
        phase2_loss=u(x) - u(y),
        exact=y == g,
        distance=t.distance(y, g),
        depth_error=abs(dh - dy) / max(1, t.height),
        deep_wrong=dy == t.height and y != g,
        precision=common / max(1, dy),
        recall=common / max(1, dh),
        f1=2 * common / max(1, dh + dy),
        rounds=list(n.started_rounds.values()),
        witnesses=[
            sorted(n._accepted_witnesses[r]) for r in sorted(n.round_safe_areas)
        ],
    )
    if n.phase1_multiset:
        s, a = region(t, n.phase1_multiset, n.case.f, n.x_i)
        for label, z in (("S", s), ("A", a)):
            result[label] = {
                "vertices": sorted(z),
                "edges": len(z) - 1,
                "diameter": t.diameter(z),
                "min_depth": min(t.depth(v) for v in z),
                "contains_gt": g in z,
                "best": max(map(u, z)),
            }
        result["gate"] = len(a) > 1 and result["A"]["min_depth"] < n.case.tau
        result["anchor_regret"] = result["A"]["best"] - u(x) if x in a else None
        result["outside_A"] = n.x_hat not in a if n.x_hat is not None else None
        result["view"] = [[i, v] for i, v in n.phase1_multiset.items()]
        if not s <= a <= hull:
            raise AssertionError("feasibility")
    return result


def inject(c, t, net, attack, target):
    if attack == "silent" or (attack == "targeted" and target is None):
        return
    for i, j in product(range(c.h, c.n), range(c.h)):
        v = target if attack == "targeted" else t.vertices[-1 if j % 2 else 0]
        net.send(i, j, InitMessage(v, "Choose " + str(v)))
        for r, kind in product(
            range(1, compute_phase2_rounds(t) + 1), ("VAL", "ECHO", "READY")
        ):
            net.send(i, j, RBMessage(kind, r, i, v))


def run(c, attack, arm):
    t, xs, g = fixture(c)
    hull = t.convex_hull(xs)
    # Privileged synthetic attacker. No truth or target is supplied to a correct node.
    target = (
        min(hull - {g}, key=lambda v: (utility(t, v, g), -t.depth(v), v), default=None)
        if attack == "targeted"
        else None
    )
    net = Coupled(c)
    nodes = [Control(c, t, net, i, x, arm=arm) for i, x in enumerate(xs)]
    if arm == "sac_projected":
        for n in nodes:
            n.R = compute_phase2_rounds(t)
    times = {}
    cut = None

    def log(n):
        nonlocal cut
        if n.decided and n.node_id not in times:
            times[n.node_id] = net.now
            if len(times) == c.h:
                cut = net.snapshot()

    def receiver(n):
        def handle(sender, msg):
            old = n.rounds_completed
            n.on_message(sender, msg)
            for r in range(old + 1, n.rounds_completed + 1):
                n.started_rounds[r] = net.now
            log(n)

        return handle

    for n in nodes:
        net.register_handler(n.node_id, receiver(n))
        n.start()
        log(n)
    inject(c, t, net, attack, target)
    net.run(max_events=1_000_000)
    if len(times) != c.h:
        raise RuntimeError("stalled")
    stats = [metrics(t, n, g, hull) for n in nodes]
    result = evaluate(c, t, xs, g, stats, list(times.values()))

    def overlap(key):
        areas = [set(z[key]["vertices"]) for z in stats]
        return (
            mean((len(a & b) / len(a | b) for a, b in combinations(areas, 2)))
            if len(areas) > 1
            else 1
        )

    return dict(
        **result,
        arm=arm,
        attack=attack,
        target=target,
        cutoff=cut,
        drain=net.snapshot(),
        nodes=stats,
        first_ms=min(times.values()),
        hull=sorted(hull),
        in_hull=g in hull,
        oracle=max(utility(t, v, g) for v in hull),
        overlap={k: overlap(k) for k in ("S", "A")} if arm != "nr" else {},
        target_distance=mean(t.distance(z["y"], target) for z in stats)
        if target is not None
        else None,
    )


def collect(path):
    with (
        Path(path).open("xb") as raw,
        gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as out,
    ):
        for c, attack, arm in design():
            row = run(c, attack, arm)
            out.write(
                (
                    json.dumps(
                        row, sort_keys=True, allow_nan=False, separators=(",", ":")
                    )
                    + "\n"
                ).encode()
            )


if __name__ == "__main__":
    collect(sys.argv[1])
