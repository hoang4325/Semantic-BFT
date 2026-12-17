"""Independent finite oracles using graph paths and subset enumeration."""

import json
from functools import lru_cache
from itertools import combinations, combinations_with_replacement, product
from random import Random

from src import AsyncNetwork, ATSAConfig, HonestATSANode, RBMessage, RootedTree
from vnext.core import region


def delayed_val():
    class Late(AsyncNetwork):
        def send(self, sender, receiver, msg):
            old = self.now
            try:
                if receiver == 0 and isinstance(msg, RBMessage) and msg.kind == "VAL":
                    self.now += 999
                return super().send(sender, receiver, msg)
            finally:
                self.now = old

    t = RootedTree(range(3), [(0, 1), (1, 2)], 0)
    cfg = ATSAConfig(6, 1, tau=0, byzantine_strategy="silent")
    net = Late(6, honest_delay_range=(1, 1), byzantine_ids=(5,))
    nodes = [HonestATSANode(i, t, cfg, net, 0) for i in range(5)]
    for i, node in enumerate(nodes):
        net.register_handler(i, node.on_message)
        node.start()
    net.run(stop_when=lambda: all(node.decided for node in nodes))
    cutoff = (net.now, net.messages_sent)
    net.run()
    return {
        "cutoff": cutoff,
        "drain": (net.now, net.messages_sent),
        "decisions": [n.decision for n in nodes],
    }


def paths(t):
    out = {}
    for x in t.vertices:
        stack = [(x, frozenset([x]))]
        while stack:
            y, path = stack.pop()
            out[x, y] = path
            stack.extend((z, path | {z}) for z in t.adj[y] if z not in path)
    return out


def oracle(t):
    path = paths(t)
    vertices = set(t.vertices)

    @lru_cache(maxsize=1024)
    def hull(points):
        a = next(iter(points))
        return set.union(set(), *(path[a, b] for b in points))

    def verify(votes, f, x, present):
        # Index 0 is self only in present mode.
        ids = range(len(votes))
        if present and votes[0] != x:
            raise ValueError("inconsistent self")
        s, a = region(t, dict(enumerate(votes)), f, x)
        expected = vertices.copy()
        anchored = vertices.copy()
        for k in range(f + 1):
            for gone in combinations(ids, k):
                keep = frozenset(votes[j] for j in ids if j not in gone)
                expected &= hull(keep)
                if not present or 0 not in gone:
                    anchored &= hull(keep | {x})
        edges = sum(
            f < sum(u in path[v, z] for z in votes) < len(votes) - f for u, v in t.edges
        )
        if expected != s or anchored != a or len(s) != 1 + edges:
            raise AssertionError(
                (t.edges, votes, x, f, present, s, a, expected, anchored)
            )
        for z in vertices:
            p = t.project(z, a)
            if p not in a or any(p not in path[z, y] for y in a):
                raise AssertionError("gate law")

    return verify


def exhaustive():
    checked = trees = 0
    for n in range(1, 5):
        vertices = range(n)
        for edges in combinations(combinations(vertices, 2), n - 1):
            from src import is_strict_tree

            if not is_strict_tree(vertices, edges, 0):
                continue
            t = RootedTree(vertices, edges, 0)
            check = oracle(t)
            trees += 1
            for f, present, slack, x in product(
                (0, 1), (False, True), (0, 1), vertices
            ):
                m = 2 * f + 1 + slack
                for votes in combinations_with_replacement(vertices, m - int(present)):
                    check(((x,) + votes) if present else votes, f, x, present)
                    checked += 1
    return {"trees": trees, "views": checked}


def randomized(seed=20261217, count=3000):
    rng = Random(seed)
    for trial in range(count):
        n = rng.randint(2, 11)
        tree = RootedTree(
            range(n), [(j, rng.randrange(j)) for j in range(1, n)], rng.randrange(n)
        )
        f = rng.randrange(4)
        votes = [rng.randrange(n) for _ in range(2 * f + 1 + rng.randrange(4))]
        present = trial % 2 == 0
        oracle(tree)(votes, f, votes[0] if present else rng.randrange(n), present)
    return {"seed": seed, "trials": count}


if __name__ == "__main__":
    print(
        json.dumps(
            {
                "delayed": delayed_val(),
                "exhaustive": exhaustive(),
                "random": randomized(),
            },
            indent=2,
        )
    )
