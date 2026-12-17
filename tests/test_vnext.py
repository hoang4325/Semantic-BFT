import json
import socket
import time
from dataclasses import replace
from itertools import combinations, pairwise
from pathlib import Path
from random import Random

import pytest
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from hypothesis import given, settings
from hypothesis import strategies as st

from src import (
    AsyncNetwork,
    InitMessage,
    RBMessage,
    RootedTree,
    WitnessMessage,
    generate_random_tree,
)
from vnext.bench import Network, simulate, unpack
from vnext.core import MAX_FRAME, Case, Node, region, sac_filter
from vnext.run import cases
from vnext.semantic import Oracle, deadline, semantic
from vnext.tcp import decode, replay_tcp, run_tcp, seal


@settings(max_examples=220, deadline=None)
@given(st.integers(0, 100000), st.integers(0, 3), st.booleans())
def test_exact_information_intersection(seed, f, include_self):
    rng = Random(seed)
    tree = generate_random_tree(rng.randrange(1, 6), rng)
    m = 2 * f + 1 + rng.randrange(3)
    votes = {j: rng.choice(tree.vertices) for j in range(m)}
    x = votes[0] if include_self else rng.choice(tree.vertices)
    s, a = region(tree, votes, f, x)
    possible = set(tree.vertices)
    for byz in combinations(range(int(include_self), m), f):
        possible &= tree.convex_hull(
            [x] + [v for j, v in votes.items() if j not in byz]
        )
    assert possible == a and s <= a
    for z in tree.vertices:
        p = tree.project(z, a)
        assert all(
            tree.distance(z, u) == tree.distance(z, p) + tree.distance(p, u) for u in a
        )


def test_tight_slack_and_bad_projection():
    t = RootedTree(range(4), [(0, 1), (1, 2), (2, 3)], root=1)
    assert region(t, {0: 0, 1: 2, 2: 2}, 1, 0) == ({2}, {0, 1, 2})
    assert t.safe_area({0: 0, 1: 0, 2: 2, 3: 2}, 1) == {0, 1, 2}
    # D=1 for the actual honest support. Unsafe refinement can move all the way to 3.
    c = Case(n=5, f=1, diameter=3, tau=5)
    fixture = (t, [0, 0, 1, 1], 0)
    outside = lambda *args: 3
    assert simulate(c, fixture, outside)["valid"]
    assert not simulate(replace(c, variant="no_projection"), fixture, outside)["valid"]


@settings(max_examples=100, deadline=None)
@given(
    st.integers(0, 1000),
    st.integers(0, 10),
    st.sampled_from(["silent", "split", "spam", "lure"]),
)
def test_byzantine_protocol(seed, d, fault):
    c = Case(n=4 + seed % 5, f=1, diameter=d, seed=seed, fault=fault)
    row = simulate(c, oracle=lambda *args: d)
    assert row["terminated"] and row["valid"] and row["agreement"]
    assert row["refine"] <= c.h and row["score"] == 0
    ds = row["diameters"]
    assert all(2 * y <= x + 1 for x, y in pairwise(ds))
    assert row["drain"]["delivered"] == row["drain"]["sent"]
    assert row["drain"]["honest"] <= c.h * c.n * (1 + 2 * (len(ds) - 1) * (1 + c.n))
    if fault == "silent":
        assert row["drain"]["honest"] == c.h * c.n * (1 + 2 * (len(ds) - 1) * (1 + c.h))
    assert row["cutoff"]["sent"] <= row["drain"]["sent"]


def test_silent_sends_can_increase_after_last_decision(monkeypatch):
    # h=5, echo threshold=4. One delayed self-VAL is unnecessary for all decisions.
    original = Network.send

    def slow(self, i, j, msg):
        now = self.now
        if i == j == 0 and isinstance(msg, RBMessage) and msg.kind == "VAL":
            self.now += 1000
        try:
            return original(self, i, j, msg)
        finally:
            self.now = now

    monkeypatch.setattr(Network, "send", slow)
    row = simulate(Case(n=6, f=1, diameter=2))
    assert row["cutoff"]["honest"] == 384
    assert row["drain"]["honest"] == 390


def test_wire_rejects_before_allocation():
    t = RootedTree(range(3), [(0, 1), (1, 2)], root=0)
    node = Node(Case(n=4, f=1, diameter=2), t, AsyncNetwork(4), 0, 0)
    for _ in range(500):
        for bad in [True, None, [], {}, 1.0, "1", -1, 10000]:
            node.on_message(bad, InitMessage(1, ""))
            node.on_message(3, RBMessage("READY", bad, 2, 1))
            node.on_message(3, RBMessage("READY", 1, bad, 1))
            node.on_message(3, RBMessage("ECHO", 1, 2, bad))
            node.on_message(3, WitnessMessage(1, ((0, 1), (1, 1), (bad, 2))))
    node.on_message(3, InitMessage(1, "é" * 513))
    node.on_message(3, InitMessage(1, "\ud800"))
    node.on_message(3, RBMessage("VAL", 1, 2, 1))
    assert (
        not node.rb._instances
        and not node.phase1_multiset
        and not node._pending_witnesses[1]
    )
    with pytest.raises(ValueError):
        unpack(b"x" * (MAX_FRAME + 1))


def test_fallback_and_deep_nontrigger():
    t = RootedTree(range(3), [(0, 1), (1, 2)], root=0)
    c = Case(diameter=2)

    def fail(*args):
        raise TimeoutError

    for bad in (fail, lambda *a: True, lambda *a: [], lambda *a: None):
        r = simulate(c, (t, [0, 0, 2, 2], 2), bad)
        assert r["errors"] == 4 and [s["prime"] for s in r["nodes"]] == r["inputs"]
    assert (
        simulate(replace(c, tau=1, fault="spam"), (t, [1, 1, 2, 2], 2), fail)["refine"]
        == 0
    )


def test_timeout_without_response():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        start = time.monotonic()
        assert deadline(s.getsockname()[1], b"{}", 0.03).get("error") in {
            "timeout",
            "transport or schema",
        }
        assert time.monotonic() - start < 4


def test_signature_domain_separation():
    key = Ed25519PrivateKey.generate()
    keys = [key.public_key()]
    nonce = b"x" * 16
    msg = InitMessage(2, "test")
    raw = seal(key, nonce, 0, 1, 7, msg)
    seen = set()
    for run, dst in [(nonce, 0), (b"y" * 16, 1)]:
        with pytest.raises(ValueError):
            decode(keys, run, dst, seen, raw)
    with pytest.raises(InvalidSignature):
        decode(
            keys,
            nonce,
            1,
            seen,
            raw[:-1] + b"!",
        )
    assert decode(keys, nonce, 1, seen, raw) == (0, msg)
    with pytest.raises(ValueError):
        decode(keys, nonce, 1, seen, raw)


def test_tcp_replay():
    c = Case(n=4, f=1, fault="spam", diameter=4)
    trace = []
    row = run_tcp(c, trace=trace)
    assert (
        row["valid"]
        and row["agreement"]
        and row["bad_frames"] == 0
        and row["rejected"] >= 21
    )
    assert replay_tcp(c, trace) == row["nodes"]
    with pytest.raises(ValueError):
        replay_tcp(c, trace[:-1])


def test_sac_keeps_equal_self_and_matching_initial_views():
    assert set(
        sac_filter(
            dict.fromkeys(range(4), (1, "")), {0: 0.5, 1: 0.5, 2: 0.1, 3: 0.9}, 0, 2
        )
    ) == {0, 1, 3}
    cfg = json.loads(Path("experiments/paired.json").read_text())
    rows = [
        simulate(c) for c in list(cases(cfg)) if c.fault == "split" and c.seed == 11
    ]
    views = [
        [s["slice"] for s in row["nodes"]]
        for row in rows
        if row["case"]["variant"] not in ("nr", "bla", "rb_llm")
    ]
    assert all(v == views[0] for v in views)
    assert all(
        r["drain"]["honest"] == 42
        for r in rows
        if r["case"]["variant"] in {"majority", "mad", "sac", "tm", "krum"}
    )
    assert all(row["terminated"] and row["inputs"] == rows[0]["inputs"] for row in rows)


def test_offline_semantic():
    for name in ("semantic", "force"):
        cfg = json.loads(Path(f"experiments/{name}.json").read_text())
        report = "semantic_replay" if name == "semantic" else name
        expected = Path(f"evidence/{report}.jsonl").read_text().splitlines()
        oracle = Oracle(
            "evidence/" + ("local" if name == "semantic" else "force") + ".json"
        )
        for c, line in zip(cases(cfg), expected, strict=True):
            row = semantic(c, oracle)
            assert row["api_calls"] == 0
            assert row["nodes"] == json.loads(line)["nodes"]
    with pytest.raises(LookupError):
        oracle("init", 0, {}, [99])
