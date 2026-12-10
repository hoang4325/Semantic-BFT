"""Invariant and mathematical specification test suite for ATSA."""

from __future__ import annotations

from itertools import combinations
import math
import random
import time
from typing import Any

import pytest

from src.atsa import (
    ATSAConfig,
    ByzantineNode,
    HonestATSANode,
    WitnessMessage,
    compute_phase2_rounds,
    default_mock_refine_fn,
    filter_safe_evidence,
    run_atsa,
    run_nowak_rybicki_pure,
)
from src.attacks import build_attack_plan, run_protocol_with_attack
from src.bracha_rb import (
    KIND_ECHO,
    KIND_READY,
    KIND_VAL,
    BrachaRBNode,
    RBMessage,
    deliver_threshold,
    echo_threshold,
    ready_amp_threshold,
)
from src.network import AsyncNetwork
from src.tree_ops import (
    RootedTree,
    depth,
    diameter,
    distance,
    generate_random_tree,
    is_connected_subtree,
    is_strict_tree,
    lca,
    lca_set,
    project,
    safe_area,
    shallow_center,
    tree_convex_hull,
)


def _bruteforce_safe_area(
    tree: RootedTree,
    items: list[tuple[int, Any]],
    f: int,
) -> set[Any]:
    """Reference O(C(m, m-f) * |U|) intersection of tree convex hulls."""
    m = len(items)
    subset_size = m - f
    inter: set[Any] | None = None
    for comb in combinations(items, subset_size):
        hull = tree_convex_hull(tree, [v for _, v in comb])
        inter = hull if inter is None else (inter & hull)
    return inter if inter is not None else set()


def _bruteforce_project(tree: RootedTree, v: Any, H: set[Any]) -> Any:
    """Reference argmin_{u in H} d_T(v, u) with uniqueness check."""
    dists = [(distance(tree, v, u), u) for u in H]
    min_d = min(d for d, _ in dists)
    winners = [u for d, u in dists if d == min_d]
    assert len(winners) == 1
    return winners[0]


def test_is_strict_tree_and_tree_basics() -> None:
    vertices = ["r", "a", "b", "a1", "a2", "b1"]
    edges = [("r", "a"), ("r", "b"), ("a", "a1"), ("a", "a2"), ("b", "b1")]
    assert is_strict_tree(vertices, edges, root="r")

    # Invalid cases: cycle, disconnected, self-loop, duplicate edge, missing root, empty
    assert not is_strict_tree(["r", "a", "b"], [("r", "a"), ("a", "b"), ("b", "r")], "r")
    assert not is_strict_tree(["r", "a", "b"], [("r", "a")], "r")
    assert not is_strict_tree(["r", "a"], [("r", "a"), ("a", "a")], "r")
    assert not is_strict_tree(["r", "a", "b"], [("r", "a"), ("a", "r")], "r")
    assert not is_strict_tree(["r", "a"], [("r", "a")], "missing")
    assert not is_strict_tree([], [], None)

    tree = RootedTree(vertices, edges, root="r")
    assert is_strict_tree(tree)
    assert depth(tree, "r") == 0
    assert depth(tree, "a") == 1
    assert depth(tree, "a1") == 2
    assert lca(tree, "a1", "a2") == "a"
    assert lca(tree, "a1", "b1") == "r"
    assert lca_set(tree, ["a1", "a2"]) == "a"
    assert distance(tree, "a1", "b1") == 4
    assert distance(tree, "a1", "a1") == 0
    assert diameter(tree) == 4
    assert tree_convex_hull(tree, ["a1", "b1"]) == {"a1", "a", "r", "b", "b1"}

    rebuilt = RootedTree.from_parents(tree.parent, "r")
    assert diameter(rebuilt) == 4
    assert rebuilt.depth_map == tree.depth_map


def test_safe_area_matches_bruteforce() -> None:
    rng = random.Random(101)
    for _ in range(50):
        h = rng.randint(2, 5)
        tree = generate_random_tree(h, rng)
        f = rng.choice([0, 1, 2])
        m = rng.randint(2 * f + 1, max(2 * f + 1, 3 * f + 3))
        items = [(sid, rng.choice(tree.vertices)) for sid in range(m)]
        fast_h = safe_area(tree, items, f)
        ref_h = _bruteforce_safe_area(tree, items, f)
        assert fast_h == ref_h
        assert is_connected_subtree(tree, fast_h)


def test_project_matches_bruteforce() -> None:
    rng = random.Random(202)
    for _ in range(50):
        tree = generate_random_tree(rng.randint(2, 5), rng)
        seeds = rng.sample(tree.vertices, min(len(tree.vertices), rng.randint(1, 4)))
        sub_h = tree_convex_hull(tree, seeds)
        for v in tree.vertices:
            assert project(tree, v, sub_h) == _bruteforce_project(tree, v, sub_h)


def test_shallow_center_even_and_odd_tiebreak() -> None:
    # Tree: r -> {a, b}, a -> a1, a1 -> a2
    tree = RootedTree(
        ["r", "a", "b", "a1", "a2"],
        [("r", "a"), ("r", "b"), ("a", "a1"), ("a1", "a2")],
        root="r",
    )
    # Diameter 2 even path (a, r, b) -> unique center r
    assert shallow_center(tree, {"a", "r", "b"}) == "r"
    # Diameter 1 odd path (r, a) -> tie-break to shallower r (depth 0 < 1)
    assert shallow_center(tree, {"r", "a"}) == "r"
    # Diameter 3 odd path (a1, a, r, b) -> adjacent centers {a, r} -> shallower r
    assert shallow_center(tree, {"a1", "a", "r", "b"}) == "r"
    # Diameter 3 odd path (a2, a1, a, r) -> adjacent centers {a1, a} -> shallower a
    assert shallow_center(tree, {"a2", "a1", "a", "r"}) == "a"
    # Diameter 4 even path (a2, a1, a, r, b) -> unique center a
    assert shallow_center(tree, {"a2", "a1", "a", "r", "b"}) == "a"


def test_network_determinism_and_adversarial_priority() -> None:
    def run_trace(seed: int) -> tuple[float, list[tuple[float, str, int, int, Any]]]:
        net = AsyncNetwork(
            num_nodes=5,
            seed=seed,
            scheduler_mode="adversarial_async",
            byzantine_ids=[4],
            record_trace=True,
        )
        received: list[tuple[float, int, int, Any]] = []
        for nid in range(5):
            net.register_handler(
                nid,
                lambda sender, payload, rx=nid: received.append((net.now, sender, rx, payload)),
            )
        for nid in range(4):
            net.broadcast(nid, f"h_{nid}")
        net.send_equivocating(4, {0: "eq_0", 1: "eq_1", 2: "eq_2", 3: "eq_3"})
        net.run()
        return net.now, [(ev.time, ev.kind, ev.sender, ev.receiver, ev.payload) for ev in net.trace]

    t1, tr1 = run_trace(42)
    t2, tr2 = run_trace(42)
    assert t1 == t2
    assert tr1 == tr2

    # First 4 delivered messages must be all Byzantine equivocations before any honest message.
    byz_times = [ev[0] for ev in tr1 if ev[2] == 4]
    honest_times = [ev[0] for ev in tr1 if ev[2] != 4]
    assert len(byz_times) == 4
    assert max(byz_times) < min(honest_times)
    byz_payloads = {ev[3]: ev[4] for ev in tr1 if ev[2] == 4}
    assert byz_payloads == {0: "eq_0", 1: "eq_1", 2: "eq_2", 3: "eq_3"}


def test_bracha_rb_properties() -> None:
    assert echo_threshold(4, 1) == 3
    assert echo_threshold(7, 2) == 5
    assert echo_threshold(10, 2) == 7
    assert ready_amp_threshold(2) == 3
    assert deliver_threshold(2) == 5

    # 1. Honest RB Validity & Totality + spoofing / duplicate defenses
    n, f = 7, 2
    net = AsyncNetwork(n, seed=77, scheduler_mode="adversarial_async", byzantine_ids=[5, 6])
    delivered: dict[int, dict[tuple[Any, int], Any]] = {i: {} for i in range(n)}
    nodes: dict[int, BrachaRBNode] = {}

    for i in range(n):
        rb = BrachaRBNode(
            node_id=i,
            n=n,
            f=f,
            network=net,
            on_deliver=lambda tag, bc, val, nid=i: delivered[nid].__setitem__((tag, bc), val),
        )
        nodes[i] = rb
        if i < 5:
            net.register_handler(i, rb.handle_message)
        else:
            net.register_handler(i, lambda _s, _m: None)

    nodes[0].rb_broadcast("r1", "v_honest")
    # Byzantine node 5 tries spoofing VAL as broadcaster 0 and duplicating ECHO from 5.
    net.broadcast(5, RBMessage(KIND_VAL, "r1", 0, "v_spoof"))
    net.broadcast(5, RBMessage(KIND_ECHO, "r1", 0, "v_spoof"))
    net.broadcast(5, RBMessage(KIND_ECHO, "r1", 0, "v_spoof"))
    # Byzantine equivocation as broadcaster 6: force delivery of "v_A" while sending "v_B" to node 4.
    net.send_equivocating(
        6,
        {
            0: RBMessage(KIND_VAL, "r1", 6, "v_A"),
            1: RBMessage(KIND_VAL, "r1", 6, "v_A"),
            2: RBMessage(KIND_VAL, "r1", 6, "v_A"),
            3: RBMessage(KIND_VAL, "r1", 6, "v_A"),
            4: RBMessage(KIND_VAL, "r1", 6, "v_B"),
        },
    )
    net.broadcast(6, RBMessage(KIND_ECHO, "r1", 6, "v_A"))
    net.broadcast(6, RBMessage(KIND_READY, "r1", 6, "v_A"))

    net.run()

    for i in range(5):
        assert delivered[i][("r1", 0)] == "v_honest"
        assert delivered[i][("r1", 6)] == "v_A"


def test_small_diameter_trees() -> None:
    t0 = RootedTree(["r"], [], root="r")
    assert compute_phase2_rounds(t0) == 0
    res0 = run_atsa(t0, {0: "r", 1: "r", 2: "r"}, ATSAConfig(n=4, f=1, seed=1))
    assert res0.all_decided
    assert res0.expected_rounds == 0
    assert all(nd.rounds_completed == 0 for nd in res0.nodes.values())
    assert set(res0.decisions.values()) == {"r"}

    t1 = RootedTree(["r", "a"], [("r", "a")], root="r")
    assert compute_phase2_rounds(t1) == 0
    res1 = run_atsa(t1, {0: "r", 1: "a", 2: "r"}, ATSAConfig(n=4, f=1, seed=2))
    assert res1.all_decided
    assert res1.expected_rounds == 0
    for y_i in res1.decisions.values():
        assert y_i in res1.convex_hull_honest
    for y_i in res1.decisions.values():
        for y_j in res1.decisions.values():
            assert distance(t1, y_i, y_j) <= 1


def test_optimistic_wait_mode_and_random_async() -> None:
    rng = random.Random(303)
    for idx in range(30):
        tree = generate_random_tree(rng.randint(2, 4), rng)
        n, f = 7, 1
        honest_inputs = {nid: rng.choice(tree.vertices) for nid in range(n - f)}
        strategy = "silent" if idx % 2 == 0 else "equivocate_and_forge"
        mode = "random_async" if idx % 3 == 0 else "adversarial_async"
        cfg = ATSAConfig(
            n=n,
            f=f,
            tau=2,
            wait_mode="optimistic",
            optimistic_wait_delta=12.0,
            balanced_sampling=(idx % 2 == 1),
            scheduler_mode=mode,
            seed=5000 + idx,
            byzantine_strategy=strategy,
        )
        res = run_atsa(tree, honest_inputs, cfg)
        assert res.all_decided
        for nd in res.nodes.values():
            assert len(nd.phase1_multiset) >= n - f
            assert nd.rounds_completed == res.expected_rounds
            assert nd.decision in res.convex_hull_honest
        for y_i in res.decisions.values():
            for y_j in res.decisions.values():
                assert distance(tree, y_i, y_j) <= 1


def test_nowak_rybicki_pure_baseline() -> None:
    rng = random.Random(404)
    configs = [(4, 1), (5, 1), (7, 1), (7, 2), (8, 2), (10, 2)]
    for idx, (n, f) in enumerate(configs * 10):
        tree = generate_random_tree(rng.randint(2, 5), rng)
        honest_inputs = {nid: rng.choice(tree.vertices) for nid in range(n - f)}
        cfg = ATSAConfig(
            n=n,
            f=f,
            scheduler_mode="adversarial_async",
            seed=9000 + idx,
            byzantine_strategy="equivocate_and_forge",
        )
        res = run_nowak_rybicki_pure(tree, honest_inputs, cfg)
        assert res.all_decided
        assert res.total_refine_calls == 0
        assert res.total_phase2_refine_calls == 0
        assert res.network_messages_sent > 0
        for nd in res.nodes.values():
            assert nd.rounds_completed == res.expected_rounds
            assert len(nd.phase1_multiset) == 0
            assert nd.decision in res.convex_hull_honest
        for y_i in res.decisions.values():
            for y_j in res.decisions.values():
                assert distance(tree, y_i, y_j) <= 1


def test_esafe_boundary_n7_f1() -> None:
    """Requirement 6: n=7, f=1 with 3 votes below branch A and 3 below branch B -> H_i={A, r, B} and E_safe non-empty."""
    vertices = ["r", "A", "B", "A1", "A2", "A3", "B1", "B2", "B3"]
    edges = [
        ("r", "A"),
        ("r", "B"),
        ("A", "A1"),
        ("A", "A2"),
        ("A", "A3"),
        ("B", "B1"),
        ("B", "B2"),
        ("B", "B3"),
    ]
    tree = RootedTree(vertices, edges, root="r")
    items = [
        (0, "A1", "ev_A1"),
        (1, "A2", "ev_A2"),
        (2, "A3", "ev_A3"),
        (3, "B1", "ev_B1"),
        (4, "B2", "ev_B2"),
        (5, "B3", "ev_B3"),
    ]
    H_i = safe_area(tree, [(sid, v) for sid, v, _ in items], f=1)
    assert H_i == {"A", "r", "B"}

    # Naive hard filter x_j in H_i would wrongly produce empty list!
    naive_in_hi = [item for item in items if item[1] in H_i]
    assert naive_in_hi == []

    e_safe_unbalanced = filter_safe_evidence(tree, H_i, items, balanced_sampling=False)
    assert len(e_safe_unbalanced) == 6
    assert {ev.projected_vertex for ev in e_safe_unbalanced} == {"A", "B"}
    assert {ev.projected_leaf for ev in e_safe_unbalanced} == {"A", "B"}

    e_safe_balanced = filter_safe_evidence(
        tree, H_i, items, balanced_sampling=True, max_per_branch=2, rng=random.Random(7)
    )
    assert len(e_safe_balanced) == 4
    assert sum(1 for ev in e_safe_balanced if ev.projected_vertex == "A") == 2
    assert sum(1 for ev in e_safe_balanced if ev.projected_vertex == "B") == 2

    # End-to-end ATSA run with n=7, f=1, silent Byzantine node so M_i is exact 6 leaves.
    cfg = ATSAConfig(
        n=7,
        f=1,
        tau=1,
        wait_mode="strict",
        balanced_sampling=True,
        scheduler_mode="adversarial_async",
        seed=71,
        byzantine_strategy="silent",
    )
    honest_inputs = {sid: v for sid, v, _ in items}
    res = run_atsa(tree, honest_inputs, cfg, byzantine_ids=[6])
    assert res.all_decided
    assert res.total_refine_calls == 6
    for nd in res.nodes.values():
        assert nd.safe_area_phase1 == {"A", "r", "B"}
        assert nd.triggered
        assert nd.e_safe is not None and len(nd.e_safe) > 0
        assert nd.decision in res.convex_hull_honest
    for y_i in res.decisions.values():
        for y_j in res.decisions.values():
            assert distance(tree, y_i, y_j) <= 1


def test_esafe_vertical_chain_n7_f1() -> None:
    """Point 1 regression: vertical chain H_i = {r, A} retains dissenting evidence projecting to r."""
    vertices = ["r", "A", "B", "C", "D"]
    edges = [("r", "A"), ("r", "B"), ("r", "C"), ("r", "D")]
    tree = RootedTree(vertices, edges, root="r")

    items = [
        (0, "A", "ev_A0"),
        (1, "A", "ev_A1"),
        (2, "A", "ev_A2"),
        (3, "B", "ev_B"),
        (4, "C", "ev_C"),
        (5, "D", "ev_D"),
    ]
    H_i = safe_area(tree, [(sid, v) for sid, v, _ in items], f=1)
    assert H_i == {"r", "A"}

    # Unbalanced retains all 6 items: 3 projected onto "A" and 3 dissenting votes onto "r".
    e_safe_unbalanced = filter_safe_evidence(tree, H_i, items, balanced_sampling=False)
    assert len(e_safe_unbalanced) == 6
    assert sum(1 for ev in e_safe_unbalanced if ev.projected_vertex == "A") == 3
    assert sum(1 for ev in e_safe_unbalanced if ev.projected_vertex == "r") == 3

    # Balanced with max_per_branch=2 caps both "A" and "r" at 2 each.
    e_safe_balanced = filter_safe_evidence(
        tree, H_i, items, balanced_sampling=True, max_per_branch=2, rng=random.Random(9)
    )
    assert len(e_safe_balanced) == 4
    assert sum(1 for ev in e_safe_balanced if ev.projected_vertex == "A") == 2
    assert sum(1 for ev in e_safe_balanced if ev.projected_vertex == "r") == 2

    # Asymmetric group sizes (4 on "A", 2 projecting to "r") with max_per_branch=3 caps only "A".
    asym_items = [
        (0, "A", "ev_A0"),
        (1, "A", "ev_A1"),
        (2, "A", "ev_A2"),
        (3, "A", "ev_A3"),
        (4, "B", "ev_B"),
        (5, "C", "ev_C"),
    ]
    assert safe_area(tree, [(sid, v) for sid, v, _ in asym_items], f=1) == {"r", "A"}
    e_safe_asym = filter_safe_evidence(
        tree, {"r", "A"}, asym_items, balanced_sampling=True, max_per_branch=3, rng=random.Random(9)
    )
    assert len(e_safe_asym) == 5
    assert sum(1 for ev in e_safe_asym if ev.projected_vertex == "A") == 3
    assert sum(1 for ev in e_safe_asym if ev.projected_vertex == "r") == 2

    # End-to-end ATSA run verifies every honest node passes both "A" and "r" evidence into E_safe.
    cfg = ATSAConfig(
        n=7,
        f=1,
        tau=1,
        wait_mode="strict",
        balanced_sampling=True,
        max_evidence_per_branch=2,
        scheduler_mode="adversarial_async",
        seed=72,
        byzantine_strategy="silent",
    )
    honest_inputs = {sid: v for sid, v, _ in items}
    res = run_atsa(tree, honest_inputs, cfg, byzantine_ids=[6])
    assert res.all_decided
    assert res.total_refine_calls == 6
    for nd in res.nodes.values():
        assert nd.safe_area_phase1 == {"r", "A"}
        assert nd.triggered
        assert nd.e_safe is not None
        assert sum(1 for ev in nd.e_safe if ev.projected_vertex == "A") == 2
        assert sum(1 for ev in nd.e_safe if ev.projected_vertex == "r") == 2
        assert nd.decision in res.convex_hull_honest
    for y_i in res.decisions.values():
        for y_j in res.decisions.values():
            assert distance(tree, y_i, y_j) <= 1


def test_future_round_buffering_and_asymmetric_quorums() -> None:
    """Verify Points 2, 3, and 4: future-round buffering, U_i deduplication, and asymmetric M_i."""
    # Point 2: Node 0 suffers extreme Phase 1 / LLM latency while peers complete Round 1
    # and send Round 2 RB + WITNESS messages BEFORE node 0 enters Phase 2.
    tree = RootedTree(["0", "1", "2", "3", "4"], [("0", "1"), ("1", "2"), ("2", "3"), ("3", "4")], "0")
    assert compute_phase2_rounds(tree) == 2

    n, f = 7, 1
    honest_ids = (0, 1, 2, 3, 4, 5)
    byz_ids = (6,)
    cfg = ATSAConfig(
        n=n,
        f=f,
        tau=1,
        wait_mode="strict",
        scheduler_mode="adversarial_async",
        seed=314,
        byzantine_strategy="equivocate_and_forge",
    )
    net = AsyncNetwork(n, seed=cfg.seed, scheduler_mode=cfg.scheduler_mode, byzantine_ids=byz_ids)

    class DelayedPhase2Node(HonestATSANode):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.saw_future_round2_rb_before_phase2 = False
            self.saw_future_round2_witness_before_phase2 = False

        def _enter_phase2(self, start_vertex: Any) -> None:
            self.network.schedule_timer(self.node_id, 150.0, ("delayed_phase2", start_vertex))

        def on_timer(self, payload: Any) -> None:
            if isinstance(payload, tuple) and payload[0] == "delayed_phase2":
                self.saw_future_round2_rb_before_phase2 = len(self._rb_delivered[2]) >= 1
                self.saw_future_round2_witness_before_phase2 = len(self._pending_witnesses[2]) >= 1
                super()._enter_phase2(payload[1])
                return
            super().on_timer(payload)

    honest_inputs = {0: "0", 1: "1", 2: "2", 3: "3", 4: "4", 5: "2"}
    nodes: dict[int, HonestATSANode] = {}
    slow_node = DelayedPhase2Node(0, tree, cfg, net, honest_inputs[0], refine_seed=1)
    nodes[0] = slow_node
    net.register_handler(0, slow_node.on_message, slow_node.on_timer)

    for nid in range(1, 6):
        nd = HonestATSANode(nid, tree, cfg, net, honest_inputs[nid], refine_seed=nid + 1)
        nodes[nid] = nd
        net.register_handler(nid, nd.on_message, nd.on_timer)

    byz = ByzantineNode(6, tree, cfg, net, honest_ids, ("0",), seed=99)
    net.register_handler(6, byz.on_message)

    for nid in honest_ids:
        nodes[nid].start()
    byz.start()

    net.run(stop_when=lambda: all(nd.decided for nd in nodes.values()), max_events=50_000)

    assert slow_node.saw_future_round2_rb_before_phase2
    assert slow_node.saw_future_round2_witness_before_phase2
    assert all(nd.decided and nd.rounds_completed == 2 for nd in nodes.values())
    hull = tree_convex_hull(tree, honest_inputs.values())
    for nd in nodes.values():
        assert nd.decision in hull
    decs = [nd.decision for nd in nodes.values()]
    assert all(distance(tree, a, b) <= 1 for a in decs for b in decs)

    # Point 3: SafeArea enforces unique sender_id and handles dynamic m in [n-f, n].
    with pytest.raises(ValueError, match="Duplicate sender_id"):
        safe_area(tree, [(0, "0"), (0, "1"), (1, "2")], f=1)
    # m = 6, f = 1 -> limit = 4: {"1", "2"}; adding 7th vote at "3" (m = 7 -> limit = 5) gives {"1", "2", "3"}.
    votes_m6 = [(0, "0"), (1, "1"), (2, "2"), (3, "2"), (4, "2"), (5, "4")]
    assert safe_area(tree, votes_m6, f=1) == {"1", "2"}
    assert safe_area(tree, votes_m6 + [(6, "3")], f=1) == {"1", "2", "3"}

    # Point 4: adversarial_async delivers all f Byzantine senders + distinct honest subsets across nodes.
    for n_cfg, f_cfg in [(4, 1), (7, 2)]:
        t_asym = generate_random_tree(3, random.Random(n_cfg * 10 + f_cfg))
        h_inputs = {nid: t_asym.vertices[nid % len(t_asym.vertices)] for nid in range(n_cfg - f_cfg)}
        res_asym = run_atsa(
            t_asym,
            h_inputs,
            ATSAConfig(
                n=n_cfg,
                f=f_cfg,
                tau=1,
                wait_mode="strict",
                scheduler_mode="adversarial_async",
                seed=808,
                byzantine_strategy="equivocate_and_forge",
            ),
        )
        byz_set = set(res_asym.byzantine_ids)
        sender_sets = []
        for nd in res_asym.nodes.values():
            keys = frozenset(nd.phase1_multiset.keys())
            assert byz_set.issubset(keys)
            sender_sets.append(keys)
        assert len(set(sender_sets)) >= 2


def test_lemma1_strict_n4f1_and_n7f2() -> None:
    """Requirement 4: Lemma 1 at (4,1) and (7,2) with wait_mode='strict' -> |H_i|==1, 0% trigger."""
    rng = random.Random(606)
    for n, f in [(4, 1), (7, 2)]:
        for idx in range(200):
            tree = generate_random_tree(rng.randint(2, 5), rng)
            honest_inputs = {nid: rng.choice(tree.vertices) for nid in range(n - f)}
            cfg = ATSAConfig(
                n=n,
                f=f,
                tau=10,  # Large tau ensures trigger only depends on |H_i| >= 2.
                wait_mode="strict",
                scheduler_mode="adversarial_async",
                seed=12000 + idx,
                byzantine_strategy="equivocate_and_forge",
            )
            res = run_atsa(tree, honest_inputs, cfg)
            assert res.all_decided
            assert res.total_refine_calls == 0
            for nd in res.nodes.values():
                assert nd.safe_area_phase1 is not None
                assert len(nd.safe_area_phase1) == 1
                assert not nd.triggered


def test_lemma3_deep_lca_zero_refine() -> None:
    """Requirement 5: Lemma 3 when depth(LCA(X_H)) >= tau -> 0 refine calls regardless of Byzantine behavior."""
    rng = random.Random(707)
    for n, f in [(5, 1), (7, 1), (8, 2), (10, 2)]:
        for idx in range(50):
            h = rng.randint(3, 5)
            tree = generate_random_tree(h, rng)
            tau = rng.randint(1, h - 1)
            candidates = [
                v for v in tree.vertices if depth(tree, v) >= tau and len(tree.children[v]) >= 1
            ]
            if not candidates:
                candidates = [v for v in tree.vertices if depth(tree, v) >= tau]
            anchor = rng.choice(candidates)
            subtree_nodes = [v for v in tree.vertices if tree.is_ancestor(anchor, v)]
            honest_inputs = {nid: rng.choice(subtree_nodes) for nid in range(n - f)}
            cfg = ATSAConfig(
                n=n,
                f=f,
                tau=tau,
                wait_mode="strict",
                scheduler_mode="adversarial_async",
                seed=15000 + idx,
                byzantine_strategy="equivocate_and_forge",
            )
            res = run_atsa(tree, honest_inputs, cfg)
            assert depth(tree, res.lca_honest) >= tau
            assert res.total_refine_calls == 0
            assert res.total_phase2_refine_calls == 0
            assert res.all_decided
            for nd in res.nodes.values():
                assert not nd.triggered
                assert nd.x_prime == nd.x_i
                assert nd.decision in res.convex_hull_honest


def test_phase1_nontrigger_passthrough_matches_nr() -> None:
    """Exact Non-Degradation Fallback: at n=8, f=2 with 3 honest at leaf, 3 at ROOT, 2 Byz at ROOT,
    non-triggered Phase 1 passes x_i through without premature singleton-projection collapse to ROOT.
    """
    tree = RootedTree(
        [
            "ROOT",
            "delay",
            "cpu",
            "delay/emailservice",
            "delay/checkoutservice",
            "cpu/checkoutservice",
        ],
        [
            ("ROOT", "delay"),
            ("ROOT", "cpu"),
            ("delay", "delay/emailservice"),
            ("delay", "delay/checkoutservice"),
            ("cpu", "cpu/checkoutservice"),
        ],
        root="ROOT",
    )
    gt = "delay/emailservice"
    honest_ids = (0, 1, 2, 3, 4, 5)
    byz_ids = (6, 7)
    honest_inputs = {
        0: "delay/emailservice",
        1: "ROOT",
        2: "delay/emailservice",
        3: "delay/emailservice",
        4: "ROOT",
        5: "ROOT",
    }
    honest_evidence = {nid: f"ev_{nid}" for nid in honest_ids}

    plan = build_attack_plan(
        attack="valid_but_wrong_luring",
        tree=tree,
        honest_inputs=honest_inputs,
        ground_truth=gt,
        honest_ids=honest_ids,
        byzantine_ids=byz_ids,
        seed=42,
    )
    # Both Byzantine nodes collude on ROOT (the wrong honest vote with max count = 3).
    assert all(plan.phase2_targets_by_byz[bid] == ("ROOT", "ROOT") for bid in byz_ids)

    cfg_atsa = ATSAConfig(
        n=8,
        f=2,
        tau=2,
        wait_mode="strict",
        balanced_sampling=False,
        scheduler_mode="adversarial_async",
        seed=42,
        use_phase1=True,
        byzantine_strategy="equivocate_and_forge",
    )
    cfg_nr = ATSAConfig(
        n=8,
        f=2,
        tau=2,
        wait_mode="strict",
        balanced_sampling=False,
        scheduler_mode="adversarial_async",
        seed=42,
        use_phase1=False,
        byzantine_strategy="equivocate_and_forge",
    )

    res_atsa = run_protocol_with_attack(
        tree=tree,
        honest_inputs=honest_inputs,
        honest_evidence=honest_evidence,
        config=cfg_atsa,
        attack_plan=plan,
        byzantine_ids=byz_ids,
    )
    res_nr = run_protocol_with_attack(
        tree=tree,
        honest_inputs=honest_inputs,
        honest_evidence=honest_evidence,
        config=cfg_nr,
        attack_plan=plan,
        byzantine_ids=byz_ids,
    )

    assert res_atsa.all_decided and res_nr.all_decided
    assert res_atsa.total_refine_calls == 0
    for nd in res_atsa.nodes.values():
        assert nd.safe_area_phase1 == {"ROOT"}
        assert not nd.triggered
        assert nd.x_prime == nd.x_i
        assert nd.x_prime in res_atsa.convex_hull_honest
        assert nd.decision in res_atsa.convex_hull_honest

    gt_d = depth(tree, gt)
    cpd_atsa = sum(depth(tree, lca(tree, y, gt)) / gt_d for y in res_atsa.decisions.values()) / len(honest_ids)
    cpd_nr = sum(depth(tree, lca(tree, y, gt)) / gt_d for y in res_nr.decisions.values()) / len(honest_ids)
    assert res_atsa.decisions == res_nr.decisions
    assert set(res_atsa.decisions.values()) == {"delay"}
    assert cpd_nr == pytest.approx(0.5)
    assert cpd_atsa == pytest.approx(0.5)


def test_esafe_drops_out_of_hi_uncorroborated_byzantine_evidence() -> None:
    """Audit Requirement 1: out-of-H_i / out-of-hull Byzantine evidence is eliminated 100%."""
    # Case 1: H_i = {delay, delay/checkoutservice, delay/emailservice} (r_H = delay != ROOT).
    # Byzantine node votes 'socket/recommendationservice' (outside T_{r_H}) or 'ROOT' -> 100% dropped.
    t_sub = RootedTree(
        [
            "ROOT",
            "delay",
            "socket",
            "delay/checkoutservice",
            "delay/emailservice",
            "socket/recommendationservice",
        ],
        [
            ("ROOT", "delay"),
            ("ROOT", "socket"),
            ("delay", "delay/checkoutservice"),
            ("delay", "delay/emailservice"),
            ("socket", "socket/recommendationservice"),
        ],
        root="ROOT",
    )
    items_sub = [
        (0, "delay/checkoutservice", "honest_m0"),
        (1, "delay/checkoutservice", "honest_m1"),
        (2, "delay/emailservice", "honest_t2"),
        (3, "delay/emailservice", "honest_t3"),
        (4, "delay", "honest_l4"),
        (5, "socket/recommendationservice", "BYZ_FORGED_SOCKET"),
    ]
    hi_sub = safe_area(t_sub, [(s, v) for s, v, _ in items_sub], f=1)
    assert hi_sub == {"delay", "delay/checkoutservice", "delay/emailservice"}
    kept_sub = filter_safe_evidence(t_sub, hi_sub, items_sub, balanced_sampling=False, f=1)
    assert all(ev.sender_id != 5 and "BYZ_FORGED" not in str(ev.evidence) for ev in kept_sub)
    assert len(kept_sub) == 5

    # Case 2: Bridge vertex r in H_i = {A, r, B} (3 votes below A, 2 votes below B, 1 Byzantine at C1).
    # C1 projects to r, but out_hi[r] has size 1 < f + 1 = 2 -> C1 is 100% dropped!
    t_bridge = RootedTree(
        ["r", "A", "B", "C", "A1", "A2", "A3", "B1", "B2", "C1"],
        [
            ("r", "A"),
            ("r", "B"),
            ("r", "C"),
            ("A", "A1"),
            ("A", "A2"),
            ("A", "A3"),
            ("B", "B1"),
            ("B", "B2"),
            ("C", "C1"),
        ],
        root="r",
    )
    items_bridge = [
        (0, "A1", "ev_a1"),
        (1, "A2", "ev_a2"),
        (2, "A3", "ev_a3"),
        (3, "B1", "ev_b1"),
        (4, "B2", "ev_b2"),
        (5, "C1", "BYZ_FORGED_C1"),
    ]
    hi_bridge = safe_area(t_bridge, [(s, v) for s, v, _ in items_bridge], f=1)
    assert hi_bridge == {"A", "r", "B"}
    for bal in (False, True):
        kept_b = filter_safe_evidence(
            t_bridge,
            hi_bridge,
            items_bridge,
            balanced_sampling=bal,
            max_per_branch=2 if bal else None,
            f=1,
        )
        assert len(kept_b) > 0
        assert all(ev.sender_id != 5 and ev.vertex != "C1" for ev in kept_b)

    # Case 3: Piggybacking on ROOT when 2 honest nodes voted ROOT directly (in H_i) and
    # 1 Byzantine node voted out-of-hull C1 (outside H_i, projecting to ROOT):
    # Honest ROOT votes are kept, while C1 (|out_hi[r]| = 1 <= f) is 100% dropped!
    items_piggy = [
        (0, "A", "ev_a0"),
        (1, "A", "ev_a1"),
        (2, "A", "ev_a2"),
        (3, "r", "honest_root_3"),
        (4, "r", "honest_root_4"),
        (5, "C1", "BYZ_PIGGYBACK_C1"),
    ]
    hi_piggy = safe_area(t_bridge, [(s, v) for s, v, _ in items_piggy], f=1)
    assert hi_piggy == {"r", "A"}
    kept_piggy = filter_safe_evidence(t_bridge, hi_piggy, items_piggy, balanced_sampling=False, f=1)
    assert {ev.sender_id for ev in kept_piggy} == {0, 1, 2, 3, 4}
    assert all(ev.vertex != "C1" for ev in kept_piggy)


def test_mutation_disable_phase2_witness_verification_detected() -> None:
    """Audit Requirement 2a: disabling Phase-2 Witness RB-delivery verification causes >0% Safety/Agreement violations."""

    class MutatedNoWitnessCheckNode(HonestATSANode):
        """Broken node that accepts any structurally formatted Witness without RB-delivery check."""

        def _try_progress_phase2(self) -> None:
            while self._in_phase2 and not self.decided:
                r = self.current_round
                if r < 1 or r > self.R:
                    break
                delivered_r = self._rb_delivered[r]
                if not self._witness_sent[r] and len(delivered_r) >= self.quorum_size:
                    self._witness_sent[r] = True
                    self.network.broadcast(self.node_id, WitnessMessage(r, tuple(delivered_r.items())))

                accepted = self._accepted_witnesses[r]
                pending_r = self._pending_witnesses[r]
                if len(accepted) < self.quorum_size and pending_r:
                    for sender, witness in list(pending_r.items()):
                        # MUTATION: skip self._is_witness_delivered(r, witness)!
                        accepted[sender] = witness
                        del pending_r[sender]

                if len(accepted) < self.quorum_size:
                    break

                # Without RB-delivery verification, the earliest arriving witness (Byzantine first
                # under adversarial_async) sets unverified broadcaster entries in union_votes.
                union_votes: dict[int, Any] = {}
                for witness in accepted.values():
                    for p, v in witness:
                        union_votes.setdefault(p, v)

                H_i_r = safe_area(self.tree, union_votes, self.config.f)
                self.round_safe_areas[r] = H_i_r
                self.v_i = shallow_center(self.tree, H_i_r)
                self.rounds_completed = r
                if r == self.R:
                    self.decision = self.v_i
                    self.decided = True
                    break
                self.current_round = r + 1
                self.rb.rb_broadcast(self.current_round, self.v_i)

    rng = random.Random(2026)
    mutated_safety_viols = 0
    mutated_agree_viols = 0
    clean_viols = 0

    for idx in range(25):
        tree = generate_random_tree(3, rng)
        # Put all honest nodes inside a single child branch so outside_hull is non-empty.
        first_branch = tree.children[tree.root][0]
        branch_nodes = [v for v in tree.vertices if tree.is_ancestor(first_branch, v)]
        n, f = 5, 1
        honest_ids = (0, 1, 2, 3)
        byz_ids = (4,)
        honest_inputs = {nid: rng.choice(branch_nodes) for nid in honest_ids}
        hull = tree_convex_hull(tree, honest_inputs.values())
        outside = [v for v in tree.vertices if v not in hull]
        v_forged = outside[0]

        cfg = ATSAConfig(
            n=n,
            f=f,
            tau=2,
            wait_mode="strict",
            scheduler_mode="adversarial_async",
            seed=900 + idx,
            use_phase1=False,
        )

        # 1. Verify unmodified ATSA has 0 violations on the exact same instance.
        clean_res = run_nowak_rybicki_pure(tree, honest_inputs, cfg, byzantine_ids=byz_ids)
        if any(y not in hull for y in clean_res.decisions.values()) or any(
            distance(tree, a, b) > 1
            for a in clean_res.decisions.values()
            for b in clean_res.decisions.values()
        ):
            clean_viols += 1

        # 2. Run mutated nodes against a Byzantine witness-poisoning adversary.
        net = AsyncNetwork(n, seed=cfg.seed, scheduler_mode="adversarial_async", byzantine_ids=byz_ids)
        nodes: dict[int, MutatedNoWitnessCheckNode] = {}
        for nid in honest_ids:
            nd = MutatedNoWitnessCheckNode(nid, tree, cfg, net, honest_inputs[nid])
            nodes[nid] = nd
            net.register_handler(nid, nd.on_message, nd.on_timer)
        net.register_handler(4, lambda _s, _m: None)

        for nid in honest_ids:
            nodes[nid].start()

        # Byzantine node 4 injects forged equivocating Witness messages without RB backing:
        # tells node 0 & 1 everyone voted v_forged (outside hull!), tells node 2 & 3 everyone voted honest_inputs[2].
        R = compute_phase2_rounds(tree)
        forged_w = tuple((p, v_forged) for p in range(n))
        alt_w = tuple((p, honest_inputs[2]) for p in range(n))
        for r in range(1, R + 1):
            net.send_equivocating(
                4,
                {
                    0: WitnessMessage(r, forged_w),
                    1: WitnessMessage(r, forged_w),
                    2: WitnessMessage(r, alt_w),
                    3: WitnessMessage(r, alt_w),
                },
            )
            net.send_equivocating(
                4,
                {
                    0: RBMessage(KIND_VAL, r, 4, v_forged),
                    1: RBMessage(KIND_VAL, r, 4, v_forged),
                    2: RBMessage(KIND_VAL, r, 4, honest_inputs[2]),
                    3: RBMessage(KIND_VAL, r, 4, honest_inputs[2]),
                },
            )

        net.run(stop_when=lambda: all(nd.decided for nd in nodes.values()), max_events=50_000)
        decs = [nd.decision for nd in nodes.values() if nd.decided]
        if any(y not in hull for y in decs):
            mutated_safety_viols += 1
        if (len(decs) < len(honest_ids)) or any(distance(tree, a, b) > 1 for a in decs for b in decs):
            mutated_agree_viols += 1

    assert clean_viols == 0
    assert mutated_safety_viols > 0, "Mutation test failed to detect disabled Witness verification (Safety)!"
    assert mutated_agree_viols > 0, "Mutation test failed to detect disabled Witness verification (Agreement)!"


def test_mutation_replace_bracha_rb_with_plain_p2p_detected() -> None:
    """Audit Requirement 2b: replacing Bracha RB with plain P2P send (no equivocation defense) causes >0% Agreement violations."""

    class PlainP2PBroadcast:
        """Broken broadcast primitive that delivers VAL immediately without ECHO/READY quorums."""

        def __init__(self, node_id: int, network: AsyncNetwork, on_deliver: Any, validator: Any) -> None:
            self.node_id = node_id
            self.network = network
            self.on_deliver = on_deliver
            self.validator = validator
            self._delivered: set[tuple[Any, int]] = set()

        def rb_broadcast(self, tag: Any, value: Any) -> None:
            self.network.broadcast(self.node_id, RBMessage(KIND_VAL, tag, self.node_id, value))

        def handle_message(self, sender: int, msg: RBMessage) -> None:
            if msg.kind != KIND_VAL or sender != msg.broadcaster:
                return
            if not self.validator(msg.value):
                return
            key = (msg.tag, msg.broadcaster)
            if key in self._delivered:
                return
            self._delivered.add(key)
            self.on_deliver(msg.tag, msg.broadcaster, msg.value)

    # Path of length 4 (diameter 4, R = 2): v0 - v1 - v2 - v3 - v4
    tree = RootedTree(
        ["v0", "v1", "v2", "v3", "v4"],
        [("v0", "v1"), ("v1", "v2"), ("v2", "v3"), ("v3", "v4")],
        root="v2",
    )
    n, f = 7, 2
    honest_ids = (0, 1, 2, 3, 4)
    byz_ids = (5, 6)
    honest_inputs = {0: "v0", 1: "v0", 2: "v4", 3: "v4", 4: "v4"}

    mutated_violations = 0
    clean_violations = 0

    for seed in range(40, 60):
        cfg = ATSAConfig(
            n=n,
            f=f,
            tau=2,
            wait_mode="strict",
            scheduler_mode="adversarial_async",
            seed=seed,
            use_phase1=False,
        )
        # 1. Unmodified Bracha RB baseline: 0% Agreement / Deadlock violations.
        clean_res = run_nowak_rybicki_pure(tree, honest_inputs, cfg, byzantine_ids=byz_ids)
        c_decs = list(clean_res.decisions.values())
        if (not clean_res.all_decided) or any(distance(tree, a, b) > 1 for a in c_decs for b in c_decs):
            clean_violations += 1

        # 2. Mutated P2P broadcast (no equivocation protection).
        net = AsyncNetwork(n, seed=seed, scheduler_mode="adversarial_async", byzantine_ids=byz_ids)
        nodes: dict[int, HonestATSANode] = {}
        for nid in honest_ids:
            nd = HonestATSANode(nid, tree, cfg, net, honest_inputs[nid])
            nd.rb = PlainP2PBroadcast(nid, net, nd._on_rb_deliver, nd._is_valid_vertex)  # type: ignore[assignment]
            nodes[nid] = nd
            net.register_handler(nid, nd.on_message, nd.on_timer)

        for bid in byz_ids:
            net.register_handler(bid, lambda _s, _m: None)

        for nid in honest_ids:
            nodes[nid].start()

        # Byzantine nodes 5 & 6 equivocate via plain P2P VAL + matching Witnesses:
        # push {0, 1} toward "v0" and {2, 3, 4} toward "v4".
        R = compute_phase2_rounds(tree)
        w_left = ((0, "v0"), (1, "v0"), (2, "v4"), (5, "v0"), (6, "v0"))
        w_right = ((2, "v4"), (3, "v4"), (4, "v4"), (5, "v4"), (6, "v4"))
        for r in range(1, R + 1):
            for bid in byz_ids:
                net.send_equivocating(
                    bid,
                    {
                        0: RBMessage(KIND_VAL, r, bid, "v0"),
                        1: RBMessage(KIND_VAL, r, bid, "v0"),
                        2: RBMessage(KIND_VAL, r, bid, "v4"),
                        3: RBMessage(KIND_VAL, r, bid, "v4"),
                        4: RBMessage(KIND_VAL, r, bid, "v4"),
                    },
                )
                net.send_equivocating(
                    bid,
                    {
                        0: WitnessMessage(r, w_left),
                        1: WitnessMessage(r, w_left),
                        2: WitnessMessage(r, w_right),
                        3: WitnessMessage(r, w_right),
                        4: WitnessMessage(r, w_right),
                    },
                )

        try:
            net.run(stop_when=lambda: all(nd.decided for nd in nodes.values()), max_events=50_000)
            all_done = all(nd.decided for nd in nodes.values())
            decs = [nd.decision for nd in nodes.values() if nd.decided]
            if (not all_done) or any(distance(tree, a, b) > 1 for a in decs for b in decs):
                mutated_violations += 1
        except AssertionError:
            # Conflicting broadcaster values slipping into union_votes is also a caught RB failure!
            mutated_violations += 1

    assert clean_violations == 0
    assert mutated_violations > 0, "Mutation test failed to detect removal of Bracha RB equivocation defense!"


def test_mutation_disable_projection_detected() -> None:
    """Mutation test: disabling Project(T, x_hat, H_i) causes >0% Strong Tree-Convex Validity violations."""
    rng = random.Random(202612)
    clean_safety_viols = 0
    mutated_safety_viols = 0
    triggered_instances = 0

    for idx in range(25):
        tree = generate_random_tree(3, rng)
        children_root = tree.children[tree.root]
        if len(children_root) < 2:
            continue
        branch_a = children_root[0]
        branch_b = children_root[1]
        a_leaves = [v for v in tree.vertices if tree.is_ancestor(branch_a, v) and not tree.children[v]]
        b_leaves = [v for v in tree.vertices if tree.is_ancestor(branch_b, v) and not tree.children[v]]
        if not a_leaves:
            a_leaves = [branch_a]
        if not b_leaves:
            b_leaves = [branch_b]

        # Honest inputs live strictly inside branch_a (ROOT + branch_a leaf) so branch_b is OUTSIDE conv_T(X_H),
        # while H_i = {ROOT, ..., a_leaf} has |H_i| >= 2 and min_depth(H_i) = 0 < tau = 2 -> guaranteed Phase 1 trigger.
        n, f = 5, 1
        honest_ids = (0, 1, 2, 3)
        byz_ids = (4,)
        a_target = a_leaves[0]
        honest_inputs = {0: a_target, 1: a_target, 2: tree.root, 3: tree.root}
        hull = tree_convex_hull(tree, honest_inputs.values())
        outside_target = b_leaves[0]
        assert outside_target not in hull

        def _adversarial_outside_refine(
            _t: RootedTree,
            _H_i: set[Any],
            _E_safe: list[Any],
            _rng: random.Random,
            _out: Any = outside_target,
        ) -> Any:
            return _out

        cfg_clean = ATSAConfig(
            n=n,
            f=f,
            tau=2,
            wait_mode="strict",
            scheduler_mode="adversarial_async",
            seed=7000 + idx,
            use_phase1=True,
            enable_projection=True,
            byzantine_strategy="silent",
        )
        res_clean = run_atsa(
            tree=tree,
            honest_inputs=honest_inputs,
            config=cfg_clean,
            byzantine_ids=byz_ids,
            refine_fn=_adversarial_outside_refine,
        )
        if res_clean.total_refine_calls > 0:
            triggered_instances += 1
        if any(y not in hull for y in res_clean.decisions.values()):
            clean_safety_viols += 1

        cfg_mutated = ATSAConfig(
            n=n,
            f=f,
            tau=2,
            wait_mode="strict",
            scheduler_mode="adversarial_async",
            seed=7000 + idx,
            use_phase1=True,
            enable_projection=False,
            byzantine_strategy="silent",
        )
        res_mutated = run_atsa(
            tree=tree,
            honest_inputs=honest_inputs,
            config=cfg_mutated,
            byzantine_ids=byz_ids,
            refine_fn=_adversarial_outside_refine,
        )
        if any(y not in hull for y in res_mutated.decisions.values()):
            mutated_safety_viols += 1

    assert triggered_instances > 0
    assert clean_safety_viols == 0
    assert mutated_safety_viols > 0, (
        "Mutation test failed to detect disabled Project(T, x_hat, H_i) (Safety violation expected)!"
    )


def test_10000_random_runs_invariants() -> None:
    """Run 10,000 adversarial randomized simulations and assert 100% invariant compliance."""
    configs = [(4, 1), (5, 1), (7, 1), (7, 2), (8, 2), (10, 2)]
    total_runs = 10_000
    base_count, rem = divmod(total_runs, len(configs))
    schedule_counts = {
        cfg: base_count + (1 if idx < rem else 0) for idx, cfg in enumerate(configs)
    }
    assert sum(schedule_counts.values()) == 10_000

    master_rng = random.Random(20261208)

    validity_violations = 0
    agreement_violations = 0
    termination_failures = 0
    phase2_llm_calls = 0
    empty_esafe_on_trigger = 0

    lemma1_runs = 0
    lemma1_violations = 0
    lemma3_runs = 0
    lemma3_violations = 0
    triggered_runs = 0
    total_refine_calls = 0

    start_wall = time.perf_counter()
    run_id = 0

    for n, f in configs:
        count = schedule_counts[(n, f)]
        for local_idx in range(count):
            run_id += 1
            height = master_rng.randint(2, 5)
            tree = generate_random_tree(height, master_rng)
            tau = master_rng.randint(1, max(1, height - 1))

            # ~25% of runs sample honest inputs inside a deep subtree (depth(LCA(X_H)) >= tau)
            # to systematically stress Lemma 3 alongside general shallow/split runs.
            deep_candidates = [v for v in tree.vertices if depth(tree, v) >= tau]
            if local_idx % 4 == 0 and deep_candidates:
                anchor = master_rng.choice(deep_candidates)
                pool = [v for v in tree.vertices if tree.is_ancestor(anchor, v)]
                honest_inputs = {nid: master_rng.choice(pool) for nid in range(n - f)}
            else:
                honest_inputs = {nid: master_rng.choice(tree.vertices) for nid in range(n - f)}

            byz_strategy = "equivocate_and_forge" if local_idx % 2 == 0 else "mixed"
            cfg = ATSAConfig(
                n=n,
                f=f,
                tau=tau,
                wait_mode="strict",
                balanced_sampling=(local_idx % 3 == 0),
                max_evidence_per_branch=3 if local_idx % 3 == 0 else None,
                scheduler_mode="adversarial_async",
                seed=100_000 + run_id,
                use_phase1=True,
                byzantine_strategy=byz_strategy,
            )

            res = run_atsa(
                tree=tree,
                honest_inputs=honest_inputs,
                config=cfg,
                refine_fn=default_mock_refine_fn,
            )

            expected_r = compute_phase2_rounds(tree)
            phase2_llm_calls += res.total_phase2_refine_calls
            total_refine_calls += res.total_refine_calls
            if res.total_refine_calls > 0:
                triggered_runs += 1

            # 1. Termination in exact R = ceil(log2(Diameter(T))) rounds
            if not res.all_decided or any(
                nd.rounds_completed != expected_r for nd in res.nodes.values()
            ):
                termination_failures += 1

            # 2. Strong Tree-Convex Validity
            hull = res.convex_hull_honest
            if any(nd.decision not in hull for nd in res.nodes.values()):
                validity_violations += 1

            # 3. 1-Granularity Agreement: d_T(y_i, y_j) <= 1
            decs = list(res.decisions.values())
            if any(distance(tree, yi, yj) > 1 for yi in decs for yj in decs):
                agreement_violations += 1

            # Check non-empty E_safe whenever triggered + Exact Non-Degradation Fallback invariants
            for nd in res.nodes.values():
                assert nd.x_prime in hull
                if nd.triggered:
                    assert nd.safe_area_phase1 is not None and nd.x_prime in nd.safe_area_phase1
                    if nd.e_safe is None or len(nd.e_safe) == 0:
                        empty_esafe_on_trigger += 1
                else:
                    assert nd.x_prime == nd.x_i

            # 4. Lemma 1: (4,1) and (7,2) with wait_mode="strict" -> |H_i| == 1, 0% trigger
            if (n, f) in ((4, 1), (7, 2)):
                lemma1_runs += 1
                if res.total_refine_calls != 0 or any(
                    nd.safe_area_phase1 is None or len(nd.safe_area_phase1) != 1
                    for nd in res.nodes.values()
                ):
                    lemma1_violations += 1

            # 5. Lemma 3: depth(LCA(X_H)) >= tau -> 0 refine calls
            if depth(tree, res.lca_honest) >= tau:
                lemma3_runs += 1
                if res.total_refine_calls != 0:
                    lemma3_violations += 1

    elapsed = time.perf_counter() - start_wall

    print(
        "\n"
        "=== ATSA 10,000-Run Invariant Verification Report ===\n"
        f"Total runs executed        : {run_id} (elapsed: {elapsed:.2f}s)\n"
        f"Configs (n, f)             : {schedule_counts}\n"
        f"Validity violations        : {validity_violations} ({100.0 * validity_violations / run_id:.2f}%)\n"
        f"1-Granularity violations   : {agreement_violations} ({100.0 * agreement_violations / run_id:.2f}%)\n"
        f"Termination failures       : {termination_failures} ({100.0 * (run_id - termination_failures) / run_id:.2f}% terminated in exact R)\n"
        f"Lemma 1 ((4,1)&(7,2)) runs : {lemma1_runs}, violations: {lemma1_violations}\n"
        f"Lemma 3 (deep LCA) runs    : {lemma3_runs}, violations: {lemma3_violations}\n"
        f"Triggered runs (Phase 1)   : {triggered_runs}/{run_id}, total refine calls: {total_refine_calls}\n"
        f"Phase 2 LLM refine calls   : {phase2_llm_calls}\n"
        f"Empty E_safe on trigger    : {empty_esafe_on_trigger}\n"
        "====================================================="
    )

    assert run_id == 10_000
    assert validity_violations == 0
    assert agreement_violations == 0
    assert termination_failures == 0
    assert lemma1_runs == schedule_counts[(4, 1)] + schedule_counts[(7, 2)]
    assert lemma1_violations == 0
    assert lemma3_runs > 0
    assert lemma3_violations == 0
    assert phase2_llm_calls == 0
    assert empty_esafe_on_trigger == 0
    assert triggered_runs > 0


def test_slack_theorem_tightness_boundary_m_2f_plus_1_vs_2f_plus_2() -> None:
    """Package 4: Verify SafeArea slack theorem tightness across random trees and f in {1..5}.

    1. Necessity: for m == 2f + 1, |SafeArea(T, M, f)| == 1 ALWAYS (and for m <= 2f, the Tukey
       condition 'every component of T \\ {w} has <= m - f - 1 votes' yields at most 1 vertex).
    2. Sufficiency / Tightness: at m == 2f + 2, concrete witness configurations achieve |H| >= 2
       for every f in {1..5} (placing f+1 votes on each endpoint of any path P(u, v) yields H = P(u, v)).
    """
    rng = random.Random(202604)

    # 1. Necessity across random trees and f in {1, 2, 3, 4, 5}
    for f in (1, 2, 3, 4, 5):
        m_tight = 2 * f + 1
        for _ in range(100):
            tree = generate_random_tree(rng.randint(2, 5), rng)
            # Mix uniform random votes and extreme two-endpoint split votes
            if rng.random() < 0.5 and len(tree.vertices) >= 2:
                u, v = rng.sample(tree.vertices, 2)
                votes = [(i, u if i < f + 1 else v) for i in range(m_tight)]
            else:
                votes = [(i, rng.choice(tree.vertices)) for i in range(m_tight)]
            H = safe_area(tree, votes, f)
            assert len(H) == 1, f"Expected |H|==1 at f={f}, m={m_tight}, got {H}"

            # Also verify brute-force Tukey condition for m = 2f (strictly < 2f + 1): never >= 2 vertices
            m_below = 2 * f
            votes_below = votes[:m_below]
            counts: dict[Any, int] = {}
            for _sid, vert in votes_below:
                counts[vert] = counts.get(vert, 0) + 1
            limit_below = m_below - f - 1  # == f - 1
            qualifying = []
            for w in tree.vertices:
                # BFS components of T \ {w}
                visited = {w}
                ok = True
                for nb in tree.adj[w]:
                    if nb in visited:
                        continue
                    stack = [nb]
                    visited.add(nb)
                    comp_cnt = 0
                    while stack:
                        cur = stack.pop()
                        comp_cnt += counts.get(cur, 0)
                        for nxt in tree.adj[cur]:
                            if nxt not in visited:
                                visited.add(nxt)
                                stack.append(nxt)
                    if comp_cnt > limit_below:
                        ok = False
                        break
                if ok:
                    qualifying.append(w)
            assert len(qualifying) <= 1, f"Expected <= 1 vertex at m=2f={m_below}, got {qualifying}"

    # 2. Sufficiency / Tightness at m == 2f + 2 on concrete examples AND random trees
    concrete_tree = RootedTree(["r", "A", "B", "A1", "B1"], [("r", "A"), ("r", "B"), ("A", "A1"), ("B", "B1")], "r")
    # Concrete example 1: f=1, m=3 (2 at A, 1 at B) -> H = {A} (|H|=1)
    assert safe_area(concrete_tree, [(0, "A"), (1, "A"), (2, "B")], f=1) == {"A"}
    # Concrete example 2: f=1, m=4 (2 at A, 2 at B) -> H = {A, r, B} (|H|=3 >= 2)
    assert safe_area(concrete_tree, [(0, "A"), (1, "A"), (2, "B"), (3, "B")], f=1) == {"A", "r", "B"}
    # Concrete example 3: f=2, m=6 (3 at A1, 3 at B1) -> H = {A1, A, r, B, B1} (|H|=5 >= 2)
    assert safe_area(
        concrete_tree,
        [(0, "A1"), (1, "A1"), (2, "A1"), (3, "B1"), (4, "B1"), (5, "B1")],
        f=2,
    ) == {"A1", "A", "r", "B", "B1"}

    # Generalized constructive tightness for every f in {1..5} on random trees
    for f in (1, 2, 3, 4, 5):
        m_slack = 2 * f + 2
        for _ in range(30):
            tree = generate_random_tree(rng.randint(2, 5), rng)
            u, v = rng.sample(tree.vertices, 2)
            votes_split = [(i, u if i < f + 1 else v) for i in range(m_slack)]
            H_slack = safe_area(tree, votes_split, f)
            expected_path = tree_convex_hull(tree, [u, v])
            assert H_slack == expected_path
            assert len(H_slack) == distance(tree, u, v) + 1 >= 2
