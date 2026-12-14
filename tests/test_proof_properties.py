"""WP2: Deterministic numerical verification of formal proof properties for ATSA."""

from __future__ import annotations

from itertools import combinations
import math
import random
from typing import Any

from src.atsa import (
    ATSAConfig,
    HonestATSANode,
    compute_phase2_rounds,
    filter_safe_evidence,
    run_atsa,
)
from src.tree_ops import (
    RootedTree,
    depth,
    diameter,
    distance,
    lca,
    project,
    safe_area,
    shallow_center,
    tree_convex_hull,
)


def _random_rooted_tree(rng: random.Random, target_height: int) -> RootedTree:
    """Generate a deterministic random rooted tree of exact height ``target_height`` (1..4)."""
    verts: list[str] = ["v0"]
    edges: list[tuple[str, str]] = []
    depths: dict[str, int] = {"v0": 0}
    idx = 1

    # First lay down a spine of exact length `target_height` so height == target_height.
    cur = "v0"
    for d in range(1, target_height + 1):
        nxt = f"v{idx}"
        idx += 1
        verts.append(nxt)
        edges.append((cur, nxt))
        depths[nxt] = d
        cur = nxt

    # Attach random extra vertices at depths 1..target_height.
    extra = rng.randint(4, 14)
    for _ in range(extra):
        eligible_parents = [v for v in verts if depths[v] < target_height]
        p = rng.choice(eligible_parents)
        nxt = f"v{idx}"
        idx += 1
        verts.append(nxt)
        edges.append((p, nxt))
        depths[nxt] = depths[p] + 1

    return RootedTree(vertices=verts, edges=edges, root="v0")


def _grow_random_connected_subtree(
    tree: RootedTree,
    seed_vertex: Any,
    target_size: int,
    rng: random.Random,
) -> set[Any]:
    """Grow a random connected subtree starting from ``seed_vertex`` up to ``target_size``."""
    sub = {seed_vertex}
    frontier = set(tree.adj[seed_vertex])
    while len(sub) < target_size and frontier:
        pick = rng.choice(sorted(frontier))
        sub.add(pick)
        frontier.remove(pick)
        for nb in tree.adj[pick]:
            if nb not in sub:
                frontier.add(nb)
    return sub


def test_wp2_i_safe_area_equals_subset_hull_intersection_and_slack_threshold() -> None:
    """WP2(i): Across 1500 configs, safe_area == intersection of (m-f)-subset hulls; tight at m=2f+1 vs >=2f+2."""
    rng = random.Random(202601)
    max_h_at_2f1 = 0
    saw_h_ge2_at_ge_2f2 = False

    for trial in range(1500):
        h = (trial % 4) + 1  # heights 1..4
        tree = _random_rooted_tree(rng, h)
        v_list = sorted(tree.vertices)
        f = 1 if (trial % 2 == 0) else 2
        # Cycle m through [2f+1, 2f+5]
        m = (2 * f + 1) + ((trial // 2) % 5)

        # Mix uniform and concentrated vote profiles to cover both tight and multi-vertex H_i
        if trial % 3 == 0:
            k_src = rng.randint(1, min(3, len(v_list)))
            hot = rng.sample(v_list, k_src)
            votes = {
                s: (rng.choice(hot) if rng.random() < 0.75 else rng.choice(v_list))
                for s in range(m)
            }
        else:
            votes = {s: rng.choice(v_list) for s in range(m)}

        H = safe_area(tree, votes, f)
        assert len(H) >= 1

        # Exact intersection of convex hulls of all subsets of size m - f
        vote_vals = [votes[s] for s in range(m)]
        inter: set[Any] | None = None
        for subset in combinations(vote_vals, m - f):
            hull_sub = tree_convex_hull(tree, subset)
            inter = hull_sub if inter is None else (inter & hull_sub)
        assert inter is not None
        assert H == inter, f"Mismatch at trial={trial}, f={f}, m={m}: H={H} vs inter={inter}"

        if m == 2 * f + 1:
            max_h_at_2f1 = max(max_h_at_2f1, len(H))
        else:
            if len(H) >= 2:
                saw_h_ge2_at_ge_2f2 = True

    assert max_h_at_2f1 == 1, f"Expected max|H|==1 at m=2f+1, got {max_h_at_2f1}"
    assert saw_h_ge2_at_ge_2f2 is True, "Expected at least one |H|>=2 config for m>=2f+2"


def test_wp2_ii_projection_subtree_mass_and_nonempty_esafe() -> None:
    """WP2(ii): Across 6000 biased-vote configs, verify Project uniqueness/idempotence, |M \\ T_{rH}| <= f, and E_safe != empty."""
    rng = random.Random(202602)
    multi_h_count = 0

    for trial in range(6000):
        h = (trial % 4) + 1
        tree = _random_rooted_tree(rng, h)
        v_list = sorted(tree.vertices)
        f = 1 if (trial % 2 == 0) else 2
        m = (2 * f + 2) + ((trial // 2) % 4)  # m in [2f+2, 2f+5] so |H|>=2 happens often

        # Biased votes: 70% drawn from 1..3 chosen vertices
        k_src = rng.randint(1, min(3, len(v_list)))
        hot = rng.sample(v_list, k_src)
        votes = {
            s: (rng.choice(hot) if rng.random() < 0.70 else rng.choice(v_list))
            for s in range(m)
        }

        H = safe_area(tree, votes, f)
        assert len(H) >= 1
        if len(H) >= 2:
            multi_h_count += 1

        # 1. Project(x, H) in H, unique minimizer, and idempotent on H
        for x in v_list:
            p = project(tree, x, H)
            assert p in H
            d_min = distance(tree, x, p)
            minimizers = [u for u in H if distance(tree, x, u) == d_min]
            assert minimizers == [p]
            if x in H:
                assert p == x

        # 2. |M \ T_{rH}| <= f where rH is the unique shallowest vertex of H
        rH = min(H, key=lambda u: depth(tree, u))
        outside_trh = sum(1 for v in votes.values() if lca(tree, v, rH) != rH)
        assert outside_trh <= f, f"trial={trial}: |M \\ T_rH|={outside_trh} > f={f}"

        # 3. filter_safe_evidence is non-empty for both unbalanced and balanced modes
        items = [(s, votes[s], f"ev_{s}") for s in range(m)]
        e_unbal = filter_safe_evidence(tree, H, items, f=f, balanced_sampling=False)
        e_bal = filter_safe_evidence(
            tree, H, items, f=f, balanced_sampling=True, max_per_branch=1
        )
        assert len(e_unbal) >= 1
        assert len(e_bal) >= 1

    assert multi_h_count >= 500, f"Expected frequent |H|>=2 under biased votes, got {multi_h_count}"


def test_wp2_iii_shallow_center_contraction_ceil_half_diameter_is_tight() -> None:
    """WP2(iii): Across 6000 intersecting subtree pairs, d(c(S1), c(S2)) <= ceil(D/2) and floor(D/2) is violated."""
    rng = random.Random(202603)
    floor_violations = 0

    for trial in range(6000):
        h = (trial % 4) + 1
        tree = _random_rooted_tree(rng, h)
        v_list = sorted(tree.vertices)
        n_v = len(v_list)

        s1_seed = rng.choice(v_list)
        s1_size = rng.randint(1, max(1, n_v // 2))
        S1 = _grow_random_connected_subtree(tree, s1_seed, s1_size, rng)

        # Pick a shared vertex z in S1 and grow connected subtree S2 from z
        z = rng.choice(sorted(S1))
        s2_size = rng.randint(1, max(1, n_v // 2))
        S2 = _grow_random_connected_subtree(tree, z, s2_size, rng)

        assert S1 & S2  # guaranteed intersecting
        hull_union = tree_convex_hull(tree, S1 | S2)
        D = diameter(tree, hull_union)
        c1 = shallow_center(tree, S1)
        c2 = shallow_center(tree, S2)
        dist = distance(tree, c1, c2)

        assert dist <= math.ceil(D / 2), (
            f"trial={trial}: d(c1, c2)={dist} > ceil(D/2)={math.ceil(D / 2)} (D={D})"
        )
        if dist > D // 2:
            floor_violations += 1

    assert floor_violations >= 1, "Expected >=1 case violating floor(D/2) to prove ceil(D/2) is necessary"


def test_wp2_iv_exact_silent_byzantine_message_formula() -> None:
    """WP2(iv): Exact silent-Byzantine message count M = |H|n + 2R|H|n(1+|H|) matches simulator at R=2."""
    # Diameter-4 tree -> R = ceil(log2(4)) = 2
    tree = RootedTree(
        vertices={"ROOT", "A", "B", "A/1", "A/2", "B/1", "B/2"},
        edges=[
            ("ROOT", "A"),
            ("ROOT", "B"),
            ("A", "A/1"),
            ("A", "A/2"),
            ("B", "B/1"),
            ("B", "B/2"),
        ],
        root="ROOT",
    )
    R = compute_phase2_rounds(tree)
    assert R == 2

    expected_table = [
        (4, 0, 336),
        (7, 1, 1218),
        (10, 2, 2960),
        (16, 4, 10176),
    ]
    leaves = ("A/1", "A/2", "B/1", "B/2")

    for n, f, expected_msgs in expected_table:
        H = n - f
        formula = H * n + 2 * R * H * n * (1 + H)
        assert formula == expected_msgs

        honest_inputs = {hid: leaves[hid % len(leaves)] for hid in range(H)}
        cfg = ATSAConfig(
            n=n,
            f=f,
            tau=2,
            wait_mode="strict",
            scheduler_mode="adversarial_async",
            seed=42,
            use_phase1=True,
            byzantine_strategy="silent",
        )
        sim = run_atsa(tree=tree, honest_inputs=honest_inputs, config=cfg)
        assert sim.all_decided is True
        assert sim.network_messages_sent == expected_msgs, (
            f"(n={n}, f={f}): sim.network_messages_sent={sim.network_messages_sent} != expected={expected_msgs}"
        )
