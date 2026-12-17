import time

import pytest

from research.deadline import BoundedOracle
from research.geometry import delayed_val, exhaustive, randomized
from src import RootedTree
from vnext.bench import simulate
from vnext.core import Case


def test_exact_five_delayed_vals():
    assert delayed_val() == {
        "cutoff": (5, 360),
        "drain": (1002, 390),
        "decisions": [0] * 5,
    }


def test_deletion_oracles():
    assert exhaustive() == {"trees": 21, "views": 7198}
    assert randomized()["trials"] == 3000


def test_skew_and_ci():
    from research.calibration import check

    data = check()
    d = data["synthetic_mean_null"]
    assert d["all_positive_frozen"] < 0.025 < d["prob_all_positive"]
    assert data["minimum_for_10pct"] == {"0": 36, "1": 54}


def test_grid_rejects_partial_duplicate_bad_types_and_drift():
    from research.provenance import FIELDS, audit, grid

    cells = set(grid())
    assert len(cells) == 53760
    k = next(iter(cells))
    row = dict(
        zip(FIELDS, k, strict=True),
        n=5,
        f=1,
        sample_seed=42,
        distributed_temperature=0.3,
        oracle_temperature=0.0,
        response_models=["gemini-4-hydrogen"],
        schedule_seed=3,
    )
    assert audit([row], [k])["grid_ok"]
    for bad in (
        [],
        [row, row],
        [row | {"f": True}],
        [row | {"response_models": ["other"]}],
        [row | {"sample_id": "outside"}],
    ):
        assert not audit(bad, [k])["grid_ok"]


def sick(kind, i, peers, options):
    peers.clear()
    if i == 0:
        time.sleep(10)
    if i == 1:
        raise ArithmeticError()
    if i == 2:
        return True
    return 2


def test_worker_deadline_and_mutation_isolation():
    t = RootedTree(range(3), [(0, 1), (1, 2)], 0)
    client = BoundedOracle(sick, 2)
    r = simulate(Case(diameter=2), (t, [0, 0, 2, 2], 2), client)
    assert client.calls == 4 and client.timeouts == 1 and client.errors == 2
    assert r["errors"] == 3 and r["valid"] and r["agreement"]
    assert [s["prime"] for s in r["nodes"]] == [0, 0, 2, 2]
    with pytest.raises(ValueError):
        BoundedOracle(sick, float("nan"))


def test_coupled_delays_and_actual_budget():
    from research.screen import Coupled, Scenario, run
    from src import InitMessage, RBMessage

    c = Scenario(n=7, f=2, b=1, seed=103)
    a, b = Coupled(c), Coupled(c)
    a.send(2, 3, InitMessage(2, ""))
    a.send(2, 3, RBMessage("VAL", 2, 2, 0))
    assert a.send(2, 3, RBMessage("VAL", 1, 2, 0)) == b.send(
        2, 3, RBMessage("VAL", 1, 2, 8)
    )
    r = run(c, "silent", "anchored")
    assert len(r["nodes"]) == 6 and len(r["nodes"][0]["view"]) == 5
    assert r["drain"]["honest"] == 6 * 7 * (1 + 6 * 7)
    with pytest.raises(ValueError):
        Scenario(n=7, f=1, b=2)


def test_screen_rejects_missing_trials(tmp_path):
    import gzip
    import json

    from research.evaluate import screen
    from research.screen import design, run

    row = run(*next(iter(design())))
    for entries in ([row], [row, row]):
        path = tmp_path / "partial.gz"
        with gzip.open(path, "wt") as f:
            for entry in entries:
                print(json.dumps(entry), file=f)
        with pytest.raises(ValueError):
            screen(path)


def test_diagnostic_and_protected_controls():
    from research.screen import design, run

    arms = {}
    for c, attack, arm in design():
        if (
            c.n == 7
            and c.b == 2
            and c.seed == 101
            and c.shape == "balanced"
            and attack == "targeted"
        ):
            arms[arm] = run(c, attack, arm)
    assert len(arms) == 11
    assert arms["sac_projected"]["agreement"] and arms["sac_projected"]["valid"]
    assert arms["sac_projected"]["score"] == arms["sac_batch"]["score"] == 5
    assert arms["sac_batch"]["drain"]["honest"] == 35
    assert arms["pass"]["refine"] == 0
    assert arms["pass"]["inputs"] == [n["prime"] for n in arms["pass"]["nodes"]]


def test_cpd_range_on_random_branched_trees():
    from random import Random

    from research.screen import utility
    from src import generate_random_tree

    rng = Random(986)
    for _ in range(120):
        t = generate_random_tree(rng.randint(1, 6), rng)
        xs = rng.sample(t.vertices, 2)
        hull = t.convex_hull(xs)
        for g in t.vertices:
            small = [utility(t, x, g) for x in xs]
            large = [utility(t, x, g) for x in hull]
            assert min(small) == min(large) and max(small) == max(large)
            for x, y in t.edges:
                assert (
                    abs(utility(t, x, g) - utility(t, y, g))
                    <= 1 / max(1, t.depth(g)) + 1e-12
                )


def test_contraction_rounding_example():
    t = RootedTree(range(4), [(0, 1), (1, 2), (2, 3)], root=0)
    x = t.shallow_center({0, 1})
    y = t.shallow_center({1, 2, 3})
    assert t.distance(x, y) == 2 > t.diameter() // 2


def test_fair_inbox_and_action_quota():
    from research.admission import Inbox
    from src import InitMessage, RBMessage, WitnessMessage

    t = RootedTree(range(3), [(0, 1), (1, 2)], 0)
    box = Inbox(t, 4, 1)
    for _ in range(10000):
        box.offer(3, InitMessage(1, "test"))
        box.offer(3, RBMessage("READY", True, 3, 1))
    assert box.pending == 1 and sum(box.rejected.values()) == 19999
    assert box.offer(3, RBMessage("VAL", 1, 3, 1))
    for b in range(4):
        for k in ("ECHO", "READY"):
            assert box.offer(3, RBMessage(k, 1, b, 2))
    assert box.offer(3, WitnessMessage(1, ((0, 0), (1, 1), (2, 2))))
    assert len(box.used[3]) == box.limit
    assert box.offer(0, InitMessage(0, "honest"))
    assert [box.pop()[0] for _ in range(2)] == [3, 0]
    assert not box.offer(3, InitMessage(2, "other"))
    assert box.pending == box.limit - 1


def test_integrity_and_timestamp_observation(tmp_path):
    import hashlib
    import json

    from research.tcp import timed
    from research.verify import verify

    c = Case(n=4, f=1, diameter=2, fault="split")
    trace = []
    row = timed(c, trace)
    assert row["terminated"] and row["valid"] and row["agreement"]
    assert len(trace) == row["drain"]["sent"]
    assert 0 <= row["first_ms"] <= row["decision_ms"] <= row["drain"]["ms"]
    path = tmp_path / "case"
    index = tmp_path / "index.json"
    path.write_bytes(b"abc")
    index.write_text(
        json.dumps({"files": {"case": hashlib.sha256(b"abc").hexdigest()}})
    )
    assert verify(tmp_path, index) == 1
    path.write_bytes(b"a")
    with pytest.raises(ValueError, match="digest mismatch"):
        verify(tmp_path, index)
