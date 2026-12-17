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
