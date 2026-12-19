import pytest

from prism_core.dataset_schedule import costs


def test_proxy():
    rows = [dict(category="CPU", load_frac=0.1, mode=m, ratio=r) for m, r in [("solo", 1), ("co", 3)]]
    assert costs(rows, "redis", 0.1, {"a": {}, "b": {}}, [{"node": "a", "workload": "redis"}], "CPU") == {"a": 3, "b": 1}
    with pytest.raises(ValueError):
        costs(rows, "redis", 0.5, {"a": {}}, [], "CPU")


def test_exact():
    rows = [dict(target="redis", node_type="m5.large", load_frac=0.1, neighbours="[]", slowdown=1.2)]
    assert costs(rows, "redis", 0.1, {"a": {"instance_type": "m5.large"}}, []) == {"a": 1.2}
