"""Experimental candidate ranking, never a P99 scheduler score."""

from . import alioth


def rank(family, candidates, predict=None):
    predict = predict or alioth.predict
    if not candidates or len(candidates) > 32:
        raise ValueError("Provide 1 to 32 candidates")
    ids = [c["node"] for c in candidates]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate node names")
    eligible = [c for c in candidates if c["eligible"]]
    # Only compare the same victim profile, not different workloads.
    if eligible:
        victim = {k: v for k, v in eligible[0]["features"].items() if k not in ("stress_type", "stress_intensity")}
        for c in eligible:
            if {k: v for k, v in c["features"].items() if k not in ("stress_type", "stress_intensity")} != victim:
                raise ValueError("All eligible candidates must share the same victim profile")
    predictions = predict(family, [c["features"] for c in eligible]) if eligible else []
    ranked = sorted([{"node": c["node"], **p} for c, p in zip(eligible, predictions, strict=False)], key=lambda p: (p["slowdown"], p["node"]))
    return {
        "family": family,
        "target": alioth.TARGET,
        "mode": "experimental_single_interferer",
        "scheduler_compatible": False,
        "recommended_node": ranked[0]["node"] if ranked else None,
        "ranked": ranked,
        "excluded": [c["node"] for c in candidates if not c["eligible"]],
    }
