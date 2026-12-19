"""Small, isolated simulator stress check with measured replay disabled."""
import os

import numpy as np

from simcluster.engine import Simulator

from .data import ROOT, digest, save


def stress():
    if os.getenv("PRISM_REPLAY_CSV"):
        return {"status": "skipped because measured replay is enabled"}
    sim = Simulator()
    rng = np.random.default_rng(7)
    rows = []
    for intensity in (0, 1, 2):
        peers = [(f"stress-stream@{intensity}", None)] if intensity else []
        for repeat in range(7):
            p99 = sim.latency("probe-mem", 0.6, peers, "m5.large", rng)["p99_ms"]
            rows.append(dict(intensity=intensity, repeat=repeat, simulated_p99_ms=float(p99)))
    medians = [float(np.median([r["simulated_p99_ms"] for r in rows if r["intensity"] == n])) for n in range(3)]
    if not 0 < medians[0] < medians[1] < medians[2]:
        raise ValueError("Simulator pressure check failed")
    key = digest(str(rows).encode())
    save(ROOT / "simulation" / (key + ".json"), dict(source="simcluster synthetic", seed=7, records=rows))
    return dict(version=key, records=len(rows), simulated_medians_ms=medians, training=False)
