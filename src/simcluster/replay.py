"""Optional measured p99 replay; unmatched scenarios remain synthetic."""
import csv
import json
import math
import os
from collections import defaultdict
from statistics import median


def key(target, node_type, load, neighbours):
    return target, node_type, round(float(load), 6), tuple(sorted(neighbours))


def load_replay():
    path = os.environ.get("PRISM_REPLAY_CSV")
    if not path:
        return {}
    groups = defaultdict(list)
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            nbs = json.loads(row["neighbours"])
            if not isinstance(nbs, list) or not all(isinstance(x, str) for x in nbs):
                raise ValueError("invalid neighbours")
            load = float(row["load_frac"])
            p99 = float(row["p99_ms"])
            solo = float(row["solo_p99_ms"])
            if not (0 < load <= 1 and math.isfinite(p99) and p99 > 0 and math.isfinite(solo) and solo > 0):
                raise ValueError("invalid replay measurement")
            groups[key(row["target"], row["node_type"], load, nbs)].append(p99)
            groups[key(row["target"], row["node_type"], load, [])].append(solo)
    return {k: median(v) for k,v in groups.items()}
