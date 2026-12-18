"""Pinned physical profiles only. No user CSV, simulation or prediction inputs."""
import ast
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(os.getenv("PRISM_PHYSICAL_ROOT", ".prism"))
REV = "c4fa40097339e9608ab71fd64c8bdea96a5e4a4c"
SHA = "4b5acfe389951edf734df26caf5bbaacbbba2df60e340758c4ed220cd65f963c"
URL = f"https://raw.githubusercontent.com/stanford-futuredata/gavel/{REV}/scheduler/physical_cluster_throughputs.json"
SOURCE = dict(url=URL, sha256=SHA, revision=REV, license="MIT (Stanford Future Data Systems)",
              publication="Gavel, OSDI 2020 https://arxiv.org/abs/2008.09213",
              collection="Physical GPU solo and packed job throughputs, scale factor one")
FEATURES = ["gpu", "victim", "solo", "neighbor", "neighbor_solo"]


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def atomic(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(raw)
    os.replace(f.name, path)


def save(path, obj):
    atomic(path, json.dumps(obj, indent=2, sort_keys=True, allow_nan=False).encode())


def acquire():
    path = ROOT / "real" / (SHA + ".json")
    if path.exists():
        raw = path.read_bytes()
    else:
        with requests.get(URL, stream=True, timeout=(10, 60)) as response:
            response.raise_for_status()
            raw = response.raw.read(1240160, decode_content=True)
    if digest(raw) != SHA:
        raise ValueError("Unapproved physical dataset checksum")
    if not path.exists():
        atomic(path, raw)
    return json.loads(raw)


def partition(a, b):
    # Keep reciprocal labels and all GPU variants of one pairing together.
    group = json.dumps(sorted([a, b]))
    bucket = int(digest(group.encode()), 16) % 10
    return group, "train" if bucket < 6 else "validation" if bucket < 8 else "test"


def prepare(data):
    rows = []
    excluded = 0
    for gpu in ("k80", "p100", "v100"):
        table = data[gpu]
        names = {k: ast.literal_eval(k)[0] for k in table if ast.literal_eval(k)[1] == 1}
        if len(names) != 26:
            raise ValueError("Unexpected profile schema")
        for a, victim in sorted(names.items()):
            for b, neighbor in sorted(names.items()):
                pair = table[a][b]
                if len(pair) != 2 or pair != table[b][a][::-1]:
                    raise ValueError("Invalid reciprocal measurement")
                solo, other = table[a]["null"], table[b]["null"]
                values = [solo, other, *pair]
                if not all(math.isfinite(v) and v >= 0 for v in values):
                    raise ValueError("Invalid throughput")
                if not min(values):
                    excluded += 1
                    continue
                group, split = partition(victim, neighbor)
                rows.append([gpu, victim, solo, neighbor, other, solo / pair[0], group, split])
    frame = pd.DataFrame(rows, columns=FEATURES + ["slowdown", "pair", "split"])
    if frame.duplicated(FEATURES).any() or frame.split.nunique() != 3:
        raise ValueError("Duplicate or incomplete dataset")
    return frame, excluded
