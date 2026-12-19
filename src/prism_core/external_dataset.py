"""Strict import of mapped, measured PRISM-format records."""
import csv
import io
import json
import math
import uuid

import pandas as pd

FP = "cpu_cores mem_mb net_mbps disk_mbps psi_cpu psi_mem psi_io sched_wait".split()
SENS = "sens_cpu sens_membw sens_cache sens_io solo_p99_ms".split()
SIGNALS = "cpu_util mem_util psi_cpu psi_mem psi_io sched_wait net_mbps disk_mbps".split()
REQUIRED = "target node node_type load_frac neighbours p99_ms solo_p99_ms signals target_fp nb_fps".split()


def number(value, name, positive=False):
    if isinstance(value, bool):
        raise ValueError(f"{name}: expected number")
    n = float(value)
    if not math.isfinite(n) or n < 0 or (positive and n == 0):
        raise ValueError(f"{name}: invalid number")
    return n


def vector(value, fields):
    if not isinstance(value, dict):
        raise ValueError("expected JSON object")
    return {k: number(value[k], k, k == "solo_p99_ms") for k in fields}


def parse_csv(text, mapping):
    if len(text.encode("utf-8")) > 5_000_000:
        raise ValueError("CSV exceeds 5 MB")
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
        raise ValueError("missing or duplicate CSV headers")
    columns = {k: mapping.get(k, k) for k in REQUIRED}
    if any(v not in reader.fieldnames for v in columns.values()):
        raise ValueError("missing required columns: " + str([k for k,v in columns.items() if v not in reader.fieldnames]))
    rows = []
    batch = str(uuid.uuid4())
    for i, raw in enumerate(reader, 2):
        try:
            if len(rows) >= 10000:
                raise ValueError("maximum 10000 rows")
            r = {k: raw[v] for k,v in columns.items()}
            for k in ("target", "node", "node_type"):
                if not r[k] or not r[k].strip():
                    raise ValueError(f"missing {k}")
                r[k] = r[k].strip()
            for k in ("load_frac", "p99_ms", "solo_p99_ms"):
                r[k] = number(r[k], k, True)
            if r["load_frac"] > 1:
                raise ValueError("load_frac must be a fraction in (0,1]")
            neighbours = json.loads(r["neighbours"])
            nbs = json.loads(r["nb_fps"])
            if not isinstance(neighbours, list) or not all(isinstance(x,str) and x for x in neighbours) or not isinstance(nbs,list) or len(nbs) != len(neighbours):
                raise ValueError("neighbours and nb_fps must be aligned JSON arrays")
            r["signals"] = json.dumps(vector(json.loads(r["signals"]), SIGNALS))
            r["target_fp"] = json.dumps(vector(json.loads(r["target_fp"]), FP + SENS))
            r["nb_fps"] = json.dumps([vector(x, FP) for x in nbs])
            r["neighbours"] = json.dumps(neighbours)
            r["slowdown"] = number(r["p99_ms"] / r["solo_p99_ms"], "slowdown", True)
            r.update(run_id=str(uuid.uuid4()), experiment_id=batch, repeat=i-2,
                     kind="colocated" if neighbours else "solo", target_graph=None)
            rows.append(r)
        except (ValueError, TypeError, KeyError, OverflowError) as e:
            raise ValueError(f"CSV row {i}: {e}") from e
    if len(rows) < 30:
        raise ValueError("at least 30 measured rows required")
    return pd.DataFrame(rows)
