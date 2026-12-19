"""Read-only GPU scheduling advice. Never emits P99 scores."""
import io
import json
import logging
import platform
import time
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .data import FEATURES, ROOT, SHA, digest

CONTRACT = "gavel.solo_over_packed.v1"


def runtime():
    return {"python": platform.python_version(), **{p: version(p) for p in
            ("numpy", "pandas", "scikit-learn", "torch", "lightgbm", "scipy", "joblib")}}


def code_hash():
    base = Path(__file__).parent
    return digest(b"".join(p.read_bytes() for p in sorted(base.glob("*.py")) +
                           [base.parent / "alioth_artifacts/prism_graph_model.py"]))


def load(meta, root):
    if (meta["contract"] != CONTRACT or meta["source"] != SHA or meta["runtime"] != runtime()
            or meta["code"] != code_hash() or meta["family"] not in list("ABCD")):
        raise ValueError("Incompatible profile model")
    path = root / "models" / meta["version"] / (meta["family"] + ".joblib")
    raw = path.read_bytes()
    if digest(raw) != meta["checksum"]:
        raise ValueError("Corrupt profile model")
    model = joblib.load(io.BytesIO(raw))
    if model.family != meta["family"]:
        raise ValueError("Model family mismatch")
    return model


def rank(candidates, root=ROOT):
    started = time.perf_counter()
    if not 1 <= len(candidates) <= 32 or len({c["node"] for c in candidates}) != len(candidates):
        raise ValueError("Expected 1–32 distinct nodes")
    eligible = [c for c in candidates if c["eligible"]]
    result = dict(contract=CONTRACT, placement_performed=False, fallback=True,
                  node=eligible[0]["node"] if eligible else None)
    if eligible:
        try:
            meta = json.loads((root / "approved.json").read_text())
            model = load(meta, root)
            df = pd.DataFrame([c["features"] for c in eligible])
            if set(df) != set(FEATURES) or df[["gpu", "victim", "solo"]].drop_duplicates().shape[0] != 1:
                raise ValueError("Incompatible comparison")
            for row in df.itertuples():
                if (model.profiles[row.gpu, row.victim] != row.solo or
                        model.profiles[row.gpu, row.neighbor] != row.neighbor_solo):
                    raise ValueError("Unknown profile")
            scores = model.predict(df)
            result.update(fallback=False, family=model.family, version=meta["version"],
                          node=eligible[int(np.argmin(scores))]["node"],
                          predictions={c["node"]: float(scores[i]) for i, c in enumerate(eligible)})
        except Exception as exc:
            result["reason"] = type(exc).__name__
    result["latency_ms"] = (time.perf_counter() - started) * 1000
    logging.getLogger(__name__).info("GPU rank fallback=%s latency_ms=%.2f", result["fallback"], result["latency_ms"])
    return result
