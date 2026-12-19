"""Job handlers. Each takes the job payload and returns a JSON-able result."""
from __future__ import annotations

import io
import json
import logging
import math
import time
import uuid
from collections.abc import Callable

import pandas as pd
from sqlalchemy import select

from prism_core import events, training_source
from prism_core.db import session_scope
from prism_core.models import (
    AbTest,
    Dataset,
    Evaluation,
    Experiment,
    Fingerprint,
    Model,
    PlacementOutcome,
    Run,
    SchedulingDecision,
    Workload,
)
from prism_core.storage import ObjectStore


def json_safe(value):
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


log = logging.getLogger("prism.worker")

Handler = Callable[[dict, Callable[[], None]], dict]


# ---------------------------------------------------------------------------------- probe
def probe(payload: dict, hb) -> dict:
    from runner.execute import probe_workload
    return probe_workload(uuid.UUID(payload["workload_id"]), payload.get("backend", "sim"))


# ----------------------------------------------------------------------------- experiment
def experiment(payload: dict, hb) -> dict:
    from runner.execute import run_experiment
    exp_id = uuid.UUID(payload["experiment_id"])
    try:
        return run_experiment(exp_id, heartbeat=hb)
    except Exception as e:
        with session_scope() as s:
            exp = s.get(Experiment, exp_id)
            if exp:
                exp.status, exp.error = "failed", str(e)[:1000]
        events.publish("experiment.status", {"experiment_id": str(exp_id), "status": "failed"})
        raise


# -------------------------------------------------------------------------------- dataset
def _latest_fps(s, backend) -> dict[str, tuple[dict, dict | None]]:
    out: dict[str, tuple[dict, dict | None]] = {}
    rows = s.execute(select(Workload.name, Fingerprint.features, Fingerprint.graph, Fingerprint.collected_at)
                     .join(Fingerprint, Fingerprint.workload_id == Workload.id)
                     .where(Fingerprint.backend == backend)
                     .order_by(Fingerprint.collected_at)).all()
    for name, feat, graph, _ in rows:
        out[name] = (feat, graph)
    return out


def build_dataset_frame(s, experiment_ids: list[uuid.UUID]) -> pd.DataFrame:
    if not experiment_ids:
        raise ValueError("at least one experiment is required to build a dataset")
    sources = dict(s.execute(select(Experiment.id, Experiment.backend).where(Experiment.id.in_(experiment_ids))).all())
    if set(sources) != set(experiment_ids) or len(set(sources.values())) != 1:
        raise ValueError("Experiments must exist and share one collection backend")
    backend = next(iter(sources.values()))
    fps = _latest_fps(s, backend)
    q = (select(Run, Workload.name).join(Workload, Run.target_id == Workload.id)
         .where(Run.experiment_id.in_(experiment_ids), Run.status == "ok", Run.slowdown.is_not(None)))
    rows, missing = [], set()
    for run, target in s.execute(q):
        if target not in fps:
            missing.add(target)
        for nb in run.neighbours:
            if nb not in fps:
                missing.add(nb)
        if missing:
            continue
        tfp, graph = fps[target]
        rows.append({
            "collection_backend": backend, "run_id": str(run.id), "experiment_id": str(run.experiment_id), "target": target, "node": run.node,
            "node_type": run.node_type or "unknown", "load_frac": run.load_frac, "repeat": run.repeat, "kind": run.kind,
            "neighbours": json.dumps(run.neighbours), "p99_ms": run.p99_ms, "solo_p99_ms": run.solo_p99_ms,
            "slowdown": run.slowdown, "signals": json.dumps(run.signals), "target_fp": json.dumps(tfp),
            "target_graph": json.dumps(graph) if graph else None,
            "nb_fps": json.dumps([fps[nb][0] for nb in run.neighbours]),
        })
    if missing:
        raise ValueError(f"these workloads have no fingerprint yet, probe them first: {sorted(missing)}")
    return pd.DataFrame(rows)


def dataset(payload: dict, hb) -> dict:
    ds_id = uuid.UUID(payload["dataset_id"])
    store = ObjectStore()
    try:
        with session_scope() as s:
            ds = s.get(Dataset, ds_id)
            df = build_dataset_frame(s, [uuid.UUID(x) for x in ds.experiment_ids])
            version = ds.version
        if len(df) < 30:
            raise ValueError(f"only {len(df)} usable runs; at least 30 are needed")
        buf = io.BytesIO()
        df.to_parquet(buf, index=False)
        key = f"datasets/{version}/runs.parquet"
        uri = store.put_bytes(key, buf.getvalue())
        manifest = {"collection_backend": df.collection_backend.iloc[0], "version": version, "rows": len(df), "experiments": [str(x) for x in df["experiment_id"].unique()],
                    "run_ids": df["run_id"].tolist(), "created_at": time.time()}
        store.put_bytes(f"datasets/{version}/manifest.json", json.dumps(manifest).encode(), "application/json")
        stats = {"collection_backend": manifest["collection_backend"], "targets": df["target"].value_counts().to_dict(), "nodes": df["node"].value_counts().to_dict(),
                 "slowdown": {"mean": float(df["slowdown"].mean()), "p50": float(df["slowdown"].median()),
                              "p90": float(df["slowdown"].quantile(0.9)), "max": float(df["slowdown"].max())},
                 "histogram": [int(x) for x in pd.cut(df["slowdown"], bins=[0, 1.05, 1.1, 1.2, 1.3, 1.5, 1.75, 2, 2.5, 99]).value_counts(sort=False)]}
        with session_scope() as s:
            ds = s.get(Dataset, ds_id)
            ds.status, ds.s3_uri, ds.row_count, ds.stats = "ready", uri, len(df), stats
        events.publish("dataset.ready", {"dataset_id": str(ds_id), "version": version, "rows": len(df)})
        return {"rows": len(df), "uri": uri}
    except Exception as e:
        with session_scope() as s:
            ds = s.get(Dataset, ds_id)
            ds.status, ds.stats = "failed", {"error": str(e)[:1000]}
        raise


def load_dataset(uri: str) -> pd.DataFrame:
    return pd.read_parquet(io.BytesIO(ObjectStore().get_bytes(uri)))


# ---------------------------------------------------------------------------------- train
def train(payload: dict, hb) -> dict:
    from prism_ml import bundle
    from prism_ml.train import evaluate, train_final

    model_id = uuid.UUID(payload["model_id"])
    with session_scope() as s:
        m = s.get(Model, model_id)
        ds = s.get(Dataset, m.dataset_id)
        provenance = dict(ds.stats or {})
        family, version, uri, level, params = m.family, m.version, ds.s3_uri, m.feature_level, dict(m.params or {})
    try:
        training_source.require_measured(provenance)
        df = load_dataset(uri)
        training_source.require_measured(provenance, df)
        hb()
        hp = params.get("hyperparameters", {})
        protocols = payload.get("protocols") or ["random", "loao", "lono"]
        t0 = time.time()
        ev = json_safe(evaluate(family, df, protocols=protocols, feature_level=level, **hp))
        hb()
        model, secs = train_final(family, df, feature_level=level, **hp)
        meta = {"model_id": str(model_id), "family": family, "version": version, "dataset_uri": uri, **model.describe()}
        key = f"models/{family}/{version}/model.joblib"
        art = ObjectStore().put_bytes(key, bundle.dump(model, meta))
        with session_scope() as s:
            m = s.get(Model, model_id)
            m.status, m.s3_uri, m.train_seconds = "ready", art, round(time.time() - t0, 2)
            m.params = {**params, **model.describe()}
            for proto, r in ev.items():
                s.add(Evaluation(model_id=model_id, protocol=proto, mae=r["mae"], spearman=r["spearman"],
                                 pairwise_acc=r["pairwise_acc"], coverage_90=r["coverage_90"], n=r["n"],
                                 details={"folds": r["folds"], "scatter": r["scatter"]}))
        events.publish("model.ready", {"model_id": str(model_id), "family": family, "version": version})
        return {"uri": art, "evaluations": {k: {kk: v[kk] for kk in ("mae", "spearman", "pairwise_acc", "coverage_90")} for k, v in ev.items()}}
    except Exception as e:
        with session_scope() as s:
            m = s.get(Model, model_id)
            m.status, m.error = "failed", str(e)[:1000]
        events.publish("model.failed", {"model_id": str(model_id)})
        raise


# -------------------------------------------------------------------------------- outcomes
def outcomes(payload: dict, hb) -> dict:
    """Measure the slowdown of placed pods and link it to the scheduling decision (FR-11)."""
    from evaluation.cluster_client import cluster_client
    cl = cluster_client()
    n = 0
    for pod in payload.get("pods", []):
        res = cl.measure(pod)
        with session_scope() as s:
            d = s.scalar(select(SchedulingDecision).where(SchedulingDecision.pod_name == pod)
                         .order_by(SchedulingDecision.at.desc()).limit(1))
            if d is None or d.outcome is not None:
                continue
            chosen = next((c for c in d.candidates if c.get("node") == d.chosen_node), {}) if d.chosen_node else {}
            s.add(PlacementOutcome(decision_id=d.id, observed_p99_ms=res["p99_ms"], observed_slowdown=res["slowdown"],
                                   predicted_slowdown=chosen.get("mean"), predicted_upper=chosen.get("upper")))
            n += 1
        events.publish("outcome.recorded", {"pod": pod, "slowdown": res["slowdown"]})
    return {"measured": n}


# ------------------------------------------------------------------------------ online A/B
def ab_test(payload: dict, hb) -> dict:
    from evaluation.online_ab import run_ab
    ab_id = uuid.UUID(payload["ab_test_id"])
    with session_scope() as s:
        ab = s.get(AbTest, ab_id)
        ab.status = "running"
        cfg = dict(ab.config)
    try:
        res = run_ab(cfg, heartbeat=hb)
        with session_scope() as s:
            ab = s.get(AbTest, ab_id)
            ab.status, ab.results = "done", res
        events.publish("abtest.done", {"ab_test_id": str(ab_id)})
        return {"summary": res.get("summary")}
    except Exception as e:
        with session_scope() as s:
            ab = s.get(AbTest, ab_id)
            ab.status, ab.results = "failed", {"error": str(e)[:1000]}
        raise


HANDLERS: dict[str, Handler] = {"probe": probe, "experiment": experiment, "dataset": dataset, "train": train,
                                "outcomes": outcomes, "ab_test": ab_test}
