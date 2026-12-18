"""Workloads, experiments, runs, datasets."""
from __future__ import annotations

import uuid
import io
import pandas as pd
from pydantic import BaseModel, Field
from prism_core.external_dataset import parse_csv
from datetime import UTC, datetime

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from prism_core import events
from prism_core.models import Dataset, Experiment, Fingerprint, Run, User, Workload
from prism_core.storage import ObjectStore
from runner.plan import expand, plan_hash

from ..deps import audit, enqueue, get_db, researcher, viewer
from ..pagination import paginate
from ..schemas import DatasetIn, DatasetOut, ExperimentIn, ExperimentOut, FingerprintOut, JobOut, RunOut, WorkloadIn, WorkloadOut

router = APIRouter()


# ------------------------------------------------------------------------------- workloads
def _wl_out(w: Workload) -> WorkloadOut:
    out = WorkloadOut.model_validate(w)
    out.fingerprint = FingerprintOut.model_validate(w.fingerprints[0]) if w.fingerprints else None
    return out


@router.get("/workloads", response_model=list[WorkloadOut], tags=["workloads"])
def list_workloads(kind: str | None = None, db: Session = Depends(get_db), _: User = Depends(viewer)):
    q = select(Workload).order_by(Workload.kind.desc(), Workload.name)
    if kind:
        q = q.where(Workload.kind == kind)
    return [_wl_out(w) for w in db.scalars(q)]


@router.post("/workloads", response_model=WorkloadOut, status_code=201, tags=["workloads"])
def create_workload(body: WorkloadIn, db: Session = Depends(get_db), user: User = Depends(researcher)):
    if db.scalar(select(Workload).where(Workload.name == body.name)):
        raise HTTPException(409, "workload exists")
    w = Workload(**body.model_dump())
    db.add(w)
    db.flush()
    audit(db, user, "workload.create", w.name)
    return _wl_out(w)


@router.post("/workloads/{wid}/probe", response_model=JobOut, status_code=202, tags=["workloads"])
def probe_workload(wid: uuid.UUID, backend: str = "sim", db: Session = Depends(get_db), user: User = Depends(researcher)):
    w = db.get(Workload, wid)
    if w is None:
        raise HTTPException(404, "workload not found")
    if backend not in ("sim", "kubernetes"):
        raise HTTPException(422, "backend must be sim or kubernetes")
    audit(db, user, "workload.probe", w.name, backend=backend)
    return enqueue(db, "probe", {"workload_id": str(wid), "backend": backend}, user)


@router.post("/workloads/probe-all", status_code=202, tags=["workloads"])
def probe_all(backend: str = "sim", only_missing: bool = True, db: Session = Depends(get_db), user: User = Depends(researcher)):
    have = set(db.scalars(select(Fingerprint.workload_id)))
    jobs = []
    for w in db.scalars(select(Workload)):
        if only_missing and w.id in have:
            continue
        jobs.append(str(enqueue(db, "probe", {"workload_id": str(w.id), "backend": backend}, user).id))
    audit(db, user, "workload.probe_all", None, count=len(jobs))
    return {"jobs": jobs}


# ----------------------------------------------------------------------------- experiments
@router.get("/experiments", tags=["experiments"])
def list_experiments(limit: int = 50, cursor: str | None = None, status: str | None = None,
                     db: Session = Depends(get_db), _: User = Depends(viewer)):
    q = select(Experiment)
    if status:
        q = q.where(Experiment.status == status)
    rows, nxt = paginate(db, q, Experiment.created_at, Experiment.id, limit, cursor, scalars=True)
    return {"items": [ExperimentOut.model_validate(e) for e in rows], "next_cursor": nxt}


@router.post("/experiments", response_model=ExperimentOut, status_code=201, tags=["experiments"])
def create_experiment(body: ExperimentIn, db: Session = Depends(get_db), user: User = Depends(researcher)):
    plan = body.plan.model_dump()
    names = set(db.scalars(select(Workload.name)))
    unknown = sorted({*plan["targets"], *(n for mix in plan["neighbour_mixes"] for n in mix)} - names)
    if unknown:
        raise HTTPException(422, f"unknown workloads: {unknown}")
    kinds = dict(db.execute(select(Workload.name, Workload.kind)).all())
    if any(kinds[t] != "target" for t in plan["targets"]):
        raise HTTPException(422, "every target must be a workload of kind 'target'")
    h = plan_hash(body.name, plan, body.backend)
    existing = db.scalar(select(Experiment).where(Experiment.plan_hash == h))
    if existing:
        raise HTTPException(409, f"an identical experiment already exists: {existing.id}")
    e = Experiment(name=body.name, plan=plan, plan_hash=h, backend=body.backend, status="draft",
                   planned_runs=len(expand(body.plan)), created_by=user.id)
    db.add(e)
    db.flush()
    audit(db, user, "experiment.create", str(e.id), name=e.name, planned_runs=e.planned_runs)
    return e


@router.get("/experiments/{eid}", response_model=ExperimentOut, tags=["experiments"])
def get_experiment(eid: uuid.UUID, db: Session = Depends(get_db), _: User = Depends(viewer)):
    e = db.get(Experiment, eid)
    if e is None:
        raise HTTPException(404, "experiment not found")
    return e


@router.post("/experiments/{eid}/{action}", response_model=ExperimentOut, tags=["experiments"])
def experiment_action(eid: uuid.UUID, action: str, db: Session = Depends(get_db), user: User = Depends(researcher)):
    e = db.get(Experiment, eid)
    if e is None:
        raise HTTPException(404, "experiment not found")
    if action == "start":
        if e.status in ("queued", "running"):
            raise HTTPException(409, f"experiment is already {e.status}")
        if e.status == "done":
            raise HTTPException(409, "experiment is finished")
        e.status = "queued"
        db.flush()
        enqueue(db, "experiment", {"experiment_id": str(e.id)}, user, max_attempts=5)
    elif action == "pause":
        if e.status not in ("queued", "running"):
            raise HTTPException(409, "only a queued or running experiment can be paused")
        e.status = "paused"
    elif action == "cancel":
        if e.status in ("done", "cancelled"):
            raise HTTPException(409, f"experiment is already {e.status}")
        e.status = "cancelled"
        e.finished_at = datetime.now(UTC)
    else:
        raise HTTPException(404, "unknown action")
    audit(db, user, f"experiment.{action}", str(e.id))
    db.commit()
    events.publish("experiment.status", {"experiment_id": str(e.id), "status": e.status})
    return e


# ------------------------------------------------------------------------------------ runs
@router.get("/runs", tags=["runs"])
def list_runs(experiment_id: uuid.UUID | None = None, target: str | None = None, node: str | None = None,
              kind: str | None = None, limit: int = 100, cursor: str | None = None,
              db: Session = Depends(get_db), _: User = Depends(viewer)):
    q = select(Run, Workload.name).join(Workload, Workload.id == Run.target_id)
    if experiment_id:
        q = q.where(Run.experiment_id == experiment_id)
    if target:
        q = q.where(Workload.name == target)
    if node:
        q = q.where(Run.node == node)
    if kind:
        q = q.where(Run.kind == kind)
    rows, nxt = paginate(db, q, Run.created_at, Run.id, limit, cursor)
    items = [RunOut(**{c: getattr(r, c) for c in RunOut.model_fields if c != "target"}, target=name) for r, name in rows]
    return {"items": items, "next_cursor": nxt}


@router.get("/runs/heatmap", tags=["runs"])
def runs_heatmap(experiment_id: uuid.UUID | None = None, node: str | None = None, db: Session = Depends(get_db),
                 _: User = Depends(viewer)):
    """Mean measured slowdown for every (target, neighbour mix) pair: the interference matrix."""
    q = (select(Workload.name, Run.neighbours, func.avg(Run.slowdown), func.count())
         .join(Workload, Workload.id == Run.target_id).where(Run.kind == "coloc", Run.status == "ok"))
    if experiment_id:
        q = q.where(Run.experiment_id == experiment_id)
    if node:
        q = q.where(Run.node == node)
    q = q.group_by(Workload.name, Run.neighbours)
    cells = [{"target": t, "mix": " + ".join(nb), "slowdown": round(float(m), 4), "runs": c} for t, nb, m, c in db.execute(q)]
    targets = sorted({c["target"] for c in cells})
    mix_mean = {}
    for c in cells:
        mix_mean.setdefault(c["mix"], []).append(c["slowdown"])
    mixes = sorted(mix_mean, key=lambda m: sum(mix_mean[m]) / len(mix_mean[m]))
    return {"targets": targets, "mixes": mixes, "cells": cells}


@router.get("/runs/summary", tags=["runs"])
def runs_summary(experiment_id: uuid.UUID | None = None, db: Session = Depends(get_db), _: User = Depends(viewer)):
    q = (select(Workload.name, Run.node, func.count(), func.avg(Run.slowdown), func.max(Run.slowdown))
         .join(Workload, Workload.id == Run.target_id).where(Run.kind == "coloc", Run.status == "ok"))
    if experiment_id:
        q = q.where(Run.experiment_id == experiment_id)
    q = q.group_by(Workload.name, Run.node).order_by(Workload.name, Run.node)
    sl = select(Run.slowdown).where(Run.kind == "coloc", Run.status == "ok", Run.slowdown.is_not(None))
    if experiment_id:
        sl = sl.where(Run.experiment_id == experiment_id)
    vals = [v for v in db.scalars(sl)]
    edges = [1.0, 1.05, 1.1, 1.2, 1.3, 1.5, 1.75, 2.0, 2.5, 99]
    hist = [sum(1 for v in vals if lo <= v < hi) for lo, hi in zip([0] + edges[:-1], edges, strict=True)]
    return {"by_target_node": [{"target": t, "node": n, "runs": c, "mean_slowdown": a, "max_slowdown": m}
                               for t, n, c, a, m in db.execute(q)],
            "histogram": {"edges": edges, "counts": hist}, "total": len(vals)}


# -------------------------------------------------------------------------------- datasets
@router.get("/datasets", response_model=list[DatasetOut], tags=["datasets"])
def list_datasets(db: Session = Depends(get_db), _: User = Depends(viewer)):
    return db.scalars(select(Dataset).order_by(Dataset.created_at.desc())).all()


@router.post("/datasets", response_model=DatasetOut, status_code=202, tags=["datasets"])
def create_dataset(body: DatasetIn, db: Session = Depends(get_db), user: User = Depends(researcher)):
    for eid in body.experiment_ids:
        e = db.get(Experiment, eid)
        if e is None:
            raise HTTPException(422, f"experiment {eid} not found")
        if e.done_runs == 0:
            raise HTTPException(422, f"experiment {e.name} has no completed runs")
    n = db.scalar(select(func.count()).select_from(Dataset)) or 0
    version = body.version or f"ds{n + 1}-{datetime.now(UTC):%Y%m%d-%H%M%S}"
    if db.scalar(select(Dataset).where(Dataset.version == version)):
        raise HTTPException(409, "dataset version exists (versions are immutable)")
    ds = Dataset(version=version, experiment_ids=[str(x) for x in body.experiment_ids], created_by=user.id)
    db.add(ds)
    db.flush()
    audit(db, user, "dataset.create", version)
    enqueue(db, "dataset", {"dataset_id": str(ds.id)}, user, max_attempts=2)
    return ds


class ExternalDatasetIn(BaseModel):
    version: str = Field(pattern=r"^[a-zA-Z0-9._-]{1,40}$")
    source: str = Field(min_length=1, max_length=500)
    csv_text: str = Field(max_length=5_000_000)
    mapping: dict[str, str] = Field(default_factory=dict)


@router.post("/datasets/import", response_model=DatasetOut, status_code=201, tags=["datasets"])
def import_dataset(body: ExternalDatasetIn, db: Session = Depends(get_db), user: User = Depends(researcher)):
    if db.scalar(select(Dataset).where(Dataset.version == body.version)):
        raise HTTPException(409, "dataset version exists")
    try:
        df = parse_csv(body.csv_text, body.mapping)
    except (ValueError, TypeError, KeyError) as exc:
        raise HTTPException(422, str(exc)) from exc
    buf = io.BytesIO()
    df.to_parquet(buf, index=False)
    ds = Dataset(version=body.version, status="ready", experiment_ids=[], row_count=len(df), created_by=user.id,
                 stats={"source": body.source, "origin": "external_user_supplied", "targets": df.target.value_counts().to_dict(),
                        "slowdown": {"mean": float(df.slowdown.mean()), "max": float(df.slowdown.max())}})
    db.add(ds)
    db.flush()
    ds.s3_uri = ObjectStore().put_bytes(f"datasets/imports/{ds.id}/runs.parquet", buf.getvalue())
    audit(db, user, "dataset.import", ds.version, source=body.source)
    db.flush()
    return ds


@router.get("/datasets/{did}", response_model=DatasetOut, tags=["datasets"])
def get_dataset(did: uuid.UUID, db: Session = Depends(get_db), _: User = Depends(viewer)):
    ds = db.get(Dataset, did)
    if ds is None:
        raise HTTPException(404, "dataset not found")
    return ds


@router.get("/datasets/{did}/download", tags=["datasets"])
def download_dataset(did: uuid.UUID, db: Session = Depends(get_db), user: User = Depends(viewer)):
    ds = db.get(Dataset, did)
    if ds is None or ds.status != "ready":
        raise HTTPException(404, "dataset not ready")
    audit(db, user, "dataset.download", ds.version)
    return {"url": ObjectStore().presign_get(ds.s3_uri, 600, f"{ds.version}.parquet"), "expires_in": 600}
