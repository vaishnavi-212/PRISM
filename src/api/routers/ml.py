"""Models (registry), evaluations, scheduling decisions, live cluster, online A/B tests, overview."""
from __future__ import annotations

import base64
import binascii
import io
import logging
import uuid
import zipfile
from datetime import UTC, datetime, timedelta

import httpx
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import func, select, update
from sqlalchemy.orm import Session, selectinload

from evaluation.cluster_client import cluster_client
from prism_core import events, training_source
from prism_core.models import AbTest, Dataset, Evaluation, Model, PlacementOutcome, SchedulingDecision, User, Workload
from prism_core.sdcbench import parse_archive
from prism_core.settings import get_settings
from prism_core.storage import ObjectStore
from prism_ml.conformal import PageHinkley
from prism_ml.models import NAMES

from ..deps import audit, enqueue, get_db, researcher, viewer
from ..pagination import paginate
from ..schemas import AbTestIn, DecisionOut, ModelOut, PodIn, TrainIn

router = APIRouter()
log = logging.getLogger("prism.api.models")


# ---------------------------------------------------------------------------------- models
@router.get("/models", response_model=list[ModelOut], tags=["models"])
def list_models(db: Session = Depends(get_db), _: User = Depends(viewer)):
    return db.scalars(select(Model).options(selectinload(Model.evaluations)).order_by(Model.created_at.desc())).all()


@router.post("/models/train", response_model=ModelOut, status_code=202, tags=["models"])
def train(body: TrainIn, db: Session = Depends(get_db), user: User = Depends(researcher)):
    ds = db.get(Dataset, body.dataset_id)
    if ds is None or ds.status != "ready":
        raise HTTPException(422, "dataset not found or not ready")
    if ds.stats.get("origin") == "sdcbench_proxy":
        raise HTTPException(422, "Scheduling-only dataset lacks ML features")
    try:
        training_source.require_measured(ds.stats)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    version = (db.scalar(select(func.max(Model.version)).where(Model.family == body.family)) or 0) + 1
    m = Model(family=body.family, name=NAMES[body.family], version=version, dataset_id=ds.id,
              feature_level=body.feature_level, params={"hyperparameters": body.hyperparameters}, created_by=user.id)
    db.add(m)
    db.flush()
    audit(db, user, "model.train", f"{body.family} v{version}", dataset=ds.version)
    enqueue(db, "train", {"model_id": str(m.id), "protocols": body.protocols}, user, max_attempts=2)
    db.refresh(m)
    return m


@router.get("/models/{mid}", response_model=ModelOut, tags=["models"])
def get_model(mid: uuid.UUID, db: Session = Depends(get_db), _: User = Depends(viewer)):
    m = db.get(Model, mid)
    if m is None:
        raise HTTPException(404, "model not found")
    return m


@router.get("/models/{mid}/evaluation/{protocol}", tags=["models"])
def model_eval_detail(mid: uuid.UUID, protocol: str, db: Session = Depends(get_db), _: User = Depends(viewer)):
    ev = db.scalar(select(Evaluation).where(Evaluation.model_id == mid, Evaluation.protocol == protocol))
    if ev is None:
        raise HTTPException(404, "no evaluation for this protocol")
    return {"protocol": protocol, "mae": ev.mae, "spearman": ev.spearman, "pairwise_acc": ev.pairwise_acc,
            "coverage_90": ev.coverage_90, "n": ev.n, **ev.details}


@router.post("/models/{mid}/activate", response_model=ModelOut, tags=["models"])
def activate(mid: uuid.UUID, db: Session = Depends(get_db), user: User = Depends(researcher)):
    m = db.get(Model, mid)
    if m is None:
        raise HTTPException(404, "model not found")
    if m.status != "ready":
        raise HTTPException(409, "only a trained model can be activated")
    # one transaction: deactivate all, activate this one (partial unique index guarantees one)
    db.execute(update(Model).where(Model.is_active.is_(True)).values(is_active=False))
    db.flush()
    m.is_active = True
    audit(db, user, "model.activate", f"{m.family} v{m.version}", model_id=str(m.id))
    db.commit()
    events.publish("model.activated", {"model_id": str(m.id), "family": m.family, "version": m.version})
    s = get_settings()
    try:   # ask the predictor to reload now; it also polls, so failure here is not fatal
        httpx.post(f"{s.predictor_url}/admin/reload", headers={"X-Admin-Token": s.jwt_secret}, timeout=5)
    except Exception as e:
        log.info("predictor not reachable for immediate reload (it will poll): %s", e)
    db.refresh(m)
    return m


@router.get("/models/{mid}/download", tags=["models"])
def download_model(mid: uuid.UUID, db: Session = Depends(get_db), user: User = Depends(viewer)):
    m = db.get(Model, mid)
    if m is None or not m.s3_uri:
        raise HTTPException(404, "model artifact not available")
    audit(db, user, "model.download", f"{m.family} v{m.version}")
    return {"url": ObjectStore().presign_get(m.s3_uri, 600, f"model-{m.family}-v{m.version}.joblib"), "expires_in": 600}


@router.get("/evaluations/leaderboard", tags=["models"])
def leaderboard(protocol: str = "loao", db: Session = Depends(get_db), _: User = Depends(viewer)):
    q = (select(Model, Evaluation, Dataset.version).join(Evaluation, Evaluation.model_id == Model.id)
         .join(Dataset, Dataset.id == Model.dataset_id).where(Evaluation.protocol == protocol, Model.status == "ready"))
    rows = [{"model_id": str(m.id), "family": m.family, "name": m.name, "version": m.version, "dataset": dv,
             "feature_level": m.feature_level, "is_active": m.is_active, "mae": e.mae, "spearman": e.spearman,
             "pairwise_acc": e.pairwise_acc, "coverage_90": e.coverage_90, "n": e.n,
             "train_seconds": m.train_seconds} for m, e, dv in db.execute(q)]
    rows.sort(key=lambda r: (-(r["pairwise_acc"] or 0), r["mae"] or 9))
    return {"protocol": protocol, "items": rows}


# ------------------------------------------------------------------------------- decisions
def _dec_out(d: SchedulingDecision) -> DecisionOut:
    o = d.outcome
    return DecisionOut(id=d.id, pod_name=d.pod_name, workload=d.workload, model_id=d.model_id, candidates=d.candidates,
                       chosen_node=d.chosen_node, latency_ms=d.latency_ms, fallback=d.fallback, reason=d.reason, at=d.at,
                       outcome={"observed_slowdown": o.observed_slowdown, "observed_p99_ms": o.observed_p99_ms,
                                "predicted_slowdown": o.predicted_slowdown, "predicted_upper": o.predicted_upper,
                                "measured_at": o.measured_at} if o else None)


@router.get("/decisions", tags=["decisions"])
def list_decisions(limit: int = 50, cursor: str | None = None, db: Session = Depends(get_db), _: User = Depends(viewer)):
    q = select(SchedulingDecision).options(selectinload(SchedulingDecision.outcome))
    rows, nxt = paginate(db, q, SchedulingDecision.at, SchedulingDecision.id, limit, cursor, scalars=True)
    return {"items": [_dec_out(d) for d in rows], "next_cursor": nxt}


@router.get("/decisions/{did}", response_model=DecisionOut, tags=["decisions"])
def get_decision(did: int, db: Session = Depends(get_db), _: User = Depends(viewer)):
    d = db.get(SchedulingDecision, did)
    if d is None:
        raise HTTPException(404, "decision not found")
    return _dec_out(d)


# ------------------------------------------------------------------------- live cluster
@router.get("/cluster/nodes", tags=["cluster"])
def nodes(_: User = Depends(viewer)):
    cl = cluster_client()
    try:
        ns = cl.nodes()
        pods = cl.pods()
    except Exception as e:
        raise HTTPException(503, f"cluster unavailable: {e}")
    for n in ns:
        n["pods"] = [p for p in pods if p.get("node") == n["name"]]
    return {"simulated": cl.simulated, "backend": get_settings().cluster_backend, "nodes": ns}


@router.post("/cluster/pods", status_code=201, tags=["cluster"])
def create_pod(body: PodIn, db: Session = Depends(get_db), user: User = Depends(researcher)):
    if db.scalar(select(Workload).where(Workload.name == body.workload)) is None:
        raise HTTPException(422, "unknown workload")
    cl = cluster_client()
    dataset = None
    if body.dataset_id and body.scheduler == 'prism-scheduler':
        if not cl.simulated:
            raise HTTPException(422, 'Dataset scheduling is local simulation only')
        ds = db.get(Dataset, body.dataset_id)
        if not ds or ds.status != 'ready' or not ds.s3_uri:
            raise HTTPException(422, 'Dataset not ready')
        proxy = ds.stats.get('origin') == 'sdcbench_proxy'
        if proxy and body.category not in ds.stats.get('categories', []):
            raise HTTPException(422, 'Select an explicit SDCBench proxy category')
        df = pd.read_parquet(io.BytesIO(ObjectStore().get_bytes(ds.s3_uri)))
        cols = ['category','load_frac','mode','ratio'] if proxy else ['target','node_type','load_frac','neighbours','slowdown']
        if not set(cols).issubset(df.columns):
            raise HTTPException(422, 'Dataset lacks scheduling columns')
        df = df[cols]
        df = df[df.category == body.category] if proxy else df[df.target == body.workload]
        if len(df)>10000:
            raise HTTPException(422, 'Too many matching rows')
        dataset = {'version':ds.version,'category':body.category if proxy else None,'rows':df.to_dict('records')}
    try:
        pod = cl.create_pod(body.workload, body.load_frac, body.scheduler, body.name, dataset=dataset) if dataset else cl.create_pod(body.workload, body.load_frac, body.scheduler, body.name)
    except ValueError as e:
        raise HTTPException(409, str(e))
    except Exception as e:
        raise HTTPException(503, f"cluster unavailable: {e}")
    audit(db, user, "cluster.pod_create", pod["name"], workload=body.workload, scheduler=body.scheduler, node=pod.get("node"))
    if pod.get("status") == "Running" and "@" not in body.workload and cl.simulated and not dataset:
        enqueue(db, "outcomes", {"pods": [pod["name"]]}, user, max_attempts=2)
    return pod


@router.delete("/cluster/pods/{name}", status_code=204, tags=["cluster"])
def delete_pod(name: str, db: Session = Depends(get_db), user: User = Depends(researcher)):
    cluster_client().delete_pod(name)
    audit(db, user, "cluster.pod_delete", name)


@router.post("/cluster/reset", status_code=204, tags=["cluster"])
def reset_cluster(db: Session = Depends(get_db), user: User = Depends(researcher)):
    cluster_client().reset()
    audit(db, user, "cluster.reset", None)


@router.post("/cluster/explain", tags=["cluster"])
def explain(body: PodIn, _: User = Depends(viewer)):
    try:
        r = httpx.post(f"{get_settings().predictor_url}/explain", json={"workload": body.workload, "load_frac": body.load_frac}, timeout=5)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        raise HTTPException(503, f"predictor unavailable: {e}")


@router.get("/predictor/info", tags=["cluster"])
def predictor_info(_: User = Depends(viewer)):
    try:
        return httpx.get(f"{get_settings().predictor_url}/info", timeout=3).json()
    except Exception as e:
        return {"error": f"predictor unavailable: {e}"}


# ---------------------------------------------------------------------------- A/B tests
@router.get("/abtests", tags=["evaluation"])
def list_ab(db: Session = Depends(get_db), _: User = Depends(viewer)):
    rows = db.scalars(select(AbTest).order_by(AbTest.created_at.desc())).all()
    return [{"id": str(a.id), "name": a.name, "status": a.status, "model_id": str(a.model_id) if a.model_id else None,
             "config": a.config, "summary": a.results.get("summary"), "error": a.results.get("error"),
             "created_at": a.created_at} for a in rows]


@router.get("/abtests/{aid}", tags=["evaluation"])
def get_ab(aid: uuid.UUID, db: Session = Depends(get_db), _: User = Depends(viewer)):
    a = db.get(AbTest, aid)
    if a is None:
        raise HTTPException(404, "A/B test not found")
    return {"id": str(a.id), "name": a.name, "status": a.status, "config": a.config, "results": a.results, "created_at": a.created_at}


@router.post("/abtests", status_code=202, tags=["evaluation"])
def create_ab(body: AbTestIn, db: Session = Depends(get_db), user: User = Depends(researcher)):
    if get_settings().cluster_backend != "sim":
        raise HTTPException(501, "online A/B on a real cluster is run with the experiment runner in V1 (see README)")
    active = db.scalar(select(Model).where(Model.is_active.is_(True)))
    if active is None:
        raise HTTPException(409, "activate a model first")
    a = AbTest(name=body.name, model_id=active.id, config=body.model_dump(exclude={"name"}), created_by=user.id)
    db.add(a)
    db.flush()
    audit(db, user, "abtest.create", body.name, model=f"{active.family} v{active.version}")
    enqueue(db, "ab_test", {"ab_test_id": str(a.id)}, user, max_attempts=1)
    return {"id": str(a.id), "status": a.status}


# -------------------------------------------------------------------------------- overview
@router.get("/overview", tags=["overview"])
def overview(db: Session = Depends(get_db), _: User = Depends(viewer)):
    since = datetime.now(UTC) - timedelta(hours=1)
    dq = select(SchedulingDecision).where(SchedulingDecision.at >= since)
    decs = db.scalars(dq).all()
    scored = [d for d in decs if not d.fallback and d.candidates]
    chosen = [next((c["mean"] for c in d.candidates if c["node"] == d.chosen_node), None) for d in scored]
    chosen = [c for c in chosen if c is not None]
    lat = sorted(d.latency_ms for d in decs)
    outs = db.execute(select(PlacementOutcome.observed_slowdown, PlacementOutcome.predicted_upper)
                      .where(PlacementOutcome.predicted_upper.is_not(None))).all()
    active = db.scalar(select(Model).where(Model.is_active.is_(True)))
    last_ab = db.scalar(select(AbTest).where(AbTest.status == "done").order_by(AbTest.created_at.desc()))
    # activity: decisions per 2-minute bucket over the last hour (for the sparkline)
    buckets = [0] * 30
    now_ts = datetime.now(UTC)
    for d in decs:
        i = int((now_ts - d.at).total_seconds() // 120)
        if 0 <= i < 30:
            buckets[29 - i] += 1
    # drift: Page-Hinkley on residuals (measured - predicted mean) of the active model's placements, oldest first
    drift = {"n": 0, "alarm": False, "statistic": 0.0, "threshold": 1.0, "mean_residual": None}
    if active:
        res = db.execute(select(PlacementOutcome.observed_slowdown, PlacementOutcome.predicted_slowdown)
                         .join(SchedulingDecision, SchedulingDecision.id == PlacementOutcome.decision_id)
                         .where(SchedulingDecision.model_id == active.id, PlacementOutcome.predicted_slowdown.is_not(None))
                         .order_by(PlacementOutcome.measured_at)).all()
        ph = PageHinkley(delta=0.02, threshold=1.0, min_samples=10)
        alarm = False
        for obs, pred in res:
            alarm = ph.update(obs - pred) or alarm
        st = ph.state()
        drift = {"n": st["n"], "alarm": alarm, "statistic": round(st["statistic"], 4), "threshold": st["threshold"],
                 "mean_residual": round(st["mean"], 4) if st["n"] else None}
    return {
        "active_model": {"id": str(active.id), "family": active.family, "name": active.name, "version": active.version} if active else None,
        "decisions_last_hour": len(decs),
        "mean_predicted_slowdown": sum(chosen) / len(chosen) if chosen else None,
        "fallback_rate": (sum(d.fallback for d in decs) / len(decs)) if decs else None,
        "extender_p95_ms": lat[int(0.95 * (len(lat) - 1))] if lat else None,
        "interval_coverage": (sum(o <= u for o, u in outs) / len(outs)) if outs else None,
        "outcomes_measured": len(outs),
        "activity": buckets,
        "drift": drift,
        "last_ab": {"name": last_ab.name, **(last_ab.results.get("summary") or {})} if last_ab else None,
        "counts": {k: db.scalar(select(func.count()).select_from(t)) for k, t in
                   (("workloads", Workload), ("models", Model), ("datasets", Dataset), ("decisions", SchedulingDecision))},
    }


# Persist research measurements as a scheduling-only dataset.

class ResearchUpload(BaseModel):
    archive: str = Field(max_length=4000000)
    version: str = Field(pattern=r"^[a-zA-Z0-9._-]{1,40}$")

@router.post("/research/import")
def research_import(body: ResearchUpload, db: Session = Depends(get_db), user: User = Depends(researcher)):
    if db.scalar(select(Dataset).where(Dataset.version == body.version)):
        raise HTTPException(409, 'dataset version exists')
    try:
        scenarios = parse_archive(base64.b64decode(body.archive, validate=True))
    except (ValueError, UnicodeError, binascii.Error, zipfile.BadZipFile, RuntimeError) as exc:
        raise HTTPException(422, str(exc)) from exc
    rows = [{'category': r['category'], 'load_frac': r['load']/100, 'mode': m,
             'ratio': v['mean']/r['modes']['solo']['mean'], 'mean': v['mean'], 'samples': v['samples']}
            for r in scenarios for m,v in r['modes'].items()]
    ds = Dataset(version=body.version, status='ready', experiment_ids=[], row_count=len(rows), created_by=user.id,
                 stats={'origin':'sdcbench_proxy','source':'SDCBench; scalar mean proxy, units unverified', 'categories':sorted({r['category'] for r in rows})})
    db.add(ds)
    db.flush()
    buf = io.BytesIO()
    pd.DataFrame(rows).to_parquet(buf,index=False)
    ds.s3_uri=ObjectStore().put_bytes(f'datasets/imports/{ds.id}/runs.parquet',buf.getvalue())
    audit(db,user,'dataset.import',ds.version)
    return {'id':str(ds.id)}
