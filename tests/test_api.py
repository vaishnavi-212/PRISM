"""Control-plane API: auth, RBAC, validation, the experiment -> dataset -> model workflow, audit, errors."""
import time
from datetime import UTC

import pytest

from worker.main import run_once

API = "/api/v1"


# ---------------------------------------------------------------------------- auth
def test_health_and_readiness(client):
    assert client.get("/healthz").json() == {"ok": True}
    r = client.get("/readyz")
    assert r.status_code == 200 and r.json()["database"] and r.json()["object_storage"]


def test_login_failure_is_401_problem_json(client):
    from api.security import login_limiter
    login_limiter.reset()
    r = client.post(f"{API}/auth/login", json={"email": "admin@prism.local", "password": "wrong"})
    assert r.status_code == 401
    assert r.headers["content-type"].startswith("application/problem+json")
    body = r.json()
    assert body["status"] == 401 and body["request_id"]


def test_login_rate_limit(client):
    from api.security import login_limiter
    login_limiter.reset()
    codes = [client.post(f"{API}/auth/login", json={"email": "x@y.z", "password": "bad"}).status_code for _ in range(7)]
    assert codes[:5] == [401] * 5 and 429 in codes[5:]
    login_limiter.reset()


def test_refresh_token_rotates_and_cannot_be_reused(client):
    from api.security import login_limiter
    login_limiter.reset()
    t = client.post(f"{API}/auth/login", json={"email": "viewer@prism.local", "password": "viewer-pass"}).json()
    r1 = client.post(f"{API}/auth/refresh", json={"refresh_token": t["refresh_token"]})
    assert r1.status_code == 200
    r2 = client.post(f"{API}/auth/refresh", json={"refresh_token": t["refresh_token"]})
    assert r2.status_code == 401
    me = client.get(f"{API}/auth/me", headers={"Authorization": f"Bearer {r1.json()['access_token']}"})
    assert me.json()["email"] == "viewer@prism.local"


def test_requests_without_or_with_bad_token_are_rejected(client):
    assert client.get(f"{API}/workloads").status_code == 401
    assert client.get(f"{API}/workloads", headers={"Authorization": "Bearer nope"}).status_code == 401


def test_expired_token_rejected(client):
    from datetime import datetime, timedelta

    import jwt

    from prism_core.settings import get_settings
    tok = jwt.encode({"sub": "00000000-0000-0000-0000-000000000000", "role": "admin", "typ": "access",
                      "exp": datetime.now(UTC) - timedelta(minutes=1)}, get_settings().jwt_secret, algorithm="HS256")
    r = client.get(f"{API}/workloads", headers={"Authorization": f"Bearer {tok}"})
    assert r.status_code == 401 and "expired" in r.json()["detail"]


# ---------------------------------------------------------------------------- RBAC
@pytest.mark.parametrize("method,path,body", [
    ("post", "/workloads", {"name": "x-new", "kind": "target"}),
    ("post", "/experiments", {"name": "x", "plan": {"targets": ["redis"], "neighbour_mixes": [["stress-cpu@1"]], "nodes": ["exp-1"]}}),
    ("post", "/datasets", {"experiment_ids": ["00000000-0000-0000-0000-000000000000"]}),
    ("post", "/models/train", {"family": "A", "dataset_id": "00000000-0000-0000-0000-000000000000"}),
    ("post", "/cluster/pods", {"workload": "redis"}),
    ("post", "/abtests", {"name": "x"}),
])
def test_viewer_cannot_write(client, viewer_h, method, path, body):
    assert getattr(client, method)(API + path, json=body, headers=viewer_h).status_code == 403


@pytest.mark.parametrize("path", ["/users", "/audit"])
def test_admin_only_endpoints(client, researcher_h, admin_h, path):
    assert client.get(API + path, headers=researcher_h).status_code == 403
    assert client.get(API + path, headers=admin_h).status_code == 200


def test_viewer_can_read(client, viewer_h):
    for p in ["/workloads", "/experiments", "/runs", "/datasets", "/models", "/decisions", "/overview", "/jobs"]:
        assert client.get(API + p, headers=viewer_h).status_code == 200, p


def test_admin_user_management(client, admin_h):
    r = client.post(f"{API}/users", json={"email": "new@prism.local", "password": "short"}, headers=admin_h)
    assert r.status_code == 422
    r = client.post(f"{API}/users", json={"email": "New@prism.local", "password": "long-enough-pw", "role": "researcher"}, headers=admin_h)
    assert r.status_code == 201 and r.json()["email"] == "new@prism.local"
    assert client.post(f"{API}/users", json={"email": "new@prism.local", "password": "long-enough-pw"}, headers=admin_h).status_code == 409
    uid = r.json()["id"]
    assert client.patch(f"{API}/users/{uid}", json={"is_active": False}, headers=admin_h).json()["is_active"] is False
    me = client.get(f"{API}/auth/me", headers=admin_h).json()
    assert client.patch(f"{API}/users/{me['id']}", json={"role": "viewer"}, headers=admin_h).status_code == 409


# ------------------------------------------------------------------- validation
def test_workload_name_validation(client, researcher_h):
    assert client.post(f"{API}/workloads", json={"name": "Bad Name", "kind": "target"}, headers=researcher_h).status_code == 422
    assert client.post(f"{API}/workloads", json={"name": "redis", "kind": "target"}, headers=researcher_h).status_code == 409


def test_experiment_rejects_unknown_workloads(client, researcher_h):
    r = client.post(f"{API}/experiments", headers=researcher_h, json={"name": "bad", "plan": {
        "targets": ["redis"], "neighbour_mixes": [["does-not-exist@1"]], "nodes": ["exp-1"]}})
    assert r.status_code == 422 and "does-not-exist@1" in r.json()["detail"]
    r = client.post(f"{API}/experiments", headers=researcher_h, json={"name": "bad", "plan": {
        "targets": ["stress-cpu@1"], "neighbour_mixes": [["stress-cpu@1"]], "nodes": ["exp-1"]}})
    assert r.status_code == 422


# ------------------------------------------------------------- end-to-end workflow
def test_runs_are_recorded_with_signals_and_slowdowns(client, viewer_h, trained):
    page = client.get(f"{API}/runs?experiment_id={trained['experiment']['id']}&kind=coloc&limit=10", headers=viewer_h).json()
    assert len(page["items"]) == 10 and page["next_cursor"]
    r = page["items"][0]
    assert r["slowdown"] > 0.5 and set(r["signals"]) >= {"psi_cpu", "psi_mem", "psi_io", "sched_wait"}
    nxt = client.get(f"{API}/runs?experiment_id={trained['experiment']['id']}&kind=coloc&limit=10&cursor={page['next_cursor']}", headers=viewer_h).json()
    assert {x["id"] for x in nxt["items"]}.isdisjoint({x["id"] for x in page["items"]})
    s = client.get(f"{API}/runs/summary", headers=viewer_h).json()
    assert s["total"] > 0 and sum(s["histogram"]["counts"]) == s["total"]


def test_resume_does_not_duplicate_runs(client, researcher_h, trained):
    from sqlalchemy import func, select

    from prism_core.db import session_scope
    from prism_core.models import Run
    eid = trained["experiment"]["id"]
    with session_scope() as s:
        before = s.scalar(select(func.count()).select_from(Run).where(Run.experiment_id == eid))
    import uuid

    from runner.execute import run_experiment
    run_experiment(uuid.UUID(eid))
    with session_scope() as s:
        after = s.scalar(select(func.count()).select_from(Run).where(Run.experiment_id == eid))
    assert before == after


def test_evaluations_and_leaderboard(client, viewer_h, trained):
    model = trained["model"]
    protos = {e["protocol"] for e in model["evaluations"]}
    assert protos == {"random", "loao", "lono"}
    lb = client.get(f"{API}/evaluations/leaderboard?protocol=loao", headers=viewer_h).json()
    assert lb["items"][0]["model_id"] == model["id"]
    det = client.get(f"{API}/models/{model['id']}/evaluation/loao", headers=viewer_h).json()
    assert len(det["folds"]) == 4 and len(det["scatter"]) > 10


def test_only_one_active_model(client, researcher_h, trained, monkeypatch):
    # Same isolated simulation fixture as conftest.trained.
    monkeypatch.setattr("prism_core.training_source.BACKEND", "sim")
    ds = trained["dataset"]
    m2 = client.post(f"{API}/models/train", json={"family": "A", "dataset_id": ds["id"], "protocols": ["random"]}, headers=researcher_h).json()
    run_once()
    a = client.post(f"{API}/models/{trained['model']['id']}/activate", headers=researcher_h)
    assert a.status_code == 200 and a.json()["is_active"]
    b = client.post(f"{API}/models/{m2['id']}/activate", headers=researcher_h)
    assert b.status_code == 200
    models = client.get(f"{API}/models", headers=researcher_h).json()
    assert [m["id"] for m in models if m["is_active"]] == [m2["id"]]
    client.post(f"{API}/models/{trained['model']['id']}/activate", headers=researcher_h)


def test_presigned_download(client, viewer_h, trained):
    r = client.get(f"{API}/datasets/{trained['dataset']['id']}/download", headers=viewer_h)
    assert r.status_code == 200 and "X-Amz-Signature" in r.json()["url"]


def test_dataset_needs_runs(client, researcher_h):
    e = client.post(f"{API}/experiments", headers=researcher_h, json={"name": "empty", "plan": {
        "targets": ["redis"], "neighbour_mixes": [["stress-cpu@1"]], "nodes": ["exp-1"]}}).json()
    r = client.post(f"{API}/datasets", json={"experiment_ids": [e["id"]]}, headers=researcher_h)
    assert r.status_code == 422


def test_pause_then_cancel(client, researcher_h):
    e = client.post(f"{API}/experiments", headers=researcher_h, json={"name": "pausable", "plan": {
        "targets": ["redis"], "neighbour_mixes": [["stress-cpu@1"]], "nodes": ["exp-1"], "load_fracs": [0.4]}}).json()
    assert client.post(f"{API}/experiments/{e['id']}/pause", headers=researcher_h).status_code == 409
    client.post(f"{API}/experiments/{e['id']}/start", headers=researcher_h)
    assert client.post(f"{API}/experiments/{e['id']}/pause", headers=researcher_h).json()["status"] == "paused"
    run_once()   # the job sees "paused" and stops without running anything
    got = client.get(f"{API}/experiments/{e['id']}", headers=researcher_h).json()
    assert got["status"] == "paused" and got["done_runs"] == 0
    assert client.post(f"{API}/experiments/{e['id']}/cancel", headers=researcher_h).json()["status"] == "cancelled"


def test_audit_log_records_actions(client, admin_h, trained):
    items = client.get(f"{API}/audit?limit=200", headers=admin_h).json()["items"]
    actions = {i["action"] for i in items}
    assert {"auth.login", "experiment.create", "experiment.start", "dataset.create", "model.train", "model.activate"} <= actions


def test_jobs_listing(client, viewer_h, trained):
    jobs = client.get(f"{API}/jobs?limit=200", headers=viewer_h).json()["items"]
    kinds = {j["kind"] for j in jobs if j["status"] == "done"}
    assert {"probe", "experiment", "dataset", "train"} <= kinds


def test_openapi_document(client):
    o = client.get(f"{API}/openapi.json").json()
    assert o["info"]["version"] == "1.0.0" and len(o["paths"]) >= 35


def test_websocket_requires_token(client, viewer_h):
    from starlette.websockets import WebSocketDisconnect
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect(f"{API}/ws/events?token=bad") as ws:
            ws.receive_json()
    tok = viewer_h["Authorization"].split()[1]
    with client.websocket_connect(f"{API}/ws/events?token={tok}") as ws:
        assert ws.receive_json()["type"] == "hello"


def test_unknown_route_is_problem_json(client, viewer_h):
    r = client.get(f"{API}/nope", headers=viewer_h)
    assert r.status_code == 404 and r.json()["title"] == "Not found"
    time.sleep(0)


def test_interference_heatmap(client, viewer_h, trained):
    h = client.get(f"{API}/runs/heatmap?experiment_id={trained['experiment']['id']}", headers=viewer_h).json()
    assert set(h["targets"]) == {"redis", "probe-cpu", "probe-mem", "ml-infer"}
    assert len(h["mixes"]) == 5 and len(h["cells"]) == 4 * 5
    assert all(c["slowdown"] > 0.5 and c["runs"] == 2 * 2 * 2 for c in h["cells"])
    one = client.get(f"{API}/runs/heatmap?experiment_id={trained['experiment']['id']}&node=exp-1", headers=viewer_h).json()
    assert all(c["runs"] == 2 * 2 for c in one["cells"])


def test_overview_has_activity_and_drift(client, viewer_h, trained):
    o = client.get(f"{API}/overview", headers=viewer_h).json()
    assert len(o["activity"]) == 30
    assert set(o["drift"]) >= {"n", "alarm", "statistic", "threshold"}
