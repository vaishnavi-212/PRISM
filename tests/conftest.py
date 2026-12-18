"""Test setup: a real PostgreSQL database (PRISM_TEST_DATABASE_URL) and S3 mocked in-process by moto."""

import os
import secrets

os.environ.setdefault("PRISM_TEST_DATABASE_URL", "postgresql+psycopg://prism:prism@localhost:5432/prism_test")
os.environ["PRISM_DATABASE_URL"] = os.environ["PRISM_TEST_DATABASE_URL"]
os.environ.update({"AWS_ACCESS_KEY_ID": "test", "AWS_SECRET_ACCESS_KEY": "test", "AWS_DEFAULT_REGION": "us-east-1",
                   "PRISM_S3_BUCKET": "prism-test", "PRISM_S3_ENDPOINT": "", "PRISM_CLUSTER_BACKEND": "sim",
                   "PRISM_JWT_SECRET": secrets.token_urlsafe(48), "PRISM_ADMIN_EMAIL": "admin@prism.local",
                   "PRISM_ADMIN_PASSWORD": "admin-pass-123", "PRISM_DISABLE_EVENTS": "1", "PRISM_PREDICTOR_AUTOCREATE": "0",
                   "PRISM_SIMCLUSTER_AUTOCREATE": "0", "PRISM_PREDICTOR_URL": "http://127.0.0.1:9", "PRISM_SIM_SECONDS_PER_RUN": "0"})

import pytest  # noqa: E402
from moto import mock_aws  # noqa: E402
from sqlalchemy import text  # noqa: E402

from prism_core.db import engine, reset_engine  # noqa: E402
from prism_core.models import Base  # noqa: E402
from prism_core.settings import reset_settings  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def aws():
    with mock_aws():
        from prism_core.storage import ObjectStore
        ObjectStore().ensure_bucket()
        yield


@pytest.fixture(scope="session", autouse=True)
def database(aws):
    reset_settings()
    reset_engine()
    with engine().begin() as c:
        c.execute(text("DROP SCHEMA public CASCADE; CREATE SCHEMA public;"))
    Base.metadata.create_all(engine())
    from prism_core.seed import seed
    seed(demo_users=True, backend="sim")
    yield
    reset_engine()


@pytest.fixture(scope="session")
def client(database):
    from fastapi.testclient import TestClient

    from api.main import create_app
    with TestClient(create_app()) as c:
        yield c


def _login(client, email, pw):
    from api.security import login_limiter
    login_limiter.reset()
    r = client.post("/api/v1/auth/login", json={"email": email, "password": pw})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


@pytest.fixture(scope="session")
def admin_h(client):
    return _login(client, "admin@prism.local", "admin-pass-123")


@pytest.fixture(scope="session")
def researcher_h(client):
    return _login(client, "researcher@prism.local", "researcher-pass")


@pytest.fixture(scope="session")
def viewer_h(client):
    return _login(client, "viewer@prism.local", "viewer-pass")


@pytest.fixture(scope="session")
def trained(client, researcher_h):
    """probe -> experiment -> dataset -> train B -> activate, all through the API and the worker."""
    r = client.post("/api/v1/workloads/probe-all", headers=researcher_h)
    assert r.status_code == 202 and len(r.json()["jobs"]) >= 10
    from worker.main import run_once
    run_once()
    wl = client.get("/api/v1/workloads", headers=researcher_h).json()
    assert all(w["fingerprint"] for w in wl)

    plan = {"targets": ["redis", "probe-cpu", "probe-mem", "ml-infer"],
            "neighbour_mixes": [["stress-cpu@1"], ["stress-cache@2"], ["stress-stream@2"], ["stress-hdd@1"], ["numpy-batch@1"]],
            "load_fracs": [0.3, 0.7], "nodes": ["exp-1", "exp-2"], "repeats": 2, "solo_repeats": 2}
    e = client.post("/api/v1/experiments", json={"name": "test-campaign", "plan": plan}, headers=researcher_h)
    assert e.status_code == 201, e.text
    exp = e.json()
    assert exp["status"] == "draft" and exp["planned_runs"] == 4 * 2 * 2 * (2 + 5 * 2)
    dup = client.post("/api/v1/experiments", json={"name": "test-campaign", "plan": plan}, headers=researcher_h)
    assert dup.status_code == 409
    assert client.post(f"/api/v1/experiments/{exp['id']}/start", headers=researcher_h).json()["status"] == "queued"
    assert client.post(f"/api/v1/experiments/{exp['id']}/start", headers=researcher_h).status_code == 409
    run_once()
    exp = client.get(f"/api/v1/experiments/{exp['id']}", headers=researcher_h).json()
    assert exp["status"] == "done" and exp["done_runs"] == exp["planned_runs"]

    d = client.post("/api/v1/datasets", json={"experiment_ids": [exp["id"]], "version": "test-v1"}, headers=researcher_h)
    assert d.status_code == 202
    run_once()
    ds = client.get(f"/api/v1/datasets/{d.json()['id']}", headers=researcher_h).json()
    assert ds["status"] == "ready" and ds["row_count"] == 4 * 2 * 2 * (2 + 5 * 2)
    assert ds["s3_uri"].startswith("s3://prism-test/datasets/test-v1/")

    # Production must reject the simulator. Exercise the legacy worker integration
    # in the isolated test DB and mocked S3 only, retaining explicit sim labels.
    from unittest.mock import patch
    rejected = client.post("/api/v1/models/train", json={"family": "B", "dataset_id": ds["id"]}, headers=researcher_h)
    assert rejected.status_code == 422 and "Kubernetes" in rejected.text
    with patch("prism_core.training_source.BACKEND", "sim"):
        m = client.post("/api/v1/models/train", json={"family": "B", "dataset_id": ds["id"]}, headers=researcher_h)
        assert m.status_code == 202 and m.json()["status"] == "training"
        run_once()
    model = client.get(f"/api/v1/models/{m.json()['id']}", headers=researcher_h).json()
    assert model["status"] == "ready", model["error"]
    return {"experiment": exp, "dataset": ds, "model": model}


