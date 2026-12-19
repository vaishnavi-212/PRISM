"""Request and response bodies (Pydantic v2). These generate the OpenAPI document."""
from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from runner.plan import PlanIn

Role = Literal["admin", "researcher", "viewer"]


class Orm(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class LoginIn(BaseModel):
    email: str = Field(max_length=255)
    password: str = Field(min_length=1, max_length=200)


class TokenOut(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    expires_in: int
    user: UserOut


class RefreshIn(BaseModel):
    refresh_token: str


class UserOut(Orm):
    id: uuid.UUID
    email: str
    role: Role
    is_active: bool
    created_at: datetime


class UserIn(BaseModel):
    email: str = Field(pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$", max_length=255)
    password: str = Field(min_length=10, max_length=200)
    role: Role = "viewer"


class UserPatch(BaseModel):
    role: Role | None = None
    is_active: bool | None = None
    password: str | None = Field(default=None, min_length=10, max_length=200)


class WorkloadIn(BaseModel):
    name: str = Field(pattern=r"^[a-z0-9][a-z0-9\-]{0,60}(@[0-9]{1,2})?$")
    kind: Literal["target", "neighbour"]
    image: str | None = Field(default=None, max_length=255)
    resources: dict[str, Any] = Field(default_factory=dict)
    slo_p99_ms: float | None = Field(default=None, gt=0)
    description: str | None = Field(default=None, max_length=500)


class FingerprintOut(Orm):
    id: uuid.UUID
    features: dict
    graph: dict | None
    node: str | None
    backend: str
    collected_at: datetime


class WorkloadOut(Orm):
    id: uuid.UUID
    name: str
    kind: str
    image: str | None
    resources: dict
    slo_p99_ms: float | None
    description: str | None
    created_at: datetime
    fingerprint: FingerprintOut | None = None


class ExperimentIn(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    backend: Literal["sim", "kubernetes"] = "sim"
    plan: PlanIn


class ExperimentOut(Orm):
    id: uuid.UUID
    name: str
    plan: dict
    plan_hash: str
    backend: str
    status: str
    planned_runs: int
    done_runs: int
    failed_runs: int
    error: str | None
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None


class RunOut(BaseModel):
    id: uuid.UUID
    experiment_id: uuid.UUID
    kind: str
    target: str
    node: str
    node_type: str | None
    load_frac: float
    neighbours: list[str]
    repeat: int
    p50_ms: float | None
    p90_ms: float | None
    p99_ms: float | None
    solo_p99_ms: float | None
    slowdown: float | None
    signals: dict
    status: str
    error: str | None
    created_at: datetime


class DatasetIn(BaseModel):
    experiment_ids: list[uuid.UUID] = Field(min_length=1, max_length=50)
    version: str | None = Field(default=None, pattern=r"^[a-zA-Z0-9._-]{1,40}$")


class DatasetOut(Orm):
    id: uuid.UUID
    version: str
    status: str
    s3_uri: str | None
    row_count: int
    experiment_ids: list
    stats: dict
    created_at: datetime


class TrainIn(BaseModel):
    family: Literal["A", "B", "C", "D"]
    dataset_id: uuid.UUID
    feature_level: Literal["full", "no_psi", "fingerprint_only"] = "full"
    hyperparameters: dict[str, Any] = Field(default_factory=dict)
    protocols: list[Literal["random", "loao", "lono"]] = Field(default=["random", "loao", "lono"])


class EvaluationOut(Orm):
    protocol: str
    mae: float | None
    spearman: float | None
    pairwise_acc: float | None
    coverage_90: float | None
    n: int


class ModelOut(Orm):
    id: uuid.UUID
    family: str
    name: str
    version: int
    dataset_id: uuid.UUID
    status: str
    s3_uri: str | None
    params: dict
    feature_level: str
    is_active: bool
    train_seconds: float | None
    error: str | None
    created_at: datetime
    evaluations: list[EvaluationOut] = []


class DecisionOut(BaseModel):
    id: int
    pod_name: str
    workload: str | None
    model_id: uuid.UUID | None
    candidates: list
    chosen_node: str | None
    latency_ms: float
    fallback: bool
    reason: str | None
    at: datetime
    outcome: dict | None = None


class PodIn(BaseModel):
    dataset_id: uuid.UUID | None = None
    category: str | None = None
    workload: str = Field(max_length=120)
    load_frac: float = Field(default=0.6, ge=0.05, le=1.0)
    scheduler: Literal["prism-scheduler", "default-scheduler"] = "prism-scheduler"
    name: str | None = Field(default=None, pattern=r"^[a-z0-9][a-z0-9\-]{0,60}$")


class AbTestIn(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    sequences: int = Field(default=20, ge=2, le=100)
    targets_per_sequence: int = Field(default=3, ge=1, le=6)
    neighbours_per_sequence: int = Field(default=3, ge=0, le=8)
    seed: int = 42


class JobOut(Orm):
    id: uuid.UUID
    kind: str
    payload: dict
    status: str
    attempts: int
    result: dict
    error: str | None
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None


class Page(BaseModel):
    items: list[Any]
    next_cursor: str | None = None


TokenOut.model_rebuild()
