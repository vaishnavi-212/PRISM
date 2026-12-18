"""Control-plane API (FastAPI): REST under /api/v1 plus a WebSocket at /api/v1/ws/events."""
from __future__ import annotations

import asyncio
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager

import jwt
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from sqlalchemy import text
from starlette.exceptions import HTTPException as StarletteHTTPException

from prism_core import events
from prism_core import logging as nnlog
from prism_core.db import engine
from prism_core.settings import get_settings
from prism_core.storage import ObjectStore

from .routers import alioth, core, lab, ml, physical
from .security import decode_access_token

log = logging.getLogger("prism.api")
REQS = Counter("prism_api_requests_total", "API requests", ["method", "route", "status"])
LAT = Histogram("prism_api_request_seconds", "API latency", ["route"], buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5))


class Hub:
    """Fans PostgreSQL notifications out to connected WebSocket clients."""

    def __init__(self):
        self.clients: set[WebSocket] = set()
        self.loop: asyncio.AbstractEventLoop | None = None
        self.listener: events.Listener | None = None

    def start(self, loop):
        self.loop = loop
        self.listener = events.Listener(self._on_event)
        self.listener.start()

    def stop(self):
        if self.listener:
            self.listener.stop()

    def _on_event(self, ev: dict):
        if self.loop:
            asyncio.run_coroutine_threadsafe(self.broadcast(ev), self.loop)

    async def broadcast(self, ev: dict):
        dead = []
        for ws in list(self.clients):
            try:
                await ws.send_json(ev)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.clients.discard(ws)


def problem(status: int, title: str, detail, request: Request) -> JSONResponse:
    """RFC 9457 problem details."""
    return JSONResponse(status_code=status, media_type="application/problem+json",
                        content={"type": "about:blank", "title": title, "status": status, "detail": detail,
                                 "request_id": getattr(request.state, "request_id", None)})


def create_app() -> FastAPI:
    hub = Hub()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        nnlog.setup(os.environ.get("PRISM_LOG_LEVEL", "INFO"))
        if os.environ.get("PRISM_DISABLE_EVENTS") != "1":
            hub.start(asyncio.get_running_loop())
        yield
        hub.stop()

    s = get_settings()
    app = FastAPI(title="PRISM - control plane API", version="1.0.0",
                  description="Interference-aware scheduling for multi-tenant Kubernetes. All endpoints except "
                              "/healthz, /readyz and /auth/login need a Bearer token.",
                  openapi_url="/api/v1/openapi.json", docs_url="/api/v1/docs", redoc_url=None, lifespan=lifespan)
    app.state.hub = hub
    app.add_middleware(CORSMiddleware, allow_origins=s.cors_origins, allow_credentials=False,
                       allow_methods=["GET", "POST", "PATCH", "DELETE"], allow_headers=["Authorization", "Content-Type", "Idempotency-Key"])

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:16]
        request.state.request_id = rid
        t0 = time.perf_counter()
        response = await call_next(request)
        route = request.scope.get("route")
        path = getattr(route, "path", "unmatched")
        dt = time.perf_counter() - t0
        REQS.labels(request.method, path, str(response.status_code)).inc()
        LAT.labels(path).observe(dt)
        response.headers["X-Request-ID"] = rid
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        if path not in ("/healthz", "/readyz", "/metrics"):
            log.info("%s %s", request.method, request.url.path,
                     extra={"request_id": rid, "path": path, "status": response.status_code, "duration_ms": round(dt * 1000, 2)})
        return response

    @app.exception_handler(StarletteHTTPException)
    async def http_exc(request: Request, exc: StarletteHTTPException):
        titles = {400: "Bad request", 401: "Unauthorized", 403: "Forbidden", 404: "Not found", 409: "Conflict",
                  422: "Unprocessable", 429: "Too many requests", 501: "Not implemented", 503: "Service unavailable"}
        resp = problem(exc.status_code, titles.get(exc.status_code, "Error"), exc.detail, request)
        if exc.headers:
            resp.headers.update(exc.headers)
        return resp

    @app.exception_handler(RequestValidationError)
    async def validation_exc(request: Request, exc: RequestValidationError):
        errs = [{"loc": list(e.get("loc", [])), "msg": e.get("msg")} for e in exc.errors()]
        return problem(422, "Validation failed", errs, request)

    @app.exception_handler(Exception)
    async def unhandled(request: Request, exc: Exception):
        log.exception("unhandled error", extra={"request_id": getattr(request.state, "request_id", None)})
        return problem(500, "Internal error", "unexpected error; quote the request_id when reporting it", request)

    for r in (core.router, lab.router, ml.router, alioth.router, physical.router):
        app.include_router(r, prefix="/api/v1")

    @app.websocket("/api/v1/ws/events")
    async def ws_events(ws: WebSocket):
        # browsers cannot set headers on WebSocket, so the access token comes as ?token=
        token = ws.query_params.get("token", "")
        try:
            decode_access_token(token)
        except jwt.InvalidTokenError:
            await ws.close(code=4401)
            return
        await ws.accept()
        hub.clients.add(ws)
        try:
            await ws.send_json({"type": "hello"})
            while True:
                await ws.receive_text()       # keepalive pings from the client
        except WebSocketDisconnect:
            pass
        finally:
            hub.clients.discard(ws)

    @app.get("/api/v1/meta", tags=["meta"])
    def meta():
        """Public facts the login page needs (no secrets)."""
        st = get_settings()
        return {"name": "PRISM", "full_name": "Predictive Interference-aware Scheduling for Multi-tenant clusters",
                "env": st.env, "cluster_backend": st.cluster_backend,
                "demo_accounts": st.env in ("local", "compose")}

    @app.get("/healthz", include_in_schema=False)
    def healthz():
        return {"ok": True}

    @app.get("/readyz", include_in_schema=False)
    def readyz():
        checks = {}
        try:
            with engine().connect() as c:
                c.execute(text("select 1"))
            checks["database"] = True
        except Exception:
            checks["database"] = False
        checks["object_storage"] = ObjectStore().ok()
        ok = all(checks.values())
        return JSONResponse({"ready": ok, **checks}, status_code=200 if ok else 503)

    @app.get("/metrics", include_in_schema=False)
    def metrics():
        return PlainTextResponse(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return app


app = create_app()
