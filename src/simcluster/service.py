"""Simulated cluster service (LOCAL SIMULATION).

Plays the part of the Kubernetes API server + kube-scheduler + Prometheus for the live
scheduling demo when no real cluster is available:

  POST /pods            create a pod; it is scheduled immediately, following kube-scheduler
                        semantics: filter (resources fit), score with NodeResourcesFit
                        (LeastAllocated) + NodeResourcesBalancedAllocation, and - only when
                        schedulerName is prism-scheduler - call the HTTP extender's
                        prioritize verb with real ExtenderArgs JSON (timeout, ignorable, weight)
  GET  /nodes, /pods    cluster state the predictor reads (like the API server + Prometheus)
  GET  /pods/{n}/measure  latency of a running target pod (placement outcome)
  GET  /metrics         node signals in Prometheus text format
On a real cluster none of this runs: kube-scheduler calls the same predictor endpoint.
"""
from __future__ import annotations

import hashlib
import logging
import os
import threading
import time
import uuid

import httpx
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from prism_core.dataset_schedule import costs

from .engine import NODE_TYPES, Simulator
from .scoring import MAX_NODE_SCORE, default_scores

log = logging.getLogger("prism.simcluster")

PRISM_SCHEDULER = "prism-scheduler"
EXTENDER_WEIGHT = 5
MAX_EXTENDER_PRIORITY = 10


def parse_nodes(spec: str) -> list[dict]:
    out = []
    for part in spec.split(","):
        name, typ = part.split("=")
        out.append({"name": name.strip(), "instance_type": typ.strip()})
    return out


class PodIn(BaseModel):
    dataset: dict | None = None
    name: str | None = Field(default=None, max_length=200)
    workload: str
    load_frac: float = Field(default=0.6, ge=0.05, le=1.0)
    scheduler_name: str = "default-scheduler"
    cpu: float | None = Field(default=None, ge=0, le=16)
    mem_mb: float | None = Field(default=None, ge=0, le=65536)


class Cluster:
    def __init__(self, nodes: list[dict], extender_url: str | None, timeout_s: float = 2.0, seed: int = 0):
        self.sim = Simulator()
        self.nodes = {n["name"]: n for n in nodes}
        self.pods: dict[str, dict] = {}
        self.extender_url = extender_url
        self.timeout_s = timeout_s
        self.seed = seed
        self.lock = threading.RLock()
        self.http = httpx.Client(timeout=timeout_s)

    def _rng(self, *parts) -> np.random.Generator:
        h = hashlib.sha256(("|".join(map(str, (self.seed,) + parts))).encode()).digest()
        return np.random.default_rng(int.from_bytes(h[:8], "little"))

    # --- state ------------------------------------------------------------------------
    def pods_on(self, node: str) -> list[dict]:
        return [p for p in self.pods.values() if p["node"] == node]

    def node_view(self, name: str) -> dict:
        n = self.nodes[name]
        cap = NODE_TYPES[n["instance_type"]]
        pods = self.pods_on(name)
        req_cpu = sum(p["requests"]["cpu"] for p in pods)
        req_mem = sum(p["requests"]["mem_mb"] for p in pods)
        # signals change slowly; seed by pod set + a 10 s time bucket so repeated reads agree
        rng = self._rng(name, ",".join(sorted(p["name"] for p in pods)), int(time.time() // 10))
        sig = self.sim.node_signals([(p["workload"], p["load_frac"]) for p in pods], n["instance_type"], rng)
        return {"name": name, "instance_type": n["instance_type"], "cores": cap["cpu"], "mem_gb": cap["mem"] / 1024,
                "allocatable": {"cpu": cap["cpu"] - 0.1, "mem_mb": cap["mem"] - 700},
                "requested": {"cpu": round(req_cpu, 3), "mem_mb": req_mem}, "pod_count": len(pods), "signals": sig}

    # --- scheduling ---------------------------------------------------------------------
    def _fits(self, node: str, req: dict) -> bool:
        v = self.node_view(node)
        return (v["requested"]["cpu"] + req["cpu"] <= v["allocatable"]["cpu"] + 1e-9
                and v["requested"]["mem_mb"] + req["mem_mb"] <= v["allocatable"]["mem_mb"])

    def _default_scores(self, nodes: list[str], req: dict) -> dict[str, dict]:
        out = {}
        for n in nodes:
            v = self.node_view(n)
            cpu_f = (v["requested"]["cpu"] + req["cpu"]) / v["allocatable"]["cpu"]
            mem_f = (v["requested"]["mem_mb"] + req["mem_mb"]) / v["allocatable"]["mem_mb"]
            out[n] = default_scores(cpu_f, mem_f)
        return out

    def _extender(self, pod: dict, nodes: list[str]) -> tuple[dict[str, int], str | None]:
        if not self.extender_url:
            return {}, "no extender configured"
        args = {"Pod": {"metadata": {"name": pod["name"], "uid": pod["uid"], "namespace": "prism-lab",
                                     "labels": {"prism/workload": pod["workload"], "prism/load-frac": str(pod["load_frac"])}},
                        "spec": {"schedulerName": pod["scheduler_name"]}},
                "NodeNames": nodes}
        try:
            r = self.http.post(f"{self.extender_url}/extender/prioritize", json=args)
            r.raise_for_status()
            return {h["Host"]: int(h["Score"]) for h in r.json()}, None
        except Exception as e:   # ignorable: true -> scheduling continues without the extender
            return {}, f"extender ignored: {type(e).__name__}"

    def schedule(self, body: PodIn) -> dict:
        if body.workload not in self.sim.cat:
            raise HTTPException(422, f"unknown workload {body.workload!r}")
        prof = self.sim.cat[body.workload]
        req = {"cpu": body.cpu if body.cpu is not None else prof.requests["cpu"],
               "mem_mb": body.mem_mb if body.mem_mb is not None else prof.requests["mem_mb"]}
        with self.lock:
            name = body.name or f"{body.workload.replace('@', '-')}-{uuid.uuid4().hex[:5]}"
            if name in self.pods:
                raise HTTPException(409, f"pod {name} already exists")
            pod = {"name": name, "uid": str(uuid.uuid4()), "workload": body.workload, "kind": prof.kind,
                   "load_frac": body.load_frac if prof.kind == "target" else None, "requests": req,
                   "scheduler_name": body.scheduler_name, "node": None, "created_at": time.time()}
            t0 = time.perf_counter()
            feasible = [n for n in self.nodes if self._fits(n, req)]
            if not feasible:
                pod["status"] = "Pending"
                pod["reason"] = "Insufficient cpu or memory on every node"
                return pod
            scores = self._default_scores(feasible, req)
            if body.dataset and body.scheduler_name == PRISM_SCHEDULER:
                try:
                    ratios = costs(body.dataset['rows'], body.workload, body.load_frac,
                                   {n:self.nodes[n] for n in feasible}, list(self.pods.values()), body.dataset.get('category'))
                except ValueError as exc:
                    raise HTTPException(422, str(exc)) from exc
                best = min(feasible, key=lambda n: (ratios[n], -sum(scores[n].values()), n))
                pod.update(node=best, status='Running', dataset_costs=ratios, dataset_version=body.dataset['version'],
                           note='Dataset-backed simulated placement', schedule_ms=round((time.perf_counter()-t0)*1000,2))
                self.pods[name] = pod
                return pod
        # The extender is called without holding the lock: it reads /nodes and /pods back
        # from this service, which would otherwise wait for the lock until its 1 s timeout.
        ext, note = ({}, None)
        if body.scheduler_name == PRISM_SCHEDULER:
            ext, note = self._extender(pod, feasible)
        with self.lock:
            if name in self.pods:
                raise HTTPException(409, f"pod {name} already exists")
            feasible = [n for n in feasible if self._fits(n, req)]
            if not feasible:
                pod["status"] = "Pending"
                pod["reason"] = "Insufficient cpu or memory on every node"
                return pod
            scores = {n: scores[n] for n in feasible}
            totals = {}
            for n in feasible:
                e = ext.get(n)
                scores[n]["extender"] = e
                totals[n] = sum(v for k, v in scores[n].items() if k != "extender") + \
                    (e * (MAX_NODE_SCORE // MAX_EXTENDER_PRIORITY) * EXTENDER_WEIGHT if e is not None else 0)
            best = max(feasible, key=lambda n: (totals[n], n))
            pod.update(node=best, status="Running", scores=scores, totals={k: round(v, 2) for k, v in totals.items()},
                       note=note, schedule_ms=round((time.perf_counter() - t0) * 1000, 2))
            self.pods[name] = pod
            return pod

    def measure(self, name: str, repeats: int = 3) -> dict:
        with self.lock:
            p = self.pods.get(name)
            if not p:
                raise HTTPException(404, "no such pod")
            if p["kind"] != "target":
                raise HTTPException(422, "only target pods serve requests")
            node = self.nodes[p["node"]]
            others = [(o["workload"], o["load_frac"]) for o in self.pods_on(p["node"]) if o["name"] != name]
            rng = self._rng("measure", name, ",".join(sorted(o["name"] for o in self.pods_on(p["node"]))))
            co = [self.sim.latency(p["workload"], p["load_frac"], others, node["instance_type"], rng)["p99_ms"] for _ in range(repeats)]
            solo = [self.sim.latency(p["workload"], p["load_frac"], [], node["instance_type"], rng)["p99_ms"] for _ in range(repeats)]
        p99, s = float(np.median(co)), float(np.median(solo))
        return {"pod": name, "node": p["node"], "p99_ms": round(p99, 4), "solo_p99_ms": round(s, 4), "slowdown": round(p99 / s, 4)}


def create_app() -> FastAPI:
    nodes = parse_nodes(os.environ.get("PRISM_SIM_NODES", "exp-1=m5.large,exp-2=c5.large"))
    ext = os.environ.get("PRISM_PREDICTOR_URL", "http://localhost:8100")
    cl = Cluster(nodes, ext, float(os.environ.get("PRISM_EXTENDER_TIMEOUT_S", "2")), int(os.environ.get("PRISM_SIM_SEED", "0")))
    app = FastAPI(title="nn simulated cluster (LOCAL SIMULATION)", version="1.0.0")
    app.state.cluster = cl

    @app.get("/healthz")
    def healthz():
        return {"ok": True, "simulated": True}

    @app.get("/nodes")
    def nodes_():
        with cl.lock:
            return [cl.node_view(n) for n in cl.nodes]

    @app.get("/pods")
    def pods_(node: str | None = None):
        with cl.lock:
            return [p for p in cl.pods.values() if node is None or p["node"] == node]

    @app.post("/pods", status_code=201)
    def create_pod(body: PodIn):
        return cl.schedule(body)

    @app.get("/pods/{name}/measure")
    def measure(name: str):
        return cl.measure(name)

    @app.delete("/pods/{name}", status_code=204)
    def delete(name: str):
        with cl.lock:
            if cl.pods.pop(name, None) is None:
                raise HTTPException(404, "no such pod")

    @app.post("/reset", status_code=204)
    def reset():
        with cl.lock:
            cl.pods.clear()

    @app.get("/workloads")
    def workloads():
        return [{"name": k, "kind": p.kind, "requests": p.requests, "description": p.description} for k, p in cl.sim.cat.items()]

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics():
        lines = ["# HELP prism_sim_node_signal Simulated node signal (PSI, run-queue wait, utilisation)",
                 "# TYPE prism_sim_node_signal gauge"]
        with cl.lock:
            for n in cl.nodes:
                v = cl.node_view(n)
                for k, val in v["signals"].items():
                    lines.append(f'prism_sim_node_signal{{node="{n}",signal="{k}"}} {val}')
                lines.append(f'prism_sim_node_pods{{node="{n}"}} {v["pod_count"]}')
        return "\n".join(lines) + "\n"

    return app


app = create_app() if os.environ.get("PRISM_SIMCLUSTER_AUTOCREATE", "1") == "1" else None
