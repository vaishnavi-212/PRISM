"""Self-running, interactive local PRISM demonstration."""
import asyncio
import logging
from collections import deque
from contextlib import asynccontextmanager, suppress
from copy import deepcopy
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from prism_ml.physical.data import FEATURES, ROOT, acquire, prepare
from prism_ml.physical.ranking import rank
from simcluster.engine import NODE_TYPES, Simulator
from simcluster.scoring import default_scores

INTERVAL = 3


class Stream:
    def __init__(self):
        self.sim = Simulator()
        self.sim.replay = {}
        self.rng = np.random.default_rng(42)
        self.history = deque(maxlen=40)
        self.tick = 0
        self.interval = INTERVAL
        self.paused = False
        self.lock = asyncio.Lock()
        self.wake = asyncio.Event()
        self.nodes = [("exp-1", "m5.large"), ("exp-2", "c5.large"), ("exp-3", "m5.xlarge")]
        self.pods = {name: [] for name, _ in self.nodes}
        self.targets = [k for k, p in self.sim.cat.items() if p.kind == "target"]
        self.stress = [k for k, p in self.sim.cat.items() if p.kind == "neighbour"]
        self.groups = []
        self.snapshot = {}

    def preload(self):
        frame, _ = prepare(acquire())
        self.groups = [g for _, g in frame[frame.split == "test"].groupby(["gpu", "victim"]) if len(g) >= 2]
        self.counts = frame.split.value_counts().to_dict()

    def replay(self):
        block = self.groups[(self.tick - 1) % len(self.groups)]
        choices = [dict(node=r["neighbor"], features=r, eligible=True) for r in block[FEATURES].to_dict("records")]
        result = rank(choices)
        return dict(**result, gpu=block.iloc[0].gpu, victim=block.iloc[0].victim,
                    observed=block.set_index("neighbor").slowdown.to_dict(), counts=self.counts)

    def measure(self, target, load, option, rng):
        _, node, kind, peers = option
        solo = float(np.median([self.sim.latency(target, load, [], kind, rng)["p99_ms"] for _ in range(5)]))
        p99 = self.sim.latency(target, load, peers, kind, rng)["p99_ms"]
        return dict(node=node, solo=solo, p99=p99, slowdown=p99 / solo)

    def step(self, workload=None, offered=None):
        self.tick += 1
        target = workload or self.targets[(self.tick - 1) % len(self.targets)]
        load = offered or float(self.rng.integers(35, 96)) / 100
        options = []
        scores = {}
        for name, kind in self.nodes:
            active = [p for p in self.pods[name] if p[2] > self.tick]
            self.pods[name] = active
            if not any(p[1] is None for p in active):
                active.append((str(self.rng.choice(self.stress)), None, self.tick + int(self.rng.integers(2, 6))))
            peers = [(k, f) for k, f, _ in active]
            requests = [self.sim.cat[k].requests for k, _ in peers + [(target, load)]]
            cap = NODE_TYPES[kind]
            cpu = sum(r["cpu"] for r in requests) / cap["cpu"]
            mem = sum(r["mem_mb"] for r in requests) / cap["mem"]
            if cpu > 1 or mem > 1:
                continue
            scores[name] = sum(default_scores(cpu, mem).values())
            pressure = self.sim.contention(peers + [(target, load)], kind)
            cost = max(pressure[k] for k in ("cpu", "membw", "cache", "io", "mem"))
            options.append((cost, name, kind, peers))
        # At most six simultaneous targets across eight cores, plus three stressors.
        # Score the same pre-placement snapshot twice with identical random draws.
        # Only the pressure policy advances state, preserving the live stream.
        original = max(options, key=lambda o: (scores[o[1]], o[1]))
        baseline = self.measure(target, load, original, deepcopy(self.rng))
        prism = self.measure(target, load, min(options), self.rng)
        self.pods[prism["node"]].append((target, load, self.tick + int(self.rng.integers(3, 7))))
        self.history.appendleft(dict(id=self.tick, target=target, load=load, manual=bool(workload),
                                     **prism, original=baseline, scores=scores,
                                     costs={n: v for v, n, _, _ in options}))
        nodes = []
        for name, kind in self.nodes:
            running = [(k, f) for k, f, _ in self.pods[name]]
            nodes.append(dict(name=name, kind=kind, pods=[k for k, _ in running],
                              **self.sim.node_signals(running, kind)))
        gpu = None
        try:
            if not self.groups and self.tick % 20 == 1 and (ROOT / "approved.json").exists():
                self.preload()
            if self.groups:
                gpu = self.replay()
        except Exception:
            logging.exception("GPU replay unavailable")
        self.snapshot = dict(nodes=nodes, events=list(self.history), gpu=gpu)

    def view(self):
        return dict(self.snapshot, paused=self.paused, interval=self.interval, targets=self.targets)


async def loop(stream):
    while True:
        try:
            await asyncio.wait_for(stream.wake.wait(), timeout=stream.interval)
            stream.wake.clear()
        except TimeoutError:
            async with stream.lock:
                if not stream.paused:
                    await asyncio.to_thread(stream.step)


@asynccontextmanager
async def lifespan(app):
    stream = Stream()
    app.state.stream = stream
    for _ in range(12):
        stream.step()
    task = asyncio.create_task(loop(stream))
    try:
        yield
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


@app.get("/")
def page():
    return FileResponse(Path(__file__).with_name("live.html"))


@app.get("/state")
def state():
    return app.state.stream.view()


ORIGINS = [f"http://{host}:{port}" for host in ("localhost", "127.0.0.1") for port in (8080, 8081)]
app.add_middleware(CORSMiddleware, allow_origins=ORIGINS, allow_methods=["GET", "POST"], allow_headers=["Content-Type"])


class Control(BaseModel):
    action: Literal["pause", "play", "speed", "submit"]
    interval: Literal[1, 3, 6] = 3
    workload: str = Field(default="redis", max_length=32)
    load: float = Field(default=0.85, ge=0.1, le=1)


@app.post("/control")
async def control(command: Control, request: Request):
    if request.headers.get("origin") not in ORIGINS:
        raise HTTPException(403, "Local dashboards only")
    stream = app.state.stream
    async with stream.lock:
        if command.action == "submit":
            if command.workload not in stream.targets:
                raise HTTPException(422, "Unknown workload")
            await asyncio.to_thread(stream.step, command.workload, command.load)
        elif command.action == "speed":
            stream.interval = command.interval
        else:
            stream.paused = command.action == "pause"
        stream.wake.set()
        return stream.view()
