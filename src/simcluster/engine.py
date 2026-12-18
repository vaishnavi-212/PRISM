"""Interference simulator - the local stand-in for the AWS experiment nodes.

LOCAL SIMULATION, NOT A MEASUREMENT. It exists so the whole platform (runner, dataset,
training, predictor, scheduler, dashboard) can be run and tested end to end on a laptop.
On the real cluster the runner uses the Kubernetes backend instead and every number comes
from the load generator and Prometheus.

How it works
  * every workload has a hidden demand vector (cpu cores, memory bandwidth, LLC, disk IO,
    memory, network) and every target a hidden sensitivity to contention on each resource
  * contention on a node is total demand / capacity per resource; the slowdown of a target
    grows non-linearly with contention, with its own load, and has node-type quirks
    (c5.large has a smaller cache share, m5.large is more memory-bandwidth bound)
  * neighbours request little CPU (Burstable) but use a lot - the situation the default
    scheduler cannot see
  * observable signals are what Prometheus would show: PSI cpu/memory/io, run-queue wait,
    utilisation, disk and network rates, all with measurement noise
  * models never see the hidden vectors; they only see fingerprints measured by probing,
    exactly like on the real cluster
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .replay import key as replay_key
from .replay import load_replay

RES = ("cpu", "membw", "cache", "io", "mem", "net")

NODE_TYPES = {
    #            cores membw(GB/s) cache(MB) io(MB/s) mem(MB) net(Mbps) speed
    "m5.large": dict(cpu=2.0, membw=9.0, cache=8.0, io=115.0, mem=8192.0, net=10000.0, speed=1.00),
    "c5.large": dict(cpu=2.0, membw=8.0, cache=6.0, io=110.0, mem=4096.0, net=10000.0, speed=0.88),
    "m5.xlarge": dict(cpu=4.0, membw=14.0, cache=12.0, io=140.0, mem=16384.0, net=10000.0, speed=1.00),
}
BACKGROUND = dict(cpu=0.10, membw=0.2, cache=0.5, io=3.0, mem=600.0, net=5.0)   # kubelet, exporters, k3s agent


@dataclass
class Service:
    name: str
    base_ms: float
    sens: dict          # cpu, membw, cache, io
    demand: dict        # per unit of load_frac (targets) or per unit of intensity (neighbours)
    fixed: dict = field(default_factory=dict)    # load-independent demand (memory)


@dataclass
class Profile:
    name: str
    kind: str                     # target | neighbour
    services: list[Service]
    requests: dict                # what the pod spec asks the scheduler for
    graph_edges: list = field(default_factory=list)
    paths: list = field(default_factory=list)   # request types: (weight, [service index chains])
    description: str = ""


def _svc(name, base, sens, demand, mem=100.0):
    s = {"cpu": 0.0, "membw": 0.0, "cache": 0.0, "io": 0.0}
    s.update(sens)
    d = {r: 0.0 for r in RES}
    d.update(demand)
    return Service(name, base, s, d, {"mem": mem})


def _target(name, base, sens, demand, mem, desc):
    return Profile(name, "target", [_svc(name, base, sens, demand, mem)], {"cpu": 0.5, "mem_mb": 512}, description=desc)


def _neighbour(app, n, demand, mem, desc):
    d = {k: v * n for k, v in demand.items()}
    return Profile(f"{app}@{n}", "neighbour", [Service(app, 0.0, {}, {**{r: 0.0 for r in RES}, **d}, {"mem": mem * n})],
                   {"cpu": 0.25 * n, "mem_mb": 256 * n}, description=desc)


def _online_boutique() -> Profile:
    S = [
        _svc("frontend", 3.0, {"cpu": .6, "membw": .2, "cache": .3}, {"cpu": .25, "membw": .2, "cache": .4}, 120),
        _svc("productcatalog", 2.0, {"cpu": .4, "cache": .6}, {"cpu": .12, "membw": .2, "cache": .6}, 60),
        _svc("currency", 1.0, {"cpu": .7}, {"cpu": .10}, 60),
        _svc("cart", 2.0, {"membw": .3, "cache": .9}, {"cpu": .10, "membw": .2, "cache": .4}, 80),
        _svc("recommendation", 4.0, {"cpu": .8, "membw": .4}, {"cpu": .20, "membw": .4, "cache": .5}, 150),
        _svc("ad", 1.5, {"cpu": .5}, {"cpu": .08}, 150),
        _svc("checkout", 3.0, {"cpu": .5, "membw": .2}, {"cpu": .10}, 60),
        _svc("payment", 1.0, {"cpu": .6}, {"cpu": .05}, 60),
        _svc("shipping", 1.5, {"cpu": .5}, {"cpu": .05}, 50),
        _svc("email", 2.0, {"cpu": .4, "io": .3}, {"cpu": .05, "io": 2.0}, 80),
        _svc("redis-cart", 1.0, {"cache": 1.0, "membw": .6}, {"cpu": .08, "membw": .5, "cache": 1.0}, 200),
    ]
    edges = [(0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (0, 6), (0, 8), (6, 7), (6, 9), (6, 2), (6, 3), (6, 1), (6, 8),
             (4, 1), (3, 10)]
    # home page: frontend then (catalog | currency | cart->redis | recommendation->catalog | ad) in parallel
    # checkout: frontend -> checkout -> payment, email, shipping, cart->redis, currency, catalog in sequence
    paths = [(0.7, ("par", [[1], [2], [3, 10], [4, 1], [5]])), (0.3, ("seq", [6, 7, 9, 8, 3, 10, 2, 1]))]
    return Profile("online-boutique", "target", S, {"cpu": 0.8, "mem_mb": 1200}, edges, paths,
                   "11-service microservice demo (call graph used by model C)")


def default_catalog() -> dict[str, Profile]:
    cat = {
        "nginx": _target("nginx", 1.5, {"cpu": .7, "membw": .15, "cache": .35}, {"cpu": .8, "membw": .6, "cache": 1.5, "io": 1, "net": 200}, 60, "static web server"),
        "redis": _target("redis", 0.8, {"cpu": .45, "membw": .6, "cache": 1.0}, {"cpu": .7, "membw": 1.2, "cache": 3.0, "net": 150}, 300, "in-memory key-value store"),
        "probe-cpu": _target("probe-cpu", 6.0, {"cpu": 1.1, "membw": .1, "cache": .2}, {"cpu": .9, "membw": .3, "cache": .5}, 120, "CPU-bound probe app"),
        "probe-mem": _target("probe-mem", 9.0, {"cpu": .3, "membw": 1.2, "cache": .7, "io": .05}, {"cpu": .6, "membw": 2.5, "cache": 3.0}, 700, "memory-bandwidth-bound probe app"),
        "probe-io": _target("probe-io", 12.0, {"cpu": .2, "membw": .1, "cache": .1, "io": 1.3}, {"cpu": .3, "membw": .2, "cache": .3, "io": 45}, 150, "disk-IO-bound probe app"),
        "ml-infer": _target("ml-infer", 14.0, {"cpu": .85, "membw": .55, "cache": .5}, {"cpu": .9, "membw": 1.5, "cache": 2.5}, 600, "model inference service"),
        "online-boutique": _online_boutique(),
    }
    neighbours = [
        ("stress-cpu", (1, 2), {"cpu": .95, "membw": .05, "cache": .2}, 40, "stress-ng CPU workers"),
        ("stress-cache", (1, 2), {"cpu": .9, "membw": .9, "cache": 5.0}, 60, "stress-ng cache thrashing"),
        ("stress-stream", (1, 2), {"cpu": .9, "membw": 3.2, "cache": 3.0}, 300, "stress-ng memory-bandwidth stream"),
        ("stress-vm", (1, 2), {"cpu": .8, "membw": 1.6, "cache": 2.0}, 640, "stress-ng virtual memory"),
        ("stress-hdd", (1, 2), {"cpu": .25, "membw": .2, "io": 55.0}, 60, "stress-ng disk writers"),
        ("net-iperf", (1, 4), {"cpu": .15, "net": 900.0}, 40, "iperf3 network streams"),
        ("numpy-batch", (1, 2), {"cpu": .95, "membw": 2.2, "cache": 3.5}, 400, "numpy matrix batch job"),
    ]
    for app, ns, dem, mem, desc in neighbours:
        for n in ns:
            p = _neighbour(app, n, dem, mem, desc)
            cat[p.name] = p
    return cat


MICRO_STRESSORS = {"cpu": "stress-cpu@1", "membw": "stress-stream@1", "cache": "stress-cache@1", "io": "stress-hdd@1"}


class Simulator:
    def __init__(self, catalog: dict[str, Profile] | None = None):
        self.cat = catalog or default_catalog()
        self.replay = load_replay()

    # ---- demand and contention -----------------------------------------------------
    def demand(self, key: str, load_frac: float | None = None) -> dict:
        p = self.cat[key]
        d = {r: 0.0 for r in RES}
        scale = 1.0 if p.kind == "neighbour" else float(load_frac if load_frac is not None else 0.5)
        for s in p.services:
            for r in RES:
                d[r] += s.demand.get(r, 0.0) * (scale if p.kind == "target" else 1.0)
            d["mem"] += s.fixed.get("mem", 0.0)
        return d

    def contention(self, pods: list[tuple[str, float]], node_type: str) -> dict:
        cap = NODE_TYPES[node_type]
        tot = dict(BACKGROUND)
        for key, lf in pods:
            for r, v in self.demand(key, lf).items():
                tot[r] = tot.get(r, 0.0) + v
        return {r: tot[r] / cap[r] for r in RES} | {"_total": tot}

    # ---- latency model --------------------------------------------------------------
    @staticmethod
    def _service_slowdown(sens: dict, c: dict, node_type: str, lf: float) -> float:
        rho = min(c["cpu"], 2.5)
        t_cpu = sens.get("cpu", 0) * 0.9 * max(0.0, rho - 0.55) ** 1.4
        t_bw = sens.get("membw", 0) * 0.75 * max(0.0, c["membw"] - 0.35) ** 1.2
        t_ca = sens.get("cache", 0) * 0.6 * (1 - math.exp(-1.4 * max(0.0, c["cache"] - 0.45)))
        t_io = sens.get("io", 0) * 0.8 * max(0.0, c["io"] - 0.25) ** 1.2
        if node_type == "c5.large":
            t_ca *= 1.35
        elif node_type == "m5.large":
            t_bw *= 1.10
        inter = 0.3 * t_bw * t_ca
        return 1.0 + (t_cpu + t_bw + t_ca + t_io + inter) * (1.0 + 0.6 * lf * lf)

    def _e2e(self, p: Profile, c: dict, node_type: str, lf: float) -> tuple[float, float]:
        """End-to-end latency (ms) with contention c, and the same with no contention."""
        def lat(i, slow):
            s = p.services[i]
            return s.base_ms * (self._service_slowdown(s.sens, c, node_type, lf) if slow else 1.0)

        def total(slow):
            if not p.paths:
                return lat(0, slow)
            out = 0.0
            for w, (mode, spec) in p.paths:
                if mode == "par":
                    out += w * (lat(0, slow) + max(sum(lat(i, slow) for i in chain) for chain in spec))
                else:
                    out += w * (lat(0, slow) + sum(lat(i, slow) for i in spec))
            return out
        return total(True), total(False)

    def latency(self, target: str, load_frac: float, others: list[tuple[str, float]], node_type: str,
                rng: np.random.Generator) -> dict:
        """Measured latency percentiles of `target` at `load_frac` with `others` on the node."""
        p = self.cat[target]
        c = self.contention([(target, load_frac)] + list(others), node_type)
        e2e, _ = self._e2e(p, c, node_type, load_frac)
        speed = NODE_TYPES[node_type]["speed"]
        queue = 1.0 + 1.2 * load_frac ** 3
        p99_true = e2e * speed * queue
        sd = 0.03
        p99 = p99_true * math.exp(rng.normal(0, sd))
        if rng.random() < 0.02:                            # occasional outlier (GC pause, noisy host)
            p99 *= rng.uniform(1.05, 1.25)
        # Only p99 is measured; other percentiles and node signals remain synthetic.
        if all(lf is None for _, lf in others):
            p99 = self.replay.get(replay_key(target, node_type, load_frac, [n for n, _ in others]), p99)
        p50 = p99 / (2.6 + 0.8 * rng.random()) * (1.0 + 0.1 * load_frac)
        p90 = p50 + 0.6 * (p99 - p50)
        return {"p50_ms": round(p50, 4), "p90_ms": round(p90, 4), "p99_ms": round(p99, 4)}

    # ---- what Prometheus would show ---------------------------------------------------
    def node_signals(self, pods: list[tuple[str, float]], node_type: str, rng: np.random.Generator | None = None) -> dict:
        c = self.contention(pods, node_type)
        tot = c["_total"]
        rho = c["cpu"]
        sig = {
            "cpu_util": min(1.0, rho),
            "mem_util": min(1.0, c["mem"]),
            "psi_cpu": min(1.0, 0.8 * max(0.0, rho - 0.4) ** 1.3),
            "psi_mem": min(1.0, 0.5 * max(0.0, c["membw"] - 0.3) ** 1.3 + 0.3 * max(0.0, c["cache"] - 0.5) + 0.6 * max(0.0, c["mem"] - 0.85)),
            "psi_io": min(1.0, 0.9 * max(0.0, c["io"] - 0.2) ** 1.2),
            "sched_wait": min(1.5, 0.6 * max(0.0, rho - 0.5) ** 1.2),
            "net_mbps": tot["net"],
            "disk_mbps": tot["io"],
        }
        if rng is not None:
            for k in sig:
                scale = 0.01 if k in ("cpu_util", "mem_util", "psi_cpu", "psi_mem", "psi_io", "sched_wait") else 0.03 * max(sig[k], 1.0)
                sig[k] = max(0.0, sig[k] + rng.normal(0, scale))
        return {k: round(v, 5) for k, v in sig.items()}

    # ---- probing a workload (fingerprint) ---------------------------------------------
    def probe(self, key: str, rng: np.random.Generator, node_type: str = "m5.large", load_frac: float = 0.6) -> tuple[dict, dict | None]:
        p = self.cat[key]
        lf = load_frac if p.kind == "target" else None
        idle = self.node_signals([], node_type, rng)
        busy = self.node_signals([(key, lf)], node_type, rng)
        d = self.demand(key, lf)
        cap = NODE_TYPES[node_type]
        fp = {
            "cpu_cores": round(min(d["cpu"], cap["cpu"]) * math.exp(rng.normal(0, 0.04)), 4),
            "mem_mb": round(d["mem"] * math.exp(rng.normal(0, 0.03)), 2),
            "net_mbps": round(d["net"] * math.exp(rng.normal(0, 0.05)), 3),
            "disk_mbps": round(d["io"] * math.exp(rng.normal(0, 0.05)), 3),
        }
        for f in ("psi_cpu", "psi_mem", "psi_io", "sched_wait"):
            fp[f] = round(max(0.0, busy[f] - idle[f]), 5)
        graph = None
        if p.kind == "target":
            solo = [self.latency(key, load_frac, [], node_type, rng)["p99_ms"] for _ in range(3)]
            fp["solo_p99_ms"] = round(float(np.median(solo)), 4)
            for r, stressor in MICRO_STRESSORS.items():
                co = [self.latency(key, load_frac, [(stressor, None)], node_type, rng)["p99_ms"] for _ in range(2)]
                fp[f"sens_{r}"] = round(max(0.0, float(np.median(co)) / fp["solo_p99_ms"] - 1.0), 4)
            fp["probe_load_frac"] = load_frac
            fp["probe_node_type"] = node_type
            # service graph as tracing + per-pod usage would report it
            base_total = sum(s.base_ms for s in p.services)
            graph = {"nodes": [{"name": s.name,
                                "cpu_cores": round(s.demand.get("cpu", 0) * load_frac * math.exp(rng.normal(0, 0.05)), 4),
                                "mem_mb": round(s.fixed.get("mem", 0), 1),
                                "latency_share": round(s.base_ms / base_total, 4)} for s in p.services],
                     "edges": [list(e) for e in p.graph_edges]}
        return fp, graph
