"""Uniform client for the live cluster: the simulated cluster service or a real Kubernetes cluster."""
from __future__ import annotations

import json
import subprocess
import time

import httpx

from prism_core.settings import get_settings

PRISM_SCHEDULER = "prism-scheduler"


class SimClusterClient:
    simulated = True

    def __init__(self, url: str | None = None):
        self.url = (url or get_settings().simcluster_url).rstrip("/")
        self.http = httpx.Client(timeout=15)

    def nodes(self) -> list[dict]:
        r = self.http.get(f"{self.url}/nodes")
        r.raise_for_status()
        return r.json()

    def pods(self, node: str | None = None) -> list[dict]:
        r = self.http.get(f"{self.url}/pods", params={"node": node} if node else None)
        r.raise_for_status()
        return r.json()

    def create_pod(self, workload: str, load_frac: float = 0.6, scheduler: str = PRISM_SCHEDULER, name: str | None = None, dataset: dict | None = None) -> dict:
        r = self.http.post(f"{self.url}/pods", json={"workload": workload, "load_frac": load_frac,
                                                    "scheduler_name": scheduler, "name": name, "dataset": dataset})
        if r.status_code >= 400:
            raise ValueError(r.json().get("detail", r.text))
        return r.json()

    def delete_pod(self, name: str) -> None:
        r = self.http.delete(f"{self.url}/pods/{name}")
        if r.status_code not in (204, 404):
            r.raise_for_status()

    def reset(self) -> None:
        self.http.post(f"{self.url}/reset").raise_for_status()

    def measure(self, name: str) -> dict:
        r = self.http.get(f"{self.url}/pods/{name}/measure")
        r.raise_for_status()
        return r.json()

    def ok(self) -> bool:
        try:
            return self.http.get(f"{self.url}/healthz", timeout=2).status_code == 200
        except Exception:
            return False


class KubeClusterClient:
    """Real cluster via kubectl. Pod creation/listing works on any cluster with our labels.

    Outcome measurement on a real cluster needs a load generator per pod; in V1 that is done
    by the experiment runner, not by this client (see README, limitations).
    """
    simulated = False

    def __init__(self, namespace: str | None = None):
        self.ns = namespace or get_settings().k8s_lab_namespace

    def _kubectl(self, *args, input: str | None = None) -> str:
        p = subprocess.run(["kubectl", *args], input=input, capture_output=True, text=True, timeout=60)
        if p.returncode != 0:
            raise RuntimeError(p.stderr.strip())
        return p.stdout

    def nodes(self) -> list[dict]:
        items = json.loads(self._kubectl("get", "nodes", "-l", "prism.lab/role=experiment", "-o", "json"))["items"]
        return [{"name": i["metadata"]["name"],
                 "instance_type": (i["metadata"]["labels"].get("prism.lab/instance-type") or i["metadata"]["labels"].get("node.kubernetes.io/instance-type", "unknown")),
                 "cores": float(i["status"]["capacity"]["cpu"]), "signals": {}} for i in items]

    def pods(self, node: str | None = None) -> list[dict]:
        sel = ["--field-selector", f"spec.nodeName={node}"] if node else []
        items = json.loads(self._kubectl("-n", self.ns, "get", "pods", "-l", "prism/workload", *sel, "-o", "json"))["items"]
        return [{"name": i["metadata"]["name"], "workload": i["metadata"]["labels"]["prism/workload"],
                 "load_frac": float(i["metadata"]["labels"].get("prism/load-frac", "0.6")),
                 "node": i["spec"].get("nodeName"), "status": i["status"].get("phase")} for i in items]

    def create_pod(self, workload: str, load_frac: float = 0.6, scheduler: str = PRISM_SCHEDULER, name: str | None = None) -> dict:
        from runner.k8s.catalog import Catalog
        cat = Catalog()
        name = name or f"{workload.replace('@', '-')}-{int(time.time()) % 100000}"
        if "@" in workload:
            app, n = workload.split("@")
            manifest = cat.neighbour_manifest(app, int(n), name, "live", self.ns, None)
        else:
            manifest = cat.target_manifest(workload, name, "live", self.ns, scheduler_name=scheduler, load_frac=load_frac)
        self._kubectl("apply", "-f", "-", input=manifest)
        for _ in range(60):
            p = [x for x in self.pods() if x["name"].startswith(name)]
            if p and p[0]["node"]:
                return p[0]
            time.sleep(1)
        return {"name": name, "node": None, "status": "Pending"}

    def delete_pod(self, name: str) -> None:
        self._kubectl("-n", self.ns, "delete", "pod", name, "--ignore-not-found")

    def reset(self) -> None:
        self._kubectl("-n", self.ns, "delete", "deploy,pod", "-l", "prism.lab/run=live", "--ignore-not-found")

    def measure(self, name: str) -> dict:
        raise NotImplementedError("outcome measurement on a real cluster is done by the experiment runner in V1")

    def ok(self) -> bool:
        try:
            self._kubectl("version", "--request-timeout=3s")
            return True
        except Exception:
            return False


def cluster_client():
    return SimClusterClient() if get_settings().cluster_backend == "sim" else KubeClusterClient()
