import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from simcluster.live import Stream


class StreamTest(unittest.TestCase):
    def test_autonomous_placements_without_registry(self):
        with tempfile.TemporaryDirectory() as tmp, patch("simcluster.live.ROOT", Path(tmp)):
            stream = Stream()
            for tick in range(1, 201):
                stream.step()
                snapshot = stream.snapshot
                self.assertIsNone(snapshot["gpu"])
                self.assertEqual(len(snapshot["events"]), min(tick, 40))
                event = snapshot["events"][0]
                self.assertEqual(event["id"], tick)
                self.assertAlmostEqual(event["slowdown"], event["p99"] / event["solo"])
                node = next(n for n in snapshot["nodes"] if n["name"] == event["node"])
                self.assertIn(event["target"], node["pods"])

    def test_controls_shared_across_local_ports(self):
        from fastapi.testclient import TestClient

        from simcluster.live import app

        with tempfile.TemporaryDirectory() as tmp, patch("simcluster.live.ROOT", Path(tmp)), TestClient(app) as client:
            dashboard = {"Origin": "http://localhost:8080"}
            simulator = {"Origin": "http://127.0.0.1:8081"}
            self.assertEqual(client.post("/control", json={"action": "pause"}).status_code, 403)
            paused = client.post("/control", headers=dashboard, json={"action": "pause"}).json()
            self.assertTrue(paused["paused"])
            client.post("/control", headers=simulator, json={"action": "submit", "workload": "redis", "load": .75})
            latest = client.get("/state", headers=dashboard).json()["events"][0]
            self.assertEqual(latest["id"], paused["events"][0]["id"] + 1)
            self.assertEqual((latest["target"], latest["load"]), ("redis", .75))
            self.assertEqual(latest["costs"][latest["node"]], min(latest["costs"].values()))
            self.assertEqual(client.post("/control", headers=dashboard, json={"action": "submit", "load": 3}).status_code, 422)
            self.assertFalse(client.post("/control", headers=simulator, json={"action": "play"}).json()["paused"])

    def test_original_and_pressure_share_snapshot_and_noise(self):
        from simcluster.scoring import default_scores

        self.assertEqual(default_scores(.5, .25), {"NodeResourcesFit": 62.5, "NodeResourcesBalancedAllocation": 75})
        with tempfile.TemporaryDirectory() as tmp, patch("simcluster.live.ROOT", Path(tmp)):
            stream = Stream()
            outcomes = set()
            for _ in range(60):
                stream.step()
                e = stream.history[0]
                original = e["original"]
                self.assertEqual(set(e["scores"]), set(e["costs"]))
                self.assertEqual(original["node"], max(e["scores"], key=lambda n: (e["scores"][n], n)))
                self.assertAlmostEqual(original["slowdown"], original["p99"] / original["solo"])
                if e["node"] == original["node"]:
                    self.assertEqual(e["p99"], original["p99"])
                    self.assertEqual(e["solo"], original["solo"])
                outcomes.add((e["p99"] < original["p99"], e["p99"] > original["p99"]))
            self.assertEqual(len(outcomes), 3)
