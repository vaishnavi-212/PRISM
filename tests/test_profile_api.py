"""Backend-only integration checks. No database or cluster access."""
import json
import unittest
import uuid
from unittest.mock import MagicMock

import pandas as pd
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.deps import researcher
from api.routers.physical import router
from prism_core.training_source import require_measured
from prism_ml.physical.data import ROOT
from worker.jobs import build_dataset_frame


class BackendTests(unittest.TestCase):
    def test_training_source(self):
        stats = {"collection_backend": "kubernetes"}
        for source in ({}, {"collection_backend": "sim"}, {"origin": "sdcbench_proxy"}):
            with self.assertRaises(ValueError):
                require_measured(source)
        for bad in (["sim"], ["kubernetes", "sim"], [None], []):
            with self.assertRaises(ValueError):
                require_measured(stats, pd.DataFrame({"collection_backend": bad}))
        require_measured(stats, pd.DataFrame({"collection_backend": ["kubernetes"]}))

    def test_source_guard(self):
        ids = [uuid.uuid4(), uuid.uuid4()]
        db = MagicMock()
        db.execute.return_value.all.return_value = [(ids[0], "sim"), (ids[1], "kubernetes")]
        with self.assertRaisesRegex(ValueError, "collection backend"):
            build_dataset_frame(db, ids)

    def test_api(self):
        app = FastAPI()
        app.include_router(router)
        client = TestClient(app)
        self.assertIn(client.post("/physical/rank", json=[]).status_code, (401, 403))
        app.dependency_overrides[researcher] = lambda: None
        self.assertEqual(client.post("/physical/rank", json=[]).status_code, 422)
        approval = ROOT / "approved.json"
        if approval.exists():
            meta = json.loads(approval.read_text())
            nodes = json.loads((ROOT / "models" / meta["version"] / "example.json").read_text())
            result = client.post("/physical/rank", json=nodes).json()
            self.assertFalse(result["fallback"], result)
            self.assertEqual(result["family"], meta["family"])
            nodes[0]["eligible"] = False
            nodes[1]["features"]["solo"] = -1
            result = client.post("/physical/rank", json=nodes).json()
            self.assertTrue(result["fallback"])
            self.assertEqual(result["node"], nodes[1]["node"])
