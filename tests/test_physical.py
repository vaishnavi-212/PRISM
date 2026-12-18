"""No database, simulator training rows, downloads or service credentials required after acquisition."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from prism_ml.physical.data import FEATURES, ROOT, SHA, acquire, partition, prepare
from prism_ml.physical.ranking import load, rank


class PhysicalTests(unittest.TestCase):
    def test_partition(self):
        self.assertEqual(partition("A", "B"), partition("B", "A"))
        frame, rejected = prepare(acquire())
        self.assertEqual((len(frame), rejected), (1881, 147))
        self.assertEqual(frame.groupby("pair").split.nunique().max(), 1)
        self.assertFalse(set(FEATURES) & {"slowdown", "pair", "split"})
        self.assertEqual(frame.split.value_counts().to_dict(), dict(train=1126, validation=376, test=379))

    def test_invalid_measurement(self):
        data = acquire()
        data["k80"]["('A3C', 1)"]["null"] = float("nan")
        with self.assertRaises(ValueError):
            prepare(data)

    def test_checksum(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp, patch("prism_ml.physical.data.ROOT", Path(tmp)):
            path = Path(tmp) / "real" / (SHA + ".json")
            path.parent.mkdir()
            path.write_text("{}")
            with self.assertRaises(ValueError):
                acquire()

    def test_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            nodes = [dict(node="busy", eligible=False), dict(node="free", eligible=True)]
            result = rank(nodes, Path(tmp))
            self.assertTrue(result["fallback"])
            self.assertEqual(result["node"], "free")
            self.assertIsNone(rank(nodes[:1], Path(tmp))["node"])

    def test_roundtrip(self):
        import os
        version = os.getenv("PRISM_TEST_PROFILE_VERSION")
        if not version:
            self.skipTest("Run make pipeline for staged artifact checks")
        manifest = json.loads((ROOT / "models" / version / "manifest.json").read_text())
        frame, _ = prepare(acquire())
        valid = frame[frame.split == "validation"]
        for family in "ABCD":
            meta = manifest[family]["artifact"]
            with self.assertRaises(ValueError):
                load(dict(meta, checksum="bad"), ROOT)
            model = load(meta, ROOT)
            pred = model.predict(valid)
            self.assertTrue(np.isfinite(pred).all())
            if family in ("A", "D"):
                x = model.design(valid)
                fitted = model.model
                if family == "A":
                    expected = np.einsum("ij,j->i", x, fitted.coef_) + fitted.intercept_
                else:
                    k = fitted.kernel_(x, fitted.X_train_)
                    expected = np.einsum("ij,j->i", k, fitted.alpha_) * fitted._y_train_std + fitted._y_train_mean
                np.testing.assert_allclose(pred, np.exp(expected), rtol=1e-8)
