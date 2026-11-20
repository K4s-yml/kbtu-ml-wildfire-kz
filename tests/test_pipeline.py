import hashlib
import json
import pathlib
import sys
import unittest
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from wildfire.config import load_config
from common import cell_id


class TestPipelineContracts(unittest.TestCase):
    def test_config_matches_audit_spec(self):
        cfg = load_config()
        self.assertEqual(cfg["grid"]["n_cells"], 1320)
        self.assertEqual(cfg["years"]["train"], [2012, 2021])
        self.assertEqual(cfg["years"]["val"], [2022, 2023])
        self.assertEqual(cfg["years"]["test"], [2024, 2025])
        self.assertEqual(cfg["static_filter"]["min_total_dates"], 22)
        self.assertEqual(cfg["static_filter"]["min_winter_dates"], 2)
        self.assertEqual(cfg["static_filter"]["fit_max_year"], 2021)

    def test_cell_id_deterministic(self):
        ids = cell_id(np.array([43.25, 51.15]), np.array([76.95, 71.45]))
        self.assertEqual(len(ids), 2)
        self.assertEqual(ids[0], "86_153")

    def test_baseline_metrics_hash_matches_local_dataset(self):
        ds_path = ROOT / "data" / "dataset.parquet"
        metrics_path = ROOT / "reports" / "baseline_metrics.json"
        if not ds_path.exists() or not metrics_path.exists():
            self.skipTest("Local dataset.parquet not present in CI")

        metrics = json.loads(metrics_path.read_text())
        self.assertIn("_meta", metrics)
        h = hashlib.sha256()
        with open(ds_path, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        self.assertEqual(metrics["_meta"]["dataset_sha256"], h.hexdigest())


if __name__ == "__main__":
    unittest.main()
