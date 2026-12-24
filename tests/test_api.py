"""API contract test on a tiny synthetic dataset and model. Proves the wiring, not forecast quality."""
import datetime as dt
import json
import os
import pathlib
import sys
import tempfile
import unittest

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
TMP = pathlib.Path(tempfile.mkdtemp())
os.environ.update(USERS_FILE=str(TMP / "users.json"), SECRET_FILE=str(TMP / "secret"),
                  MODEL_PATH=str(TMP / "bundle.joblib"), DATA_PATH=str(TMP / "dataset.parquet"))

from fastapi.testclient import TestClient  # noqa: E402

from api import auth  # noqa: E402
from api.server import app  # noqa: E402
from wildfire.model_utils import FEATURES, WildfireModel  # noqa: E402


def setUpModule():
    rng = np.random.default_rng(0)
    cells = json.loads((ROOT / "api" / "geo.json").read_text("utf-8"))["cells"][:20]
    rows = [{"cell_id": f"c{i}", "date": pd.Timestamp("2024-08-10") + pd.Timedelta(days=d), "lat": c[0], "lon": c[1]}
            for d in range(10) for i, c in enumerate(cells)]
    df = pd.DataFrame(rows)
    for f in FEATURES:
        df[f] = rng.random(len(df))
    df["fire_next_3d"] = (df.temp_max > 0.8).astype("int8")
    df.to_parquet(TMP / "dataset.parquet", index=False)
    booster = lgb.train({"objective": "binary", "verbose": -1}, lgb.Dataset(df[FEATURES], df.fire_next_3d), 10)
    joblib.dump(WildfireModel(model=booster), TMP / "bundle.joblib")
    auth.add("tester", "test-password", "Tester")


class ApiContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        cls.client.__enter__()
        got = cls.client.post("/api/v1/auth/login", json={"login": "tester", "password": "test-password"}).json()
        cls.h = {"Authorization": f"Bearer {got['token']}"}

    @classmethod
    def tearDownClass(cls):
        cls.client.__exit__(None, None, None)

    def cell(self, **body):
        return self.client.post("/api/v1/predict/cell", headers=self.h, json=body)

    def test_needs_token(self):
        self.assertEqual(self.client.get("/api/v1/predict/grid?date=2024-08-15").status_code, 401)

    def test_grid_and_season(self):
        grid = self.client.get("/api/v1/predict/grid?date=2024-08-15", headers=self.h).json()
        self.assertEqual(len(grid["cells"]), 20)
        self.assertEqual({"cell_id", "lat", "lon", "region", "probability", "risk_level", "actual_fire"},
                         set(grid["cells"][0]))
        days = self.client.get("/api/v1/season?year=2024", headers=self.h).json()["days"]
        self.assertEqual(len(days), 10)

    def test_cell_matches_grid(self):
        first = self.client.get("/api/v1/predict/grid?date=2024-08-15", headers=self.h).json()["cells"][0]
        got = self.cell(lat=first["lat"], lon=first["lon"], date="2024-08-15").json()
        self.assertEqual(got["cell_id"], first["cell_id"])
        self.assertAlmostEqual(got["probability"], first["probability"])
        self.assertEqual(len(got["top_factors"]), 3)

    def test_errors(self):
        self.assertEqual(self.cell(lat=10, lon=10, date="2024-08-15").status_code, 422)
        self.assertEqual(self.client.get("/api/v1/predict/grid?date=2023-01-01", headers=self.h).status_code, 404)
        self.assertEqual(self.client.get("/api/v1/predict/live", headers=self.h).status_code, 503)


if __name__ == "__main__":
    unittest.main()
