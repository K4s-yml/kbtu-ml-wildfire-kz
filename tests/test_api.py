"""API contract test on a tiny synthetic dataset and model. Proves the wiring, not forecast quality."""
import datetime as dt
import json
import os
import pathlib
import sys
import tempfile
import time
import unittest
from unittest import mock

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import requests

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
TMP = pathlib.Path(tempfile.mkdtemp())
os.environ.update(USERS_FILE=str(TMP / "users.json"), SECRET_FILE=str(TMP / "secret"),
                  MODEL_PATH=str(TMP / "bundle.joblib"), DATA_PATH=str(TMP / "dataset.parquet"),
                  LIVE_CACHE=str(TMP / "live"), LIVE_PREWARM="0")

from fastapi.testclient import TestClient  # noqa: E402

from api import auth, live  # noqa: E402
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

    def test_health_says_when_the_model_is_synthetic(self):
        bundle = self.client.app.state.store.bundle
        self.assertFalse(self.client.get("/api/v1/health").json()["demo"])
        with mock.patch.object(bundle, "synthetic", True, create=True):
            self.assertTrue(self.client.get("/api/v1/health").json()["demo"])

    def test_needs_token(self):
        self.assertEqual(self.client.get("/api/v1/predict/grid?date=2024-08-15").status_code, 401)

    def test_grid_and_season(self):
        grid = self.client.get("/api/v1/predict/grid?date=2024-08-15", headers=self.h).json()
        self.assertEqual(len(grid["cells"]), 20)
        self.assertEqual({"cell_id", "lat", "lon", "region", "probability", "risk_level", "actual_fire"},
                         set(grid["cells"][0]))
        days = self.client.get("/api/v1/season?year=2024", headers=self.h).json()["days"]
        t = grid["thresholds"]  # интерфейс красит и считает по ним, поэтому они должны совпадать с risk_level
        for c in grid["cells"]:
            self.assertEqual(c["risk_level"], ["Low", "Moderate", "High", "Extreme"][sum(c["probability"] > x for x in t)])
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

    def test_junk_credentials_are_refused_not_crashed(self):
        token = self.client.get("/api/v1/auth/me", headers={"Authorization": b"Bearer a.\xe9"})
        password = self.client.post("/api/v1/auth/login", content='{"login": "tester", "password": "\\ud800"}',
                                    headers={"Content-Type": "application/json"})
        self.assertEqual((token.status_code, password.status_code), (401, 401))

    def test_bad_coordinates(self):
        self.assertEqual(self.cell(lat=200, lon=70, date="2024-08-15").status_code, 422)
        nan = self.client.post("/api/v1/predict/cell", content='{"lat": NaN, "lon": 70}',
                               headers={**self.h, "Content-Type": "application/json"})
        self.assertEqual(nan.status_code, 422)

    def test_broken_weather_cache(self):
        cells = self.client.app.state.store.cells
        with tempfile.TemporaryDirectory() as d, mock.patch.object(live, "CACHE_DIR", pathlib.Path(d)), \
                mock.patch.object(live.Live, "_fetch", lambda *a: None):
            broken = pathlib.Path(d) / f"{dt.datetime.now(dt.timezone.utc).date()}.parquet"
            broken.write_bytes(b"PAR1 half a file")
            self.assertIsNone(live.Live(cells).get()[1])
            self.assertFalse(broken.exists())

    def test_live_without_internet_says_so_briefly(self):
        def offline(*a):
            raise requests.ConnectionError("HTTPSConnectionPool: url /v1/forecast?latitude=" + "50.25," * 100)

        cells = self.client.app.state.store.cells
        with tempfile.TemporaryDirectory() as d, mock.patch.object(live, "CACHE_DIR", pathlib.Path(d)), \
                mock.patch.object(live, "_get", offline):
            feed = live.Live(cells)
            with self.assertLogs(live.log, "ERROR"):
                feed._fetch(dt.datetime.now(dt.timezone.utc).date(), pathlib.Path(d) / "x.parquet")
            message = feed.get()[2]
        self.assertIn("проверьте интернет", message)
        self.assertLess(len(message), 200)

    def test_live(self):
        today = dt.datetime.now(dt.timezone.utc).date()
        days = [(today - dt.timedelta(45 - i)).isoformat() for i in range(46)]
        values = dict(zip(live.DAILY, (20.0, 28.0, 5.0, 0.0, 25.0, 0.1)))
        daily = {"time": days, **{k: [v] * 46 for k, v in values.items()}}
        daily["precipitation_sum"][-4] = 5.0
        got = live.features(daily, today)
        self.assertEqual((got["days_without_rain"], got["precip_7d"], got["temp_7d_mean"]), (3, 5.0, 20.0))
        self.assertLess(got["humidity_min"], got["humidity_mean"])

        with mock.patch.object(live, "_get", lambda s, p: [{"daily": daily}] * len(p["latitude"].split(","))):
            first = self.client.get("/api/v1/predict/live", headers=self.h)
            self.assertEqual(first.status_code, 503)
            for _ in range(100):
                reply = self.client.get("/api/v1/predict/live", headers=self.h)
                if reply.status_code == 200:
                    break
                time.sleep(0.05)
        cells = reply.json()["cells"]
        self.assertEqual(len(cells), 20)
        self.assertIsNone(cells[0]["actual_fire"])
        detail = self.cell(lat=cells[0]["lat"], lon=cells[0]["lon"]).json()
        self.assertAlmostEqual(detail["probability"], cells[0]["probability"])


if __name__ == "__main__":
    unittest.main()
