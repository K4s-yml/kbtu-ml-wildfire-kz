import json
import pathlib
import sys
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wildfire import model_utils as mu
from wildfire.fwi import _dc, _dmc, _ffmc, _indices


class TestFeatureContract(unittest.TestCase):
    def test_no_coords_no_leaks(self):
        mu.assert_no_leakage(mu.FEATURES)
        for c in ("lat", "lon", "cell_id", "date", "fire_next_1d", "fire_next_3d"):
            self.assertNotIn(c, mu.FEATURES)
        self.assertEqual(len(mu.STATIC_FEATURES), 14)

    def test_leak_guard_raises(self):
        with self.assertRaises(ValueError):
            mu.assert_no_leakage(["temp_mean", "fire_next_1d"])


class TestRiskLevels(unittest.TestCase):
    def test_mapping(self):
        t = {"low_max": 0.05, "moderate_max": 0.15, "high_max": 0.35}
        lv = mu.risk_level(np.array([0.0, 0.05, 0.06, 0.15, 0.2, 0.35, 0.9]), t)
        self.assertEqual(list(lv), ["Low", "Low", "Moderate", "Moderate", "High", "High", "Extreme"])


class TestFWI(unittest.TestCase):
    def test_van_wagner_reference_day(self):
        a = lambda x: np.array([float(x)])
        F = _ffmc(a(85), a(17), a(42), a(25), a(0))
        P = _dmc(a(6), a(17), a(42), a(0), 4)
        D = _dc(a(15), a(17), a(0), 4)
        isi, _bui, fwi = _indices(F, P, D, a(25))
        self.assertAlmostEqual(float(F[0]), 87.692, places=2)
        self.assertAlmostEqual(float(P[0]), 8.545, places=2)
        self.assertAlmostEqual(float(D[0]), 19.013, places=1)
        self.assertAlmostEqual(float(isi[0]), 10.853, places=2)
        self.assertAlmostEqual(float(fwi[0]), 10.096, places=2)


class TestThresholdsFile(unittest.TestCase):
    def test_schema_and_monotonic(self):
        p = ROOT / "models" / "risk_thresholds.json"
        if not p.exists():
            self.skipTest("risk_thresholds.json not generated yet")
        j = json.loads(p.read_text())
        self.assertEqual(j["model_name"], "wildfire-lgbm-kz")
        t = j["thresholds"]
        self.assertTrue(0 < t["low_max"] < t["moderate_max"] < t["high_max"] < 1)
        for k in ("metrics_val", "metrics_test"):
            self.assertEqual({"pr_auc", "roc_auc", "brier"}, set(j[k]))


class TestInference(unittest.TestCase):
    def test_bundle_predicts_valid_probabilities(self):
        p = ROOT / "models" / "wildfire_bundle.joblib"
        if not p.exists():
            self.skipTest("bundle not generated yet")
        import joblib
        import pandas as pd
        b = joblib.load(p)
        self.assertNotIn("lat", b.features)
        self.assertNotIn("lon", b.features)
        X = pd.DataFrame([{f: 0.0 for f in b.features}, {f: 1.0 for f in b.features}])
        pr = b.predict_proba(X)
        self.assertEqual(pr.shape, (2,))
        self.assertTrue(((pr >= 0) & (pr <= 1)).all())
        self.assertTrue(set(b.predict_level(X)) <= set(mu.RISK_LEVELS))


if __name__ == "__main__":
    unittest.main()
