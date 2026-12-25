import copy
import json
import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from quality_gate import evaluate_gate  # noqa: E402


class TestQualityGate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.final = json.loads((ROOT / "reports" / "final_metrics.json").read_text(encoding="utf-8"))
        cls.baseline = json.loads((ROOT / "reports" / "baseline_metrics.json").read_text(encoding="utf-8"))
        cls.thresholds = json.loads((ROOT / "models" / "risk_thresholds.json").read_text(encoding="utf-8"))

    def test_committed_artifacts_pass_gate(self):
        passed, checks = evaluate_gate(self.final, self.baseline, self.thresholds)
        failed = [name for name, ok, _ in checks if not ok]
        self.assertTrue(passed, f"Unexpected failures: {failed}")

    def test_dataset_sha256_mismatch_fails(self):
        bad_final = copy.deepcopy(self.final)
        bad_final["dataset_sha256"] = "0" * 64
        passed, checks = evaluate_gate(bad_final, self.baseline, self.thresholds)
        self.assertFalse(passed)
        failed = {name for name, ok, _ in checks if not ok}
        self.assertIn("dataset_sha256_match", failed)

    def test_baseline_regression_fails(self):
        bad_final = copy.deepcopy(self.final)
        bad_final["val_2022_2023"]["lightgbm_calibrated"]["pr_auc"] = 0.20
        passed, checks = evaluate_gate(bad_final, self.baseline, self.thresholds)
        self.assertFalse(passed)
        failed = {name for name, ok, _ in checks if not ok}
        self.assertIn("val_beats_baseline_pr_auc", failed)

    def test_worse_calibration_brier_fails(self):
        bad_final = copy.deepcopy(self.final)
        bad_final["test_2024_2025"]["lightgbm_calibrated"]["brier"] = 0.041
        passed, checks = evaluate_gate(bad_final, self.baseline, self.thresholds)
        self.assertFalse(passed)
        failed = {name for name, ok, _ in checks if not ok}
        self.assertIn("calibration_improves_brier", failed)

    def test_leaked_coordinate_feature_fails(self):
        bad_final = copy.deepcopy(self.final)
        bad_final["features"].append("lat")
        passed, checks = evaluate_gate(bad_final, self.baseline, self.thresholds)
        self.assertFalse(passed)
        failed = {name for name, ok, _ in checks if not ok}
        self.assertIn("feature_contract", failed)

    def test_threshold_drift_fails(self):
        bad_thresholds = copy.deepcopy(self.thresholds)
        bad_thresholds["thresholds"]["high_max"] = 0.10
        passed, checks = evaluate_gate(self.final, self.baseline, bad_thresholds)
        self.assertFalse(passed)
        failed = {name for name, ok, _ in checks if not ok}
        self.assertIn("thresholds_sync_and_monotonic", failed)


if __name__ == "__main__":
    unittest.main()
