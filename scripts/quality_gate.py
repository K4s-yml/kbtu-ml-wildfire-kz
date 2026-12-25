"""Automated ML quality gate and optional MLflow Registry promotion (@candidate -> @production)."""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from wildfire.model_utils import FEATURES  # noqa: E402


def evaluate_gate(
    final: dict[str, Any],
    baseline: dict[str, Any],
    thresholds_doc: dict[str, Any],
    *,
    min_test_pr_auc: float = 0.25,
    min_test_roc_auc: float = 0.80,
    max_test_brier: float = 0.045,
    min_spatial_roc_auc: float = 0.75,
    min_spatial_pr_auc: float = 0.20,
) -> tuple[bool, list[tuple[str, bool, str]]]:
    checks: list[tuple[str, bool, str]] = []

    def add(name: str, ok: bool, detail: str) -> None:
        checks.append((name, bool(ok), detail))

    base_sha = baseline.get("_meta", {}).get("dataset_sha256", "")
    final_sha = final.get("dataset_sha256", "")
    add(
        "dataset_sha256_match",
        bool(base_sha) and final_sha == base_sha,
        f"final={final_sha[:12]} baseline={base_sha[:12]}",
    )

    feats = final.get("features", [])
    add(
        "feature_contract",
        feats == FEATURES and final.get("n_features") == len(FEATURES),
        f"n_features={final.get('n_features')} expected={len(FEATURES)}",
    )

    f_thr = final.get("thresholds", {})
    t_thr = thresholds_doc.get("thresholds", {})
    thr_vals = [f_thr.get("low_max"), f_thr.get("moderate_max"), f_thr.get("high_max")]
    thr_monotonic = all(isinstance(v, (int, float)) for v in thr_vals) and (
        0.0 < thr_vals[0] < thr_vals[1] < thr_vals[2] < 1.0
    )
    add(
        "thresholds_sync_and_monotonic",
        f_thr == t_thr and thr_monotonic,
        f"thresholds={f_thr}",
    )

    base_lgbm = baseline["lightgbm_v2_no_coords"]
    val_raw = final["val_2022_2023"]["lightgbm_raw"]
    val_cal = final["val_2022_2023"]["lightgbm_calibrated"]
    add(
        "val_beats_baseline_pr_auc",
        val_cal["pr_auc"] >= base_lgbm["pr_auc"],
        f"{val_cal['pr_auc']:.4f} >= {base_lgbm['pr_auc']:.4f}",
    )
    add(
        "val_beats_baseline_roc_auc",
        val_cal["roc_auc"] >= base_lgbm["roc_auc"],
        f"{val_cal['roc_auc']:.4f} >= {base_lgbm['roc_auc']:.4f}",
    )
    add(
        "val_beats_baseline_brier",
        val_cal["brier"] <= base_lgbm["brier"],
        f"{val_cal['brier']:.4f} <= {base_lgbm['brier']:.4f}",
    )

    test_raw = final["test_2024_2025"]["lightgbm_raw"]
    test_cal = final["test_2024_2025"]["lightgbm_calibrated"]
    test_clim = final["test_2024_2025"]["climatology"]
    add(
        "calibration_improves_brier",
        val_cal["brier"] <= val_raw["brier"] and test_cal["brier"] <= test_raw["brier"],
        f"val {val_raw['brier']:.4f}->{val_cal['brier']:.4f}, test {test_raw['brier']:.4f}->{test_cal['brier']:.4f}",
    )

    add(
        "test_pr_auc_gate",
        test_cal["pr_auc"] > test_clim["pr_auc"] and test_cal["pr_auc"] >= min_test_pr_auc,
        f"{test_cal['pr_auc']:.4f} > clim {test_clim['pr_auc']:.4f} & >= {min_test_pr_auc:.2f}",
    )
    add(
        "test_roc_auc_gate",
        test_cal["roc_auc"] > test_clim["roc_auc"] and test_cal["roc_auc"] >= min_test_roc_auc,
        f"{test_cal['roc_auc']:.4f} > clim {test_clim['roc_auc']:.4f} & >= {min_test_roc_auc:.2f}",
    )
    add(
        "test_brier_gate",
        test_cal["brier"] < test_clim["brier"] and test_cal["brier"] <= max_test_brier,
        f"{test_cal['brier']:.4f} < clim {test_clim['brier']:.4f} & <= {max_test_brier:.3f}",
    )

    spatial = final["spatial_block_validation_val"]
    add(
        "spatial_generalization_gate",
        spatial["pooled_unseen_roc_auc"] >= min_spatial_roc_auc
        and spatial["pooled_unseen_pr_auc"] >= min_spatial_pr_auc,
        f"unseen ROC-AUC={spatial['pooled_unseen_roc_auc']:.4f} PR-AUC={spatial['pooled_unseen_pr_auc']:.4f}",
    )

    passed = all(ok for _, ok, _ in checks)
    return passed, checks


def promote_mlflow_model(model_name: str, tracking_uri: str, from_alias: str, to_alias: str) -> str:
    import mlflow
    from mlflow.tracking import MlflowClient

    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)
    mv = client.get_model_version_by_alias(model_name, from_alias)
    client.set_registered_model_alias(model_name, to_alias, mv.version)
    return str(mv.version)


def main() -> int:
    ap = argparse.ArgumentParser(description="Validate final model metrics against baseline and quality gates.")
    ap.add_argument("--final", type=pathlib.Path, default=ROOT / "reports" / "final_metrics.json")
    ap.add_argument("--baseline", type=pathlib.Path, default=ROOT / "reports" / "baseline_metrics.json")
    ap.add_argument("--thresholds", type=pathlib.Path, default=ROOT / "models" / "risk_thresholds.json")
    ap.add_argument("--promote", action="store_true", help="Promote @candidate -> @production in MLflow Registry")
    ap.add_argument("--tracking-uri", default=f"file:{ROOT / 'mlruns'}")
    ap.add_argument("--from-alias", default="candidate")
    ap.add_argument("--to-alias", default="production")
    args = ap.parse_args()

    final = json.loads(args.final.read_text(encoding="utf-8"))
    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    thresholds_doc = json.loads(args.thresholds.read_text(encoding="utf-8"))

    passed, checks = evaluate_gate(final, baseline, thresholds_doc)
    for name, ok, detail in checks:
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {name}: {detail}")

    if not passed:
        print("QUALITY GATE FAILED", file=sys.stderr)
        return 1

    print("QUALITY GATE PASSED")
    if args.promote:
        model_name = final.get("model_name", "wildfire-lgbm-kz")
        version = promote_mlflow_model(model_name, args.tracking_uri, args.from_alias, args.to_alias)
        print(f"Promoted {model_name} v{version}: @{args.from_alias} -> @{args.to_alias}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
