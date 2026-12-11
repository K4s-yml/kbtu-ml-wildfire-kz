import hashlib
import json
import pathlib
import sys
import pandas as pd
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wildfire.config import load_config

FEATURES = [
    "lat", "lon", "month", "day_of_year",
    "temp_mean", "temp_max", "humidity_min", "humidity_mean",
    "wind_max", "precip_sum", "soil_moisture",
    "precip_7d", "precip_14d", "precip_30d",
    "temp_7d_mean", "humidity_7d_mean", "days_without_rain",
]
STATIC_FEATURES = [
    "lc_tree", "lc_shrub", "lc_grass", "lc_crop", "lc_built", "lc_bare", "lc_water",
    "ndvi_mean", "ndvi_max", "evi_mean", "elev_mean", "slope_mean",
    "dist_built_km", "dist_water_km",
]


def file_sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def eval_preds(y_true, y_prob):
    return {
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "brier": round(float(brier_score_loss(y_true, y_prob)), 4),
    }


def main():
    cfg = load_config()
    tr_start, tr_end = cfg["years"]["train"]
    va_start, va_end = cfg["years"]["val"]

    ds_path = pathlib.Path("data/dataset.parquet")
    ds_hash = file_sha256(ds_path)

    df = pd.read_parquet(ds_path)
    df["year"] = pd.to_datetime(df["date"]).dt.year
    tr = df[(df["year"] >= tr_start) & (df["year"] <= tr_end)]
    va = df[(df["year"] >= va_start) & (df["year"] <= va_end)]
    y_tr, y_va = tr["fire_next_3d"].values, va["fire_next_3d"].values

    results = {
        "_meta": {
            "dataset_path": str(ds_path),
            "dataset_sha256": ds_hash,
            "dataset_rows": int(len(df)),
            "train_years": [tr_start, tr_end],
            "val_years": [va_start, va_end],
            "static_filter": cfg["static_filter"],
        }
    }

    clim = tr.groupby(["cell_id", "month"])["fire_next_3d"].mean().rename("p_clim")
    p_clim = va.merge(clim, on=["cell_id", "month"], how="left")["p_clim"].fillna(y_tr.mean()).values
    results["climatology_cell_month"] = eval_preds(y_va, p_clim)

    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300))
    lr.fit(tr[FEATURES], y_tr)
    results["logistic_regression"] = eval_preds(y_va, lr.predict_proba(va[FEATURES])[:, 1])

    lgbm = lgb.LGBMClassifier(
        n_estimators=400, learning_rate=0.05, num_leaves=63,
        min_child_samples=100, subsample_for_bin=200000,
        n_jobs=-1, random_state=42, verbose=-1,
    )
    lgbm.fit(tr[FEATURES], y_tr)
    results["lightgbm_v1"] = eval_preds(y_va, lgbm.predict_proba(va[FEATURES])[:, 1])

    no_coords = [c for c in FEATURES if c not in ("lat", "lon")]
    lgbm_nc = lgb.LGBMClassifier(
        n_estimators=400, learning_rate=0.05, num_leaves=63,
        min_child_samples=100, subsample_for_bin=200000,
        n_jobs=-1, random_state=42, verbose=-1,
    )
    lgbm_nc.fit(tr[no_coords], y_tr)
    results["lightgbm_no_coords"] = eval_preds(y_va, lgbm_nc.predict_proba(va[no_coords])[:, 1])

    feats_v2 = FEATURES + STATIC_FEATURES
    lgbm_v2 = lgb.LGBMClassifier(
        n_estimators=400, learning_rate=0.05, num_leaves=63,
        min_child_samples=100, subsample_for_bin=200000,
        n_jobs=-1, random_state=42, verbose=-1,
    )
    lgbm_v2.fit(tr[feats_v2], y_tr)
    results["lightgbm_v2"] = eval_preds(y_va, lgbm_v2.predict_proba(va[feats_v2])[:, 1])

    feats_v2_nc = no_coords + STATIC_FEATURES
    lgbm_v2_nc = lgb.LGBMClassifier(
        n_estimators=400, learning_rate=0.05, num_leaves=63,
        min_child_samples=100, subsample_for_bin=200000,
        n_jobs=-1, random_state=42, verbose=-1,
    )
    lgbm_v2_nc.fit(tr[feats_v2_nc], y_tr)
    results["lightgbm_v2_no_coords"] = eval_preds(y_va, lgbm_v2_nc.predict_proba(va[feats_v2_nc])[:, 1])

    pathlib.Path("reports").mkdir(exist_ok=True)
    with open("reports/baseline_metrics.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"dataset_sha256: {ds_hash}")
    for name in ("climatology_cell_month", "logistic_regression", "lightgbm_v1", "lightgbm_no_coords", "lightgbm_v2", "lightgbm_v2_no_coords"):
        m = results[name]
        print(f"{name:24s} | PR-AUC: {m['pr_auc']:.4f} | ROC-AUC: {m['roc_auc']:.4f} | Brier: {m['brier']:.4f}")


if __name__ == "__main__":
    main()
