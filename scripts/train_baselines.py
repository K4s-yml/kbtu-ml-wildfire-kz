import json
import pathlib
import pandas as pd
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss

FEATURES = [
    "lat", "lon", "month", "day_of_year",
    "temp_mean", "temp_max", "humidity_min", "humidity_mean",
    "wind_max", "precip_sum", "soil_moisture",
    "precip_7d", "precip_14d", "precip_30d",
    "temp_7d_mean", "humidity_7d_mean", "days_without_rain",
]


def eval_preds(y_true, y_prob):
    return {
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "brier": round(float(brier_score_loss(y_true, y_prob)), 4),
    }


def main():
    df = pd.read_parquet("data/dataset.parquet")
    df["year"] = pd.to_datetime(df["date"]).dt.year
    tr = df[df["year"] <= 2021]
    va = df[df["year"].isin([2022, 2023])]
    y_tr, y_va = tr["fire_next_3d"].values, va["fire_next_3d"].values

    results = {}

    clim = tr.groupby(["cell_id", "month"])["fire_next_3d"].mean().rename("p_clim")
    p_clim = va.merge(clim, on=["cell_id", "month"], how="left")["p_clim"].fillna(y_tr.mean()).values
    results["climatology_cell_month"] = eval_preds(y_va, p_clim)

    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300, n_jobs=-1))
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

    pathlib.Path("reports").mkdir(exist_ok=True)
    with open("reports/baseline_metrics.json", "w") as f:
        json.dump(results, f, indent=2)

    for name, m in results.items():
        print(f"{name:24s} | PR-AUC: {m['pr_auc']:.4f} | ROC-AUC: {m['roc_auc']:.4f} | Brier: {m['brier']:.4f}")


if __name__ == "__main__":
    main()
