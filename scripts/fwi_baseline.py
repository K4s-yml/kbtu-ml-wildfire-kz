"""Task 4.2 - Canadian FWI physical baseline vs ML on Val 2022-2023.

NOTE: dataset.parquet has no *_noon columns (scripts/06_gee_to_weather.py documents this);
daily proxies are used: temp_max, humidity_min, wind_max (km/h), precip_sum.
Output: reports/fwi_baseline.json (and data/fwi_scores.parquet cache for plots).
Usage : python scripts/fwi_baseline.py
"""
import json
import pathlib
import sys

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from wildfire.config import load_config
from wildfire.fwi import compute_fwi
from wildfire.model_utils import load_dataset, split_by_years, file_sha256, TARGET

COLS = ["cell_id", "date", "temp_max", "humidity_min", "wind_max", "precip_sum", TARGET]


def main():
    cfg = load_config()
    ds = ROOT / "data" / "dataset.parquet"
    df = load_dataset(ds, columns=COLS)
    fw = compute_fwi(df)
    fw.to_parquet(ROOT / "data" / "fwi_scores.parquet", index=False)
    df = df.merge(fw.drop(columns=[]), on=["cell_id", "date"])
    sp = split_by_years(df, cfg)
    res = {"dataset_sha256": file_sha256(ds),
           "inputs": {"temp": "temp_max", "rh": "humidity_min", "wind_kmh": "wind_max",
                      "rain_mm": "precip_sum", "note": "no *_noon columns in dataset; daily proxies"}}
    for split in ("train", "val"):   # test is intentionally not touched here
        y = sp[split][TARGET].values
        res[split] = {c: {"pr_auc": round(float(average_precision_score(y, sp[split][c])), 4),
                          "roc_auc": round(float(roc_auc_score(y, sp[split][c])), 4)}
                      for c in ("fwi", "isi", "bui", "ffmc", "dmc", "dc")}
        res[split]["prevalence"] = round(float(y.mean()), 4)
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "fwi_baseline.json").write_text(json.dumps(res, indent=2))
    v = res["val"]
    print(f"Val 2022-2023 | prevalence {v['prevalence']}")
    for c in ("fwi", "isi", "bui", "ffmc", "dmc", "dc"):
        print(f"  {c:5s} PR-AUC {v[c]['pr_auc']:.4f}  ROC-AUC {v[c]['roc_auc']:.4f}")


if __name__ == "__main__":
    main()
