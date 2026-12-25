"""Synthetic model and data, so the interface can be shown without the team's files.

    python -m api.demo      writes data/demo/ (start it with demo.bat)

Nothing here is a forecast: features are generated and the "fires" are invented.
"""
import json
import pathlib
import sys

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from wildfire.model_utils import FEATURES, STATIC_FEATURES, WildfireModel, load_thresholds  # noqa: E402

OUT = ROOT / "data" / "demo"


def main():
    rng = np.random.default_rng(1)
    cells = json.loads((ROOT / "api" / "geo.json").read_text("utf-8"))["cells"]
    lat, lon = np.array([c[0] for c in cells]), np.array([c[1] for c in cells])
    dates = pd.date_range("2024-08-01", "2024-08-31")
    n, m = len(cells), len(dates)
    df = pd.DataFrame({"cell_id": np.tile([f"{int(a // 0.5)}_{int(o // 0.5)}" for a, o in zip(lat, lon)], m),
                       "date": dates.repeat(n), "lat": np.tile(lat, m), "lon": np.tile(lon, m)})
    # plausible August ranges, so the weather card does not show nonsense
    ranges = {"temp_mean": (18, 28), "temp_max": (24, 39), "temp_7d_mean": (18, 28), "humidity_min": (12, 45),
              "humidity_mean": (25, 65), "humidity_7d_mean": (25, 65), "wind_max": (8, 38), "precip_sum": (0, 2),
              "precip_7d": (0, 12), "precip_14d": (0, 25), "precip_30d": (0, 50), "soil_moisture": (0.05, 0.3),
              "elev_mean": (0, 900), "slope_mean": (0, 8), "dist_built_km": (0, 90), "dist_water_km": (0, 40)}
    for f in FEATURES:
        lo, hi = ranges.get(f, (0, 1))
        df[f] = (lo + (hi - lo) * rng.random(n * m)).astype("float32")
    df["month"], df["day_of_year"] = df.date.dt.month, df.date.dt.day_of_year
    df["days_without_rain"] = rng.integers(0, 25, n * m).astype("float32")
    # smooth spatial pattern, so the map shows areas instead of noise
    wave = (np.sin(df.lat * 0.9) + np.sin(df.lon * 0.35) + 2) / 4
    df["lc_crop"] = (0.8 * wave + 0.2 * df.lc_crop).astype("float32")
    for f in STATIC_FEATURES:  # местность у ячейки одна на все дни
        df[f] = np.tile(df[f].values[:n], m)
    rest = [f for f in STATIC_FEATURES if f.startswith("lc_") and f != "lc_crop"]  # доли покрова в сумме 100 %
    share = df[rest].values / df[rest].values.sum(axis=1, keepdims=True)
    df[rest] = (share * (1 - df.lc_crop.values[:, None])).astype("float32")
    df["fire_next_3d"] = (rng.random(n * m) < df.lc_crop ** 6 * 0.6).astype("int8")
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT / "dataset.parquet", index=False)
    booster = lgb.train({"objective": "binary", "verbose": -1, "seed": 1}, lgb.Dataset(df[FEATURES], df.fire_next_3d), 30)
    bundle = WildfireModel(model=booster, thresholds=load_thresholds())
    bundle.synthetic = True  # по этой метке интерфейс показывает плашку «ДЕМО», как бы его ни запустили
    joblib.dump(bundle, OUT / "wildfire_bundle.joblib")


if __name__ == "__main__":
    main()
