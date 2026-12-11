"""Step 4. Join weather + fire labels -> one row per (cell, day) with features and targets.

Input : data/cells.parquet, data/<weather-dir>/*.parquet (default weather), data/fires_clean.parquet,
        optional data/cell_static.parquet
Output: data/dataset.parquet
Rules : * features use only days <= d (rolling windows look backwards)
        * target fire_next_3d = a fire record in the same cell on any of d+1, d+2, d+3
        * rows kept: March-October; rows whose d+3 is past the end of fire data are dropped
"""
import argparse, pathlib
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", default="data")
ap.add_argument("--weather-dir", default="weather", help="subfolder of data-dir with weather files (weather_gee for the Earth Engine path)")
ap.add_argument("--fires-end", default=None, help="last date covered by the fire data (default: max date in fires file)")
a = ap.parse_args()
d = pathlib.Path(a.data_dir)

cells = pd.read_parquet(d / "cells.parquet")
w = pd.concat((pd.read_parquet(p) for p in sorted((d / a.weather_dir).glob("*.parquet"))), ignore_index=True)
w = w.sort_values(["cell_id", "date"]).reset_index(drop=True)
for col in [c for c in w.columns if "soil_moisture" in c]:
    w[col] = w[col].clip(lower=0.0)
gaps = w.groupby("cell_id")["date"].diff().dropna().ne(pd.Timedelta(days=1)).sum()
if gaps:
    raise SystemExit(f"{gaps} date gaps in weather series: download consecutive years for every cell")

g = w.groupby("cell_id", sort=False)
for k in (7, 14, 30):
    w[f"precip_{k}d"] = g["precip_sum"].transform(lambda s, k=k: s.rolling(k, min_periods=k).sum())
w["temp_7d_mean"] = g["temp_mean"].transform(lambda s: s.rolling(7, min_periods=7).mean())
w["humidity_7d_mean"] = g["humidity_mean"].transform(lambda s: s.rolling(7, min_periods=7).mean())


def dry_streak(p):
    wet, out, c = (p.to_numpy() >= 1.0), np.zeros(len(p), "int16"), 0
    for i, x in enumerate(wet):
        c = 0 if x else c + 1
        out[i] = c
    return pd.Series(out, index=p.index)


w["days_without_rain"] = g["precip_sum"].transform(dry_streak)

# labels
fires = pd.read_parquet(d / "fires_clean.parquet")
w = w.merge(fires[["cell_id", "date"]].assign(fire_today=1), on=["cell_id", "date"], how="left")
w["fire_today"] = w["fire_today"].fillna(0).astype("int8")
g = w.groupby("cell_id", sort=False)["fire_today"]
w["fire_next_1d"] = g.shift(-1)
w["fire_next_3d"] = np.maximum.reduce([g.shift(-k).fillna(0) for k in (1, 2, 3)])

fires_end = pd.Timestamp(a.fires_end) if a.fires_end else min(fires["date"].max(), w["date"].max())
w = w[w["date"] + pd.Timedelta(days=3) <= fires_end]  # label must be fully observable
w = w[w["date"].dt.month.between(3, 10)].copy()
w["month"], w["day_of_year"] = w["date"].dt.month.astype("int8"), w["date"].dt.dayofyear.astype("int16")
w = w.merge(cells[["cell_id", "lat", "lon"]], on="cell_id", how="left")
static_path = d / "cell_static.parquet"
if static_path.exists():
    w = w.merge(pd.read_parquet(static_path), on="cell_id", how="left")
w["fire_next_1d"] = w["fire_next_1d"].fillna(0).astype("int8")
w["fire_next_3d"] = w["fire_next_3d"].astype("int8")
w = w.drop(columns="fire_today")  # same-day fire is not a feature (would leak)
w.to_parquet(d / "dataset.parquet", index=False)

print(f"rows: {len(w):,}  cells: {w.cell_id.nunique()}  dates: {w.date.min().date()}..{w.date.max().date()}")
print(f"positive share fire_next_3d: {w.fire_next_3d.mean():.2%}   fire_next_1d: {w.fire_next_1d.mean():.2%}")
print("positive share by month:\n", (w.groupby("month").fire_next_3d.mean() * 100).round(2).to_string())
print("NaN share per column (>0 only):\n", w.isna().mean()[lambda s: s > 0].round(4).to_string())
