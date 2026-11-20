"""Step 3. Clean FIRMS detections and aggregate to (cell, date).

Input : data/firms/*.csv   (FIRMS archive download: VIIRS S-NPP 375 m, Kazakhstan, include ALL months,
                            at least Mar-Nov of every year; columns latitude, longitude, acq_date, confidence, frp, [type])
Output: data/fires_clean.parquet  (cell_id, date, n_det, max_frp)

Filters (heuristics; tune after looking at the printed counts):
  * type != 0 (static land source / offshore / volcano) if the column exists
  * confidence 'low' removed
  * static sources (gas flares, plants): ~1 km location with detections on >= STATIC_MIN_DATES dates
    or on >= WINTER_MIN_DATES winter dates (Dec-Feb, when vegetation fires are essentially absent)
Land-cover filtering (WorldCover) is a separate optional step.
Stubble burning is NOT removed: it is counted as fire (state this in the report).
"""
import argparse, pathlib
import pandas as pd
from common import cell_id

STATIC_MIN_DATES = 22
WINTER_MIN_DATES = 2

ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", default="data")
a = ap.parse_args()
d = pathlib.Path(a.data_dir)

files = sorted((d / "firms").glob("*.csv"))
if not files:
    raise SystemExit(f"No CSV files in {d/'firms'}")
f = pd.concat((pd.read_csv(p, dtype={"confidence": str}) for p in files), ignore_index=True)
f["date"] = pd.to_datetime(f["acq_date"]).dt.normalize()
n0 = len(f)
print(f"raw detections: {n0}")

if "type" in f.columns:
    f = f[f["type"].fillna(0).astype(int) == 0]
    print(f"after type==0: {len(f)}")
conf = f["confidence"].astype(str).str.lower()
f = f[conf.isin(["n", "nominal", "h", "high"]) | pd.to_numeric(conf, errors="coerce").ge(30)]
print(f"after confidence filter: {len(f)}")

f["loc"] = (f["latitude"] // 0.02).astype(int).astype(str) + "_" + (f["longitude"] // 0.02).astype(int).astype(str)
f_tr = f[f["date"].dt.year <= 2021]
per = f_tr.groupby("loc").agg(n_dates=("date", "nunique"))
per["winter_dates"] = f_tr[f_tr["date"].dt.month.isin([12, 1, 2])].groupby("loc")["date"].nunique()
per["winter_dates"] = per["winter_dates"].fillna(0)
static = per[(per.n_dates >= STATIC_MIN_DATES) | (per.winter_dates >= WINTER_MIN_DATES)].index
print(f"static-source locations removed: {len(static)}; detections removed: {f['loc'].isin(static).sum()}")
f = f[~f["loc"].isin(static)]

f["cell_id"] = cell_id(f["latitude"].to_numpy(), f["longitude"].to_numpy())
out = f.groupby(["cell_id", "date"]).agg(n_det=("date", "size"), max_frp=("frp", "max")).reset_index()
out.to_parquet(d / "fires_clean.parquet", index=False)
print(f"kept {len(f)} detections ({len(f)/n0:.0%}) -> {len(out)} (cell, date) fire records")
