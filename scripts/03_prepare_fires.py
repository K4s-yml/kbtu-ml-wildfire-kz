"""Step 3. Clean FIRMS detections and aggregate to (cell, date).

Input : data/firms/*.csv
Output: data/fires_clean.parquet  (cell_id, date, n_det, max_frp)
"""
import argparse, pathlib, sys
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from common import cell_id
from wildfire.config import load_config

cfg = load_config()
sf = cfg["static_filter"]
GRID_DEG = float(sf["grid_deg"])
STATIC_MIN_DATES = int(sf["min_total_dates"])
WINTER_MIN_DATES = int(sf["min_winter_dates"])
FIT_MAX_YEAR = int(sf["fit_max_year"])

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

f["loc"] = (f["latitude"] // GRID_DEG).astype(int).astype(str) + "_" + (f["longitude"] // GRID_DEG).astype(int).astype(str)
f_tr = f[f["date"].dt.year <= FIT_MAX_YEAR]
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
