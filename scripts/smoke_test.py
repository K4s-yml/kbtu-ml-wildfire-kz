"""Smoke test of steps 3-4 on FAKE data (not real weather or fires!).
It only checks the join/label/rolling logic. Run: python3 scripts/smoke_test.py"""
import pathlib, subprocess, sys, tempfile
import numpy as np, pandas as pd

here = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(here))
from common import cell_id

tmp = pathlib.Path(tempfile.mkdtemp())
(tmp / "weather").mkdir(); (tmp / "firms").mkdir()
rng = np.random.default_rng(0)
pts = {"A": (50.2, 70.2), "B": (48.7, 65.3), "C": (45.1, 60.4)}
ids = {k: str(cell_id(*v)[0]) for k, v in pts.items()}
pd.DataFrame({"cell_id": list(ids.values()), "lat": [v[0] for v in pts.values()], "lon": [v[1] for v in pts.values()]}).to_parquet(tmp / "cells.parquet")

dates = pd.date_range("2023-01-01", "2024-12-31")
for k, cid in ids.items():
    for y in (2023, 2024):
        dd = dates[dates.year == y]
        n = len(dd)
        pd.DataFrame({"date": dd, "temp_mean": 15 + rng.normal(0, 5, n), "temp_max": 20.0, "humidity_min": 30.0, "humidity_mean": 50.0,
                      "wind_max": 20.0, "precip_sum": np.where(rng.random(n) < .3, 3.0, 0.0), "soil_moisture": .2,
                      "temp_noon": 20.0, "humidity_noon": 30.0, "wind_noon": 10.0, "cell_id": cid}).to_parquet(tmp / "weather" / f"{cid}_{y}.parquet")

rows = [  # lat, lon, date, confidence, type
    (50.2, 70.2, "2024-07-10", "n", 0),   # real fire in A
    (50.2, 70.2, "2024-07-11", "h", 0),
    (48.7, 65.3, "2024-08-01", "l", 0),   # low confidence -> dropped
    (45.1, 60.4, "2024-06-05", "n", 2),   # type 2 (static) -> dropped
]
rows += [(46.0, 61.0, f"2023-{m:02d}-{dy:02d}", "n", 0) for m in (12, 1, 2) for dy in range(1, 5)]  # flare: winter detections
pd.DataFrame(rows, columns=["latitude", "longitude", "acq_date", "confidence", "type"]).assign(frp=5.0).to_csv(tmp / "firms" / "t.csv", index=False)

for s in ("03_prepare_fires.py", "04_build_dataset.py"):
    subprocess.run([sys.executable, str(here / s), "--data-dir", str(tmp)] + (["--fires-end", "2024-12-31"] if s.startswith("04") else []), check=True)

ds = pd.read_parquet(tmp / "dataset.parquet")
a = ds[ds.cell_id == ids["A"]].set_index("date")
# fire on 10th and 11th -> label 1 for days 7..10 (d+1..d+3 hits 10 or 11), 0 for 11 and later
got = a.loc["2024-07-06":"2024-07-12", "fire_next_3d"].tolist()
assert got == [0, 1, 1, 1, 1, 0, 0], got
assert a.loc["2024-07-09", "fire_next_1d"] == 1 and a.loc["2024-07-08", "fire_next_1d"] == 0
assert ds[ds.cell_id == ids["B"]].fire_next_3d.sum() == 0, "low-confidence detection leaked"
assert ds[ds.cell_id == ids["C"]].fire_next_3d.sum() == 0, "static (type 2) detection leaked"
# rolling feature uses only the past: recompute precip_7d for one date
w = pd.read_parquet(tmp / "weather" / f"{ids['A']}_2024.parquet").set_index("date").precip_sum
w_all = pd.concat([pd.read_parquet(tmp / "weather" / f"{ids['A']}_2023.parquet").set_index("date").precip_sum, w])
exp = w_all.loc["2024-07-02":"2024-07-08"].sum()
assert abs(a.loc["2024-07-08", "precip_7d"] - exp) < 1e-4
assert ds.date.dt.month.between(3, 10).all()
assert "fire_today" not in ds.columns
print("SMOKE TEST OK")
