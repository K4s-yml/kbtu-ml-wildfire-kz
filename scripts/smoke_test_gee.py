"""Smoke test of steps 6 -> 3 -> 4 (Earth Engine path) on FAKE data. Run: python3 scripts/smoke_test_gee.py
It does NOT test Earth Engine itself (needs your account): only the conversion/cleaning/merge logic."""
import pathlib, subprocess, sys, tempfile
import numpy as np, pandas as pd

here = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(here))
from common import cell_id
import importlib.util
spec = importlib.util.spec_from_file_location("conv", here / "06_gee_to_weather.py")
conv = importlib.util.module_from_spec(spec); spec.loader.exec_module(conv)

assert abs(conv.rh(20.0, 20.0) - 100) < 1e-6 and 28 < conv.rh(30.0, 10.0) < 30  # Magnus sanity

tmp = pathlib.Path(tempfile.mkdtemp()); (tmp / "gee").mkdir(); (tmp / "firms").mkdir()
rng = np.random.default_rng(1)
pts = {"A": (50.2, 70.2), "B": (48.7, 65.3), "C": (45.1, 60.4), "D": (52.3, 75.1)}
ids = {k: str(cell_id(*v)[0]) for k, v in pts.items()}
pd.DataFrame({"cell_id": list(ids.values()), "lat": [v[0] for v in pts.values()], "lon": [v[1] for v in pts.values()]}).to_parquet(tmp / "cells.parquet")

dates = pd.date_range("2023-01-01", "2024-12-31")
frames = []
for k, cid in ids.items():
    n = len(dates)
    t = 283 + 15 * np.sin((dates.dayofyear.to_numpy() - 100) / 365 * 2 * np.pi) + rng.normal(0, 2, n)
    f = pd.DataFrame({
        "cell_id": cid, "date": dates.strftime("%Y-%m-%d"),
        "temperature_2m": t, "temperature_2m_max": t + 7, "dewpoint_temperature_2m": t - 8,
        "u_component_of_wind_10m_min": -rng.random(n) * 4, "u_component_of_wind_10m_max": rng.random(n) * 4,
        "v_component_of_wind_10m_min": -rng.random(n) * 4, "v_component_of_wind_10m_max": rng.random(n) * 4,
        "total_precipitation_sum": np.where(rng.random(n) < .3, 0.003, 0.0), "volumetric_soil_water_layer_1": 0.2,
    })
    if k == "B":
        f.loc[[100, 300], "temperature_2m"] = np.nan          # 2 isolated NaNs -> interpolated
    if k == "C":
        f.loc[200:219, "temperature_2m"] = np.nan             # 20 NaNs -> dropped (>1%)
    if k == "D":
        f = f.drop(index=range(400, 405))                     # 5 consecutive missing dates -> dropped (gap > 3)
    frames.append(f)
big = pd.concat(frames)
big[big.date < "2024-01-01"].to_csv(tmp / "gee" / "era5land_daily_2023_p1of1.csv", index=False)
big[big.date >= "2024-01-01"].to_csv(tmp / "gee" / "era5land_daily_2024_p1of1.csv", index=False)

run = lambda *a: subprocess.run([sys.executable, *map(str, a)], check=True)
run(here / "06_gee_to_weather.py", "--data-dir", tmp)
out = sorted(p.name for p in (tmp / "weather_gee").glob("*.parquet"))
assert out == sorted(f"{ids[k]}_{y}.parquet" for k in "AB" for y in (2023, 2024)), out
wa = pd.concat(pd.read_parquet(p) for p in (tmp / "weather_gee").glob(f"{ids['A']}_*.parquet"))
assert wa.humidity_min.between(0, 100).all() and wa.humidity_mean.between(0, 100).all()
assert (wa.wind_max >= 0).all() and (wa.precip_sum >= 0).all() and wa.precip_sum.max() <= 3.0001
assert abs(wa.temp_max.mean() - wa.temp_mean.mean() - 7) < 1e-3
assert not pd.concat(pd.read_parquet(p) for p in (tmp / "weather_gee").glob(f"{ids['B']}_*.parquet")).isna().any().any()
assert len(wa) == 731 + 0 or len(wa) == len(dates)

pd.DataFrame([(50.2, 70.2, "2024-07-10", "n", 0)], columns=["latitude", "longitude", "acq_date", "confidence", "type"]).assign(frp=5.0).to_csv(tmp / "firms" / "t.csv", index=False)
run(here / "03_prepare_fires.py", "--data-dir", tmp)
run(here / "04_build_dataset.py", "--data-dir", tmp, "--weather-dir", "weather_gee", "--fires-end", "2024-12-31")
ds = pd.read_parquet(tmp / "dataset.parquet")
assert set(ds.cell_id) == {ids["A"], ids["B"]}
a = ds[ds.cell_id == ids["A"]].set_index("date")
assert a.loc["2024-07-06":"2024-07-12", "fire_next_3d"].tolist() == [0, 1, 1, 1, 0, 0, 0], a.loc["2024-07-06":"2024-07-12", "fire_next_3d"].tolist()
print("GEE SMOKE TEST OK")
