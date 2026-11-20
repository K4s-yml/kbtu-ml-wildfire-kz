"""Step 2. Download weather (ERA5 via Open-Meteo Historical API) per cell and year,
aggregate hourly -> daily, and cache each (cell, year) as its own parquet file.
It is resumable: existing files are skipped, so you can re-run after a rate limit.

Input : data/cells.parquet        Output: data/weather/<cell_id>_<year>.parquet
Usage : python3 scripts/02_fetch_weather.py --years 2023 2024 --n-cells 50      # demo
        python3 scripts/02_fetch_weather.py --years 2012 2025 --n-cells 200 --max-requests 350    # one daily portion (~9 100 Open-Meteo calls)
        python3 scripts/02_fetch_weather.py --years 2012 2025                  # full (all cells, range)
Needs internet access to archive-api.open-meteo.com. Check variable names in
https://open-meteo.com/en/docs/historical-weather-api if the API returns an error.
"""
import argparse, pathlib, sys, time
import pandas as pd, requests

URL = "https://archive-api.open-meteo.com/v1/archive"
HOURLY = ["temperature_2m", "relative_humidity_2m", "wind_speed_10m", "precipitation", "soil_moisture_0_to_7cm"]
NOON_UTC = 6  # ~ local noon for Kazakhstan (UTC+5/+6); used for FWI-style noon values


def fetch(session, lat, lon, year):
    p = dict(latitude=lat, longitude=lon, start_date=f"{year}-01-01", end_date=f"{year}-12-31",
             hourly=",".join(HOURLY), timezone="UTC", wind_speed_unit="kmh")
    for attempt in range(8):
        r = session.get(URL, params=p, timeout=90)
        if r.status_code == 200:
            return r.json()
        if r.status_code == 429:
            t = r.text.lower()
            if "daily" in t:
                sys.exit("Daily Open-Meteo limit reached. Re-run tomorrow: finished files are kept.")
            if "hourly" in t:
                print("  hourly limit reached, waiting 10 min ...", flush=True); time.sleep(600); continue
            print("  rate limit (per minute), waiting 70 s ...", flush=True); time.sleep(70); continue
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
    raise RuntimeError("too many retries")


def to_daily(js):
    h = pd.DataFrame(js["hourly"])
    h["time"] = pd.to_datetime(h["time"])
    h["date"] = h["time"].dt.normalize()
    g = h.groupby("date")
    out = pd.DataFrame({
        "temp_mean": g.temperature_2m.mean(), "temp_max": g.temperature_2m.max(),
        "humidity_min": g.relative_humidity_2m.min(), "humidity_mean": g.relative_humidity_2m.mean(),
        "wind_max": g.wind_speed_10m.max(), "precip_sum": g.precipitation.sum(min_count=1),
        "soil_moisture": g.soil_moisture_0_to_7cm.mean(),
    })
    noon = h[h.time.dt.hour == NOON_UTC].set_index("date")
    out["temp_noon"] = noon.temperature_2m
    out["humidity_noon"] = noon.relative_humidity_2m
    out["wind_noon"] = noon.wind_speed_10m
    return out.reset_index().astype({c: "float32" for c in out.columns if c != "date"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--years", nargs=2, type=int, required=True, metavar=("FIRST", "LAST"))
    ap.add_argument("--n-cells", type=int, default=0, help="random subset for the demo (0 = all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pause", type=float, default=1.0, help="seconds between requests")
    ap.add_argument("--max-requests", type=int, default=0, help="stop after N new requests (0 = no cap); re-run to continue")
    a = ap.parse_args()
    d = pathlib.Path(a.data_dir); (d / "weather").mkdir(exist_ok=True)
    cells = pd.read_parquet(d / "cells.parquet")
    if a.n_cells:
        cells = cells.sample(a.n_cells, random_state=a.seed).sort_values("cell_id")
        cells.to_parquet(d / "demo_cells.parquet", index=False)
    s = requests.Session()
    todo = [(c, y) for c in cells.itertuples() for y in range(a.years[0], a.years[1] + 1)
            if not (d / "weather" / f"{c.cell_id}_{y}.parquet").exists()]
    print(f"{len(todo)} requests to make" + (f", doing at most {a.max_requests} now" if a.max_requests else ""))
    if a.max_requests:
        todo = todo[:a.max_requests]
    for k, (c, y) in enumerate(todo, 1):
        to_daily(fetch(s, c.lat, c.lon, y)).assign(cell_id=c.cell_id).to_parquet(d / "weather" / f"{c.cell_id}_{y}.parquet", index=False)
        if k % 20 == 0:
            print(f"  {k}/{len(todo)}")
        time.sleep(a.pause)
    print("done")


if __name__ == "__main__":
    main()
