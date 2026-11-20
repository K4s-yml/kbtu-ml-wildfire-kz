"""Step 6 (Earth Engine path). Convert the CSVs exported by 05 into per-(cell, year) weather files
in the same format as step 2, so that step 4 can be used unchanged.

Input : data/gee/*.csv        Output: data/weather_gee/<cell_id>_<year>.parquet
Usage : python scripts/06_gee_to_weather.py
        python scripts/04_build_dataset.py --weather-dir weather_gee

Derived variables (daily values; approximations are marked):
  temp_mean, temp_max   = temperature_2m, temperature_2m_max            (K -> °C)
  precip_sum            = total_precipitation_sum                       (m -> mm)
  soil_moisture         = volumetric_soil_water_layer_1
  humidity_mean         ~ RH(temp_mean, dewpoint_mean)                   (Magnus formula)
  humidity_min          ~ RH(temp_max,  dewpoint_mean)                   (APPROXIMATION of the afternoon minimum)
  wind_max              ~ sqrt(max|u|^2 + max|v|^2) * 3.6                (km/h; APPROXIMATION of the max speed)
No *_noon columns exist in this path (FWI baseline will use the daily values).
Cells with more than 1% missing days are dropped; shorter gaps (<= 3 days) are interpolated.
"""
import argparse, pathlib, sys
import numpy as np, pandas as pd

BANDS = ["temperature_2m", "temperature_2m_max", "dewpoint_temperature_2m",
         "u_component_of_wind_10m_min", "u_component_of_wind_10m_max",
         "v_component_of_wind_10m_min", "v_component_of_wind_10m_max",
         "total_precipitation_sum", "volumetric_soil_water_layer_1"]
OUT = ["temp_mean", "temp_max", "humidity_min", "humidity_mean", "wind_max", "precip_sum", "soil_moisture"]


def sat_vp(t_c):  # saturation vapour pressure, hPa (Alduchov-Eskridge / Magnus)
    return 6.1094 * np.exp(17.625 * t_c / (t_c + 243.04))


def rh(t_c, td_c):
    return np.clip(100.0 * sat_vp(td_c) / sat_vp(t_c), 0.0, 100.0)


def convert(df):
    t_mean, t_max = df.temperature_2m - 273.15, df.temperature_2m_max - 273.15
    td = df.dewpoint_temperature_2m - 273.15
    u = np.maximum(df.u_component_of_wind_10m_min.abs(), df.u_component_of_wind_10m_max.abs())
    v = np.maximum(df.v_component_of_wind_10m_min.abs(), df.v_component_of_wind_10m_max.abs())
    return pd.DataFrame({
        "cell_id": df.cell_id, "date": df.date,
        "temp_mean": t_mean, "temp_max": t_max,
        "humidity_min": rh(t_max, np.minimum(td, t_max)), "humidity_mean": rh(t_mean, np.minimum(td, t_mean)),
        "wind_max": np.sqrt(u ** 2 + v ** 2) * 3.6,
        "precip_sum": df.total_precipitation_sum.clip(lower=0) * 1000.0,
        "soil_moisture": df.volumetric_soil_water_layer_1,
    })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default="weather_gee")
    ap.add_argument("--max-missing", type=float, default=0.01, help="drop cells with more missing days than this share")
    a = ap.parse_args()
    d = pathlib.Path(a.data_dir)
    files = sorted((d / "gee").glob("*.csv"))
    if not files:
        sys.exit(f"No CSV files in {d/'gee'}. Download them from your Google Drive folder first.")
    df = pd.concat((pd.read_csv(p, dtype={"cell_id": str}) for p in files), ignore_index=True)
    miss = [c for c in ["cell_id", "date"] + BANDS if c not in df.columns]
    if miss:
        sys.exit(f"Missing columns in the CSVs: {miss}")
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    n0 = len(df)
    df = df.drop_duplicates(["cell_id", "date"], keep="last")
    print(f"{len(files)} files, {n0} rows ({n0 - len(df)} duplicates removed), {df.cell_id.nunique()} cells, "
          f"{df.date.min().date()} .. {df.date.max().date()}")

    w = convert(df)
    full = pd.date_range(w.date.min(), w.date.max(), freq="D")
    out_dir = d / a.out
    out_dir.mkdir(exist_ok=True)
    kept, dropped, filled = 0, [], 0
    for cid, g in w.groupby("cell_id"):
        g = g.set_index("date").reindex(full)
        bad = g[OUT].isna().any(axis=1)
        if bad.mean() > a.max_missing:
            dropped.append((cid, round(float(bad.mean()), 3))); continue
        if bad.any():
            if bad.groupby((~bad).cumsum()).sum().max() > 3:   # longest run of missing days
                dropped.append((cid, "gap > 3 days")); continue
            g[OUT] = g[OUT].interpolate(limit=3, limit_direction="both")
            filled += int(bad.sum())
            if g[OUT].isna().any().any():
                dropped.append((cid, "gap > 3 days")); continue
        g = g[OUT].astype("float32")
        g["cell_id"] = cid
        g.index.name = "date"
        g = g.reset_index()
        for y, gy in g.groupby(g.date.dt.year):
            gy.to_parquet(out_dir / f"{cid}_{y}.parquet", index=False)
        kept += 1
    print(f"cells written: {kept}; dropped: {len(dropped)}; interpolated days: {filled}")
    if dropped:
        print("  dropped cells (id, missing share):", dropped[:20], "..." if len(dropped) > 20 else "")
    print("value ranges (all kept cells):")
    print(w[OUT].describe().loc[["min", "mean", "max"]].round(2).to_string())
    if w.temp_mean.min() < -60 or w.temp_max.max() > 60 or w.humidity_min.max() > 100:
        print("WARNING: implausible temperature/humidity values, check the export")


if __name__ == "__main__":
    main()
