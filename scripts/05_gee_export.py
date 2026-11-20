"""Step 5 (Earth Engine path, replaces 02). Export DAILY ERA5-Land weather for ALL grid cells
to your Google Drive as CSV. One Earth Engine export task per (year, part).

Prerequisites (once):  pip install earthengine-api pandas pyarrow
                       earthengine authenticate      # and a Google Cloud project registered for Earth Engine
Usage:
  python scripts/05_gee_export.py --project YOUR_PROJECT_ID --check              # sanity check, submits nothing
  python scripts/05_gee_export.py --project YOUR_PROJECT_ID --years 2024 2024    # first test: one year
  python scripts/05_gee_export.py --project YOUR_PROJECT_ID --years 2012 2025    # everything
  python scripts/05_gee_export.py --project YOUR_PROJECT_ID --status             # progress of the tasks
Then download the CSVs from the Drive folder (default: wildfire_gee) into data/gee/ and run 06_gee_to_weather.py.

Each grid cell is a 0.5° square; the weather is the MEAN of the ERA5-Land pixels (~11 km) over that square.
Dataset: ECMWF/ERA5_LAND/DAILY_AGGR (daily mean/min/max, precipitation as daily sum).
"""
import argparse, pathlib, sys
import pandas as pd
import ee

DATASET = "ECMWF/ERA5_LAND/DAILY_AGGR"
BANDS = [
    "temperature_2m", "temperature_2m_max", "dewpoint_temperature_2m",
    "u_component_of_wind_10m_min", "u_component_of_wind_10m_max",
    "v_component_of_wind_10m_min", "v_component_of_wind_10m_max",
    "total_precipitation_sum", "volumetric_soil_water_layer_1",
]
SCALE = 11132   # native pixel size of ERA5-Land in Earth Engine, metres
HALF = 0.25     # half of the 0.5° cell
PREFIX = "era5land_daily_"


def cells_fc(data_dir):
    cells = pd.read_parquet(data_dir / "cells.parquet")
    feats = [ee.Feature(ee.Geometry.Rectangle([r.lon - HALF, r.lat - HALF, r.lon + HALF, r.lat + HALF],
                                              proj="EPSG:4326", geodesic=False), {"cell_id": r.cell_id})
             for r in cells.itertuples()]
    return ee.FeatureCollection(feats), len(cells)


def parts(year, n):
    size = 12 // n
    for k in range(n):
        m0, m1 = k * size + 1, k * size + 1 + size
        end = f"{year + 1}-01-01" if m1 > 12 else f"{year}-{m1:02d}-01"
        yield k + 1, f"{year}-{m0:02d}-01", end


def last_date():
    col = ee.ImageCollection(DATASET)
    return ee.Date(col.aggregate_max("system:time_start")).format("YYYY-MM-dd").getInfo()


def check(fc, n_cells):
    col = ee.ImageCollection(DATASET)
    first = ee.Date(col.aggregate_min("system:time_start")).format("YYYY-MM-dd").getInfo()
    bands = col.first().bandNames().getInfo()
    missing = [b for b in BANDS if b not in bands]
    print(f"dataset {DATASET}: {first} .. {last_date()}")
    print(f"cells to export: {n_cells}")
    print("missing bands:", missing or "none")
    if missing:
        sys.exit("Some bands are missing: the dataset layout changed; tell the assistant.")
    img = col.filterDate("2024-07-01", "2024-07-02").first().select(BANDS)
    one = img.reduceRegions(collection=fc.limit(2), reducer=ee.Reducer.mean(), scale=SCALE).getInfo()
    for f in one["features"]:
        print("test values", f["properties"])
    print("OK: Earth Engine works with this project.")


def status():
    rows = []
    for t in ee.batch.Task.list():
        st = t.status()
        if st.get("description", "").startswith(PREFIX):
            rows.append((st["description"], st["state"], st.get("error_message", "")))
    if not rows:
        print("no tasks found"); return
    counts = {}
    for _, s, _ in rows:
        counts[s] = counts.get(s, 0) + 1
    print("states:", counts)
    for d, s, e in sorted(rows):
        print(f"  {d:34s} {s:10s} {e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True, help="your Google Cloud project id registered for Earth Engine")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--years", nargs=2, type=int, metavar=("FIRST", "LAST"))
    ap.add_argument("--parts", type=int, default=2, choices=[1, 2, 3, 4, 6, 12], help="tasks per year (default 2: half-years)")
    ap.add_argument("--folder", default="wildfire_gee", help="Google Drive folder for the CSV files")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    ee.Initialize(project=a.project)
    fc, n_cells = cells_fc(pathlib.Path(a.data_dir))
    if a.check:
        return check(fc, n_cells)
    if a.status:
        return status()
    if not a.years:
        sys.exit("give --years FIRST LAST (or --check / --status)")

    last = last_date()
    existing = {}
    for t in ee.batch.Task.list():
        st = t.status()
        existing[st.get("description", "")] = st["state"]
    col = ee.ImageCollection(DATASET).select(BANDS)
    submitted = skipped = 0
    for year in range(a.years[0], a.years[1] + 1):
        for k, start, end in parts(year, a.parts):
            desc = f"{PREFIX}{year}_p{k}of{a.parts}"
            if end > last and start > last:
                print(f"skip {desc}: data end at {last}"); continue
            if existing.get(desc) in ("READY", "RUNNING", "COMPLETED"):
                print(f"skip {desc}: already {existing[desc]}"); skipped += 1; continue

            def per_image(img):
                day = img.date().format("YYYY-MM-dd")
                return (img.reduceRegions(collection=fc, reducer=ee.Reducer.mean(), scale=SCALE, tileScale=2)
                        .map(lambda f: f.set("date", day)))

            table = col.filterDate(start, end).map(per_image).flatten()
            if a.dry_run:
                print(f"[dry-run] would submit {desc}: {start} .. {end}"); continue
            task = ee.batch.Export.table.toDrive(collection=table, description=desc, folder=a.folder,
                                                 fileNamePrefix=desc, fileFormat="CSV",
                                                 selectors=["cell_id", "date"] + BANDS)
            task.start()
            submitted += 1
            print(f"submitted {desc}: {start} .. {end}")
    print(f"done: {submitted} submitted, {skipped} already existed. Follow progress with --status "
          f"or at https://code.earthengine.google.com/tasks")


if __name__ == "__main__":
    main()
