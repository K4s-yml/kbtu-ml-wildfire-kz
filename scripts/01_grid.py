"""Step 1. Build the 0.5° grid over Kazakhstan (cells whose centre lies inside the border).
Input : data/kazakhstan.geojson   Output: data/cells.parquet
Usage : python3 scripts/01_grid.py [--data-dir data]
"""
import argparse, json, math, pathlib
import pandas as pd
from shapely.geometry import shape, Point
from shapely.prepared import prep
from common import STEP

ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", default="data")
a = ap.parse_args()
d = pathlib.Path(a.data_dir)

geom = shape(json.loads((d / "kazakhstan.geojson").read_text())["features"][0]["geometry"])
pg = prep(geom)
minx, miny, maxx, maxy = geom.bounds
rows = []
for i in range(math.floor(miny / STEP), math.ceil(maxy / STEP)):
    for j in range(math.floor(minx / STEP), math.ceil(maxx / STEP)):
        lat, lon = (i + 0.5) * STEP, (j + 0.5) * STEP
        if pg.contains(Point(lon, lat)):
            rows.append({"cell_id": f"{i}_{j}", "lat": lat, "lon": lon})
cells = pd.DataFrame(rows)
cells.to_parquet(d / "cells.parquet", index=False)
print(f"{len(cells)} cells -> {d/'cells.parquet'}  (lat {cells.lat.min()}..{cells.lat.max()}, lon {cells.lon.min()}..{cells.lon.max()})")
