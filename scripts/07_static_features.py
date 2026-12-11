import argparse, pathlib, sys
import ee, numpy as np, pandas as pd
from scipy.spatial import cKDTree

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from wildfire.config import load_config

HALF = 0.25  # half of 0.5 deg cell


def build_static_image(fit_max_year: int) -> ee.Image:
    wc = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map")
    lc_bands = ee.Image.cat([
        wc.eq(10).rename("lc_tree"),
        wc.eq(20).rename("lc_shrub"),
        wc.eq(30).rename("lc_grass"),
        wc.eq(40).rename("lc_crop"),
        wc.eq(50).rename("lc_built"),
        wc.eq(60).rename("lc_bare"),
        wc.eq(80).rename("lc_water"),
    ]).toFloat()

    modis = (
        ee.ImageCollection("MODIS/061/MOD13A2")
        .filterDate("2012-01-01", f"{fit_max_year}-12-31")
        .filter(ee.Filter.calendarRange(3, 10, "month"))
    )
    ndvi_mean = modis.select("NDVI").mean().multiply(0.0001).rename("ndvi_mean")
    ndvi_max = modis.select("NDVI").max().multiply(0.0001).rename("ndvi_max")
    evi_mean = modis.select("EVI").mean().multiply(0.0001).rename("evi_mean")

    srtm = ee.Image("USGS/SRTMGL1_003").select("elevation")
    elev = srtm.rename("elev_mean").toFloat()
    slope = ee.Terrain.slope(srtm).rename("slope_mean").toFloat()

    return ee.Image.cat([lc_bands, ndvi_mean, ndvi_max, evi_mean, elev, slope])


def add_proximity_features(df: pd.DataFrame) -> pd.DataFrame:
    # Approximate metric projection (km) for Kazakhstan latitudes
    lat_rad = np.deg2rad(df["lat"].mean())
    xy = np.column_stack([df["lon"] * 111.32 * np.cos(lat_rad), df["lat"] * 110.57])

    built_mask = df["lc_built"] > 0.002
    water_mask = df["lc_water"] > 0.02

    df["dist_built_km"] = cKDTree(xy[built_mask]).query(xy, k=1)[0].astype("float32")
    df["dist_water_km"] = cKDTree(xy[water_mask]).query(xy, k=1)[0].astype("float32")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--batch-size", type=int, default=330)
    a = ap.parse_args()

    cfg = load_config()
    fit_max_year = int(cfg["static_filter"]["fit_max_year"])
    d = pathlib.Path(a.data_dir)
    cells = pd.read_parquet(d / "cells.parquet")

    ee.Initialize(project=a.project)
    img = build_static_image(fit_max_year)

    rows = []
    for start in range(0, len(cells), a.batch_size):
        chunk = cells.iloc[start : start + a.batch_size]
        feats = [
            ee.Feature(
                ee.Geometry.Rectangle(
                    [r.lon - HALF, r.lat - HALF, r.lon + HALF, r.lat + HALF],
                    proj="EPSG:4326",
                    geodesic=False,
                ),
                {"cell_id": r.cell_id},
            )
            for r in chunk.itertuples()
        ]
        res = img.reduceRegions(
            collection=ee.FeatureCollection(feats),
            reducer=ee.Reducer.mean(),
            scale=500,
            tileScale=4,
        ).getInfo()
        rows.extend(f["properties"] for f in res["features"])
        print(f"Processed {min(start + a.batch_size, len(cells))}/{len(cells)} cells")

    static_df = pd.DataFrame(rows)
    out = cells[["cell_id", "lat", "lon"]].merge(static_df, on="cell_id", how="left")
    num_cols = [c for c in out.columns if c not in ("cell_id", "lat", "lon")]
    out[num_cols] = out[num_cols].fillna(0.0).astype("float32")
    out = add_proximity_features(out)
    out = out.drop(columns=["lat", "lon"])

    out_path = d / "cell_static.parquet"
    out.to_parquet(out_path, index=False)
    print(f"Saved {out.shape} -> {out_path}")
    print(out.describe().loc[["min", "mean", "max"]].round(3).to_string())


if __name__ == "__main__":
    main()