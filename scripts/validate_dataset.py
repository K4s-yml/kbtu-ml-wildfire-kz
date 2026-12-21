import argparse
import pathlib
import sys

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wildfire.config import load_config
from wildfire.model_utils import FEATURES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    args = ap.parse_args()

    cfg = load_config()
    expected_cells = int(cfg["grid"]["n_cells"])

    p = pathlib.Path(args.data_dir) / "dataset.parquet"
    assert p.exists(), f"Missing {p}"
    df = pd.read_parquet(p)

    n_rows, n_cols = df.shape
    n_cells = df["cell_id"].nunique()
    n_nans = int(df.isna().sum().sum())
    n_dups = int(df.duplicated(["cell_id", "date"]).sum())
    pos_3d = df["fire_next_3d"].mean() * 100
    pos_1d = df["fire_next_1d"].mean() * 100
    sm_min = float(df["soil_moisture"].min())

    missing_features = [c for c in FEATURES if c not in df.columns]
    assert not missing_features, f"Missing model features: {missing_features}"
    assert n_cells == expected_cells, f"Expected {expected_cells} cells, got {n_cells}"
    assert n_nans == 0, f"Found {n_nans} NaNs"
    assert n_dups == 0, f"Found {n_dups} duplicate (cell_id, date) rows"
    assert set(df["fire_next_1d"].unique()) <= {0, 1}, "fire_next_1d is not binary"
    assert set(df["fire_next_3d"].unique()) <= {0, 1}, "fire_next_3d is not binary"
    assert (df["fire_next_3d"] >= df["fire_next_1d"]).all(), "fire_next_3d < fire_next_1d violation"
    assert sm_min >= 0.0, f"Negative soil_moisture: {sm_min}"
    assert df["humidity_min"].between(0.0, 100.0).all(), "humidity_min outside [0, 100]"
    assert df["humidity_mean"].between(0.0, 100.0).all(), "humidity_mean outside [0, 100]"
    assert (df["precip_sum"] >= 0.0).all(), "Negative precip_sum"
    assert (df["wind_max"] >= 0.0).all(), "Negative wind_max"

    top5 = (
        df.groupby("cell_id")["fire_next_3d"]
        .mean()
        .sort_values(ascending=False)
        .head(5) * 100
    ).round(2).to_dict()

    print(f"Dataset OK | rows={n_rows:,} cols={n_cols} cells={n_cells} NaNs={n_nans} dups={n_dups}")
    print(f"Positive rate | fire_next_3d={pos_3d:.2f}% | fire_next_1d={pos_1d:.2f}%")
    print(f"Top 5 cells (%): {top5}")


if __name__ == "__main__":
    main()
