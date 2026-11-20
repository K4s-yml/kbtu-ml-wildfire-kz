import pathlib
import pandas as pd


def main():
    p = pathlib.Path("data/dataset.parquet")
    assert p.exists(), f"Missing {p}"
    df = pd.read_parquet(p)

    n_rows, n_cols = df.shape
    n_cells = df["cell_id"].nunique()
    n_nans = int(df.isna().sum().sum())
    pos_3d = df["fire_next_3d"].mean() * 100
    pos_1d = df["fire_next_1d"].mean() * 100
    sm_min = float(df["soil_moisture"].min())

    assert n_cells == 1320, f"Expected 1320 cells, got {n_cells}"
    assert n_nans == 0, f"Found {n_nans} NaNs"
    assert sm_min >= 0.0, f"Negative soil_moisture: {sm_min}"

    top5 = (
        df.groupby("cell_id")["fire_next_3d"]
        .mean()
        .sort_values(ascending=False)
        .head(5) * 100
    ).round(2).to_dict()

    print(f"Dataset OK | rows={n_rows:,} cols={n_cols} cells={n_cells} NaNs={n_nans}")
    print(f"Positive rate | fire_next_3d={pos_3d:.2f}% | fire_next_1d={pos_1d:.2f}%")
    print(f"Top 5 cells (%): {top5}")


if __name__ == "__main__":
    main()
