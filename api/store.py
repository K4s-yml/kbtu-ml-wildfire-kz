"""Model bundle + dataset, scored once at startup. All API answers are read from memory."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import logging
import os
import pathlib
import sys

import joblib
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # the pickled bundle refers to wildfire.model_utils

from wildfire.model_utils import STATIC_FEATURES, file_sha256, risk_level  # noqa: E402

MODEL_PATH = pathlib.Path(os.getenv("MODEL_PATH", ROOT / "models" / "wildfire_bundle.joblib"))
DATA_PATH = pathlib.Path(os.getenv("DATA_PATH", ROOT / "data" / "dataset.parquet"))
YEARS = (2022, 2025)  # validation + test: the years the model was not trained on
WEATHER_SHOWN = ["temp_max", "humidity_min", "wind_max", "precip_7d", "days_without_rain",
                 "soil_moisture", "temp_7d_mean", "precip_30d"]
log = logging.getLogger("uvicorn.error")


def _regions(lat: np.ndarray, lon: np.ndarray) -> list[str]:
    """Region of the nearest cell in the map geometry (the dataset has none)."""
    geo = json.loads((ROOT / "api" / "geo.json").read_text("utf-8"))
    pts = np.array([c[:2] for c in geo["cells"]], float)
    near = [int(((pts - (a, o)) ** 2).sum(1).argmin()) for a, o in zip(lat, lon)]
    return [geo["regions"][geo["cells"][i][2]] for i in near]


class Store:
    def __init__(self, model_path=MODEL_PATH, data_path=DATA_PATH):
        for path in (model_path, data_path):
            if not pathlib.Path(path).exists():
                raise SystemExit(f"Нет файла {path}. Возьмите его у того, кто обучал модель (см. api/README.md).")
        self.bundle = joblib.load(model_path)
        if not getattr(self.bundle, "synthetic", False):  # демо-данные и не должны совпадать с обучающими
            self._check_hash(data_path)

        columns = list(dict.fromkeys(["cell_id", "date", "lat", "lon", "fire_next_3d", *self.bundle.features]))
        df = pd.read_parquet(data_path, columns=columns,
                             filters=[("date", ">=", pd.Timestamp(f"{YEARS[0]}-01-01")),
                                      ("date", "<", pd.Timestamp(f"{YEARS[1] + 1}-01-01"))])
        df = df.sort_values(["date", "cell_id"]).reset_index(drop=True)
        df["p"] = self._scores(df, model_path, data_path)
        self.df = df
        self.days = {d.date(): slice(i[0], i[-1] + 1) for d, i in df.groupby("date").indices.items()}

        cells = df.drop_duplicates("cell_id").sort_values("cell_id")
        self.cells = cells[["cell_id", "lat", "lon"]].reset_index(drop=True)
        self.region = dict(zip(self.cells.cell_id, _regions(self.cells.lat.values, self.cells.lon.values)))
        self.static = df.drop_duplicates("cell_id")[["cell_id", "lat", "lon", *STATIC_FEATURES]]

    def _scores(self, df: pd.DataFrame, model_path, data_path) -> np.ndarray:
        """Score once; later starts read the cache. The key changes when either file changes."""
        stamp = "".join(f"{s.st_size}:{s.st_mtime_ns};" for s in (os.stat(model_path), os.stat(data_path)))
        cache = pathlib.Path(data_path).parent / f"scores_{hashlib.sha256(stamp.encode()).hexdigest()[:16]}.npy"
        try:
            scores = np.load(cache)
            if len(scores) == len(df):
                return scores
        except (OSError, ValueError, EOFError):  # no cache yet, or a half-written one: score again
            pass
        log.info("Scoring %s cell-days", len(df))
        scores = self.bundle.predict_proba(df)
        try:
            np.save(cache, scores)
        except OSError as e:
            log.warning("Cannot cache scores: %s", e)
        return scores

    def _check_hash(self, data_path):
        card = ROOT / "reports" / "final_metrics.json"
        if card.exists():
            want = json.loads(card.read_text("utf-8")).get("dataset_sha256")
            if want and file_sha256(data_path) != want:
                log.warning("dataset.parquet differs from the one the model was trained on (sha256)")

    def day(self, date: dt.date) -> pd.DataFrame | None:
        s = self.days.get(date)
        return None if s is None else self.df.iloc[s]

    def live_day(self, weather: pd.DataFrame) -> pd.DataFrame:
        day = self.static.merge(weather, on="cell_id").sort_values("cell_id").reset_index(drop=True)
        day["p"] = self.bundle.predict_proba(day)
        return day

    def grid(self, day: pd.DataFrame | None) -> list[dict] | None:
        if day is None:
            return None
        levels = risk_level(day.p.values, self.bundle.thresholds)
        return [{"cell_id": c, "lat": float(a), "lon": float(o), "region": self.region[c],
                 "probability": float(p), "risk_level": str(lv), "actual_fire": None if f is None else int(f)}
                for c, a, o, p, lv, f in zip(day.cell_id, day.lat, day.lon, day.p, levels,
                                             day.get("fire_next_3d", [None] * len(day)))]

    def season(self, year: int) -> list[dict]:
        t = self.bundle.thresholds
        d = self.df[self.df.date.dt.year == year]
        agg = pd.DataFrame({"date": d.date, "high": d.p > t["moderate_max"], "extreme": d.p > t["high_max"],
                            "fires": d.fire_next_3d}).groupby("date").sum()
        return [{"date": i.date().isoformat(), "high": int(r.high), "extreme": int(r.extreme), "fires": int(r.fires)}
                for i, r in agg.iterrows()]

    def nearest(self, lat: float, lon: float) -> str | None:
        """Cell containing the point, or None outside the 0.5 degree grid."""
        d = np.maximum(np.abs(self.cells.lat.values - lat), np.abs(self.cells.lon.values - lon))
        i = int(d.argmin())
        return None if d[i] > 0.25 + 1e-9 else self.cells.cell_id.iloc[i]

    def cell(self, cell_id: str, date: dt.date, day: pd.DataFrame | None) -> dict | None:
        if day is None:
            return None
        row = day[day.cell_id == cell_id]
        if row.empty:
            return None
        features = self.bundle.features
        # LightGBM's built-in TreeSHAP; the last column is the base value. Units: log-odds before calibration.
        contrib = self.bundle.model.predict(row[features], pred_contrib=True)[0][:-1]
        top = np.argsort(-np.abs(contrib))[:3]
        r = row.iloc[0]
        p = float(r.p)
        return {"cell_id": cell_id, "lat": float(r.lat), "lon": float(r.lon), "region": self.region[cell_id],
                "date": date.isoformat(), "probability": p,
                "risk_level": risk_level(p, self.bundle.thresholds),
                "actual_fire": int(r["fire_next_3d"]) if "fire_next_3d" in day else None,
                "weather_summary": {k: float(r[k]) for k in WEATHER_SHOWN},
                "terrain_summary": {k: float(r[k]) for k in STATIC_FEATURES},
                "top_factors": [{"feature": features[i], "value": float(r[features[i]]),
                                 "contribution": float(contrib[i])} for i in top]}
