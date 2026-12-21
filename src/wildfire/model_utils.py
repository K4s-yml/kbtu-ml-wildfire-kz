"""Shared feature contract, data loading and inference helpers.

Used by the training scripts (scripts/train_mlflow.py, scripts/fwi_baseline.py)
and by the FastAPI backend, so preprocessing/inference logic is never duplicated.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]

# --- Feature contract -------------------------------------------------------
WEATHER_FEATURES = [
    "month", "day_of_year",
    "temp_mean", "temp_max", "humidity_min", "humidity_mean",
    "wind_max", "precip_sum", "soil_moisture",
    "precip_7d", "precip_14d", "precip_30d",
    "temp_7d_mean", "humidity_7d_mean", "days_without_rain",
]
STATIC_FEATURES = [
    "lc_tree", "lc_shrub", "lc_grass", "lc_crop", "lc_built", "lc_bare", "lc_water",
    "ndvi_mean", "ndvi_max", "evi_mean", "elev_mean", "slope_mean",
    "dist_built_km", "dist_water_km",
]
# Main model: weather + 14 static terrain features, WITHOUT lat/lon.
FEATURES = WEATHER_FEATURES + STATIC_FEATURES
FORBIDDEN = ["cell_id", "date", "fire_next_1d", "fire_next_3d", "lat", "lon"]
TARGET = "fire_next_3d"

RISK_LEVELS = ["Low", "Moderate", "High", "Extreme"]
DEFAULT_THRESHOLDS = {"low_max": 0.05, "moderate_max": 0.15, "high_max": 0.35}
MODEL_NAME = "wildfire-lgbm-kz"


def assert_no_leakage(features: list[str]) -> None:
    bad = sorted(set(features) & set(FORBIDDEN))
    if bad:
        raise ValueError(f"Forbidden columns in feature list: {bad}")


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_dataset(path=None, columns=None, downcast=True, years=None) -> pd.DataFrame:
    """Load dataset.parquet with a year column; float32 to keep memory low.

    years=(first, last) pushes a date filter down to parquet, so rows of other
    periods (e.g. the held-out test years) are never materialised.
    """
    path = pathlib.Path(path or ROOT / "data" / "dataset.parquet")
    filters = None
    if years is not None:
        filters = [("date", ">=", pd.Timestamp(f"{years[0]}-01-01")),
                   ("date", "<", pd.Timestamp(f"{years[1] + 1}-01-01"))]
    if columns is not None and "date" not in columns:
        columns = list(columns) + ["date"]
    df = pd.read_parquet(path, columns=columns, filters=filters)
    df["year"] = df["date"].dt.year.astype("int16")
    if downcast:
        for c in df.select_dtypes("float64").columns:
            df[c] = df[c].astype("float32")
    return df


def split_by_years(df: pd.DataFrame, cfg: dict) -> dict[str, pd.DataFrame]:
    out = {}
    for name in ("train", "val", "test"):
        a, b = cfg["years"][name]
        out[name] = df[(df["year"] >= a) & (df["year"] <= b)]
    return out


# --- Risk levels ------------------------------------------------------------
def load_thresholds(path=None) -> dict:
    path = pathlib.Path(path or ROOT / "models" / "risk_thresholds.json")
    if path.exists():
        return json.loads(path.read_text())["thresholds"]
    return dict(DEFAULT_THRESHOLDS)


def risk_level(prob, thresholds: dict | None = None):
    """Map calibrated probability(ies) to Low/Moderate/High/Extreme."""
    t = thresholds or load_thresholds()
    p = np.asarray(prob, dtype=float)
    idx = np.digitize(p, [t["low_max"], t["moderate_max"], t["high_max"]], right=True)
    names = np.array(RISK_LEVELS)[idx]
    return str(names) if p.ndim == 0 else names


# --- Model wrapper ----------------------------------------------------------
@dataclass
class WildfireModel:
    """Bundle: tree model + (optional) probability calibrator + thresholds.

    predict_proba(df) takes a DataFrame with at least FEATURES columns
    (extra columns, incl. lat/lon/cell_id, are ignored) and returns calibrated
    fire probabilities for the next 3 days.
    """
    model: object
    calibrator: object | None = None      # sklearn IsotonicRegression / LogisticRegression
    calibration_method: str | None = None  # "isotonic" | "sigmoid" | None
    features: list[str] = field(default_factory=lambda: list(FEATURES))
    thresholds: dict = field(default_factory=lambda: dict(DEFAULT_THRESHOLDS))

    def _raw(self, X: pd.DataFrame) -> np.ndarray:
        X = X[self.features]
        if hasattr(self.model, "predict_proba"):
            return self.model.predict_proba(X)[:, 1]
        return self.model.predict(X)

    def apply_calibration(self, raw: np.ndarray) -> np.ndarray:
        if self.calibrator is None:
            return raw
        if self.calibration_method == "isotonic":
            return self.calibrator.predict(raw)
        z = _logit(raw).reshape(-1, 1)
        return self.calibrator.predict_proba(z)[:, 1]

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.apply_calibration(self._raw(X))

    def predict_level(self, X: pd.DataFrame) -> np.ndarray:
        return risk_level(self.predict_proba(X), self.thresholds)


def _logit(p, eps=1e-6):
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    return np.log(p / (1 - p))


def top_factors(shap_row: np.ndarray, features: list[str], k: int = 3):
    """Top-k features by |SHAP| for one row (used by API 'top-3 factors')."""
    order = np.argsort(-np.abs(shap_row))[:k]
    return [(features[i], float(shap_row[i])) for i in order]


def load_production_model(name: str = MODEL_NAME, alias: str = "production",
                          tracking_uri: str | None = None) -> WildfireModel:
    """Load the registered bundle from MLflow Model Registry (@production)."""
    import joblib
    import mlflow
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    local = mlflow.artifacts.download_artifacts(f"models:/{name}@{alias}")
    p = pathlib.Path(local)
    cand = list(p.rglob("wildfire_bundle.joblib"))
    if not cand:
        raise FileNotFoundError("wildfire_bundle.joblib not found in registered model")
    return joblib.load(cand[0])
