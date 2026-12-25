# Wildfire Risk Forecasting in Kazakhstan (3-Day Horizon)

Spatiotemporal binary classification pipeline predicting wildfire occurrence (`fire_next_3d`) across 1,320 grid cells (0.5 x 0.5 deg) in Kazakhstan over fire seasons (March-October, 2012-2025; 4,527,600 cell-days).

All pipeline split boundaries and static-source thresholds are defined in `configs/data.yaml`.

## Web interface and API

On Windows run `start.bat` (needs `models/wildfire_bundle.joblib` and `data/dataset.parquet`), or `demo.bat` to see the interface on synthetic data without them. Docker and manual start: [api/README.md](api/README.md) (in Russian).

The first start asks you to set a password for the `admin` user. To reset a forgotten one, run `.venv\Scripts\python.exe -m api.auth add admin` in the project folder.

## Data Pipeline & Reproducibility

1. Clone and install dependencies:

       git clone https://github.com/K4s-yml/kbtu-ml-wildfire-kz.git
       cd kbtu-ml-wildfire-kz
       python3 -m venv venv && source venv/bin/activate
       pip install -r requirements.txt

2. Build spatial grid (`data/cells.parquet`):

       python scripts/01_grid.py

3. Prepare target from NASA FIRMS VIIRS annual CSVs placed in `data/firms/*.csv` (`data/fires_clean.parquet`):

       python scripts/03_prepare_fires.py

4. Export ERA5-Land daily weather via Google Earth Engine to Google Drive (`wildfire_gee/`):

       python scripts/05_gee_export.py --project YOUR_GCP_PROJECT_ID --years 2012 2025

   Download the exported CSV files from the `wildfire_gee` folder in Google Drive into `data/gee/*.csv`, then convert them into per-(cell, year) Parquet files (`data/weather_gee/<cell_id>_<year>.parquet`):

       python scripts/06_gee_to_weather.py

   *Note: `scripts/02_fetch_weather.py` (Open-Meteo) is deprecated and retained only for reference.*

5. Extract static cell features (`data/cell_static.parquet` — ESA WorldCover, MODIS NDVI/EVI, SRTM terrain, distance to built-up/water) via Google Earth Engine:

       python scripts/07_static_features.py --project YOUR_GCP_PROJECT_ID

6. Merge features and target into `data/dataset.parquet` and validate:

       python scripts/04_build_dataset.py --weather-dir weather_gee
       python scripts/validate_dataset.py

7. Run unit/contract tests and validation baselines (`reports/baseline_metrics.json`):

       python -m unittest discover -s tests -v
       python scripts/train_baselines.py

## Validation Benchmark (2022-2023)

| Model | PR-AUC | ROC-AUC | Brier |
| :--- | :---: | :---: | :---: |
| Climatology (`cell_id`, `month`) | 0.3146 | 0.8521 | 0.0427 |
| Logistic Regression | 0.1482 | 0.6959 | 0.0481 |
| LightGBM (v1 baseline) | 0.3653 | 0.8680 | 0.0414 |
| LightGBM (no `lat`/`lon`) | 0.1715 | 0.7564 | 0.0470 |
| LightGBM (v2 + static features) | 0.3945 | 0.8808 | 0.0408 |
| LightGBM (v2 static, no `lat`/`lon`) | 0.3918 | 0.8798 | 0.0409 |


## ML Modeling, MLflow & SHAP

Main model: LightGBM on weather + 14 static terrain features (no `lat`/`lon`), Platt-calibrated, risk levels in
`models/risk_thresholds.json`. Tracking: MLflow experiment `wildfire-risk-kz` (`file:./mlruns`), registered model `wildfire-lgbm-kz`.

```
make fwi                # Canadian FWI baseline -> reports/fwi_baseline.json
make train-compare      # LightGBM / CatBoost / XGBoost on the same features
make train-tune         # Optuna (resumable, sqlite in artifacts/)
make train-fit          # final model on full Train 2012-2021 (resumable)
make train-calibrate    # Platt/isotonic on Val + risk thresholds
make train-spatial      # leave-one-geographic-block-out validation
make train-test         # opens Test 2024-2025 ONCE (lock: artifacts/.test_opened)
make train-explain      # SHAP + figures in reports/figures/
make train-register     # final run + Model Registry (alias @candidate; quality_gate promotes to @production)
```
Inference: `from wildfire.model_utils import load_production_model, risk_level` (or `joblib.load("models/wildfire_bundle.joblib")`).
After copying `mlruns/` to another machine run `python scripts/fix_mlruns_paths.py` once.
Notes: the dataset has no `*_noon` columns, so FWI uses daily `temp_max`, `humidity_min`, `wind_max`, `precip_sum`.
Metrics: `reports/final_metrics.json`.

## MLOps, CI & Quality Gate

Automated checks run on every push and pull request via GitHub Actions (`.github/workflows/ci.yml`):

* `ruff check .` — static lint checks (`pyproject.toml`)
* `make test` — unit and API contract tests (`tests/`)
* `make smoke` — synthetic end-to-end pipeline smoke tests (`scripts/smoke_test.py`, `scripts/smoke_test_gee.py`)
* `make quality-gate` — validates `reports/final_metrics.json` against `reports/baseline_metrics.json`, `models/risk_thresholds.json`, feature contract, and spatial generalization gates (`scripts/quality_gate.py`)
* `docker build` — verifies container build and `api.server` imports

Local CI mirror and containerized stack (with `/api/v1/health` and Streamlit healthchecks):

```bash
make ci              # run lint, unit tests, smoke tests, and quality gate locally
make promote         # run quality gate and promote @candidate -> @production in MLflow Registry
make docker-up       # build and start API (8000) + Streamlit UI (8501)
make docker-down     # stop containers
``` 