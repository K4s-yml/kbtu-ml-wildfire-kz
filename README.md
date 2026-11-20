# Wildfire Risk Forecasting in Kazakhstan (3-Day Horizon)

Spatiotemporal binary classification pipeline predicting wildfire occurrence (`fire_next_3d`) across 1,320 grid cells (0.5 x 0.5 deg) in Kazakhstan over fire seasons (March-October, 2012-2025; 4,527,600 cell-days).

## Data Pipeline & Reproducibility

1. Clone and install dependencies:

       git clone https://github.com/K4s-yml/wildfire-risk-kz.git
       cd wildfire-risk-kz
       python3 -m venv venv && source venv/bin/activate
       pip install -r requirements.txt

2. Build spatial grid (`data/grid.parquet`):

       python scripts/01_grid.py

3. Prepare target from NASA FIRMS VIIRS annual CSVs placed in `data/raw/firms/` (`data/fires_daily.parquet`):

       python scripts/03_prepare_fires.py

4. Export and aggregate ERA5-Land weather via Google Earth Engine (`data/weather_daily.parquet`):

       python scripts/05_gee_export.py
       python scripts/06_gee_to_weather.py

   *Note: `scripts/02_fetch_weather.py` (Open-Meteo) is deprecated and retained only for reference.*

5. Merge features and target into `data/dataset.parquet` and validate:

       python scripts/04_build_dataset.py
       python scripts/validate_dataset.py

6. Run validation baselines (`reports/baseline_metrics.json`):

       python scripts/train_baselines.py

## Validation Benchmark (2022-2023)

| Model | PR-AUC | ROC-AUC | Brier |
| :--- | :---: | :---: | :---: |
| Climatology (`cell_id`, `month`) | 0.3208 | 0.8542 | 0.0432 |
| Logistic Regression | 0.1476 | 0.6936 | 0.0488 |
| LightGBM (v1 baseline) | 0.3668 | 0.8691 | 0.0419 |
| LightGBM (no `lat`/`lon`) | 0.1728 | 0.7550 | 0.0477 |
