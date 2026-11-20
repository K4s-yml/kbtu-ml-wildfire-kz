# Data Audit & Leakage Prevention Log (v1)

## 1. Dataset Integrity
- **Grid:** 1,320 cells ($0.5^\circ \times 0.5^\circ$) covering Kazakhstan.
- **Period:** Fire seasons (March–October) 2012–2025 (`4,527,600` cell-days, `0` NaNs, `0` duplicates).
- **Split:** Train `2012–2021` (`3,234,000` rows), Validation `2022–2023` (`646,800` rows), Test `2024–2025` (`646,800` rows, untouched).

## 2. Industrial Flare & Static Source Cleanup (`scripts/03_prepare_fires.py`)
- **Problem:** Initial VIIRS filtering (`0.01°` grid, `100` total days / `5` winter days) left industrial gas flares and metallurgical plants in top cells (Zhanazhol `74.3%`, Aksu `52.0%`, Karachaganak `46.7%`, Temirtau `45.2%`, Tengiz `40.0%`) due to 375m pixel drift across `0.01°` boundaries.
- **Fix:** Coarsened static-source grouping to `0.02°` (`lat // 0.02`), tightened thresholds to `STATIC_MIN_DATES = 30` and `WINTER_MIN_DATES = 2`, and restricted static-source identification strictly to **training years (`<= 2021`)** to prevent test leakage.
- **Result:** Removed `1,174` industrial locations (`76,266` detections); kept `1,399,644` detections (`74%`) → `165,984` `(cell, date)` records. Clipped floating-point noise in `soil_moisture` (`-1.37e-20` → `0.0`).
- **Clean v1 Positive Share (`fire_next_3d`):** **6.69%** overall (`fire_next_1d`: `3.17%`). Top cells are now genuine seasonal agricultural/reed-burning regions (Syr Darya floodplain, Ili delta, Almaty region).

## 3. Baseline Validation Benchmark (`2022–2023`)
| Model | PR-AUC | ROC-AUC | Brier |
| :--- | :---: | :---: | :---: |
| Prevalence (random) | 0.0493 | 0.5000 | 0.0475 |
| Climatology (`cell_id`, `month`) | 0.3172 | 0.8591 | 0.0409 |
| Logistic Regression | 0.1504 | 0.7075 | 0.0459 |
| Random Forest (500k) | 0.2825 | 0.8389 | 0.0416 |
| XGBoost (full) | 0.3474 | 0.8682 | 0.0400 |
| **LightGBM (full)** | **0.3699** | **0.8771** | **0.0395** |
| LightGBM (no `lat`/`lon`) | 0.1743 | — | — |
