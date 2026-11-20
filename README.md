# Wildfire Risk Forecasting in Kazakhstan (3-Day Horizon)

Spatiotemporal binary classification pipeline predicting wildfire occurrence (`fire_next_3d`) across **1,320 grid cells** ($0.5^\circ \times 0.5^\circ$) in Kazakhstan over fire seasons (March–October, 2012–2025; `4,527,600` cell-days).

## Data Engineering & Leak-Free Processing
- **Static Source Filtering (`scripts/03_prepare_fires.py`):** Coarsened VIIRS grouping to `0.02°` (`>= 30` total days or `>= 2` winter days) fitted strictly on training years (`<= 2021`) to remove industrial gas flares and metallurgical plants (`1,174` locations / `76,266` detections removed; clean `6.69%` positive rate).
- **Temporal Split:** Train `2012–2021` (`3,234,000` rows), Validation `2022–2023` (`646,800` rows), Test `2024–2025` (`646,800` rows, holdout).

## Validation Benchmark (2022–2023)
| Model | PR-AUC | ROC-AUC | Brier |
| :--- | :---: | :---: | :---: |
| Climatology (`cell_id`, `month`) | 0.3172 | 0.8591 | 0.0409 |
| Logistic Regression | 0.1504 | 0.7075 | 0.0459 |
| **LightGBM (v1 baseline)** | **0.3699** | **0.8771** | **0.0395** |
| LightGBM (ablation: no `lat`/`lon`) | 0.1743 | 0.7521 | 0.0451 |

## Usage

    python scripts/validate_dataset.py
    python scripts/train_baselines.py
