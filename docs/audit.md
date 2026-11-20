# Dataset v1 Audit

- Grid: 1,320 cells (0.5 x 0.5 deg) covering Kazakhstan.
- Temporal coverage: March-October, 2012-2025 (4,527,600 cell-days, 0 NaNs).
- Split: Train 2012-2021 (3,234,000), Validation 2022-2023 (646,800), Test 2024-2025 (646,800).
- Positive rate: `fire_next_3d` = 6.69%, `fire_next_1d` = 3.17%.
- Static industrial source cleanup: `0.02 deg` bins with `>= 30` total active days or `>= 2` winter days fitted strictly on `year <= 2021` (1,174 static locations / 76,266 detections removed).

## Validation Metrics (2022-2023, synced with `reports/baseline_metrics.json`)

| Model | PR-AUC | ROC-AUC | Brier |
| :--- | :---: | :---: | :---: |
| Climatology (`cell_id`, `month`) | 0.3208 | 0.8542 | 0.0432 |
| Logistic Regression | 0.1476 | 0.6936 | 0.0488 |
| LightGBM (v1 baseline) | 0.3668 | 0.8691 | 0.0419 |
| LightGBM (no `lat`/`lon`) | 0.1728 | 0.7550 | 0.0477 |
