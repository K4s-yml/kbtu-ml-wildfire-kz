# Dataset v1 Audit

- Grid: 1,320 cells (0.5 x 0.5 deg) covering Kazakhstan.
- Temporal coverage: March-October, 2012-2025 (4,527,600 cell-days, 0 NaNs).
- Split: Train 2012-2021 (3,234,000), Validation 2022-2023 (646,800), Test 2024-2025 (646,800).
- Static industrial source cleanup:
  - Previously, the `30 / 2` threshold was inspected across all years (`2012–2025`, 14 seasons).
  - Re-evaluated strictly on the 10-year training window (`2012–2021`): 99.5th percentile is `17.0` active days, 99.9th is `38.0`. Threshold updated to `>= 22` total active days (`~2.2` days/year) or `>= 2` winter days on `0.02 deg` bins fitted exclusively on `year <= 2021` (1,471 static locations / 95,606 detections removed).

## Validation Metrics (2022-2023, synced with `reports/baseline_metrics.json`)

| Model | PR-AUC | ROC-AUC | Brier |
| :--- | :---: | :---: | :---: |
| Climatology (`cell_id`, `month`) | 0.3146 | 0.8521 | 0.0427 |
| Logistic Regression | 0.1482 | 0.6959 | 0.0481 |
| LightGBM (v1 baseline) | 0.3653 | 0.8680 | 0.0414 |
| LightGBM (no `lat`/`lon`) | 0.1715 | 0.7564 | 0.0470 |
| LightGBM (v2 + static features) | 0.3945 | 0.8808 | 0.0408 |
| LightGBM (v2 static, no `lat`/`lon`) | 0.3918 | 0.8798 | 0.0409 |
