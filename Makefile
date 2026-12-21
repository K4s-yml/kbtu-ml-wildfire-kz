.PHONY: gee-export static-features dataset validate baselines test clean fwi train-compare train-tune train-fit train-calibrate train-spatial train-test train-explain train-register

gee-export:
	@test -n "$(GEE_PROJECT)" || (echo "Usage: make gee-export GEE_PROJECT=your-gcp-project-id" && exit 1)
	python scripts/05_gee_export.py --project $(GEE_PROJECT) --years 2012 2025

static-features:
	@test -n "$(GEE_PROJECT)" || (echo "Usage: make static-features GEE_PROJECT=your-gcp-project-id" && exit 1)
	python scripts/07_static_features.py --project $(GEE_PROJECT)

dataset:
	python scripts/01_grid.py
	python scripts/03_prepare_fires.py
	python scripts/06_gee_to_weather.py
	python scripts/04_build_dataset.py --weather-dir weather_gee
	python scripts/validate_dataset.py

validate:
	python scripts/validate_dataset.py

baselines:
	python scripts/train_baselines.py

test:
	python -m unittest discover -s tests -v

clean:
	rm -rf __pycache__ scripts/__pycache__ src/**/__pycache__ tests/__pycache__

# --- ML modeling + MLflow (TZ #2); run in this order, each step is resumable ---
fwi:
	python scripts/fwi_baseline.py
train-compare:
	for f in lgbm catboost xgboost; do python scripts/train_mlflow.py compare --family $$f; done
train-tune:
	python scripts/train_mlflow.py tune --budget 600
train-fit:
	python scripts/train_mlflow.py fit --budget 3000
train-calibrate:
	python scripts/train_mlflow.py calibrate
train-spatial:
	python scripts/train_mlflow.py spatial
train-test:
	python scripts/train_mlflow.py test
train-explain:
	python scripts/train_mlflow.py explain
train-register:
	python scripts/train_mlflow.py register

# MLflow Tracking Server (UI + Model Registry) on the local ./mlruns store -> http://localhost:5000
mlflow-ui:
	MLFLOW_ALLOW_FILE_STORE=true mlflow server --backend-store-uri file:./mlruns --default-artifact-root ./mlruns --host 0.0.0.0 --port 5000
