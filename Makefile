.PHONY: gee-export static-features dataset validate baselines test clean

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
