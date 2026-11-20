.PHONY: validate baselines dataset clean

dataset:
	python scripts/01_grid.py
	python scripts/03_prepare_fires.py
	python scripts/05_gee_export.py
	python scripts/06_gee_to_weather.py
	python scripts/04_build_dataset.py --weather-dir weather_gee

validate:
	python scripts/validate_dataset.py

baselines:
	python scripts/train_baselines.py

clean:
	rm -rf __pycache__ scripts/__pycache__ src/**/__pycache__ tests/__pycache__
