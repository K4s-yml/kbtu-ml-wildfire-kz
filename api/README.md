# API прогноза пожаров и интерфейс ӨРТ 72

## Что нужно положить (этих файлов нет в git)

| Файл | Откуда |
| --- | --- |
| `models/wildfire_bundle.joblib` | создаётся `make train-test`, есть у того, кто обучал модель |
| `data/dataset.parquet` | `scripts/04_build_dataset.py`, тот же, на котором обучали |

## Запуск (из корня репозитория)

```bash
pip install -r api/requirements.txt -r frontend/requirements.txt
python -m api.auth add admin --name "Имя" --role "Администратор"
uvicorn api.server:app --port 8000
```

Во втором терминале:

```bash
cd frontend
streamlit run app.py
```

При старте сервер один раз считает прогноз на все дни 2022–2025 и дальше отвечает из памяти.

## Проверка

`python -m unittest tests.test_api` использует крошечные синтетические данные: проверяет связку, а не качество модели.

## Пока не сделано

Режим «Прогноз сейчас»: `/predict/live` отвечает 503. Нужна загрузка свежей погоды и пересчёт признаков так же, как при обучении.
