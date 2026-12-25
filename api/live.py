"""Live forecast: recent weather from Open-Meteo -> the same features as in training.

Formulas follow scripts/06_gee_to_weather.py and scripts/04_build_dataset.py. Differences from training:
the point at the cell centre instead of the mean over the cell, a weather model instead of ERA5-Land,
and the dry-days counter cannot exceed the PAST_DAYS window.
The free Open-Meteo quota is weighted, so one full refresh takes several minutes and runs in the background.
"""
from __future__ import annotations

import datetime as dt
import logging
import os
import pathlib
import threading
import time

import numpy as np
import pandas as pd
import requests

URL = "https://api.open-meteo.com/v1/forecast"
DAILY = ["temperature_2m_mean", "temperature_2m_max", "dew_point_2m_mean", "precipitation_sum",
         "wind_speed_10m_max", "soil_moisture_0_to_7cm_mean"]
PAST_DAYS, BATCH, PAUSE = 45, 100, 45.0  # 100 points x 46 days is about 330 weighted calls, limit 600/min
CACHE_DIR = pathlib.Path(os.getenv("LIVE_CACHE", pathlib.Path(__file__).resolve().parents[1] / "data" / "live"))
log = logging.getLogger("uvicorn.error")


def _rh(t, td):
    vp = lambda x: 6.1094 * np.exp(17.625 * x / (x + 243.04))
    return np.clip(100.0 * vp(np.minimum(td, t)) / vp(t), 0.0, 100.0)


def features(daily: dict, today: dt.date) -> dict:
    """One Open-Meteo "daily" block -> model weather features for `today` (the last day of the block)."""
    w = pd.DataFrame(daily)
    if w["time"].iloc[-1] != today.isoformat() or w[DAILY].tail(30).isna().any().any():
        raise ValueError("Open-Meteo вернул неполный ряд погоды")
    t_mean, t_max, td = w.temperature_2m_mean, w.temperature_2m_max, w.dew_point_2m_mean
    rain = w.precipitation_sum.clip(lower=0)
    h_mean = _rh(t_mean, td)
    wet = np.flatnonzero(rain.values >= 1.0)
    out = {"month": today.month, "day_of_year": today.timetuple().tm_yday,
           "temp_mean": t_mean.iloc[-1], "temp_max": t_max.iloc[-1],
           "humidity_min": _rh(t_max, td).iloc[-1], "humidity_mean": h_mean.iloc[-1],
           "wind_max": w.wind_speed_10m_max.iloc[-1], "precip_sum": rain.iloc[-1],
           "soil_moisture": max(float(w.soil_moisture_0_to_7cm_mean.iloc[-1]), 0.0),
           "temp_7d_mean": t_mean.tail(7).mean(), "humidity_7d_mean": h_mean.tail(7).mean(),
           "days_without_rain": len(rain) - 1 - wet[-1] if len(wet) else len(rain)}
    out.update({f"precip_{k}d": rain.tail(k).sum() for k in (7, 14, 30)})
    return {k: float(v) for k, v in out.items()}


def _short(e: Exception) -> str:
    """Текст для экрана: requests кладёт в исключение весь URL с сотней координат."""
    if isinstance(e, (requests.ConnectionError, requests.Timeout)):
        return "нет связи с api.open-meteo.com, проверьте интернет"
    if isinstance(e, requests.HTTPError) and e.response is not None:
        return f"Open-Meteo ответил ошибкой {e.response.status_code}"
    return str(e)[:200]


def _get(session, params):
    for _ in range(6):
        r = session.get(URL, params=params, timeout=90)
        if r.status_code != 429:
            r.raise_for_status()
            return r.json()
        if "daily" in r.text.lower():
            raise RuntimeError("исчерпан суточный лимит Open-Meteo")
        time.sleep(600 if "hourly" in r.text.lower() else 70)
    raise RuntimeError("Open-Meteo не отвечает из-за лимита запросов")


class Live:
    """Today's weather for every cell; fetched once a day, cached on disk."""

    def __init__(self, cells: pd.DataFrame):
        self.cells = cells
        self.date, self.frame, self.done, self.error = None, None, 0, None
        self._lock, self._running = threading.Lock(), False

    def get(self) -> tuple[dt.date, pd.DataFrame | None, str]:
        today = dt.datetime.now(dt.timezone.utc).date()  # training days are UTC days
        with self._lock:
            if self.date == today and self.frame is not None:
                return today, self.frame, ""
            cache = CACHE_DIR / f"{today}.parquet"
            if cache.exists() and not self._running:
                try:
                    self.date, self.frame = today, pd.read_parquet(cache)
                    return today, self.frame, ""
                except Exception:  # half-written file from an interrupted run: fetch again
                    log.warning("Broken weather cache %s, loading again", cache)
                    cache.unlink()
            message = f"Загружаю погоду: {self.done} из {len(self.cells)} ячеек. Это несколько минут, нажмите «Прогноз сейчас» позже."
            if not self._running:
                if self.error:
                    message, self.error = f"Не удалось получить погоду: {self.error}. Повторное нажатие запустит загрузку снова.", None
                else:
                    self._running, self.done = True, 0
                    threading.Thread(target=self._fetch, args=(today, cache), daemon=True).start()
            return today, None, message

    def _fetch(self, today, cache):
        try:
            rows, session = [], requests.Session()
            for start in range(0, len(self.cells), BATCH):
                part = self.cells.iloc[start:start + BATCH]
                got = _get(session, {"latitude": ",".join(f"{v:.2f}" for v in part.lat),
                                     "longitude": ",".join(f"{v:.2f}" for v in part.lon),
                                     "daily": ",".join(DAILY), "past_days": PAST_DAYS, "forecast_days": 1,
                                     "timezone": "GMT", "wind_speed_unit": "kmh"})
                for cell_id, place in zip(part.cell_id, got if isinstance(got, list) else [got]):
                    rows.append({"cell_id": cell_id, **features(place["daily"], today)})
                self.done = len(rows)
                if len(rows) < len(self.cells):
                    time.sleep(PAUSE)
            frame = pd.DataFrame(rows)
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            tmp = cache.with_suffix(".tmp")
            frame.to_parquet(tmp, index=False)
            os.replace(tmp, cache)  # readers never see a half-written file
            with self._lock:
                self.date, self.frame = today, frame
        except Exception as e:
            log.exception("Live weather failed")
            self.error = _short(e)
        finally:
            self._running = False
