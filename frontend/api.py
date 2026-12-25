"""Клиент бэкенда. Меняешь контракт — правишь только этот файл."""
import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
TIMEOUT = 30  # вход считает PBKDF2; на занятом ноутбуке 8 секунд не хватало


class OutOfBounds(Exception):
    """422: точка вне Казахстана."""


class Denied(Exception):
    """401, 429 или 503 от входа: текст показываем пользователю."""


class NotReady(Exception):
    """503 от прогноза: свежая погода ещё загружается."""


class ApiDown(Exception):
    """Бэкенд не отвечает или вернул 5xx."""


class NoData(ApiDown):
    """404 от прогноза: на эту дату в датасете ничего нет."""


def _detail(r) -> str | None:
    try:
        d = r.json().get("detail")
        return d if isinstance(d, str) else None
    except (ValueError, AttributeError):
        return None


def _call(method, path, token=None, timeout=TIMEOUT, **kw):
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    try:
        r = requests.request(method, f"{API_URL}/api/v1{path}", timeout=timeout, headers=headers, **kw)
    except requests.ConnectionError as e:
        raise ApiDown("нет соединения") from e
    except requests.Timeout as e:
        raise ApiDown(f"нет ответа {timeout} секунд") from e
    if r.status_code == 401 or (path.startswith("/auth/") and r.status_code in (429, 503)):
        raise Denied(_detail(r) or "Войди в систему")
    if r.status_code == 503 and path.startswith("/predict/"):
        raise NotReady(_detail(r) or "Прогноз ещё готовится")
    if r.status_code == 404 and path.startswith("/predict/"):
        raise NoData(_detail(r) or "Нет данных на эту дату")
    if r.status_code == 422:
        raise OutOfBounds(r.text)
    if not r.ok:
        raise ApiDown(f"{r.status_code}: {r.text[:200]}")
    return r.json()


def login(name: str, password: str):
    """Не кэшируется и не пишется в лог: через эту функцию проходит пароль."""
    return _call("POST", "/auth/login", timeout=60, json={"login": name, "password": password})


@st.cache_data(ttl=60, show_spinner=False)
def me(token: str):
    return _call("GET", "/auth/me", token)


@st.cache_data(ttl=20, show_spinner=False)
def health():
    return _call("GET", "/health")


# Имя с подчёркиванием не входит в ключ кэша: данные общие для всех, кто вошёл.
@st.cache_data(ttl=3600, show_spinner=False, max_entries=400)
def grid(date: str, _token: str):
    return _call("GET", "/predict/grid", _token, params={"date": date})


@st.cache_data(ttl=900, show_spinner="Считаю риск по свежей погоде Open-Meteo")
def live(_token: str):
    return _call("GET", "/predict/live", _token)


@st.cache_data(ttl=86400, show_spinner=False)
def season(year: int, _token: str):
    return _call("GET", "/season", _token, params={"year": year})["days"]


@st.cache_data(ttl=3600, show_spinner=False, max_entries=2000)
def cell(lat: float, lon: float, date: str | None, _token: str):
    return _call("POST", "/predict/cell", _token, json={"lat": lat, "lon": lon, "date": date})
