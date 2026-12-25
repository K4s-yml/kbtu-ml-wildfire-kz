"""ӨРТ 72: прогноз природных пожаров Казахстана.

Скрипт ничего не рисует сам: читает запрос пользователя, берёт данные в API и отдаёт их компоненту.
Запуск из папки frontend: streamlit run app.py
"""
import os
import time
from pathlib import Path

import streamlit as st

import api
from components import firemap

START = {"mode": "hist", "date": "2024-08-15", "point": None}  # с какой даты открывать защиту

st.set_page_config(page_title="ӨРТ 72", page_icon=str(Path(__file__).parent / "static" / "favicon.svg"), layout="wide")
st.html("""<style>
[data-testid=stHeader],[data-testid=stToolbar],[data-testid=stSidebar],[data-testid=stDecoration],[data-testid=stStatusWidget]{display:none}
[data-testid=stMainBlockContainer]{padding:0;max-width:none}
[data-testid=stMain] iframe{position:fixed;inset:0;width:100vw!important;height:100vh!important;border:0;color-scheme:dark}
</style>""")

def demo() -> bool:
    """Синтетические данные: по переменной запуска или по ответу API, если он поднят отдельно."""
    try:
        return bool(os.getenv("DEMO")) or bool(api.health().get("demo"))
    except api.ApiDown:
        return False


if demo():  # synthetic model and data: must be visible on every screen and screenshot
    st.html("""<style>@media(max-width:620px){#demo{top:auto!important;bottom:2px}}</style><div id="demo" style="position:fixed;top:2px;left:50%;transform:translateX(-50%);z-index:1000001;pointer-events:none;width:max-content;max-width:94vw;
    background:#b00020;color:#fff;padding:2px 12px;border-radius:6px;font:600 12px/1.3 sans-serif;text-align:center">
    ДЕМО · синтетические данные и модель · это не прогноз</div>""")


def load(q: dict, token: str) -> dict:
    live, waiting = q["mode"] == "live", None
    try:
        grid = api.live(token) if live else api.grid(q["date"], token)
    except api.NotReady as e:  # пока грузится погода, показываем историю и пояснение
        live, waiting, q = False, ("Прогноз ещё не готов", str(e)), START
        grid = api.grid(q["date"], token)
    except api.NoData as e:  # остаёмся на последней показанной дате и говорим почему
        waiting, q = ("Нет данных на эту дату", "В демо есть только август 2024." if demo() else str(e)), {**START, "date": st.session_state.get("shown", START["date"]), "point": q.get("point")}
        grid = api.grid(q["date"], token)
    cells, date = grid["cells"], grid["date"]
    if not live:
        st.session_state.shown = date
    when = None if live else date
    top = max(cells, key=lambda c: c["probability"])  # пустое состояние: самая опасная ячейка дня
    point, error = q.get("point") or (top["lat"], top["lon"]), waiting
    try:
        detail = api.cell(point[0], point[1], when, token)
        st.session_state.good = (detail["lat"], detail["lon"])
    except api.OutOfBounds:
        error = ("Точка вне Казахстана", f"{point[0]}, {point[1]} не попадает в сетку. Карта покрывает широту 40.5–55.5 и долготу 46.5–87.5 внутри границ страны.")
        detail = api.cell(*st.session_state.get("good", (top["lat"], top["lon"])), when, token)
    return {"mode": "live" if live else "hist", "date": date, "t": grid.get("thresholds"), "detail": detail, "error": error, "fly": bool(q.get("fly")) and not error,
            "cells": [[c["lat"], c["lon"], c["region"], str(c["cell_id"])] for c in cells],
            "p": [round(c["probability"], 5) for c in cells], "fire": None if live else [c["actual_fire"] for c in cells],
            "days": None if live else api.season(int(date[:4]), token)}


def sign(ev: dict) -> tuple[str | bool, str | None]:
    """Вход, вход по сохранённому токену и выход. Возвращает (сообщение для экрана входа, новый токен)."""
    kind = ev.get("type")
    if kind == "logout":
        S.pop("token", None); S.pop("user", None)
    elif kind == "login":
        got = api.login(ev["login"], ev["password"])
        S.token, S.user = got["token"], got["user"]
        return True, got["token"]
    elif kind == "token":
        S.user, S.token = api.me(ev["token"]), ev["token"]
    return True, None


S = st.session_state
event = S.get("firemap") or {}
message, new_token = True, None
try:
    if event.get("ts") != S.get("seen"):  # каждое событие обрабатываем один раз
        S.seen = event.get("ts")
        message, new_token = sign(event)
    if S.get("token"):
        S.user = api.me(S.token)  # сессия ещё жива?
        query = event if event.get("type") == "query" else START
        data = {**load(query, S.token), "user": S.user, "token": new_token}
    else:
        data = {"auth": message}
except api.Denied as e:
    S.pop("token", None); S.pop("user", None)
    data = {"auth": str(e)}
except api.ApiDown as e:
    text = f"Проверь, что бэкенд запущен на {api.API_URL}. Причина: {e}."
    data = {"down": text, "user": S.user} if S.get("user") else {"auth": f"Сервер не отвечает. {text}"}
firemap({**data, "rev": event.get("ts") or time.time_ns() // 1_000_000})
