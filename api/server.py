"""FastAPI backend for the ӨРТ 72 interface.  Run from the repo root: uvicorn api.server:app --port 8000"""
from __future__ import annotations

import datetime as dt
import os
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from . import auth
from .live import Live
from .store import Store

NO_DATE = "Нет данных на эту дату: доступны март–октябрь 2022–2025"


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.store = Store()
    app.state.live = Live(app.state.store.cells)
    if os.getenv("LIVE_PREWARM", "1") == "1":
        app.state.live.get()  # start the slow weather download now, not on the first click
    yield


app = FastAPI(title="Wildfire Risk KZ", lifespan=lifespan)


@app.exception_handler(auth.AuthError)
def _auth_error(_: Request, e: auth.AuthError):
    return JSONResponse({"detail": e.text}, status_code=e.code)


@app.exception_handler(RequestValidationError)
def _bad_request(_: Request, e: RequestValidationError):
    # the default reply echoes the input back, and NaN cannot be written as JSON
    return JSONResponse({"detail": "Неверный запрос: " + ", ".join(str(x["loc"][-1]) for x in e.errors())}, status_code=422)


def user(authorization: str = Header("")) -> dict:
    return auth.check(authorization.removeprefix("Bearer ").strip())


def store(request: Request) -> Store:
    return request.app.state.store


def live_day(request: Request):
    """(date, scored frame) for today, or 503 while the weather is still loading."""
    date, weather, message = request.app.state.live.get()
    if weather is None:
        raise HTTPException(503, message)
    return date, store(request).live_day(weather)


class LoginRequest(BaseModel):
    login: str
    password: str


class CellRequest(BaseModel):
    lat: float = Field(ge=-90, le=90, allow_inf_nan=False)
    lon: float = Field(ge=-180, le=180, allow_inf_nan=False)
    date: dt.date | None = None  # None = live forecast


@app.post("/api/v1/auth/login")
def sign_in(q: LoginRequest):
    return auth.login(q.login, q.password)


@app.get("/api/v1/auth/me")
def me(u: dict = Depends(user)):
    return u


@app.get("/api/v1/health")
def health(s: Store = Depends(store)):
    return {"status": "ok", "model": "wildfire-lgbm-kz", "demo": bool(getattr(s.bundle, "synthetic", False))}


def levels(s: Store) -> list[float]:
    """Границы уровней риска из самой модели: интерфейс красит и считает по ним."""
    return [s.bundle.thresholds[k] for k in ("low_max", "moderate_max", "high_max")]


@app.get("/api/v1/predict/grid", dependencies=[Depends(user)])
def grid(date: dt.date, s: Store = Depends(store)):
    cells = s.grid(s.day(date))
    if cells is None:
        raise HTTPException(404, NO_DATE)
    return {"date": date.isoformat(), "mode": "historical", "thresholds": levels(s), "cells": cells}


@app.get("/api/v1/predict/live", dependencies=[Depends(user)])
def live(request: Request, s: Store = Depends(store)):
    date, day = live_day(request)
    return {"date": date.isoformat(), "mode": "live", "thresholds": levels(s), "cells": s.grid(day)}


@app.get("/api/v1/season", dependencies=[Depends(user)])
def season(year: int, s: Store = Depends(store)):
    days = s.season(year)
    if not days:
        raise HTTPException(404, NO_DATE)
    return {"year": year, "days": days}


@app.post("/api/v1/predict/cell", dependencies=[Depends(user)])
def cell(q: CellRequest, request: Request, s: Store = Depends(store)):
    cell_id = s.nearest(q.lat, q.lon)
    if cell_id is None:
        raise HTTPException(422, "Точка вне границ Казахстана")
    date, day = live_day(request) if q.date is None else (q.date, s.day(q.date))
    detail = s.cell(cell_id, date, day)
    if detail is None:
        raise HTTPException(404, NO_DATE)
    return detail
