"""Canadian Forest Fire Weather Index (Van Wagner & Pickett 1985), vectorised over cells.

Inputs per cell-day (daily, because the dataset has no *_noon columns):
  temp (°C)            <- temp_max      (afternoon proxy for noon temperature)
  rh   (%)             <- humidity_min  (afternoon proxy for noon RH)
  wind (km/h)          <- wind_max      (daily max proxy for noon wind)
  rain (mm / 24 h)     <- precip_sum
The moisture codes are stateful, so they are iterated day by day inside every
season (March 1 start-up: FFMC=85, DMC=6, DC=15; the dataset only covers Mar-Oct).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Day-length adjustment factors by month (index 0 = January), northern hemisphere
_LE_DMC = np.array([6.5, 7.5, 9.0, 12.8, 13.9, 13.9, 12.4, 10.9, 9.4, 8.0, 7.0, 6.0])
_LF_DC = np.array([-1.6, -1.6, -1.6, 0.9, 3.8, 5.8, 6.4, 5.0, 2.4, 0.4, -1.6, -1.6])


def _ffmc(F0, T, H, W, r):
    mo = 147.2 * (101.0 - F0) / (59.5 + F0)
    rf = np.maximum(r - 0.5, 0.0)
    wet = rf > 0
    rf_s = np.where(wet, rf, 1.0)
    add = 42.5 * rf_s * np.exp(-100.0 / (251.0 - np.minimum(mo, 250.0))) * (1 - np.exp(-6.93 / rf_s))
    add = add + np.where(mo > 150.0, 0.0015 * (mo - 150.0) ** 2 * np.sqrt(rf_s), 0.0)
    mo = np.where(wet, np.minimum(mo + add, 250.0), mo)

    Ed = 0.942 * H ** 0.679 + 11.0 * np.exp((H - 100.0) / 10.0) + 0.18 * (21.1 - T) * (1 - np.exp(-0.115 * H))
    Ew = 0.618 * H ** 0.753 + 10.0 * np.exp((H - 100.0) / 10.0) + 0.18 * (21.1 - T) * (1 - np.exp(-0.115 * H))
    sw = np.sqrt(W)
    ko = 0.424 * (1 - (H / 100.0) ** 1.7) + 0.0694 * sw * (1 - (H / 100.0) ** 8)
    kd = ko * 0.581 * np.exp(0.0365 * T)
    kl = 0.424 * (1 - ((100.0 - H) / 100.0) ** 1.7) + 0.0694 * sw * (1 - ((100.0 - H) / 100.0) ** 8)
    kw = kl * 0.581 * np.exp(0.0365 * T)
    m_dry = Ed + (mo - Ed) * 10.0 ** (-kd)
    m_wet = Ew - (Ew - mo) * 10.0 ** (-kw)
    m = np.where(mo > Ed, m_dry, np.where(mo < Ew, m_wet, mo))
    return 59.5 * (250.0 - m) / (147.2 + m)


def _dmc(P0, T, H, r, month):
    T = np.maximum(T, -1.1)
    rk = 1.894 * (T + 1.1) * (100.0 - H) * _LE_DMC[month - 1] * 1e-4
    P = P0.copy()
    wet = r > 1.5
    re = np.where(wet, 0.92 * r - 1.27, 1.0)
    Mo = 20.0 + np.exp(5.6348 - P0 / 43.43)
    b = np.where(P0 <= 33.0, 100.0 / (0.5 + 0.3 * P0),
                 np.where(P0 <= 65.0, 14.0 - 1.3 * np.log(np.maximum(P0, 1e-6)),
                          6.2 * np.log(np.maximum(P0, 1e-6)) - 17.2))
    Mr = Mo + 1000.0 * re / (48.77 + b * re)
    Pr = np.maximum(244.72 - 43.43 * np.log(np.maximum(Mr - 20.0, 1e-6)), 0.0)
    P = np.where(wet, Pr, P0)
    return P + rk


def _dc(D0, T, r, month):
    T = np.maximum(T, -2.8)
    pe = np.maximum((0.36 * (T + 2.8) + _LF_DC[month - 1]) / 2.0, 0.0)
    wet = r > 2.8
    rw = np.where(wet, 0.83 * r - 1.27, 0.0)
    Qo = 800.0 * np.exp(-D0 / 400.0)
    Qr = Qo + 3.937 * rw
    Dr = np.maximum(400.0 * np.log(800.0 / Qr), 0.0)
    D = np.where(wet, Dr, D0)
    return D + pe


def _indices(F, P, D, W):
    m = 147.2 * (101.0 - F) / (59.5 + F)
    fF = 91.9 * np.exp(-0.1386 * m) * (1.0 + m ** 5.31 / 4.93e7)
    isi = 0.208 * np.exp(0.05039 * W) * fF
    bui = np.where(P <= 0.4 * D, 0.8 * P * D / (P + 0.4 * D + 1e-9),
                   P - (1.0 - 0.8 * D / (P + 0.4 * D + 1e-9)) * (0.92 + (0.0114 * P) ** 1.7))
    bui = np.maximum(bui, 0.0)
    fD = np.where(bui <= 80.0, 0.626 * bui ** 0.809 + 2.0,
                  1000.0 / (25.0 + 108.64 * np.exp(-0.023 * bui)))
    B = 0.1 * isi * fD
    fwi = np.where(B > 1.0, np.exp(2.72 * (0.434 * np.log(np.maximum(B, 1e-9))) ** 0.647), B)
    return isi, bui, fwi


def compute_fwi(df: pd.DataFrame, temp="temp_max", rh="humidity_min", wind="wind_max",
                rain="precip_sum") -> pd.DataFrame:
    """Return a frame (cell_id, date, ffmc, dmc, dc, isi, bui, fwi) for every row of df."""
    cols = ["cell_id", "date", temp, rh, wind, rain]
    d = df[cols].copy()
    d["year"] = d["date"].dt.year
    parts = []
    for _, g in d.groupby("year"):
        dates = np.sort(g["date"].unique())
        cells = np.sort(g["cell_id"].unique())
        def pv(c, g=g, dates=dates, cells=cells):
            return g.pivot(index="date", columns="cell_id", values=c).reindex(index=dates, columns=cells).to_numpy(float)

        T, H, W, R = pv(temp), np.clip(pv(rh), 0, 100), np.maximum(pv(wind), 0), np.maximum(pv(rain), 0)
        months = pd.DatetimeIndex(dates).month.to_numpy()
        n, k = T.shape
        F, P, D = np.full(k, 85.0), np.full(k, 6.0), np.full(k, 15.0)
        out = {x: np.empty((n, k)) for x in ("ffmc", "dmc", "dc", "isi", "bui", "fwi")}
        with np.errstate(all="ignore"):
            for i in range(n):
                F = _ffmc(F, T[i], H[i], W[i], R[i])
                P = _dmc(P, T[i], H[i], R[i], months[i])
                D = _dc(D, T[i], R[i], months[i])
                isi, bui, fwi = _indices(F, P, D, W[i])
                for name, arr in zip(out, (F, P, D, isi, bui, fwi)):
                    out[name][i] = arr
        idx = pd.MultiIndex.from_product([dates, cells], names=["date", "cell_id"])
        parts.append(pd.DataFrame({k_: v.ravel() for k_, v in out.items()}, index=idx).reset_index())
    res = pd.concat(parts, ignore_index=True)
    res["date"] = pd.to_datetime(res["date"])
    return df[["cell_id", "date"]].merge(res, on=["cell_id", "date"], how="left")
