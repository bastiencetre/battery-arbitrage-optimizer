"""Next-day hourly price forecasts using only information available before the day-ahead auction.

The auction for day D closes at noon on D-1. At that time the prices of D-1 are already known (they were
fixed by the auction of D-2), so the features use prices of D-1, D-2 and D-7 plus the calendar. Using
anything observed on day D itself (realised wind, realised prices) would be data leakage.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor


def daily_matrix(prices: pd.Series) -> pd.DataFrame:
    """Rows = days, columns = hours 0..23 (days with a missing or extra hour, e.g. DST changes, dropped)."""
    df = prices.to_frame("p")
    df["date"] = df.index.date
    df["hour"] = df.index.hour
    m = df.pivot_table(index="date", columns="hour", values="p")
    m.index = pd.to_datetime(m.index)
    return m.dropna()


def lagged(m: pd.DataFrame, days: int) -> pd.DataFrame:
    """Prices of calendar day D - days, for each day D of m.

    A day missing from m (spring clock change, gap in the source) is replaced by the last complete day before it,
    so nothing later than D - days is ever used.
    """
    return m.asfreq("D").ffill().shift(days).reindex(m.index)


def features(m: pd.DataFrame) -> pd.DataFrame:
    """Long table: one row per (day, hour) with features known at D-1 noon and the target price."""
    rows = []
    lag1, lag2, lag7 = lagged(m, 1), lagged(m, 2), lagged(m, 7)
    for h in m.columns:
        f = pd.DataFrame(index=m.index)
        f["hour"] = h
        f["dow"] = m.index.day_of_week
        f["month"] = m.index.month
        f["p_d1"] = lag1[h]
        f["p_d2"] = lag2[h]
        f["p_d7"] = lag7[h]
        f["d1_mean"] = lag1.mean(axis=1)
        f["d1_max"] = lag1.max(axis=1)
        f["d1_min"] = lag1.min(axis=1)
        f["d7_mean"] = lag7.mean(axis=1)
        f["target"] = m[h]
        rows.append(f)
    out = pd.concat(rows).dropna()
    return out.sort_index(kind="stable")  # same row order, hence same model, whatever the pandas version


def walk_forward(m: pd.DataFrame, first_test_year: int = 2023) -> pd.DataFrame:
    """Train on all years before Y, predict year Y; repeat for each test year (no look-ahead)."""
    feats = features(m)
    preds = []
    for year in sorted({d.year for d in feats.index if d.year >= first_test_year}):
        train = feats[feats.index.year < year]
        test = feats[feats.index.year == year]
        model = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                              random_state=0)
        X = [c for c in feats.columns if c != "target"]
        model.fit(train[X], train["target"])
        p = test[["hour"]].copy()
        p["forecast"] = model.predict(test[X])
        preds.append(p)
    long = pd.concat(preds)
    return long.pivot_table(index=long.index, columns="hour", values="forecast")


def mae(forecast: pd.DataFrame, actual: pd.DataFrame) -> float:
    common = forecast.index.intersection(actual.index)
    return float(np.abs(forecast.loc[common].values - actual.loc[common].values).mean())
