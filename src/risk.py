"""Risk of a daily strategy: monthly gains, worst month and share of losing days."""
from __future__ import annotations

import pandas as pd

LOSS = -0.01  # EUR: a day at or above this is not a loss (an idle battery earns 0 up to solver rounding)


def common_days(daily: pd.DataFrame, strategies: list[str], first_year: int) -> pd.DataFrame:
    """Daily gains from first_year on, limited to days on which every strategy has a schedule."""
    return daily.loc[daily.index.year >= first_year, strategies].dropna()


def monthly_gain(gains: pd.DataFrame) -> pd.DataFrame:
    """Gain of each strategy (columns) summed over each calendar month (rows)."""
    return gains.groupby(gains.index.to_period("M")).sum()


def risk_table(gains: pd.DataFrame) -> pd.DataFrame:
    """One row per strategy: average and worst month, share of losing days, worst day."""
    monthly = monthly_gain(gains)
    return pd.DataFrame({
        "mean_month": monthly.mean(),
        "worst_month_gain": monthly.min(),
        "worst_month": monthly.idxmin().astype(str),
        "losing_months": (monthly < LOSS).sum(),
        "losing_days": (gains < LOSS).mean(),
        "worst_day_gain": gains.min(),
        "worst_day": gains.idxmin().dt.strftime("%Y-%m-%d"),
    })
