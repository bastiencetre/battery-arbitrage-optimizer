import numpy as np
import pandas as pd
import pytest

from src.optimizer import Battery, revenue, schedule
from src.risk import common_days, monthly_gain, risk_table


def gains():
    # January: 10 - 4 = 6 and 1 + 1 = 2. February: -5 + 2 = -3 and 3 + 0 = 3.
    index = pd.to_datetime(["2024-01-30", "2024-01-31", "2024-02-01", "2024-02-02"])
    return pd.DataFrame({"a": [10.0, -4.0, -5.0, 2.0], "b": [1.0, 1.0, 3.0, 0.0]}, index=index)


def test_monthly_gain_is_the_sum_of_the_days_of_each_month():
    monthly = monthly_gain(gains())
    assert [str(p) for p in monthly.index] == ["2024-01", "2024-02"]
    assert monthly["a"].tolist() == [6.0, -3.0]
    assert monthly["b"].tolist() == [2.0, 3.0]


def test_risk_table_matches_hand_calculation():
    table = risk_table(gains())
    a, b = table.loc["a"], table.loc["b"]
    assert (a["mean_month"], a["worst_month_gain"], a["worst_month"], a["losing_months"]) == (1.5, -3.0, "2024-02", 1)
    assert (a["losing_days"], a["worst_day_gain"], a["worst_day"]) == (0.5, -5.0, "2024-02-01")
    assert (b["worst_month_gain"], b["worst_month"], b["losing_months"]) == (2.0, "2024-01", 0)
    assert b["losing_days"] == 0  # a day at exactly zero is not a loss


def test_solver_rounding_on_an_idle_day_is_not_a_loss():
    day = pd.DataFrame({"a": [-1e-9]}, index=pd.to_datetime(["2024-01-01"]))
    assert risk_table(day).loc["a", "losing_days"] == 0


def test_common_days_keeps_only_days_traded_by_every_strategy():
    daily = gains()
    daily.loc["2024-01-31", "b"] = np.nan
    daily.loc[pd.Timestamp("2023-12-31")] = [7.0, 7.0]
    kept = common_days(daily.sort_index(), ["a", "b"], first_year=2024)
    assert kept.index.strftime("%m-%d").tolist() == ["01-30", "02-01", "02-02"]


def test_perfect_foresight_never_has_a_losing_day():
    # Staying idle is always feasible and earns zero, so the optimum on the true prices cannot be negative.
    rng, battery = np.random.default_rng(3), Battery()
    index = pd.date_range("2024-01-01", periods=40, freq="D")
    earned = []
    for _ in index:
        prices = rng.normal(40, 60, 24)
        earned.append(revenue(prices, *schedule(prices, battery)[:2], battery))
    table = risk_table(pd.DataFrame({"perfect": earned}, index=index))
    assert table.loc["perfect", "losing_days"] == pytest.approx(0)
