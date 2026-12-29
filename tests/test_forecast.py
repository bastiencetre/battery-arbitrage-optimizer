import numpy as np
import pandas as pd

from src.forecast import daily_matrix, features, lagged, walk_forward


def price_matrix(start, days):
    index = pd.date_range(start, periods=days, freq="D")
    values = np.arange(days * 24, dtype=float).reshape(days, 24)
    return pd.DataFrame(values, index=index, columns=range(24))


def test_features_use_only_prices_known_by_previous_day():
    matrix = price_matrix("2024-01-01", 24)
    changed_day = matrix.index[16]
    changed = matrix.copy()
    changed.loc[changed_day:] += 10000

    original_features = features(matrix)
    changed_features = features(changed)
    original_rows = original_features.loc[original_features.index <= changed_day].drop(columns="target")
    changed_rows = changed_features.loc[changed_features.index <= changed_day].drop(columns="target")
    pd.testing.assert_frame_equal(original_rows, changed_rows)

    prior_day_changed = matrix.copy()
    prior_day_changed.loc[changed_day - pd.Timedelta(days=1)] += 500
    before = original_features.loc[changed_day].drop(columns="target")
    after = features(prior_day_changed).loc[changed_day].drop(columns="target")
    assert not before.equals(after)


def test_lag_features_match_daily_matrix_cells():
    matrix = price_matrix("2024-02-01", 10)
    result = features(matrix)
    day, hour = matrix.index[8], 6
    row = result.loc[day].set_index("hour")

    assert row.loc[hour, "p_d1"] == matrix.loc[day - pd.Timedelta(days=1), hour]
    assert row.loc[hour, "p_d2"] == matrix.loc[day - pd.Timedelta(days=2), hour]
    assert row.loc[hour, "p_d7"] == matrix.loc[day - pd.Timedelta(days=7), hour]
    assert row.loc[hour, "d1_mean"] == matrix.loc[day - pd.Timedelta(days=1)].mean()
    assert row.loc[hour, "d7_mean"] == matrix.loc[day - pd.Timedelta(days=7)].mean()


def test_lags_count_calendar_days_across_a_missing_day():
    matrix = price_matrix("2024-03-20", 20)
    missing = pd.Timestamp("2024-03-31")
    gap = matrix.drop(index=missing)
    day = pd.Timedelta(days=1)

    # D-7 is seven calendar days back, not seven rows back.
    pd.testing.assert_series_equal(lagged(gap, 7).loc[missing + 3 * day], matrix.loc[missing - 4 * day],
                                   check_names=False)
    # When the lagged day itself is missing, the last complete day before it is used, never a later one.
    for days in (1, 2, 7):
        pd.testing.assert_series_equal(lagged(gap, days).loc[missing + days * day], matrix.loc[missing - day],
                                       check_names=False)
    row = features(gap).loc[missing + 3 * day].set_index("hour")
    assert row.loc[6, "p_d1"] == matrix.loc[missing + 2 * day, 6]
    assert row.loc[6, "p_d2"] == matrix.loc[missing + day, 6]
    assert row.loc[6, "p_d7"] == matrix.loc[missing - 4 * day, 6]
    assert lagged(gap, 1).index.equals(gap.index)
    assert lagged(gap, 7).iloc[:7].isna().all().all()


def test_feature_rows_are_ordered_by_day_then_hour():
    result = features(price_matrix("2024-02-01", 12))
    assert result.index.is_monotonic_increasing
    assert result["hour"].tolist() == list(range(24)) * 5


def test_daily_matrix_drops_spring_dst_day():
    index = pd.date_range("2024-03-30", "2024-04-02", freq="h", inclusive="left",
                          tz="Europe/Berlin")
    matrix = daily_matrix(pd.Series(np.arange(len(index)), index=index))

    assert pd.Timestamp("2024-03-31") not in matrix.index
    assert len(matrix) == 2
    assert matrix.shape[1] == 24


def test_walk_forward_ignores_prices_after_the_forecast_day():
    parts = [price_matrix(f"{year}-01-01", 35) for year in (2020, 2021, 2022)]
    matrix = pd.concat(parts)
    baseline = walk_forward(matrix, first_test_year=2021)

    future_year = matrix.copy()
    future_year.loc[future_year.index.year == 2022] += 5000
    changed_year_forecasts = walk_forward(future_year, first_test_year=2021)
    pd.testing.assert_frame_equal(baseline.loc[baseline.index.year == 2021],
                                  changed_year_forecasts.loc[changed_year_forecasts.index.year == 2021])

    changed_day = pd.Timestamp("2021-02-01")
    changed_test_prices = matrix.copy()
    changed_test_prices.loc[changed_day:] += 7000
    changed_day_forecasts = walk_forward(changed_test_prices, first_test_year=2021)
    pd.testing.assert_frame_equal(baseline.loc[:changed_day], changed_day_forecasts.loc[:changed_day])
