import numpy as np
import pytest

from src.optimizer import Battery, revenue, schedule


def prices_with_spread(seed):
    rng = np.random.default_rng(seed)
    prices = rng.normal(35, 18, 24)
    prices[3] = -25
    prices[19] = 140
    return prices


PRICE_DAYS = {
    "spread": prices_with_spread(4),
    "flat": np.full(24, 30.0),
    "negative": np.full(24, -100.0),
    "spike": np.r_[np.full(18, 40.0), 3000.0, np.full(5, 40.0)],
}
SMALL_BATTERY = Battery(power_mw=0.7, energy_mwh=1.4, round_trip=0.81, deg_cost=2, max_cycles=0.8, soc_start=0.3)


@pytest.mark.parametrize("battery", [Battery(), SMALL_BATTERY], ids=["default", "small"])
@pytest.mark.parametrize("prices", PRICE_DAYS.values(), ids=PRICE_DAYS.keys())
def test_schedule_obeys_battery_constraints(prices, battery):
    charge, discharge, soc = schedule(prices, battery)
    eta = np.sqrt(battery.round_trip)
    start = battery.soc_start * battery.energy_mwh
    expected_soc = start + np.cumsum(eta * charge - discharge / eta)

    assert np.all((charge >= -1e-8) & (charge <= battery.power_mw + 1e-8))
    assert np.all((discharge >= -1e-8) & (discharge <= battery.power_mw + 1e-8))
    assert np.all((soc >= -1e-8) & (soc <= battery.energy_mwh + 1e-8))
    np.testing.assert_allclose(soc, expected_soc, atol=1e-8)
    assert soc[-1] == pytest.approx(start)
    assert discharge.sum() <= battery.max_cycles * battery.energy_mwh + 1e-8


@pytest.mark.parametrize("seed", range(5))
def test_perfect_foresight_is_never_beaten(seed):
    # The constraints do not depend on prices, so a schedule built on any forecast is feasible here too.
    battery = Battery()
    actual = prices_with_spread(seed)
    best = revenue(actual, *schedule(actual, battery)[:2], battery)
    forecasts = [prices_with_spread(100 + i) for i in range(10)] + [actual[::-1], np.roll(actual, 1)]

    for forecast in forecasts:
        assert revenue(actual, *schedule(forecast, battery)[:2], battery) <= best + 1e-7


def test_two_hour_day_matches_hand_calculation():
    # Buy 1 MWh at 10, sell 0.88 MWh at 100, pay 5 EUR/MWh of degradation: -10 + 88 - 4.4 = 73.6 EUR.
    prices, battery = np.array([10.0, 100.0]), Battery()
    charge, discharge, _ = schedule(prices, battery)
    assert revenue(prices, charge, discharge, battery) == pytest.approx(73.6)


def test_lossless_two_level_day_has_hand_checkable_revenue():
    prices = np.full(24, 10.0)
    prices[0], prices[12] = 0.0, 20.0
    battery = Battery(power_mw=1, energy_mwh=1, round_trip=1, deg_cost=0,
                      max_cycles=1, soc_start=0)
    charge, discharge, _ = schedule(prices, battery)

    # One MWh bought at 0 and sold at 20 earns exactly 20 EUR.
    assert revenue(prices, charge, discharge, battery) == pytest.approx(20)


def test_flat_positive_prices_leave_battery_idle():
    prices = np.full(24, 30.0)
    battery = Battery()
    charge, discharge, _ = schedule(prices, battery)

    assert np.allclose(charge, 0)
    assert np.allclose(discharge, 0)
    assert revenue(prices, charge, discharge, battery) == pytest.approx(0)


def test_positive_prices_do_not_charge_and_discharge_together():
    battery = Battery()
    for seed in range(5):
        prices = np.abs(prices_with_spread(seed)) + 1
        charge, discharge, _ = schedule(prices, battery)
        assert np.all(np.minimum(charge, discharge) < 1e-8)


@pytest.mark.parametrize("price, overlap", [(-30.0, False), (-100.0, True)])
def test_lp_overlaps_charge_and_discharge_only_at_very_negative_prices(price, overlap):
    # Known limit of the linear model: burning energy in losses pays only below
    # -deg_cost * 0.88 / (1 - 0.88) = -36.7 EUR/MWh. Forbidding it needs binary variables (MILP).
    charge, discharge, _ = schedule(np.array([price, price]), Battery())
    assert np.any(np.minimum(charge, discharge) > 1e-6) == overlap
