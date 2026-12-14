"""Daily arbitrage schedule of a battery as a linear programme (scipy / HiGHS).

Decision variables for each hour t of the day: charge c_t (MW), discharge d_t (MW), state of charge s_t (MWh).

    maximise   sum_t price_t * (d_t - c_t) - deg_cost * sum_t d_t
    subject to s_t = s_{t-1} + eta_c * c_t - d_t / eta_d       (energy balance, 1-hour steps)
               0 <= c_t, d_t <= P ;  0 <= s_t <= E
               s_0 = s_end = E * soc_start                        (same state of charge every midnight)
               sum_t d_t <= max_cycles * E                        (daily cycle limit)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog


@dataclass
class Battery:
    power_mw: float = 1.0          # P: max charge / discharge power
    energy_mwh: float = 2.0        # E: storage capacity (2-hour battery)
    round_trip: float = 0.88       # round-trip efficiency, split equally between charge and discharge
    deg_cost: float = 5.0          # degradation cost, EUR per MWh discharged
    max_cycles: float = 1.5        # max full cycles per day
    soc_start: float = 0.5         # state of charge at midnight, as a share of E


def schedule(prices: np.ndarray, b: Battery) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Optimal (charge, discharge, soc) for one day of hourly prices."""
    n = len(prices)
    eta = np.sqrt(b.round_trip)
    # variable vector x = [c_0..c_{n-1}, d_0..d_{n-1}, s_0..s_{n-1}]  (s_t = soc at the end of hour t)
    cost = np.concatenate([prices, -prices + b.deg_cost, np.zeros(n)])  # linprog minimises
    A_eq = np.zeros((n, 3 * n))
    b_eq = np.zeros(n)
    for t in range(n):
        A_eq[t, 2 * n + t] = 1.0          # s_t
        if t > 0:
            A_eq[t, 2 * n + t - 1] = -1.0  # - s_{t-1}
        else:
            b_eq[t] = b.soc_start * b.energy_mwh
        A_eq[t, t] = -eta                  # - eta_c * c_t
        A_eq[t, n + t] = 1.0 / eta         # + d_t / eta_d
    # end-of-day state of charge equals the start
    end_row = np.zeros(3 * n); end_row[3 * n - 1] = 1.0
    A_eq = np.vstack([A_eq, end_row]); b_eq = np.append(b_eq, b.soc_start * b.energy_mwh)
    A_ub = np.zeros((1, 3 * n)); A_ub[0, n:2 * n] = 1.0
    b_ub = np.array([b.max_cycles * b.energy_mwh])
    bounds = [(0, b.power_mw)] * (2 * n) + [(0, b.energy_mwh)] * n
    res = linprog(cost, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(res.message)
    x = res.x
    return x[:n], x[n:2 * n], x[2 * n:]


def revenue(prices: np.ndarray, charge: np.ndarray, discharge: np.ndarray, b: Battery) -> float:
    """Cash earned when the schedule is settled at the actual prices (EUR)."""
    return float(np.sum(prices * (discharge - charge)) - b.deg_cost * discharge.sum())
