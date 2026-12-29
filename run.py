"""Value of a 1 MW / 2 MWh battery on the German and French day-ahead markets.

Three strategies, all settled at the real day-ahead prices:
  1. perfect foresight  — schedule optimised on the actual prices (upper bound)
  2. persistence        — schedule optimised on yesterday's prices
  3. ML forecast        — schedule optimised on a gradient-boosting forecast (walk-forward, no leakage)

Usage:  python run.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data import hourly_prices
from src.forecast import daily_matrix, lagged, mae, walk_forward
from src.optimizer import Battery, revenue, schedule

OUT = Path(__file__).resolve().parent
FIG = OUT / "figures"; FIG.mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
FIRST_TEST_YEAR = 2023


def run_zone(zone: str, bat: Battery):
    m = daily_matrix(hourly_prices(zone))
    ml = walk_forward(m, FIRST_TEST_YEAR)
    persist = lagged(m, 1)
    rows = []
    for day in m.index:
        actual = m.loc[day].values
        c, d, _ = schedule(actual, bat)
        row = {"date": day, "perfect": revenue(actual, c, d, bat), "spread": actual.max() - actual.min()}
        if day in persist.index and not persist.loc[day].isna().any():
            c, d, _ = schedule(persist.loc[day].values, bat)
            row["persistence"] = revenue(actual, c, d, bat)
        if day in ml.index:
            c, d, _ = schedule(ml.loc[day].values, bat)
            row["ml"] = revenue(actual, c, d, bat)
        rows.append(row)
    daily = pd.DataFrame(rows).set_index("date")
    yearly = daily.groupby(daily.index.year)[["perfect", "persistence", "ml"]].sum(min_count=1)
    n_days = daily.groupby(daily.index.year).size()
    yearly["days"] = n_days
    test = m[m.index.year >= FIRST_TEST_YEAR]
    errors = {"MAE persistence": mae(persist.loc[test.index], test), "MAE ML": mae(ml, test)}
    return m, daily, yearly, errors


def main():
    bat = Battery()
    results = {}
    for zone in ["DE", "FR"]:
        print(f"Running {zone}…")
        results[zone] = run_zone(zone, bat)
        results[zone][2].round(0).to_csv(OUT / f"results_yearly_{zone}.csv")

    # Figure 1: revenue per year and strategy (EUR per MW of battery)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, (zone, (_, _, yearly, _)) in zip(axes, results.items()):
        x = np.arange(len(yearly)); w = 0.27
        for i, (col, colr, lab) in enumerate([("perfect", "#1f4e79", "Perfect foresight"),
                                               ("ml", "#2e8b57", "ML forecast"),
                                               ("persistence", "#c0392b", "Persistence (D-1)")]):
            ax.bar(x + (i - 1) * w, yearly[col] / bat.power_mw / 1000, width=w, color=colr, label=lab)
        last = results[zone][1].index.max()
        ax.set_xticks(x); ax.set_xticklabels([f"{y}\n(to {last:%b})" if y == last.year and last.month < 12 else str(y) for y in yearly.index], fontsize=8)
        ax.set_title(f"{zone}: day-ahead arbitrage revenue")
        ax.set_ylabel("k EUR per MW per year")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "revenue_by_year.png"); plt.close(fig)

    # Figure 2: an example day (highest-spread day of the last full year, Germany)
    m, daily, _, _ = results["DE"]
    last = daily[daily.index.year == daily.index.year.max() - 1]
    day = last["spread"].idxmax()
    c, d, s = schedule(m.loc[day].values, bat)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 5), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
    ax1.plot(range(24), m.loc[day].values, color="#1f4e79", marker=".")
    ax1.set_ylabel("Day-ahead price\n(EUR/MWh)")
    ax1.set_title(f"Optimal schedule on {day:%d %b %Y} (Germany, perfect foresight)")
    ax2.bar(range(24), d - c, color=np.where(d - c > 0, "#2e8b57", "#c0392b"), label="Discharge (+) / charge (-), MW")
    ax2.plot(range(24), s, color="black", marker=".", lw=1, label="State of charge, MWh")
    ax2.axhline(0, color="grey", lw=.6)
    ax2.set_xlabel("Hour"); ax2.set_xticks(range(0, 24, 2))
    ax2.legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout(); fig.savefig(FIG / "example_day_DE.png"); plt.close(fig)

    # Summary
    lines = ["# Results summary", "", f"Battery: {bat}", ""]
    for zone, (_, daily, yearly, errors) in results.items():
        lines.append(f"## {zone}")
        lines.append("| year | perfect (EUR/MW) | ML (EUR/MW) | persistence (EUR/MW) | ML capture | persistence capture |")
        lines.append("|---|---|---|---|---|---|")
        for y, r in yearly.iterrows():
            ml = f"{r['ml']:,.0f}" if pd.notna(r["ml"]) else "-"
            cap_ml = f"{r['ml'] / r['perfect']:.0%}" if pd.notna(r["ml"]) else "-"
            ylab = f"{y} (to {daily.index.max():%b})" if y == daily.index.max().year and daily.index.max().month < 12 else y
            lines.append(f"| {ylab} | {r['perfect']:,.0f} | {ml} | {r['persistence']:,.0f} | {cap_ml} | {r['persistence'] / r['perfect']:.0%} |")
        lines.append(f"\nForecast error on {FIRST_TEST_YEAR}+ (EUR/MWh): " + ", ".join(f"{k} = {v:.1f}" for k, v in errors.items()) + "\n")
    (OUT / "results_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
