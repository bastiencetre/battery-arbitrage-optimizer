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
from src.risk import common_days, monthly_gain, risk_table

OUT = Path(__file__).resolve().parent
FIG = OUT / "figures"; FIG.mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
FIRST_TEST_YEAR = 2023
STRATEGIES = {"perfect": "Perfect foresight", "ml": "ML forecast", "persistence": "Persistence"}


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
    results, gains = {}, {}
    for zone in ["DE", "FR"]:
        print(f"Running {zone}…")
        results[zone] = run_zone(zone, bat)
        results[zone][2].round(0).to_csv(OUT / f"results_yearly_{zone}.csv")
        gains[zone] = common_days(results[zone][1], list(STRATEGIES), FIRST_TEST_YEAR)
        monthly_gain(gains[zone]).round(0).to_csv(OUT / f"results_monthly_{zone}.csv", index_label="month")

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

    # Figure 3: revenue month by month over the test years, ML strategy against the upper bound
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.2), sharex=True, sharey=True)
    for ax, (zone, g) in zip(axes, gains.items()):
        monthly = monthly_gain(g) / bat.power_mw / 1000
        x = np.arange(len(monthly)); worst = int(monthly["ml"].argmin())
        ax.bar(x, monthly["ml"], width=0.8, color="#2e8b57", label="ML forecast")
        ax.step(x, monthly["perfect"], where="mid", color="#1f4e79", lw=1.3, label="Perfect foresight")
        ax.annotate(f"worst month: {monthly['ml'].iloc[worst]:.1f}k", (worst, monthly["ml"].iloc[worst]),
                    xytext=(worst, 9.5), ha="center", fontsize=8, arrowprops={"arrowstyle": "-", "lw": 0.8})
        ax.set_title(f"{zone}: monthly day-ahead revenue"); ax.set_ylabel("k EUR per MW")
        ticks = [i for i, p in enumerate(monthly.index) if p.month in (1, 7)]
        ax.set_xticks(ticks); ax.set_xticklabels([f"{monthly.index[i].to_timestamp():%b %Y}" for i in ticks], fontsize=8)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout(); fig.savefig(FIG / "revenue_by_month.png"); plt.close(fig)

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
        g = gains[zone]
        lines.append(f"Risk, {g.index.min():%b %Y} to {g.index.max():%b %Y}, {len(g)} days:\n")
        lines.append("| strategy | average month (EUR/MW) | worst month (EUR/MW) | losing months | losing days | worst day (EUR/MW) |")
        lines.append("|---|---|---|---|---|---|")
        for name, r in risk_table(g).iterrows():
            lines.append(f"| {STRATEGIES[name]} | {r['mean_month']:,.0f} | {r['worst_month_gain']:,.0f} ({r['worst_month']}) "
                         f"| {r['losing_months']} | {r['losing_days']:.1%} | {r['worst_day_gain']:,.0f} ({r['worst_day']}) |")
        lines.append("")
    (OUT / "results_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
