# Battery arbitrage on the German and French day-ahead markets

How much can a grid battery earn by buying power when it is cheap and selling it when it is expensive, and how much of that value survives when you have to **forecast** tomorrow's prices instead of knowing them?

A 1 MW / 2 MWh battery is optimised day by day with a **linear programme** and settled at the real day-ahead prices for 2019–2026. Three strategies are compared:

| strategy | schedule built on | role |
|---|---|---|
| Perfect foresight | the actual prices of the day | theoretical maximum |
| Persistence | yesterday's prices | naive benchmark |
| ML forecast | gradient-boosting forecast trained walk-forward | realistic strategy |

## Key results

![revenue](figures/revenue_by_year.png)

Revenue per MW of battery (EUR/MW/year, day-ahead only):

| | 2023 | 2024 | 2025 | 2026 (Jan–Nov) |
|---|---|---|---|---|
| **DE** perfect foresight | 54,277 | 65,671 | 74,517 | 85,136 |
| DE ML forecast | 44,362 (82%) | 56,463 (86%) | 64,810 (87%) | 75,106 (88%) |
| DE persistence | 40,423 (74%) | 51,499 (78%) | 60,848 (82%) | 71,034 (83%) |
| **FR** perfect foresight | 45,105 | 44,409 | 53,619 | 76,435 |
| FR ML forecast | 35,806 (79%) | 35,313 (80%) | 44,237 (83%) | 66,274 (87%) |
| FR persistence | 31,783 (70%) | 30,354 (68%) | 39,807 (74%) | 61,656 (81%) |

(% = share of the perfect-foresight value captured)

1. **Arbitrage value has grown with solar.** German perfect-foresight revenue rose from about EUR 12k/MW in 2019 to about EUR 75k/MW in 2025. The spread between the midday solar trough and the evening peak widened. 2022 (EUR 105k) was a one-off due to the gas crisis and extreme price levels.
2. **The forecast is worth money.** The ML schedule captures 79–88% of the theoretical value against 68–83% for the naive one. That is about EUR 4–5k more per MW per year in both countries, or roughly EUR 0.4–0.5m a year on a 100 MW portfolio.
3. **The daily shape is increasingly predictable.** Even the naive strategy keeps improving (74% → 83% in Germany), because the solar-driven "charge at noon, discharge in the evening" pattern now repeats almost every day.
4. **A small error in price level can still give the right schedule.** The ML forecast only cuts the hourly error modestly (MAE 25.2 vs 28.5 EUR/MWh in Germany, 2023+). The battery only needs the *ranking* of hours to be right, not the exact price.

![example day](figures/example_day_DE.png)

## Risk: how the revenue is spread

Same days for all strategies, January 2023 to November 2026, EUR per MW. Gains are net of the EUR 5/MWh degradation cost but before investment and fixed costs, so a "losing" day or month is one where trading alone lost money.

| | average month | worst month | losing months | losing days | worst day |
|---|---|---|---|---|---|
| **DE** perfect foresight | 5,949 | 1,890 (Feb 2024) | 0 of 47 | 0% | 1 |
| DE ML forecast | 5,122 | 1,166 (Jan 2024) | 0 of 47 | 2.2% | −26 |
| DE persistence | 4,762 | 1,024 (Feb 2024) | 0 of 47 | 3.6% | −69 |
| **FR** perfect foresight | 4,672 | 1,844 (Feb 2024) | 0 of 47 | 0% | 8 |
| FR ML forecast | 3,864 | 1,281 (Dec 2025) | 0 of 47 | 1.1% | −20 |
| FR persistence | 3,481 | 1,038 (Dec 2025) | 0 of 47 | 3.1% | −70 |

![monthly revenue](figures/revenue_by_month.png)

- **The risk is a weak month, not a trading loss.** No month is negative, but with a forecast or with persistence the worst one brings in only a quarter to a third of the average. All the worst months fall between December and February.
- **The forecast helps on the bad days too.** It has fewer losing days than persistence, and its worst day is much milder.
- **Even perfect foresight has weak months** (EUR 1.8–1.9k), because the price spread itself is small. A better forecast cannot remove that part of the risk.

## The optimisation

For each day, with hourly prices p_t, charge c_t, discharge d_t and state of charge s_t:

```
maximise   Σ p_t (d_t − c_t) − k · Σ d_t                (k = EUR 5/MWh degradation cost)
subject to s_t = s_{t−1} + η·c_t − d_t/η                (η = √0.88, i.e. 88% round trip)
           0 ≤ c_t, d_t ≤ 1 MW,   0 ≤ s_t ≤ 2 MWh
           s_0 = s_24 = 1 MWh                           (same state of charge every midnight)
           Σ d_t ≤ 1.5 × 2 MWh                          (cycle limit)
```

Solved with `scipy.optimize.linprog` (HiGHS). About 3,000 days per country take a few seconds.

## The forecast (and how leakage is avoided)

The day-ahead auction for day D closes at **noon on D−1**. At that moment the prices of D−1 are known (they were set the day before), but the prices of day D are not. Features are therefore limited to:

- prices of the same hour on D−1, D−2 and D−7,
- the mean, min and max of D−1 and the mean of D−7,
- hour, day of week and month.

D−k means calendar days. Days without 24 distinct hourly prices (spring clock change, one gap in the French data) are not traded, and when one of them is needed as D−k, the last complete day before it is used.

Model: `HistGradientBoostingRegressor`, trained **walk-forward** (train on all years before Y, test on Y) for Y = 2023 … 2026.

The figures above were produced with scikit-learn 1.10.0. The ML revenue of a given year moves by about 1%, and by up to 2–3% in the runs checked, with the scikit-learn version or the random seed. Smaller differences between two models should not be read as progress.

## Limits and next steps

- Day-ahead only. A real battery stacks revenues: intraday, balancing (aFRR/FCR) and capacity. Day-ahead arbitrage is a lower bound.
- Hourly resolution. Since 1 Oct 2025 the day-ahead market runs in 15-minute products. Averaging them to the hour understates the 2025–2026 spreads.
- Price taker. The battery does not move prices, which is fine at 1 MW but not for a large fleet.
- Linear degradation cost and a single round-trip efficiency.
- Fundamentals are not used yet, and they are not all available in time:
  - **Load**: the day-ahead forecast must be published at least two hours before the auction closes ([Regulation (EU) 543/2013](https://eur-lex.europa.eu/eli/reg/2013/543/oj), art. 6), so it is the natural next feature. It can be revised afterwards, so an archived value is not always the one known at noon.
  - **Wind and solar**: the forecasts are only due by 18:00 on D−1 (art. 14), after the auction, and are then updated intraday. Using the archived series could leak information. They would need forecasts with an issue time before noon, such as archived weather-model runs.
  - **TTF and EUA**: the last settlement known at noon on D−1 is that of the previous trading day, not of D−1 itself.

## Run it

```bash
pip install -r requirements.txt
python run.py
```

Tests run offline on synthetic prices: battery constraints, perfect foresight never beaten on the same objective, no price from day D or later in the forecast of day D, and risk measures checked by hand.

```bash
pip install pytest
pytest -q
```

## Data

[Energy-Charts](https://www.energy-charts.info) API by Fraunhofer ISE (Bundesnetzagentur | SMARD.de, ENTSO-E), licensed CC BY 4.0.
