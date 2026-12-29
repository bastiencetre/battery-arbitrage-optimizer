# Results summary

Battery: Battery(power_mw=1.0, energy_mwh=2.0, round_trip=0.88, deg_cost=5.0, max_cycles=1.5, soc_start=0.5)

## DE
| year | perfect (EUR/MW) | ML (EUR/MW) | persistence (EUR/MW) | ML capture | persistence capture |
|---|---|---|---|---|---|
| 2019 | 12,034 | - | 5,346 | - | 44% |
| 2020 | 14,131 | - | 7,934 | - | 56% |
| 2021 | 41,298 | - | 27,742 | - | 67% |
| 2022 | 105,063 | - | 77,381 | - | 74% |
| 2023 | 54,277 | 44,362 | 40,423 | 82% | 74% |
| 2024 | 65,671 | 56,463 | 51,499 | 86% | 78% |
| 2025 | 74,517 | 64,810 | 60,848 | 87% | 82% |
| 2026 (to Nov) | 85,136 | 75,106 | 71,034 | 88% | 83% |

Forecast error on 2023+ (EUR/MWh): MAE persistence = 28.5, MAE ML = 25.2

Risk, Jan 2023 to Nov 2026, 1426 days:

| strategy | average month (EUR/MW) | worst month (EUR/MW) | losing months | losing days | worst day (EUR/MW) |
|---|---|---|---|---|---|
| Perfect foresight | 5,949 | 1,890 (2024-02) | 0 | 0.0% | 1 (2025-10-04) |
| ML forecast | 5,122 | 1,166 (2024-01) | 0 | 2.2% | -26 (2024-01-13) |
| Persistence | 4,762 | 1,024 (2024-02) | 0 | 3.6% | -69 (2026-11-16) |

## FR
| year | perfect (EUR/MW) | ML (EUR/MW) | persistence (EUR/MW) | ML capture | persistence capture |
|---|---|---|---|---|---|
| 2019 | 9,397 | - | 4,439 | - | 47% |
| 2020 | 9,696 | - | 5,138 | - | 53% |
| 2021 | 35,188 | - | 22,993 | - | 65% |
| 2022 | 84,526 | - | 45,405 | - | 54% |
| 2023 | 45,105 | 35,806 | 31,783 | 79% | 70% |
| 2024 | 44,409 | 35,313 | 30,354 | 80% | 68% |
| 2025 | 53,619 | 44,237 | 39,807 | 83% | 74% |
| 2026 (to Nov) | 76,435 | 66,274 | 61,656 | 87% | 81% |

Forecast error on 2023+ (EUR/MWh): MAE persistence = 23.2, MAE ML = 21.4

Risk, Jan 2023 to Nov 2026, 1425 days:

| strategy | average month (EUR/MW) | worst month (EUR/MW) | losing months | losing days | worst day (EUR/MW) |
|---|---|---|---|---|---|
| Perfect foresight | 4,672 | 1,844 (2024-02) | 0 | 0.0% | 8 (2023-12-24) |
| ML forecast | 3,864 | 1,281 (2025-12) | 0 | 1.1% | -20 (2024-04-16) |
| Persistence | 3,481 | 1,038 (2025-12) | 0 | 3.1% | -70 (2026-11-23) |
