# B4: matched-activity test

Nearest neighbours in (activity, density) space among 611 scanned 2D rules, for each reference rule. Distance is |Δactivity| + |Δdensity|; scores are the 3-draw scan values unless marked as re-scored.

## Life (B3/S23) — activity 0.0529, density 0.075, **S = 17.57**

| neighbour | activity | density | S | ΔS |
|---|---|---|---|---|
| `B458/S25678` | 0.0107 | 0.072 | 15.57 | -2.00 |
| `B4678/S1246` | 0.0044 | 0.075 | 8.97 | -8.61 |
| `B357/S0178` | 0.0043 | 0.071 | 9.35 | -8.22 |
| `B6/S345` | 0.0001 | 0.075 | 6.36 | -11.21 |
| `B47/S023` | 0.0003 | 0.071 | 7.17 | -10.40 |

## Diamoeba (B35678/S5678) — activity 0.0163, density 0.670, **S = 25.60**

| neighbour | activity | density | S | ΔS |
|---|---|---|---|---|
| `B348/S34567` | 0.0170 | 0.695 | 10.55 | -15.04 |
| `B358/S023456` | 0.0132 | 0.637 | 12.99 | -12.61 |
| `B24/S24568` | 0.0039 | 0.693 | 9.69 | -15.91 |
| `B1678/S345678` | 0.0152 | 0.705 | 12.95 | -12.65 |
| `B268/S24567` | 0.0590 | 0.668 | 15.34 | -10.26 |

## Serviettes (B234/S) — activity 0.7426, density 0.371, **S = 17.01**

| neighbour | activity | density | S | ΔS |
|---|---|---|---|---|
| `B1247/S8` | 0.7397 | 0.370 | 14.66 | -2.35 |
| `B234/S68` | 0.7435 | 0.388 | 15.24 | -1.77 |
| `B134/S` | 0.7302 | 0.365 | 12.40 | -4.61 |
| `B245/S067` | 0.7290 | 0.380 | 12.02 | -4.99 |
| `B1238/S0` | 0.7237 | 0.364 | 19.65 | +2.64 |

## DayNight (B3678/S34678) — activity 0.0698, density 0.487, **S = 17.66**

| neighbour | activity | density | S | ΔS |
|---|---|---|---|---|
| `B1/S3456` | 0.0444 | 0.476 | 13.09 | -4.57 |
| `B1378/S1234` | 0.0354 | 0.498 | 12.01 | -5.65 |
| `B238/S2347` | 0.0340 | 0.500 | 13.83 | -3.83 |
| `B127/S23478` | 0.0440 | 0.460 | 12.55 | -5.11 |
| `B37/S012348` | 0.0159 | 0.488 | 11.89 | -5.77 |

## Re-scored at 10 draws (the 3-draw scan gaps confirmed)

| rule | role | activity | density | S (10 draws) |
|---|---|---|---|---|
| `B3/S23` | Life (B3/S23) | 0.0529 | 0.075 | 17.08 ± 1.91 |
| `B458/S25678` | nearest neighbour | 0.0107 | 0.072 | 15.22 ± 1.58 |

| `B35678/S5678` | Diamoeba (B35678/S5678) | 0.0163 | 0.670 | 24.48 ± 1.95 |
| `B348/S34567` | nearest neighbour | 0.0170 | 0.695 | 10.71 ± 1.00 |

| `B234/S` | Serviettes (B234/S) | 0.7426 | 0.371 | 16.68 ± 1.72 |
| `B1247/S8` | nearest neighbour | 0.7397 | 0.370 | 14.63 ± 1.27 |

| `B3678/S34678` | DayNight (B3678/S34678) | 0.0698 | 0.487 | 17.39 ± 2.06 |
| `B1/S3456` | nearest neighbour | 0.0444 | 0.476 | 12.74 ± 0.86 |

## The two contrasts that decide it

**Same activity, different score.** Diamoeba (activity 0.0163, density 0.670) scores **25.60**; Coral (activity 0.0177, density 0.784) scores **16.26** — activities agree to within 0.0014 yet the scores differ by **9.34 bits**.

**Different activity, same score.** Life (activity 0.0529) and Serviettes (activity 0.7426) differ by a factor of 14 in activity and 0.296 in density, yet score **17.57** and **17.01** — a gap of 0.56 bits.

