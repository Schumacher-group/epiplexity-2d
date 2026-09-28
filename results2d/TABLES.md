# 2D epiplexity score tables (mean ± std over 10 draws)

## Main run: depth-3 observer (radius 2), prescribed settings
STEP 0 (eca_reservoir_scores.csv): top rules: [('110', 63.02304039001465), ('25', 42.871056365966794), ('73', 37.368628311157224), ('54', 36.632836532592776), ('22', 35.538970184326175), ('9', 34.77284240722656)]
STEP 0 pass condition (rule 110 first over 88 rules): PASS

| setting | burn-in | Life | best complex | best chaotic | best ordered | outcome check |
|---|---|---|---|---|---|---|
| 16x16_c64 | 0 | 10.88±0.83 | Life 10.88±0.83 | Seeds 9.81±0.90 | Vote 10.58±0.98 | chaotic: above; ordered: above |
| 16x16_c64 | 32 | 11.85±1.11 | Life 11.85±1.11 | Seeds 11.61±1.14 | Maze 5.20±0.58 | chaotic: above; ordered: SEP |
| 16x16_c64 | 128 | 12.32±0.96 | Life 12.32±0.96 | Seeds 11.69±1.13 | Maze 5.20±0.58 | chaotic: above; ordered: SEP |
| 16x16_c64 | 1000 | 8.72±1.11 | DayNight 14.24±1.14 | Seeds 11.86±1.20 | Maze 5.20±0.58 | chaotic: BELOW; ordered: SEP |
| 32x32_c16 | 0 | 3.90±0.95 | Life 3.90±0.95 | Seeds 2.77±1.02 | Vote 6.66±1.41 | chaotic: above; ordered: BELOW |
| 32x32_c16 | 32 | 4.11±1.37 | DayNight 5.25±1.32 | Seeds 2.84±1.27 | Vote 5.50±1.15 | chaotic: above; ordered: BELOW |
| 32x32_c16 | 128 | 3.91±1.12 | DayNight 5.70±1.19 | Seeds 2.87±1.27 | Vote 5.50±1.15 | chaotic: above; ordered: BELOW |
| 32x32_c16 | 1000 | 4.72±1.29 | DayNight 6.26±1.61 | Seeds 2.84±1.28 | Vote 5.50±1.15 | chaotic: above; ordered: BELOW |

### 16x16_c64
| rule | observed | burn-in 0 | burn-in 32 | burn-in 128 | burn-in 1000 |
|---|---|---|---|---|---|
| Life (B3/S23) | complex | 10.88 ± 0.83 | 11.85 ± 1.11 | 12.32 ± 0.96 | 8.72 ± 1.11 |
| HighLife (B36/S23) | complex | 10.48 ± 1.25 | 11.29 ± 0.83 | 11.35 ± 1.21 | 7.58 ± 0.77 |
| DayNight (B3678/S34678) | complex | 8.89 ± 0.83 | 11.07 ± 1.12 | 11.57 ± 1.17 | 14.24 ± 1.14 |
| Seeds (B2/S) | chaotic | 9.81 ± 0.90 | 11.61 ± 1.14 | 11.69 ± 1.13 | 11.86 ± 1.20 |
| LwoD (B3/S012345678) | ordered | 7.88 ± 0.56 | 5.02 ± 0.59 | 5.02 ± 0.59 | 5.02 ± 0.59 |
| Maze (B3/S12345) | ordered | 9.12 ± 0.72 | 5.20 ± 0.58 | 5.20 ± 0.58 | 5.20 ± 0.58 |
| Vote (B5678/S45678) | ordered | 10.58 ± 0.98 | 5.13 ± 0.58 | 5.13 ± 0.58 | 5.13 ± 0.58 |
| Stains (B3678/S235678) | ordered | 9.58 ± 0.71 | 3.00 ± 0.42 | 3.00 ± 0.42 | 3.00 ± 0.42 |
| Null (B/S) | null | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

### 32x32_c16
| rule | observed | burn-in 0 | burn-in 32 | burn-in 128 | burn-in 1000 |
|---|---|---|---|---|---|
| Life (B3/S23) | complex | 3.90 ± 0.95 | 4.11 ± 1.37 | 3.91 ± 1.12 | 4.72 ± 1.29 |
| HighLife (B36/S23) | complex | 3.00 ± 0.83 | 4.09 ± 1.39 | 3.77 ± 1.22 | 3.81 ± 1.00 |
| DayNight (B3678/S34678) | complex | 2.84 ± 0.98 | 5.25 ± 1.32 | 5.70 ± 1.19 | 6.26 ± 1.61 |
| Seeds (B2/S) | chaotic | 2.77 ± 1.02 | 2.84 ± 1.27 | 2.87 ± 1.27 | 2.84 ± 1.28 |
| LwoD (B3/S012345678) | ordered | 4.70 ± 1.09 | 4.73 ± 1.14 | 4.73 ± 1.14 | 4.73 ± 1.14 |
| Maze (B3/S12345) | ordered | 4.98 ± 1.32 | 4.61 ± 1.32 | 4.61 ± 1.32 | 4.61 ± 1.32 |
| Vote (B5678/S45678) | ordered | 6.66 ± 1.41 | 5.50 ± 1.15 | 5.50 ± 1.15 | 5.50 ± 1.15 |
| Stains (B3678/S235678) | ordered | 3.41 ± 0.96 | 3.11 ± 1.16 | 3.11 ± 1.16 | 3.11 ± 1.16 |
| Null (B/S) | null | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

## Diagnostic: 32x32 torus, 64 channels, depth 3
| setting | burn-in | Life | best complex | best chaotic | best ordered | outcome check |
|---|---|---|---|---|---|---|
| 32x32_c64 | 0 | 9.84±1.05 | Life 9.84±1.05 | Seeds 9.38±1.01 | Vote 10.91±1.08 | chaotic: above; ordered: BELOW |
| 32x32_c64 | 32 | 11.69±1.43 | Life 11.69±1.43 | Seeds 9.29±1.12 | Vote 5.56±0.79 | chaotic: above; ordered: SEP |
| 32x32_c64 | 128 | 12.00±1.28 | Life 12.00±1.28 | Seeds 9.39±1.14 | Vote 5.56±0.79 | chaotic: SEP; ordered: SEP |
| 32x32_c64 | 1000 | 10.12±1.35 | DayNight 12.74±1.07 | Seeds 9.32±1.03 | Vote 5.56±0.79 | chaotic: above; ordered: SEP |

### 32x32_c64
| rule | observed | burn-in 0 | burn-in 32 | burn-in 128 | burn-in 1000 |
|---|---|---|---|---|---|
| Life (B3/S23) | complex | 9.84 ± 1.05 | 11.69 ± 1.43 | 12.00 ± 1.28 | 10.12 ± 1.35 |
| HighLife (B36/S23) | complex | 9.45 ± 1.11 | 10.86 ± 1.25 | 10.85 ± 1.34 | 9.06 ± 1.05 |
| DayNight (B3678/S34678) | complex | 7.50 ± 0.84 | 9.94 ± 1.24 | 10.49 ± 1.31 | 12.74 ± 1.07 |
| Seeds (B2/S) | chaotic | 9.38 ± 1.01 | 9.29 ± 1.12 | 9.39 ± 1.14 | 9.32 ± 1.03 |
| LwoD (B3/S012345678) | ordered | 8.23 ± 0.70 | 5.28 ± 0.76 | 5.28 ± 0.76 | 5.28 ± 0.76 |
| Maze (B3/S12345) | ordered | 9.72 ± 0.86 | 5.52 ± 0.72 | 5.52 ± 0.72 | 5.52 ± 0.72 |
| Vote (B5678/S45678) | ordered | 10.91 ± 1.08 | 5.56 ± 0.79 | 5.56 ± 0.79 | 5.56 ± 0.79 |
| Stains (B3678/S235678) | ordered | 8.58 ± 0.90 | 3.47 ± 0.41 | 3.47 ± 0.41 | 3.47 ± 0.42 |
| Null (B/S) | null | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

## Follow-up: depth-2 observer (radius 1), prescribed settings
| setting | burn-in | Life | best complex | best chaotic | best ordered | outcome check |
|---|---|---|---|---|---|---|
| 16x16_c64 | 0 | 18.03±0.80 | HighLife 18.41±0.66 | Seeds 15.70±0.79 | Stains 17.73±0.81 | chaotic: SEP; ordered: above |
| 16x16_c64 | 32 | 20.38±0.67 | Life 20.38±0.67 | Seeds 19.85±0.71 | Maze 5.76±0.41 | chaotic: above; ordered: SEP |
| 16x16_c64 | 128 | 21.61±0.66 | Life 21.61±0.66 | Seeds 20.40±0.87 | Maze 5.76±0.41 | chaotic: above; ordered: SEP |
| 16x16_c64 | 1000 | 14.05±1.58 | DayNight 20.65±0.69 | Seeds 20.15±1.00 | Maze 5.74±0.43 | chaotic: BELOW; ordered: SEP |
| 32x32_c16 | 0 | 5.99±1.51 | Life 5.99±1.51 | Seeds 4.46±1.47 | Maze 7.22±1.56 | chaotic: above; ordered: BELOW |
| 32x32_c16 | 32 | 6.11±1.73 | DayNight 6.68±1.60 | Seeds 5.32±1.46 | Vote 5.85±1.10 | chaotic: above; ordered: above |
| 32x32_c16 | 128 | 5.93±1.64 | DayNight 7.31±1.49 | Seeds 5.31±1.51 | Vote 5.85±1.10 | chaotic: above; ordered: above |
| 32x32_c16 | 1000 | 7.16±1.79 | DayNight 8.20±0.89 | Seeds 5.33±1.45 | Vote 5.85±1.10 | chaotic: above; ordered: above |

### 16x16_c64
| rule | observed | burn-in 0 | burn-in 32 | burn-in 128 | burn-in 1000 |
|---|---|---|---|---|---|
| Life (B3/S23) | complex | 18.03 ± 0.80 | 20.38 ± 0.67 | 21.61 ± 0.66 | 14.05 ± 1.58 |
| HighLife (B36/S23) | complex | 18.41 ± 0.66 | 19.84 ± 0.71 | 20.54 ± 0.89 | 13.12 ± 1.12 |
| DayNight (B3678/S34678) | complex | 16.98 ± 0.89 | 19.48 ± 0.76 | 19.77 ± 0.68 | 20.65 ± 0.69 |
| Seeds (B2/S) | chaotic | 15.70 ± 0.79 | 19.85 ± 0.71 | 20.40 ± 0.87 | 20.15 ± 1.00 |
| LwoD (B3/S012345678) | ordered | 11.44 ± 0.42 | 5.17 ± 0.20 | 5.17 ± 0.20 | 5.17 ± 0.20 |
| Maze (B3/S12345) | ordered | 12.82 ± 0.35 | 5.76 ± 0.41 | 5.76 ± 0.41 | 5.74 ± 0.43 |
| Vote (B5678/S45678) | ordered | 13.12 ± 0.49 | 4.97 ± 0.49 | 4.97 ± 0.49 | 4.97 ± 0.49 |
| Stains (B3678/S235678) | ordered | 17.73 ± 0.81 | 3.29 ± 0.71 | 3.29 ± 0.71 | 3.29 ± 0.71 |
| Null (B/S) | null | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

### 32x32_c16
| rule | observed | burn-in 0 | burn-in 32 | burn-in 128 | burn-in 1000 |
|---|---|---|---|---|---|
| Life (B3/S23) | complex | 5.99 ± 1.51 | 6.11 ± 1.73 | 5.93 ± 1.64 | 7.16 ± 1.79 |
| HighLife (B36/S23) | complex | 5.00 ± 1.20 | 6.06 ± 1.58 | 5.69 ± 1.47 | 5.95 ± 1.53 |
| DayNight (B3678/S34678) | complex | 4.49 ± 1.56 | 6.68 ± 1.60 | 7.31 ± 1.49 | 8.20 ± 0.89 |
| Seeds (B2/S) | chaotic | 4.46 ± 1.47 | 5.32 ± 1.46 | 5.31 ± 1.51 | 5.33 ± 1.45 |
| LwoD (B3/S012345678) | ordered | 6.96 ± 1.44 | 5.49 ± 0.80 | 5.49 ± 0.80 | 5.49 ± 0.80 |
| Maze (B3/S12345) | ordered | 7.22 ± 1.56 | 5.56 ± 0.78 | 5.56 ± 0.78 | 5.55 ± 0.78 |
| Vote (B5678/S45678) | ordered | 7.09 ± 1.63 | 5.85 ± 1.10 | 5.85 ± 1.10 | 5.85 ± 1.10 |
| Stains (B3678/S235678) | ordered | 5.33 ± 1.26 | 3.90 ± 1.21 | 3.90 ± 1.21 | 3.91 ± 1.21 |
| Null (B/S) | null | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
