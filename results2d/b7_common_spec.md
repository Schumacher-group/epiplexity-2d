# B7: common specification, 1D and 2D

Every specification fitted to BOTH dimensions, so the R² values compare like with like. 88 ECA rules; 611 sampled 2D Life-like rules. `balance` is density·(1−density); `log activity` is log₁₀(max(activity, 1e-4)).

| specification | 1D R² | 1D adj R² | 2D R² | 2D adj R² | rule 110 residual (bits) |
|---|---|---|---|---|---|
| activity + density (linear) | 0.252 | 0.234 | 0.412 | 0.410 | **+44.70** |
| + balance | 0.252 | 0.225 | 0.489 | 0.487 | **+44.68** |
| + activity^2 (inverted U) | 0.522 | 0.499 | 0.503 | 0.500 | **+35.58** |
| + activity^3 | 0.535 | 0.507 | 0.520 | 0.516 | **+36.73** |
| log activity + density + balance | 0.333 | 0.309 | 0.679 | 0.678 | **+42.94** |
| full: cubic activity + log activity + density + balance | 0.537 | 0.502 | 0.762 | 0.759 | **+36.27** |

## Rule 110 against the best-fitting 1D model

Best 1D specification by adjusted R²: **+ activity^3** (R² = 0.535).

Rule 110's residual against it is **+36.73 bits**, which is rank **1 of 88** among positive residuals.

| rank | rule | score | predicted | residual |
|---|---|---|---|---|
| 1 | 110 | 63.02 | 26.29 | +36.73 |
| 2 | 25 | 42.87 | 19.72 | +23.15 |
| 3 | 73 | 37.37 | 17.60 | +19.77 |
| 4 | 22 | 35.54 | 17.05 | +18.49 |
| 5 | 54 | 36.63 | 20.34 | +16.29 |
| 6 | 9 | 34.77 | 19.06 | +15.71 |
| 7 | 41 | 33.64 | 17.95 | +15.69 |
| 8 | 126 | 23.11 | 15.03 | +8.08 |

## Largest positive residuals in 2D under the same specification (R² = 0.520)

| rank | rule | score | predicted | residual |
|---|---|---|---|---|
| 1 | `B35678/S5678` Diamoeba | 25.60 | 10.55 | +15.05 |
| 2 | `B3468/S02`  | 20.64 | 6.95 | +13.69 |
| 3 | `B347/S027`  | 20.03 | 7.08 | +12.95 |
| 4 | `B348/S028`  | 18.65 | 6.39 | +12.27 |
| 5 | `B348/S05`  | 18.78 | 6.57 | +12.21 |
| 6 | `B34/S046`  | 17.47 | 6.31 | +11.15 |
| 7 | `B3/S04567`  | 15.54 | 6.14 | +9.40 |
| 8 | `B3/S23` Life | 17.57 | 8.36 | +9.22 |
| 9 | `B36/S13567`  | 15.62 | 6.84 | +8.78 |
| 10 | `B14568/S678`  | 21.14 | 12.38 | +8.77 |

### Residual rank of the named 2D reference rules

| rule | residual | rank of 611 |
|---|---|---|
| Life `B3/S23` | +9.22 | 8 / 611 |
| Diamoeba `B35678/S5678` | +15.05 | 1 / 611 |
| Serviettes `B234/S` | +4.40 | 44 / 611 |
| Day & Night `B3678/S34678` | +5.44 | 37 / 611 |
| HighLife `B36/S23` | +6.41 | 32 / 611 |
| Coral `B3/S45678` | +6.54 | 31 / 611 |
| Seeds `B2/S` | +0.32 | 218 / 611 |
