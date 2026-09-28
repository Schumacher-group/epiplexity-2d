# B1: do activity and density explain the 1D ECA ranking?

88 locally-unique ECA rules, paper settings (width 64, burn-in 1000, tau = 32, N = 512).

| model | R² | adjusted R² |
|---|---|---|
| activity only | 0.124 | 0.113 |
| density only | 0.248 | 0.239 |
| activity + density | 0.252 | 0.234 |
| activity + density + balance | 0.252 | 0.225 |
| activity + activity^2 + density + balance | 0.522 | 0.499 |

### Largest positive residuals (score higher than activity/density predict)

| rule | score | predicted | residual | activity | density |
|---|---|---|---|---|---|
| 110 | 63.02 | 18.35 | +44.68 | 0.4285 | 0.5757 |
| 25 | 42.87 | 15.16 | +27.71 | 0.6864 | 0.4463 |
| 22 | 35.54 | 11.48 | +24.05 | 0.5138 | 0.3414 |
| 73 | 37.37 | 14.57 | +22.80 | 0.3300 | 0.4610 |
| 9 | 34.77 | 13.93 | +20.84 | 0.6431 | 0.4099 |
| 41 | 33.64 | 12.92 | +20.72 | 0.6387 | 0.3769 |
| 54 | 36.63 | 16.13 | +20.50 | 0.7131 | 0.4756 |
| 18 | 18.97 | 6.05 | +12.92 | 0.3531 | 0.1765 |

**Rule 110**: observed score 63.02 (rank 1 of 88). The activity+density model predicts 18.35, which would rank **4 of 88**; residual +44.68.

Pearson r(activity, score) = 0.352; r(density, score) = 0.498; r(balance, score) = 0.470.
