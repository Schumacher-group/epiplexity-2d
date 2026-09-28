# B1/B2/B3: what does the estimator measure, in 1D and in 2D?

Identical regression specification applied to the 88 locally-unique ECA rules at the paper's settings and to 611 randomly sampled 2D Life-like rules at the primary 2D configuration (32×32, 64ch, τ=32, burn-in 128).

## Variance explained by activity and density

| model | 1D R² (n=88) | 2D R² (n=611) |
|---|---|---|
| activity only | 0.124 | 0.365 |
| density only | 0.248 | 0.239 |
| activity + density | 0.252 | 0.412 |
| activity + density + balance | 0.252 | 0.489 |
| activity + activity^2 + density + balance | 0.522 | 0.503 |

## Rule 110 against the activity+density model

Observed score **63.02**, rank **1 of 88**. Predicted from activity and density alone: **18.35**, which would rank **3 of 88**. Residual **+44.68 bits** — the largest in the set.

## Matched-activity pairs in 2D

Pairs of 2D rules whose activity and density agree closely, with the score difference. If the score is a function of activity and density, matched pairs must score alike.

| rule A | rule B | activity | density | S(A) | S(B) | ΔS |
|---|---|---|---|---|---|---|
| `B2345/S1348` | `B134678/S367` | 0.6513 / 0.6519 | 0.521 / 0.512 | 16.58 | 10.23 | **6.34** |
| `B13467/S137` | `B1234/S0124` | 0.6845 / 0.6867 | 0.478 / 0.471 | 12.90 | 18.19 | **5.29** |
| `B24568/S0578` | `B1345678/S056` | 0.9902 / 0.9935 | 0.495 / 0.503 | 15.22 | 10.49 | **4.73** |
| `B2345/S1348` | `B345/S0257` | 0.6513 / 0.6527 | 0.521 / 0.520 | 16.58 | 12.37 | **4.21** |
| `B147/S3567` | `B258/S13578` | 0.3993 / 0.3994 | 0.405 / 0.400 | 13.21 | 9.16 | **4.04** |
| `B34568/S0348` | `B3457/S367` | 0.6603 / 0.6616 | 0.531 / 0.536 | 16.00 | 12.29 | **3.71** |
| `B1/S6` | `B2/S7` | 0.4211 / 0.4219 | 0.214 / 0.211 | 14.97 | 12.45 | **2.52** |
| `B1/S6` | `B2/S` | 0.4211 / 0.4219 | 0.214 / 0.211 | 14.97 | 12.58 | **2.39** |
| `B1247/S8` | `B234/S` | 0.7397 / 0.7426 | 0.370 / 0.371 | 14.66 | 17.01 | **2.35** |
| `B1457/S02458` | `B2467/S02467` | 0.4896 / 0.4896 | 0.559 / 0.549 | 13.20 | 10.88 | **2.32** |
| `B13458/S02357` | `B3457/S2458` | 0.5504 / 0.5529 | 0.593 / 0.584 | 12.30 | 14.56 | **2.25** |
| `B14/S2467` | `B14/S0238` | 0.3973 / 0.3979 | 0.387 / 0.388 | 10.12 | 12.26 | **2.14** |

Across all **55** matched pairs the score difference has median **0.87** bits, mean **1.29**, and maximum **6.34** — against a typical per-rule sd of 0.98 bits over 3 draws.

## Residual spread

2D: activity+density+balance leaves a residual sd of **3.15 bits** on a score range of 0.0–25.6 (R² = 0.489).
1D: the same model leaves a residual sd of **10.56 bits** on a range of 0.0–63.0.
