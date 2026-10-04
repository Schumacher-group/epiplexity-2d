# Shared-lag Bernoulli estimator: summary

S_SL = shared-lag estimator (frozen specification). S_CR = last round's chain-rule estimator. S_PH = per-horizon Bernoulli arm. S = published spectral code at n_fixed (float64). All in bits. Deviations and implementation choices: DEVIATIONS.md.

## 1. Step 0: mechanism check (S_CR refits, 32x32, draws 0-2)

| rule | tau | beta on y_(tau-1): mean ± sd (draws 0, 1, 2) | beta on y_(tau-2) | KL_tau (bits) | KL without lags | lag share (bits) |
|---|---|---|---|---|---|---|
| Seeds | 2 | -10.48 ± 3.24; -10.49 ± 3.24; -10.48 ± 3.24 | n/a; n/a; n/a | 138.0 | 117.7 | +20.3 |
| Seeds | 4 | -8.98 ± 1.67; -8.99 ± 1.67; -8.95 ± 1.67 | -0.10 ± 0.03; -0.12 ± 0.03; -0.13 ± 0.03 | 21.2 | 5.7 | +15.5 |
| Seeds | 8 | -7.93 ± 1.01; -7.98 ± 1.02; -7.98 ± 1.02 | -0.06 ± 0.03; -0.10 ± 0.03; -0.11 ± 0.03 | 40.1 | 0.0 | +40.1 |
| Seeds | 16 | -7.08 ± 0.65; -7.10 ± 0.65; -7.14 ± 0.65 | -0.07 ± 0.03; -0.08 ± 0.03; -0.09 ± 0.03 | 81.8 | 0.0 | +81.8 |
| Seeds | 32 | -6.26 ± 0.42; -6.27 ± 0.42; -6.23 ± 0.42 | -0.11 ± 0.03; -0.07 ± 0.03; -0.04 ± 0.03 | 153.1 | 2.0 | +151.1 |
| Serviettes | 2 | -13.10 ± 3.62; -12.57 ± 3.55; -13.00 ± 3.61 | n/a; n/a; n/a | 242.0 | 248.0 | -6.0 |
| Serviettes | 4 | -10.90 ± 1.85; -10.88 ± 1.85; -10.89 ± 1.85 | +0.29 ± 0.04; +0.31 ± 0.04; +0.36 ± 0.04 | 37.0 | 121.4 | -84.4 |
| Serviettes | 8 | -9.95 ± 1.15; -10.03 ± 1.15; -9.95 ± 1.14 | +0.29 ± 0.04; +0.25 ± 0.04; +0.28 ± 0.04 | 43.6 | 27.5 | +16.2 |
| Serviettes | 16 | -9.11 ± 0.74; -9.07 ± 0.74; -9.08 ± 0.74 | +0.26 ± 0.04; +0.23 ± 0.04; +0.30 ± 0.04 | 88.1 | 3.2 | +84.8 |
| Serviettes | 32 | -8.29 ± 0.49; -8.27 ± 0.49; -8.27 ± 0.49 | +0.28 ± 0.04; +0.31 ± 0.04; +0.35 ± 0.04 | 163.1 | 3.8 | +159.3 |
| Life | 2 | +1.65 ± 0.06; +1.84 ± 0.06; +1.70 ± 0.06 | n/a; n/a; n/a | 179.9 | 195.5 | -15.6 |
| Life | 4 | +2.09 ± 0.06; +2.17 ± 0.06; +2.16 ± 0.06 | +0.72 ± 0.06; +0.83 ± 0.06; +0.69 ± 0.06 | 135.2 | 158.9 | -23.7 |
| Life | 8 | +2.62 ± 0.06; +2.55 ± 0.06; +2.53 ± 0.06 | +0.82 ± 0.07; +0.92 ± 0.07; +0.89 ± 0.07 | 98.7 | 125.9 | -27.2 |
| Life | 16 | +2.68 ± 0.06; +2.68 ± 0.06; +2.79 ± 0.06 | +1.07 ± 0.07; +0.94 ± 0.07; +0.93 ± 0.07 | 84.7 | 100.0 | -15.2 |
| Life | 32 | +2.78 ± 0.07; +2.74 ± 0.07; +2.69 ± 0.07 | +0.84 ± 0.08; +1.00 ± 0.07; +0.83 ± 0.08 | 95.4 | 68.7 | +26.7 |

Rule convention for the held-out sets: as in the 611-rule scan, B0 excluded, nonempty birth set, any survival set (step0_mechanism.md).

*Reading.* The explanation holds. Seeds and Serviettes put a strongly negative coefficient on y_(tau-1) at every horizon: -6.2 to -10.5 and -8.3 to -13.1 logits, consistent across draws. Life's coefficient is +1.7 to +2.8. In the two empty-survival rules the lag block's share of KL_tau rises with tau to +151 and +159 bits at tau = 32, while Life's share is negative at tau <= 16.

## 2. Test bed T

| test | criterion | result |
|---|---|---|
| T1 (gated) | exact KL = log-det = decomposition to 1e-8 | PASS |
| T2 (gated) | global flip and rotation x5, relative change < 1e-6 | PASS |
| T3 | K^beta(32) - K^beta(4) <= 12 bits, every chain and feature set | FAIL |
| T4 | sum_(tau>=2) K^h + K^beta <= 79.9 bits | PASS |
| T5 | null reference (no criterion) | reported |
| T6 | inserted duplicate (report only) | reported |
| float64 1D check | S_CR within 1e-4 of saved, five rules | PASS |

*Reading.* Both gated tests pass: the identity and decomposition hold to 1.9e-14, and the global flip and rotation x5 change S_SL by less than 1e-6. T4 passes with margin: frozen targets cost 3.9 bits (S_CR 67-88) and period-2 costs 7.2 bits beyond horizon 1 (S_CR about 152). T3 fails its pre-registered bound. K^beta grows by +43 and +33 bits from D = 4 to 32 against 12, while S_CR grows x52 to x88 on the same targets. Most of that growth (+31 and +23 bits) comes from D = 4 to 8, where lags 5-8 first exist; from D = 8 to 32 it is +12 and +10 (T3_diagnosis.md). The T5 null 95th percentiles of S_SL are 26.2 bits in 1D and 47.8 in 2D at p = 0.5. An inserted duplicate horizon is charged +238 to +256 bits in the window blocks, with K^beta almost unchanged (+0.1), and raises the training log-loss by about 11,700-11,900 bits.

## 3. Pre-registered predictions on held-out rules

Rule-draws scored: 360 (150 H-random rules, 30 H-empty rules, 2 draws each). Runtime projection after the 20-draw pilot: 6.9 h; sets not cut.

**H1** (log(S_SL / S_CR) lower in H-empty than in H-random). Median per-rule log ratio: H-empty -1.600 (n = 24 rules), H-random -1.463 (n = 143); difference -0.137, 95 % Bayesian-bootstrap interval [-0.513, +0.261]. Rule-draws excluded for a zero score: 26. **NOT HELD**.

**H2** (frozen rules at the null). Rule-draws with activity < 0.001: 98 (49 rules; H-random 82, H-empty 16). At or below the T5 2D null 95th percentile (47.8 bits): 98 = 100.0 %. S_SL among them: median 3.8, max 36.2 bits. **HELD**.

*Reading.* H1 is not held. The median log(S_SL/S_CR) is lower in H-empty (-1.60) than in H-random (-1.46), but the 95 % interval of the difference, [-0.51, +0.26], includes zero. H2 is held: all 98 low-activity rule-draws (49 rules) score at or below the 2D null 95th percentile, median 3.8 and maximum 36.2 bits against 47.8.

## 4. Held-out descriptive results

Spearman over 150 H-random rules (means over draws):

| score | with activity | with density |
|---|---|---|
| S_SL | +0.594 | +0.579 |
| S_CR | +0.754 | +0.607 |
| S | +0.808 | +0.778 |

Top ten H-random rules by S_SL:

| rank | rule | S_SL | K^beta | S_CR | S | activity | density |
|---|---|---|---|---|---|---|---|
| 1 | B34/S148 | 3406 | 48.0 | 4646 | 29.37 | 0.3484 | 0.258 |
| 2 | B45678/S02356 | 3361 | 48.7 | 4576 | 27.16 | 0.0893 | 0.134 |
| 3 | B14/S12348 | 1220 | 41.7 | 2021 | 16.20 | 0.0216 | 0.512 |
| 4 | B378/S2367 | 1146 | 53.1 | 2847 | 27.02 | 0.2561 | 0.293 |
| 5 | B1678/S345678 | 1101 | 44.7 | 1928 | 13.07 | 0.0152 | 0.705 |
| 6 | B268/S24567 | 982 | 53.7 | 2480 | 22.65 | 0.0590 | 0.668 |
| 7 | B16/S2348 | 893 | 45.8 | 1732 | 10.44 | 0.0239 | 0.413 |
| 8 | B178/S1247 | 853 | 34.3 | 717 | 7.76 | 0.0048 | 0.361 |
| 9 | B23457/S013456 | 840 | 46.4 | 2184 | 31.93 | 0.4932 | 0.640 |
| 10 | B1235/S0138 | 779 | 54.7 | 2643 | 29.15 | 0.7133 | 0.460 |

H-empty: median S_SL 406 (H-random 310); median S_CR 3064 (H-random 1214).

Reference rules (Step R, 32x32, mean of draws 0-4) placed in the H-random S_SL distribution (150 rules; rank 1 = highest):

| rule | S_SL | would rank | percentile |
|---|---|---|---|
| Life | 1764 | 3 of 151 | 99 |
| HighLife | 1968 | 3 of 151 | 99 |
| DayNight | 2606 | 3 of 151 | 99 |
| Diamoeba | 1738 | 3 of 151 | 99 |
| Coral | 1553 | 3 of 151 | 99 |

*Reading.* Over H-random, S_SL correlates with activity at +0.59, against +0.75 for S_CR and +0.81 for S, and with density at +0.58, against +0.61 and +0.78. H-empty rules keep a higher median S_SL than H-random (406 vs 310 bits), though the gap is much smaller than under S_CR (3,064 vs 1,214). Two held-out rules score above every reference rule, B34/S148 (3,406) and B45678/S02356 (3,361). Life, HighLife, DayNight, Diamoeba and Coral (1,553-2,606 bits at 32x32) would each rank third of 151.

## 5. Step R: reference rules and 1D (not held-out)

2D, draws 0-4, mean ± s.d. beta_1 is the shared coefficient on y_(tau-1).

| board | rule | S | S_PH | S_CR | S_SL | K^beta | sum K^h | beta_1 | separated horizons |
|---|---|---|---|---|---|---|---|---|---|
| 32 | Life | 25.66 ± 1.33 | 3443 ± 175 | 3177 ± 80 | 1764 ± 71 | 50.5 ± 0.1 | 1713 ± 71 | +2.60 | 0.00 |
| 32 | HighLife | 25.40 ± 1.13 | 3330 ± 183 | 3414 ± 112 | 1968 ± 99 | 50.2 ± 0.0 | 1918 ± 99 | +2.26 | 0.00 |
| 32 | DayNight | 29.90 ± 2.21 | 5113 ± 254 | 4061 ± 149 | 2606 ± 148 | 49.5 ± 0.1 | 2557 ± 148 | +2.00 | 0.00 |
| 32 | Seeds | 24.95 ± 1.26 | 520 ± 22 | 3099 ± 34 | 572 ± 48 | 66.7 ± 0.1 | 506 ± 47 | -11.76 | 0.00 |
| 32 | LwoD | 5.59 ± 0.38 | 1133 ± 227 | 94 ± 7 | 4 ± 0 | 3.9 ± 0.0 | 0 ± 0 | +24.22 | 1.00 |
| 32 | Maze | 5.94 ± 0.40 | 1858 ± 228 | 221 ± 25 | 59 ± 15 | 9.8 ± 2.1 | 49 ± 13 | +13.71 | 0.95 |
| 32 | Vote | 5.65 ± 0.22 | 798 ± 158 | 90 ± 17 | 5 ± 3 | 4.1 ± 0.3 | 1 ± 2 | +24.19 | 0.99 |
| 32 | Stains | 3.39 ± 0.20 | 456 ± 72 | 76 ± 13 | 5 ± 2 | 3.9 ± 0.2 | 1 ± 2 | +20.45 | 0.99 |
| 32 | Null | 0.00 ± 0.00 | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0.0 ± 0.0 | 0 ± 0 | +0.00 | nan |
| 32 | Serviettes | 28.25 ± 1.25 | 1282 ± 63 | 3543 ± 22 | 851 ± 18 | 68.7 ± 0.5 | 782 ± 18 | -14.45 | 0.00 |
| 32 | Coral | 19.88 ± 1.26 | 8887 ± 1279 | 2687 ± 104 | 1553 ± 107 | 46.1 ± 0.1 | 1507 ± 107 | +1.47 | 0.00 |
| 32 | Diamoeba | 32.39 ± 2.15 | 4288 ± 242 | 2810 ± 120 | 1738 ± 116 | 41.1 ± 0.3 | 1697 ± 116 | +1.90 | 0.00 |
| 64 | Life | 25.55 ± 1.36 | 3470 ± 267 | 3144 ± 78 | 1737 ± 74 | 50.4 ± 0.1 | 1686 ± 74 | +2.61 | 0.00 |
| 64 | HighLife | 25.38 ± 1.27 | 3367 ± 174 | 3458 ± 50 | 2014 ± 41 | 50.2 ± 0.1 | 1964 ± 41 | +2.26 | 0.00 |
| 64 | DayNight | 29.35 ± 2.29 | 4824 ± 224 | 3997 ± 146 | 2536 ± 157 | 49.7 ± 0.1 | 2486 ± 157 | +1.99 | 0.00 |
| 64 | Seeds | 24.83 ± 1.10 | 519 ± 17 | 3104 ± 32 | 577 ± 41 | 66.7 ± 0.1 | 510 ± 41 | -11.75 | 0.00 |
| 64 | LwoD | 5.58 ± 0.40 | 1135 ± 222 | 94 ± 7 | 4 ± 0 | 3.9 ± 0.0 | 0 ± 0 | +24.22 | 1.00 |
| 64 | Maze | 5.94 ± 0.38 | 1991 ± 208 | 237 ± 18 | 75 ± 10 | 11.6 ± 2.1 | 63 ± 10 | +10.52 | 0.95 |
| 64 | Vote | 5.67 ± 0.22 | 804 ± 172 | 99 ± 25 | 8 ± 6 | 4.6 ± 1.0 | 4 ± 5 | +22.36 | 0.99 |
| 64 | Stains | 3.71 ± 0.57 | 477 ± 107 | 81 ± 16 | 5 ± 2 | 4.2 ± 0.6 | 1 ± 2 | +20.30 | 0.99 |
| 64 | Null | 0.00 ± 0.00 | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0.0 ± 0.0 | 0 ± 0 | +0.00 | nan |
| 64 | Serviettes | 28.04 ± 0.91 | 1299 ± 59 | 3551 ± 24 | 858 ± 25 | 68.8 ± 0.5 | 790 ± 24 | -14.47 | 0.00 |
| 64 | Coral | 19.57 ± 1.28 | 8929 ± 1473 | 2667 ± 105 | 1550 ± 127 | 46.2 ± 0.2 | 1503 ± 128 | +1.47 | 0.00 |
| 64 | Diamoeba | 29.00 ± 1.56 | 4470 ± 119 | 2695 ± 72 | 1500 ± 70 | 44.3 ± 0.2 | 1455 ± 70 | +2.70 | 0.00 |

**R1** (retest of C2, not held-out: Seeds and Serviettes below Life at both boards): **HELD**. Seeds - Life at 32: -1191 ± 51 (5/5 draws below); Serviettes - Life at 32: -913 ± 29 (5/5 draws below); Seeds - Life at 64: -1160 ± 46 (5/5 draws below); Serviettes - Life at 64: -878 ± 31 (5/5 draws below).
Other comparisons under S_SL: Diamoeba - Life at 32: -26 ± 76 (4/5 draws below Life); Coral - Life at 32: -211 ± 54 (5/5 draws below Life); Diamoeba - Life at 64: -237 ± 44 (5/5 draws below Life); Coral - Life at 64: -187 ± 50 (5/5 draws below Life).

1D, width 63, 10 draws. Rank of rule 110 (of 88): S 1, S_PH 1, S_CR 1, S_SL 1. Spearman S_SL vs S 0.821, vs S_CR 0.946. Rules with mean S_SL at or below the T5 1D null 95th percentile (26.2 bits): 36.

| rank | S | | S_CR | | S_SL | | K^beta |
|---|---|---|---|---|---|---|---|
| 1 | 110 | 67.88 | 110 | 6012 | 110 | 4636 | 54.9 |
| 2 | 25 | 53.80 | 46 | 5646 | 73 | 4385 | 58.0 |
| 3 | 73 | 37.70 | 73 | 5019 | 54 | 2920 | 59.2 |
| 4 | 22 | 36.08 | 54 | 4243 | 25 | 2582 | 65.6 |
| 5 | 54 | 34.95 | 25 | 4238 | 41 | 2282 | 58.6 |
| 6 | 41 | 32.45 | 41 | 4132 | 122 | 2064 | 46.1 |
| 7 | 105 | 26.54 | 27 | 3635 | 126 | 1967 | 46.7 |
| 8 | 150 | 26.24 | 9 | 3419 | 146 | 1805 | 54.9 |
| 9 | 106 | 25.67 | 14 | 3406 | 18 | 1719 | 55.0 |
| 10 | 43 | 25.57 | 11 | 3158 | 22 | 1583 | 49.1 |

Wolfram-class means (20 classified rules): class 2: S 21.5, S_CR 2166, S_SL 869; class 3: S 27.8, S_CR 692, S_SL 445; class 4: S 40.2, S_CR 3638, S_SL 2493.

*Reading.* R1 holds (not held-out): Seeds and Serviettes score 878-1,191 bits below Life at both boards, in 5/5 draws. Their shared beta_1 is -11.8 and -14.5, against +2.6 for Life, and their K^beta is 67-69 bits, against about 50. The frozen and ordered rules score 4-8 bits (Maze 59-75), with 95-100 % of horizons separated. Among the live rules, DayNight scores highest, then HighLife. Diamoeba is level with Life at 32x32 (-26 ± 76 bits) and below it at 64x64 (-237 ± 44). Coral is 187-211 bits below Life. In 1D, rule 110 ranks first under S_SL, as under S, S_PH and S_CR. S_SL correlates 0.82 with S and 0.95 with S_CR over the 88 rules. The class means order IV > II > III, and 36 rules are at or below the 1D null.

## 6. Non-converged fits, cap and floor hits, separated horizons

| set | joint fits | MacKay non-converged | Newton non-convergence (solves) | beta capped | beta floor | alpha_h capped (horizons) | alpha_h floor | separated horizons |
|---|---|---|---|---|---|---|---|---|
| Test bed T | 273 | 153 | 0 | 40 | 0 | 3078 | 0 | 5.3 % |
| Step H | 360 | 186 | 1 | 0 | 0 | 6141 | 0 | 29.0 % |
| Step R 2D | 120 | 24 | 8 | 0 | 0 | 1518 | 0 | 35.7 % |
| Step R 1D | 880 | 256 | 0 | 32 | 0 | 14176 | 0 | 42.8 % |

Fraction of separated horizons per 2D reference rule (Step R, both boards): Life 0.00, HighLife 0.00, DayNight 0.00, Seeds 0.00, LwoD 1.00, Maze 0.95, Vote 0.99, Stains 0.99, Null nan, Serviettes 0.00, Coral 0.00, Diamoeba 0.00.
Held-out: H-random 0.31, H-empty 0.20. 1D: 0.43.

*Reading.* No alpha floor was hit anywhere, and Newton failed to converge in only 9 joint fits. MacKay reached the 500-update limit in many joint fits (H 186 of 360, R 1D 256 of 880), because convergence requires all 33 groups to settle and near-zero groups drift slowly towards the cap. Continuing 9 randomly sampled non-converged fits (6 in 1D, 3 held-out in 2D) to 3,000 updates changed S_SL by at most 6.6e-5 relative (0.006 bits). The separated-horizon fraction is near 1 for the frozen and ordered reference rules and 0 for the live ones.

## 7. Wall clock

| stage | wall clock |
|---|---|
| Step 0 | 1.2 min |
| Test bed T | 167.5 min |
| Step H | 368.5 min |
| Step R | 64.1 min |

Apple M1 Max, 9 single-threaded workers, float64 readout algebra.
