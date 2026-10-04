# Chain-rule Bernoulli estimator: summary

S_CR = chain-rule estimator (frozen specification). S_PH = the previous round's per-horizon Bernoulli arm (baseline; saved values, reproduced in 0b). S_PH^S = the frozen specification without the lag block. S = published spectral code at n_fixed. Deviations and implementation choices: DEVIATIONS.md.

## 1. Step 0

Overall: 0a PASS, 0b PASS.
0a: exact KL from Sigma vs 1/2 log det(I + A^-1/2 S A^-1/2), relative 1.3e-14. 0b: the engine without the lag block, with the previous round's curvature and bounds, reproduces the saved S_PH on five 2D cells to <= 1.5e-10.

*Reading.* Both implementation checks pass with margin: the KL identity holds to 1.3e-14, and the engine reproduces the saved per-horizon arm to 1.5e-10 once the lag block is removed and the previous round's curvature is used.

## 2. Test bed B

| test | criterion | result |
|---|---|---|
| B1 | median per-horizon KL <= 1 bit (null) | FAIL |
| B2 (i) | dup - orig <= 7.49 bits | FAIL |
| B2 (ii) | sum tau >= 2 <= 232.1 bits | PASS |
| B2 (iii) | sum tau >= 2 <= 232.1 bits | PASS |
| B3 (gated) | relative change < 1e-6 | PASS |
| B4 (gated) | relative change < 1e-6 | PASS |
| B5 | all finite, no floor hits | PASS |
| B6 | strictly decreasing, eps = 0.5 <= null 95th pct (D = 1 and 32) | FAIL |

The three non-gated failures were checked for bugs before Test bed A (B_bugcheck.md); none was found.

*Reading.* Both exact invariances (bit flip and rotation with rescaling) hold, and deterministic targets give finite fits with no floor hits; the identity target costs 8.8 bits. Under S_CR the fully frozen and period-2 cases cost 58-59 and 164-175 bits over horizons 2-32, against 266-1,264 and 1,301-1,506 bits under S_PH. Three pre-registered criteria fail. The null median per-horizon KL is 0.95-1.41 bits against <= 1 (the 32-horizon null total is 56-77 bits). A duplicated horizon adds 14-16 bits against <= 7.5: the copy itself costs 7.2, and the rest comes from later horizons carrying a duplicated lag column. And S_CR rises from eps = 0 to 0.05 before falling to the null level at eps = 0.5; the exact Beta-binomial reference rises the same way (29.9 to 128.5 bits).

## 3. Test bed A

| A3 correlation (88 rules) | Spearman |
|---|---|
| S_PH: reservoir vs indicator | 0.941 |
| S_CR: reservoir vs indicator | 0.986 |
| indicator S_PH vs A1 (sum over horizons) | 0.981 |

| A2 horizons | Laplace / exact | MacKay-Laplace / exact |
|---|---|---|
| completely separated | median 1.748 (IQR 1.582-1.938) | median 1.601 (IQR 1.580-1.627) |
| not separated | median 1.000 (IQR 1.000-1.000) | median 0.957 (IQR 0.863-0.990) |

A1 sanity: deterministic 12/32 windows 30.542 bits (target 30.542); common rate 0.000 bits.

*Reading.* With the reservoir replaced by window indicators, the rankings barely change (Spearman 0.941 for S_PH and 0.986 for S_CR), and indicator S_PH tracks the exact Beta-binomial reference at 0.981. Laplace is accurate when a horizon is not separated (median ratio to exact 1.000) but overstates KL on completely separated horizons (median 1.75, IQR 1.58-1.94). The MacKay-Laplace fit overstates separated horizons by 1.60 and understates the rest slightly (0.957).

## 4. Step C: 2D reference rules

Mean ± s.d. over 10 draws. S = published spectral code at n_fixed (float64). Null reference (B1, 2D Life features, iid targets, 32-horizon S_CR): median 67.5 / 95th pct 87.6 bits at p = 0.5; 76.2 / 95.9 at p = 0.2. alpha_h cap = fraction of non-degenerate horizons where the window features add nothing once the site's past is known.

| board | rule | S | S_PH | S_PH^S | S_CR | alpha_h cap fraction |
|---|---|---|---|---|---|---|
| 16 | Life | 24.74 ± 1.90 | 4410 ± 418 | 4389 ± 418 | 3208 ± 85 | 0.00 |
| 16 | HighLife | 25.41 ± 1.68 | 4097 ± 420 | 4079 ± 420 | 3552 ± 100 | 0.00 |
| 16 | DayNight | 31.31 ± 2.28 | 4629 ± 354 | 4605 ± 353 | 3666 ± 194 | 0.00 |
| 16 | Seeds | 26.21 ± 1.61 | 1374 ± 275 | 1373 ± 275 | 3972 ± 255 | 0.00 |
| 16 | LwoD | 5.62 ± 0.39 | 1145 ± 172 | 1132 ± 171 | 94 ± 5 | 0.97 |
| 16 | Maze | 5.97 ± 0.42 | 1880 ± 234 | 1868 ± 235 | 213 ± 19 | 0.93 |
| 16 | Vote | 5.67 ± 0.44 | 822 ± 115 | 787 ± 114 | 96 ± 20 | 0.96 |
| 16 | Stains | 3.57 ± 0.58 | 488 ± 118 | 469 ± 115 | 77 ± 16 | 0.96 |
| 16 | Null | 0.00 ± 0.00 | 0 ± 0 | 0 ± 0 | 0 ± 0 | nan |
| 16 | Serviettes | 27.38 ± 1.54 | 1256 ± 71 | 1255 ± 71 | 3540 ± 61 | 0.37 |
| 16 | Coral | 18.69 ± 1.72 | 8135 ± 876 | 8115 ± 876 | 2383 ± 132 | 0.01 |
| 16 | Diamoeba | 10.51 ± 5.24 | 1172 ± 328 | 1139 ± 318 | 221 ± 83 | 0.81 |
| 24 | Life | 24.70 ± 1.56 | 3760 ± 359 | 3744 ± 359 | 3219 ± 83 | 0.00 |
| 24 | HighLife | 25.36 ± 1.75 | 3643 ± 408 | 3628 ± 408 | 3495 ± 96 | 0.00 |
| 24 | DayNight | 28.79 ± 2.11 | 4867 ± 368 | 4849 ± 368 | 3880 ± 133 | 0.00 |
| 24 | Seeds | 24.54 ± 1.52 | 512 ± 48 | 511 ± 48 | 3102 ± 46 | 0.50 |
| 24 | LwoD | 5.63 ± 0.39 | 1137 ± 171 | 1125 ± 170 | 94 ± 5 | 0.97 |
| 24 | Maze | 5.86 ± 0.37 | 1815 ± 122 | 1804 ± 122 | 209 ± 14 | 0.93 |
| 24 | Vote | 5.67 ± 0.37 | 871 ± 138 | 835 ± 138 | 110 ± 25 | 0.95 |
| 24 | Stains | 3.60 ± 0.42 | 473 ± 78 | 454 ± 76 | 79 ± 14 | 0.96 |
| 24 | Null | 0.00 ± 0.00 | 0 ± 0 | 0 ± 0 | 0 ± 0 | nan |
| 24 | Serviettes | 27.35 ± 1.59 | 1231 ± 89 | 1230 ± 89 | 3532 ± 63 | 0.39 |
| 24 | Coral | 19.42 ± 1.36 | 9150 ± 1440 | 9129 ± 1438 | 2704 ± 89 | 0.00 |
| 24 | Diamoeba | 31.34 ± 2.09 | 3235 ± 175 | 3191 ± 174 | 2120 ± 106 | 0.00 |
| 32 | Life | 24.81 ± 1.56 | 3560 ± 225 | 3545 ± 225 | 3205 ± 76 | 0.00 |
| 32 | HighLife | 24.89 ± 1.54 | 3543 ± 351 | 3529 ± 351 | 3480 ± 123 | 0.00 |
| 32 | DayNight | 28.64 ± 2.58 | 4944 ± 352 | 4927 ± 351 | 3945 ± 167 | 0.00 |
| 32 | Seeds | 24.44 ± 1.41 | 504 ± 59 | 503 ± 59 | 3095 ± 57 | 0.45 |
| 32 | LwoD | 5.62 ± 0.39 | 1143 ± 176 | 1131 ± 175 | 94 ± 5 | 0.97 |
| 32 | Maze | 5.90 ± 0.42 | 1890 ± 207 | 1879 ± 206 | 224 ± 20 | 0.93 |
| 32 | Vote | 5.62 ± 0.37 | 838 ± 122 | 803 ± 121 | 99 ± 21 | 0.96 |
| 32 | Stains | 3.57 ± 0.66 | 472 ± 72 | 453 ± 69 | 77 ± 15 | 0.96 |
| 32 | Null | 0.00 ± 0.00 | 0 ± 0 | 0 ± 0 | 0 ± 0 | nan |
| 32 | Serviettes | 27.46 ± 1.71 | 1250 ± 90 | 1249 ± 90 | 3542 ± 58 | 0.37 |
| 32 | Coral | 19.13 ± 1.34 | 8861 ± 1128 | 8839 ± 1126 | 2707 ± 125 | 0.00 |
| 32 | Diamoeba | 31.79 ± 2.17 | 4102 ± 302 | 4077 ± 301 | 2765 ± 110 | 0.00 |
| 48 | Life | 25.13 ± 1.29 | 3678 ± 392 | 3663 ± 392 | 3202 ± 106 | 0.00 |
| 48 | HighLife | 25.16 ± 1.64 | 3540 ± 316 | 3525 ± 316 | 3491 ± 90 | 0.00 |
| 48 | DayNight | 28.61 ± 2.20 | 4896 ± 334 | 4880 ± 334 | 3936 ± 169 | 0.00 |
| 48 | Seeds | 24.33 ± 1.46 | 492 ± 61 | 491 ± 61 | 3084 ± 61 | 0.52 |
| 48 | LwoD | 5.62 ± 0.40 | 1140 ± 172 | 1128 ± 171 | 94 ± 5 | 0.97 |
| 48 | Maze | 5.91 ± 0.43 | 1840 ± 244 | 1829 ± 243 | 217 ± 23 | 0.93 |
| 48 | Vote | 5.64 ± 0.38 | 854 ± 139 | 819 ± 135 | 104 ± 22 | 0.95 |
| 48 | Stains | 3.98 ± 0.84 | 471 ± 81 | 452 ± 79 | 84 ± 20 | 0.95 |
| 48 | Null | 0.00 ± 0.00 | 0 ± 0 | 0 ± 0 | 0 ± 0 | nan |
| 48 | Serviettes | 27.46 ± 1.40 | 1218 ± 69 | 1216 ± 69 | 3519 ± 53 | 0.40 |
| 48 | Coral | 19.33 ± 1.56 | 8969 ± 1112 | 8948 ± 1109 | 2686 ± 124 | 0.00 |
| 48 | Diamoeba | 29.47 ± 2.48 | 4273 ± 286 | 4244 ± 288 | 2713 ± 56 | 0.00 |
| 64 | Life | 24.90 ± 1.61 | 3625 ± 375 | 3610 ± 375 | 3184 ± 102 | 0.00 |
| 64 | HighLife | 24.93 ± 1.62 | 3572 ± 348 | 3557 ± 349 | 3492 ± 77 | 0.00 |
| 64 | DayNight | 28.72 ± 2.43 | 4768 ± 277 | 4751 ± 276 | 3915 ± 148 | 0.00 |
| 64 | Seeds | 24.23 ± 1.62 | 505 ± 53 | 504 ± 53 | 3097 ± 51 | 0.47 |
| 64 | LwoD | 5.61 ± 0.40 | 1140 ± 173 | 1128 ± 172 | 94 ± 5 | 0.97 |
| 64 | Maze | 5.97 ± 0.38 | 1947 ± 177 | 1936 ± 175 | 232 ± 18 | 0.92 |
| 64 | Vote | 5.63 ± 0.35 | 828 ± 147 | 794 ± 145 | 102 ± 23 | 0.95 |
| 64 | Stains | 3.74 ± 0.48 | 479 ± 91 | 461 ± 89 | 79 ± 14 | 0.96 |
| 64 | Null | 0.00 ± 0.00 | 0 ± 0 | 0 ± 0 | 0 ± 0 | nan |
| 64 | Serviettes | 27.32 ± 1.60 | 1243 ± 101 | 1242 ± 101 | 3529 ± 52 | 0.36 |
| 64 | Coral | 19.08 ± 1.40 | 8999 ± 1311 | 8978 ± 1309 | 2698 ± 139 | 0.00 |
| 64 | Diamoeba | 28.65 ± 1.49 | 4332 ± 182 | 4295 ± 183 | 2674 ± 86 | 0.01 |

Order under S_CR per board: 
- 16: Seeds > DayNight > HighLife > Serviettes > Life > Coral > Diamoeba > Maze > Vote > LwoD > Stains > Null
- 24: DayNight > Serviettes > HighLife > Life > Seeds > Coral > Diamoeba > Maze > Vote > LwoD > Stains > Null
- 32: DayNight > Serviettes > HighLife > Life > Seeds > Diamoeba > Coral > Maze > Vote > LwoD > Stains > Null
- 48: DayNight > Serviettes > HighLife > Life > Seeds > Diamoeba > Coral > Maze > Vote > LwoD > Stains > Null
- 64: DayNight > Serviettes > HighLife > Life > Seeds > Coral > Diamoeba > Maze > Vote > LwoD > Stains > Null

*Reading.* S_CR moves the frozen and ordered rules to the bottom: Stains, Vote, LwoD and Maze score 77-232 bits, near the 2D null reference (95th percentile 88 bits at p = 0.5). Their window features are capped in 92-97 % of horizons, so once the site's own past is known they add nothing. Coral falls from 8,100-9,200 bits to 2,400-2,700. The chaotic rules rise: Serviettes goes from 1,220-1,260 to 3,520-3,540 bits and Seeds from 490-1,370 to 3,080-3,970. At 32x32, Serviettes' KL at tau = 32 is 163 bits under S_CR against 2 bits without the lag block, with training accuracy 0.74. From 24x24 up the order is DayNight > Serviettes > HighLife > Life > Seeds, then Diamoeba and Coral, then the frozen rules.

## 5. Pre-registered expectations C1-C3

| board | Life S_CR | Stains | Vote | Serviettes | Diamoeba | Coral | Coral/Life S_CR | Coral/Life S_PH | Coral/Life S_PH^S |
|---|---|---|---|---|---|---|---|---|---|
| 16 | 3208 | 77 | 96 | 3540 | 221 | 2383 | 0.743 | 1.845 | 1.849 |
| 24 | 3219 | 79 | 110 | 3532 | 2120 | 2704 | 0.840 | 2.434 | 2.438 |
| 32 | 3205 | 77 | 99 | 3542 | 2765 | 2707 | 0.845 | 2.489 | 2.493 |
| 48 | 3202 | 84 | 104 | 3519 | 2713 | 2686 | 0.839 | 2.439 | 2.443 |
| 64 | 3184 | 79 | 102 | 3529 | 2674 | 2698 | 0.848 | 2.482 | 2.487 |

- **C1** (Stains and Vote below Life at every board, S_CR): **HELD**.
- **C2** (Serviettes below Life at every board): **NOT HELD**.
- **C3** (Coral/Life smaller under S_CR than under S_PH at every board): **HELD** (against S_PH^S: held).
- Diamoeba vs Life (no prediction): 16: Diamoeba - Life -2987 ± 34 bits (10/10 draws Diamoeba > Life); 24: Diamoeba - Life -1099 ± 49 bits (10/10 draws Diamoeba > Life); 32: Diamoeba - Life -440 ± 46 bits (10/10 draws Diamoeba > Life); 48: Diamoeba - Life -489 ± 30 bits (10/10 draws Diamoeba > Life); 64: Diamoeba - Life -510 ± 28 bits (10/10 draws Diamoeba > Life).

*Reading.* C1 and C3 held at every board size. Stains and Vote score 77-110 bits against Life's 3,184-3,219, and Coral/Life is 0.74-0.85 under S_CR against 1.85-2.49 under S_PH. C2 did not hold: Serviettes is 313-345 bits above Life at every board size. Diamoeba is below Life at every board, by 440-510 bits from 32x32 up and by 2,987 bits at 16x16, in 10 of 10 draws each.

## 6. ECA (width 63) top ten

| rank | S | | S_PH | | S_CR | | alpha_h cap fraction (S_CR rule) |
|---|---|---|---|---|---|---|---|
| 1 | 110 | 67.88 | 110 | 5329 | 110 | 6012 | 0.00 |
| 2 | 25 | 53.80 | 73 | 4918 | 46 | 5646 | 0.00 |
| 3 | 73 | 37.70 | 54 | 4195 | 73 | 5019 | 0.00 |
| 4 | 22 | 36.08 | 25 | 3343 | 54 | 4243 | 0.00 |
| 5 | 54 | 34.95 | 43 | 2644 | 25 | 4238 | 0.00 |
| 6 | 41 | 32.45 | 142 | 2602 | 41 | 4132 | 0.00 |
| 7 | 105 | 26.54 | 41 | 2576 | 27 | 3635 | 0.33 |
| 8 | 150 | 26.24 | 62 | 2528 | 9 | 3419 | 0.00 |
| 9 | 106 | 25.67 | 122 | 2425 | 14 | 3406 | 0.00 |
| 10 | 43 | 25.57 | 126 | 2367 | 11 | 3158 | 0.29 |

Rank of rule 110 (of 88): S 1, S_PH 1, S_PH^S 1, S_CR 1. Spearman over 88 rules: S vs S_CR 0.703, S_PH vs S_CR 0.662. Null reference (1D rule-30 features, p = 0.5): 95th pct 79.0 bits; rules with mean S_CR below it: 31.
Wolfram-class means (20 classified rules): class 2: S 21.5, S_PH 1463, S_CR 2166; class 3: S 27.8, S_PH 481, S_CR 692; class 4: S 40.2, S_PH 3058, S_CR 3638.

*Reading.* In 1D, rule 110 ranks 1st under S, S_PH and S_CR. S_CR correlates 0.70 with S and 0.66 with S_PH over the 88 rules. The class means order IV > II > III under S_CR (3,638, 2,166 and 692 bits), as under S_PH, whereas S orders IV > III > II. 31 of the 88 rules have a mean S_CR below the 1D null 95th percentile (79 bits).

## 7. Non-converged fits, cap and floor hits (S_CR)

| set | horizon fits | degenerate | non-converged | alpha_h capped | alpha_y capped | alpha_h floor | alpha_y floor | Newton non-convergence |
|---|---|---|---|---|---|---|---|---|
| ECA w63 | 28160 | 2560 | 502 | 14005 | 2123 | 0 | 0 | 10380 |
| 2D reference | 19200 | 1600 | 197 | 7582 | 16 | 0 | 0 | 14997 |
| Test bed B (S_CR fits) | 8054 | 1 | 340 | 2576 | 1696 | 0 | 0 | 1244 |

Per 2D rule (all boards and draws):

| rule | non-converged | alpha_h capped | alpha_y capped | floor hits |
|---|---|---|---|---|
| Life | 0 | 0 | 0 | 0 |
| HighLife | 0 | 0 | 0 | 0 |
| DayNight | 0 | 0 | 0 | 0 |
| Seeds | 89 | 621 | 0 | 0 |
| LwoD | 0 | 1550 | 0 | 0 |
| Maze | 2 | 1482 | 0 | 0 |
| Vote | 0 | 1527 | 0 | 0 |
| Stains | 0 | 1534 | 0 | 0 |
| Null | 0 | 0 | 0 | 0 |
| Serviettes | 100 | 604 | 0 | 0 |
| Coral | 2 | 2 | 0 | 0 |
| Diamoeba | 4 | 262 | 16 | 0 |

ECA: non-converged horizons in 35 rules (max 43 per rule over 10 draws); list in stepC_per_horizon.csv.

## 8. Wall clock

| stage | wall clock |
|---|---|
| Step 0 | 3.9 min |
| Test bed B | 115.2 min |
| Test bed A + Step C ECA | 245.3 min |
| Step C 2D | 278.6 min |

Apple M1 Max, 9 single-threaded workers, float64 readout algebra, float32 reservoir forward passes.
