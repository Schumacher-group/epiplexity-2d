# Evidence-optimised Bayesian readout vs the published spectral code

S = published spectral code (ridge lambda = 0.03). S_B = sum over horizons of the Gaussian KL at the per-horizon evidence optimum, in bits. All S_B variants use n_fixed = 32,256 site-samples. 1D: 88 ECA rules, 256 channels, burn-in 1000, tau 32, N = 512. 2D: twelve reference rules, 64 channels, burn-in 128, tau 32, N = 512, boards 16 to 64. Ten draws each; seeds in the CSVs. Mean ± s.d. over draws throughout.

## 1. Step 0

Overall: 0a PASS, 0b PASS, 0c PASS

- 0a (synthetic, n = 4000, m = 64): all three identities hold to <= 1.1e-11 relative.
- 0b (rule 110, w64): posterior mean at lambda = 0.03 equals `ridge_least_squares` to 2.5e-10; our normalization is bit-identical to `normalized_design`; float64 S = 63.2176 vs the repository's float32 63.2214 (6.0e-5 relative).
- 0c (rule 110, w63): in float64 the identity holds to <= 1.8e-11 on the 30 horizons with cond(beta G + alpha I) <= 1e10, but to only 1.2e-9 and 3.6e-8 on the two floor-hit horizons (tau = 1, 2; cond 1e11 and 3e12). The 3.6e-8 exceeds the 1e-8 tolerance, so the first run of 0c FAILED. Both sides then evaluated at 40 digits from the same sufficient statistics agree to 6e-35; the float64 miss is conditioning of the reference computation, not the formula. Recorded as a pass with this caveat; see step0_tests.md.
- Eigenvalues of G below 1e-12 max(g) are treated as zero. In 1D the observer sees a 5-cell window, so the exact feature matrix has at most 32 distinct rows and rank <= 32 of 256; the other directions are float32 jitter (checked against a float64 forward pass). The Bernoulli arm is fitted in the same retained eigenbasis.

*Reading.* The Gaussian identities are exact to rounding. The one tolerance miss is on horizons where the sigma^2 floor makes the precision matrix nearly singular. Those same floor-hit horizons dominate S_B in 1D (Section 2).

## 2. ECA

### Width 63

| rank | rule (S) | S | rule (S_B) | S_B | S_B excl. floor-hit horizons |
|---|---|---|---|---|---|
| 1 | 110 | 67.88 | 204 | 11302 | 0 |
| 2 | 25 | 53.80 | 51 | 11302 | 0 |
| 3 | 73 | 37.70 | 29 | 10828 | 0 |
| 4 | 22 | 36.08 | 108 | 10754 | 0 |
| 5 | 54 | 34.95 | 5 | 10650 | 0 |
| 6 | 41 | 32.45 | 76 | 8880 | 0 |
| 7 | 105 | 26.54 | 94 | 8651 | 2837 |
| 8 | 150 | 26.24 | 200 | 7839 | 0 |
| 9 | 106 | 25.67 | 33 | 6882 | 0 |
| 10 | 43 | 25.57 | 1 | 6814 | 0 |

Rank of rule 110 (of 88): S_full 1, S_nfixed 1, S_B 11, S_B_plus_gamma 9, S_B_shared 12, S_B_bern 1, S_B_nonfloor 1, S_B_floor1e-4 7.

Wolfram-class means (20 classified rules):

| class | n | S_full | S_nfixed | S_B | S_B_plus_gamma | S_B_shared | S_B_bern | S_B_nonfloor | S_B_floor1e-4 |
|---|---|---|---|---|---|---|---|---|---|
| 2 | 11 | 21.5 | 21.5 | 2868.4 | 3179.7 | 3168.5 | 1462.6 | 1578.3 | 2551.3 |
| 3 | 5 | 27.8 | 27.8 | 1308.4 | 1437.7 | 4481.7 | 481.2 | 337.0 | 1103.7 |
| 4 | 4 | 40.2 | 40.2 | 4137.3 | 4600.2 | 5064.7 | 3057.5 | 3268.1 | 3951.3 |

Spearman over 88 rule means: S (full) vs S_B 0.168; S (n_fixed) vs S_B 0.168; S (full) vs S_B excluding floor-hit horizons 0.713.

Floor hits (Gaussian, floor 1e-6) by horizon, fraction of (rule, draw): tau 1: 0.91, tau 2: 0.91, tau 3: 0.38, tau 4: 0.38, tau >= 5: 0.347. Floor-hit horizons carry 78.1 % of total S_B. Raising the floor to 1e-4 changes S_B by -652.3 bits on average.

### Width 64

Cross-check: S (full, float64) rule means vs the published `eca_reservoir_scores.csv` (float32 path): max |diff| = 0.776 bits, median 0.085; float64 is never higher (max +0.0001); Spearman over 88 rules 0.9974; rule 110 first in both. The gap is a float32 artifact in the published path, not a protocol difference: on rule 2, draw 0, the float32 ridge solve on the float64-normalized design reproduces the published value (1.921 vs 1.921) while float64 gives 0.963, and the float32 readout carries spurious singular values of about 0.67 (relative error in W 0.96). Rounding along the ~226-dimensional null space of G (rank <= 32 in 1D) is amplified by 1/lambda = 33 and priced by the spectral code. The effect is up to about 1 bit per draw, largest for rules with small readouts, and 0.004 bits for rule 110. All S values in this report are float64.

| rank | rule (S) | S | rule (S_B) | S_B | S_B excl. floor-hit horizons |
|---|---|---|---|---|---|
| 1 | 110 | 62.98 | 204 | 11302 | 0 |
| 2 | 25 | 42.74 | 51 | 11302 | 0 |
| 3 | 73 | 37.31 | 29 | 10828 | 0 |
| 4 | 54 | 36.52 | 108 | 10753 | 0 |
| 5 | 22 | 35.21 | 5 | 10652 | 0 |
| 6 | 9 | 34.56 | 76 | 8880 | 0 |
| 7 | 41 | 33.39 | 94 | 8650 | 2836 |
| 8 | 105 | 26.88 | 200 | 7839 | 0 |
| 9 | 150 | 26.83 | 33 | 6881 | 0 |
| 10 | 106 | 25.36 | 1 | 6815 | 0 |

Rank of rule 110 (of 88): S_full 1, S_nfixed 1, S_B 12, S_B_plus_gamma 11, S_B_shared 12, S_B_nonfloor 1, S_B_floor1e-4 9.

Wolfram-class means (20 classified rules):

| class | n | S_full | S_nfixed | S_B | S_B_plus_gamma | S_B_shared | S_B_nonfloor | S_B_floor1e-4 |
|---|---|---|---|---|---|---|---|---|
| 2 | 11 | 22.1 | 22.1 | 2964.3 | 3289.9 | 3252.3 | 1654.2 | 2643.5 |
| 3 | 5 | 27.7 | 27.8 | 1364.3 | 1484.1 | 4493.0 | 251.5 | 1118.4 |
| 4 | 4 | 39.6 | 39.6 | 4124.4 | 4588.6 | 5022.7 | 3253.8 | 3937.7 |

Spearman over 88 rule means: S (full) vs S_B 0.250; S (n_fixed) vs S_B 0.247; S (full) vs S_B excluding floor-hit horizons 0.745.

Floor hits (Gaussian, floor 1e-6) by horizon, fraction of (rule, draw): tau 1: 0.89, tau 2: 0.89, tau 3: 0.38, tau 4: 0.38, tau >= 5: 0.348. Floor-hit horizons carry 78.4 % of total S_B. Raising the floor to 1e-4 changes S_B by -650.3 bits on average.

*Reading.* Under S_B the 1D top ten consists of deterministic rules (204, 51, 29, 108, 5, ...) whose every horizon hits the sigma^2 floor, so their scores are set by the floor. The identity rule 204 costs 353 bits on each of its 32 horizons, all floor-hit, and nothing outside them. Horizons tau = 1 and 2 hit the floor in about 90 % of (rule, draw) pairs because both are exact functions of the observer's 5-cell window. Floor-hit horizons carry 78 % of total S_B, and moving the floor to 1e-4 lowers S_B by about 650 bits on average. Rule 110 ranks 11th (w63) and 12th (w64) under S_B. It ranks 1st under S, under S_B restricted to non-floor horizons, and under the Bernoulli arm. Spearman between S and S_B is 0.17 and 0.25; restricted to non-floor horizons it is 0.71 and 0.75. Class means order IV > II > III under S_B and under the Bernoulli arm, against IV > III > II under S. Beyond the observer's radius the noise-scale inference does what was intended for a chaotic rule: in the spot check, rule 30's horizons from tau = 3 onwards contribute 0 to 3.4 bits each.

## 3. 2D reference rules

Cross-check: S (full) vs the A6 finite-size run (same seeds, float32 path): max |diff| of rule x size means = 0.3860 bits over 60 cells.

| board | rule | S (full) | S (n_fixed) | S_B | S_B + gamma/2 | S_B shared | S_B Bernoulli |
|---|---|---|---|---|---|---|---|
| 16 | Life | 20.09 ± 1.70 | 24.74 ± 1.90 | 6593 ± 525 | 7876 ± 562 | 6601 ± 533 | 4410 ± 418 |
| 16 | HighLife | 19.48 ± 1.77 | 25.41 ± 1.68 | 4706 ± 420 | 5845 ± 465 | 4757 ± 412 | 4097 ± 420 |
| 16 | DayNight | 24.18 ± 2.23 | 31.31 ± 2.28 | 6874 ± 365 | 8162 ± 381 | 6865 ± 381 | 4629 ± 354 |
| 16 | Seeds | 19.14 ± 1.60 | 26.21 ± 1.61 | 1302 ± 247 | 1813 ± 323 | 2175 ± 194 | 1374 ± 275 |
| 16 | LwoD | 6.02 ± 0.59 | 5.62 ± 0.39 | 15344 ± 1853 | 16807 ± 1863 | 15344 ± 1853 | 1145 ± 172 |
| 16 | Maze | 6.42 ± 0.62 | 5.97 ± 0.42 | 15353 ± 1631 | 16816 ± 1641 | 15347 ± 1629 | 1880 ± 234 |
| 16 | Vote | 6.16 ± 0.59 | 5.67 ± 0.44 | 17242 ± 2368 | 18710 ± 2376 | 17242 ± 2368 | 822 ± 115 |
| 16 | Stains | 4.21 ± 0.58 | 3.57 ± 0.58 | 18687 ± 1956 | 20156 ± 1962 | 18665 ± 1973 | 488 ± 118 |
| 16 | Null | 0.00 ± 0.00 | 0.00 ± 0.00 | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 |
| 16 | Serviettes | 20.68 ± 1.83 | 27.38 ± 1.54 | 1273 ± 73 | 1582 ± 77 | 3364 ± 205 | 1256 ± 71 |
| 16 | Coral | 16.42 ± 1.39 | 18.69 ± 1.72 | 13459 ± 1594 | 14911 ± 1604 | 13449 ± 1582 | 8135 ± 876 |
| 16 | Diamoeba | 11.13 ± 5.28 | 10.51 ± 5.24 | 18636 ± 2445 | 20081 ± 2438 | 18282 ± 2468 | 1172 ± 328 |
| 24 | Life | 18.05 ± 1.75 | 24.70 ± 1.56 | 4698 ± 355 | 5826 ± 400 | 4786 ± 338 | 3760 ± 359 |
| 24 | HighLife | 16.64 ± 1.64 | 25.36 ± 1.75 | 3612 ± 363 | 4611 ± 418 | 3746 ± 329 | 3643 ± 408 |
| 24 | DayNight | 18.79 ± 1.95 | 28.79 ± 2.11 | 6365 ± 510 | 7631 ± 544 | 6349 ± 508 | 4867 ± 368 |
| 24 | Seeds | 14.11 ± 1.48 | 24.54 ± 1.52 | 475 ± 41 | 591 ± 39 | 1505 ± 155 | 512 ± 48 |
| 24 | LwoD | 6.20 ± 0.69 | 5.63 ± 0.39 | 15351 ± 1842 | 16814 ± 1852 | 15351 ± 1842 | 1137 ± 171 |
| 24 | Maze | 6.57 ± 0.68 | 5.86 ± 0.37 | 15345 ± 1600 | 16808 ± 1610 | 15340 ± 1601 | 1815 ± 122 |
| 24 | Vote | 6.42 ± 0.71 | 5.67 ± 0.37 | 17166 ± 2372 | 18634 ± 2380 | 17166 ± 2373 | 871 ± 138 |
| 24 | Stains | 4.60 ± 0.36 | 3.60 ± 0.42 | 18825 ± 2130 | 20293 ± 2137 | 18820 ± 2130 | 473 ± 78 |
| 24 | Null | 0.00 ± 0.00 | 0.00 ± 0.00 | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 |
| 24 | Serviettes | 17.88 ± 1.60 | 27.35 ± 1.59 | 1248 ± 87 | 1551 ± 97 | 3378 ± 205 | 1231 ± 89 |
| 24 | Coral | 15.82 ± 1.41 | 19.42 ± 1.36 | 13077 ± 1485 | 14527 ± 1494 | 13061 ± 1469 | 9150 ± 1440 |
| 24 | Diamoeba | 26.13 ± 2.04 | 31.34 ± 2.09 | 12501 ± 854 | 13929 ± 867 | 12713 ± 862 | 3235 ± 175 |
| 32 | Life | 16.90 ± 1.55 | 24.81 ± 1.56 | 4218 ± 162 | 5290 ± 188 | 4317 ± 184 | 3560 ± 225 |
| 32 | HighLife | 15.65 ± 1.54 | 24.89 ± 1.54 | 3437 ± 261 | 4406 ± 306 | 3565 ± 262 | 3543 ± 351 |
| 32 | DayNight | 17.27 ± 1.87 | 28.64 ± 2.58 | 6186 ± 463 | 7442 ± 490 | 6138 ± 460 | 4944 ± 352 |
| 32 | Seeds | 12.58 ± 1.53 | 24.44 ± 1.41 | 472 ± 53 | 590 ± 53 | 1515 ± 155 | 504 ± 59 |
| 32 | LwoD | 6.28 ± 0.76 | 5.62 ± 0.39 | 15329 ± 1815 | 16792 ± 1825 | 15329 ± 1815 | 1143 ± 176 |
| 32 | Maze | 6.81 ± 0.80 | 5.90 ± 0.42 | 15316 ± 1613 | 16779 ± 1623 | 15310 ± 1612 | 1890 ± 207 |
| 32 | Vote | 6.57 ± 0.80 | 5.62 ± 0.37 | 17197 ± 2391 | 18665 ± 2399 | 17197 ± 2391 | 838 ± 122 |
| 32 | Stains | 4.68 ± 0.50 | 3.57 ± 0.66 | 19131 ± 1707 | 20600 ± 1712 | 19111 ± 1690 | 472 ± 72 |
| 32 | Null | 0.00 ± 0.00 | 0.00 ± 0.00 | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 |
| 32 | Serviettes | 16.69 ± 1.45 | 27.46 ± 1.71 | 1267 ± 90 | 1574 ± 94 | 3355 ± 213 | 1250 ± 90 |
| 32 | Coral | 15.35 ± 1.64 | 19.13 ± 1.34 | 12872 ± 1288 | 14321 ± 1299 | 12869 ± 1301 | 8861 ± 1128 |
| 32 | Diamoeba | 24.36 ± 2.24 | 31.79 ± 2.17 | 10254 ± 1260 | 11639 ± 1290 | 10123 ± 1437 | 4102 ± 302 |
| 48 | Life | 16.22 ± 1.62 | 25.13 ± 1.29 | 4438 ± 420 | 5538 ± 474 | 4509 ± 379 | 3678 ± 392 |
| 48 | HighLife | 14.55 ± 1.76 | 25.16 ± 1.64 | 3389 ± 247 | 4351 ± 289 | 3532 ± 271 | 3540 ± 316 |
| 48 | DayNight | 15.62 ± 2.11 | 28.61 ± 2.20 | 6104 ± 538 | 7355 ± 572 | 6061 ± 531 | 4896 ± 334 |
| 48 | Seeds | 10.95 ± 1.31 | 24.33 ± 1.46 | 454 ± 51 | 561 ± 56 | 1482 ± 167 | 492 ± 61 |
| 48 | LwoD | 6.38 ± 0.81 | 5.62 ± 0.40 | 15354 ± 1821 | 16817 ± 1831 | 15354 ± 1821 | 1140 ± 172 |
| 48 | Maze | 6.90 ± 0.83 | 5.91 ± 0.43 | 15342 ± 1630 | 16805 ± 1640 | 15337 ± 1629 | 1840 ± 244 |
| 48 | Vote | 6.75 ± 0.91 | 5.64 ± 0.38 | 17194 ± 2412 | 18662 ± 2420 | 17194 ± 2412 | 854 ± 139 |
| 48 | Stains | 5.04 ± 0.59 | 3.98 ± 0.84 | 18751 ± 1945 | 20220 ± 1952 | 18768 ± 1957 | 471 ± 81 |
| 48 | Null | 0.00 ± 0.00 | 0.00 ± 0.00 | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 |
| 48 | Serviettes | 15.45 ± 1.42 | 27.46 ± 1.40 | 1234 ± 68 | 1534 ± 73 | 3359 ± 222 | 1218 ± 69 |
| 48 | Coral | 15.20 ± 1.69 | 19.33 ± 1.56 | 12893 ± 1338 | 14342 ± 1349 | 12872 ± 1320 | 8969 ± 1112 |
| 48 | Diamoeba | 21.65 ± 1.73 | 29.47 ± 2.48 | 8166 ± 419 | 9476 ± 432 | 7670 ± 333 | 4273 ± 286 |
| 64 | Life | 15.89 ± 1.61 | 24.90 ± 1.61 | 4426 ± 367 | 5524 ± 411 | 4529 ± 311 | 3625 ± 375 |
| 64 | HighLife | 14.29 ± 1.68 | 24.93 ± 1.62 | 3426 ± 302 | 4396 ± 356 | 3547 ± 315 | 3572 ± 348 |
| 64 | DayNight | 15.06 ± 2.03 | 28.72 ± 2.43 | 5979 ± 366 | 7223 ± 392 | 5943 ± 378 | 4768 ± 277 |
| 64 | Seeds | 10.17 ± 1.14 | 24.23 ± 1.62 | 457 ± 26 | 574 ± 29 | 1499 ± 138 | 505 ± 53 |
| 64 | LwoD | 6.44 ± 0.83 | 5.61 ± 0.40 | 15297 ± 1857 | 16760 ± 1867 | 15297 ± 1857 | 1140 ± 173 |
| 64 | Maze | 6.98 ± 0.83 | 5.97 ± 0.38 | 15291 ± 1602 | 16755 ± 1612 | 15285 ± 1602 | 1947 ± 177 |
| 64 | Vote | 6.85 ± 0.97 | 5.63 ± 0.35 | 17259 ± 2387 | 18727 ± 2395 | 17259 ± 2387 | 828 ± 147 |
| 64 | Stains | 5.20 ± 0.69 | 3.74 ± 0.48 | 19763 ± 3238 | 21234 ± 3243 | 19750 ± 3238 | 479 ± 91 |
| 64 | Null | 0.00 ± 0.00 | 0.00 ± 0.00 | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 |
| 64 | Serviettes | 14.89 ± 1.29 | 27.32 ± 1.60 | 1261 ± 96 | 1571 ± 115 | 3360 ± 204 | 1243 ± 101 |
| 64 | Coral | 15.13 ± 1.53 | 19.08 ± 1.40 | 12937 ± 1539 | 14386 ± 1550 | 12925 ± 1528 | 8999 ± 1311 |
| 64 | Diamoeba | 20.90 ± 1.89 | 28.65 ± 1.49 | 7445 ± 521 | 8718 ± 558 | 6959 ± 590 | 4332 ± 182 |

Rank order under S_B (mean over draws), per board:

- 16: S_B Stains > Diamoeba > Vote > Maze > LwoD > Coral > DayNight > Life > HighLife > Seeds > Serviettes > Null; S DayNight > Serviettes > Life > HighLife > Seeds > Coral > Diamoeba > Maze > Vote > LwoD > Stains > Null
- 24: S_B Stains > Vote > LwoD > Maze > Coral > Diamoeba > DayNight > Life > HighLife > Serviettes > Seeds > Null; S Diamoeba > DayNight > Life > Serviettes > HighLife > Coral > Seeds > Maze > Vote > LwoD > Stains > Null
- 32: S_B Stains > Vote > LwoD > Maze > Coral > Diamoeba > DayNight > Life > HighLife > Serviettes > Seeds > Null; S Diamoeba > DayNight > Life > Serviettes > HighLife > Coral > Seeds > Maze > Vote > LwoD > Stains > Null
- 48: S_B Stains > Vote > LwoD > Maze > Coral > Diamoeba > DayNight > Life > HighLife > Serviettes > Seeds > Null; S Diamoeba > Life > DayNight > Serviettes > Coral > HighLife > Seeds > Maze > Vote > LwoD > Stains > Null
- 64: S_B Stains > Vote > LwoD > Maze > Coral > Diamoeba > DayNight > Life > HighLife > Serviettes > Seeds > Null; S Diamoeba > Life > Coral > DayNight > Serviettes > HighLife > Seeds > Maze > Vote > LwoD > Stains > Null

*Reading.* S_B inverts the published 2D ordering. From 24x24 up the order is identical at every board: the frozen and ordered rules lead (Stains, Vote, LwoD, Maze at 15,000-19,000 bits), then Coral, Diamoeba, DayNight, Life and HighLife, with Serviettes and Seeds last above Null. At burn-in 128, Stains and Vote are frozen: no cell differs between the input and any horizon in the 64 boards checked. Each horizon's readout reconstructs the current state (R^2 0.994-0.997, lambda_hat ~1e-4) at 537-601 bits per horizon. None of these horizons hits the floor. S_B sums independent per-horizon KLs, so a repeated horizon is charged once per copy, 32 times here, whereas the spectral code charges a duplicated column zero. The S_B + gamma/2 and shared-hyperparameter variants give the same leaders; the shared variant roughly triples Serviettes and Seeds, which still stay below Life. S (n_fixed) exceeds S (full) by 5-14 bits for live rules, as expected from S falling with sample count. S (full) reproduces the A6 run to within 0.39 bits per cell; this float32-vs-float64 gap was not separately diagnosed in 2D.

## 4. Pre-registered predictions

**P1.** Serviettes strictly below Life under S_B at every board size.

| board | Life S_B | Serviettes S_B | Serv - Life (paired by draw) ± s.e. | draws with Serv > Life |
|---|---|---|---|---|
| 16 | 6593 | 1273 | -5320 ± 177 | 0/10 |
| 24 | 4698 | 1248 | -3450 ± 129 | 0/10 |
| 32 | 4218 | 1267 | -2951 ± 57 | 0/10 |
| 48 | 4438 | 1234 | -3204 ± 152 | 0/10 |
| 64 | 4426 | 1261 | -3165 ± 134 | 0/10 |

P1: **HELD**.

**P2.** Serviettes' KL_d near zero from about tau = 3 (criterion: mean KL_d at tau = 3, 8, 32 each < 5 % of mean KL_1, at every board).

| board | KL_1 | KL_2 | KL_3 | KL_8 | KL_32 | KL_3/KL_1 | KL_8/KL_1 | KL_32/KL_1 | Life KL_3, KL_8, KL_32 |
|---|---|---|---|---|---|---|---|---|---|
| 16 | 414.6 | 248.4 | 184.6 | 31.30 | 0.87 | 0.445 | 0.075 | 0.002 | 239.6, 194.3, 195.0 |
| 24 | 412.4 | 242.4 | 177.9 | 32.57 | 3.14 | 0.431 | 0.079 | 0.008 | 212.2, 157.7, 119.3 |
| 32 | 413.6 | 253.0 | 180.2 | 29.44 | 2.24 | 0.436 | 0.071 | 0.005 | 206.3, 139.9, 95.8 |
| 48 | 409.4 | 239.9 | 177.0 | 31.26 | 0.60 | 0.432 | 0.076 | 0.001 | 199.7, 144.1, 105.2 |
| 64 | 415.4 | 252.8 | 174.1 | 29.88 | 2.05 | 0.419 | 0.072 | 0.005 | 198.1, 151.6, 102.3 |

P2: **NOT HELD**.

**P3.** Diamoeba at or above Life under S_B.

| board | Life S_B | Diamoeba S_B | Diam - Life (paired) ± s.e. | draws with Diam >= Life | S: Diam - Life |
|---|---|---|---|---|---|
| 16 | 6593 | 18636 | +12043 ± 725 | 10/10 | -8.95 |
| 24 | 4698 | 12501 | +7803 ± 299 | 10/10 | +8.08 |
| 32 | 4218 | 10254 | +6036 ± 402 | 10/10 | +7.46 |
| 48 | 4438 | 8166 | +3729 ± 164 | 10/10 | +5.43 |
| 64 | 4426 | 7445 | +3019 ± 244 | 10/10 | +5.01 |

P3: **HELD**.

*Reading.* P1 held with wide margins: Serviettes scores 1,234-1,273 against Life's 4,218-6,593, and no draw is reversed at any board. P2 did not hold under the pre-set criterion. Serviettes' KL_d falls from about 413 bits at tau = 1 to 174-185 at tau = 3 (42-45 %), about 30 at tau = 8 (7-8 %) and 0.6-3.1 at tau = 32 (under 1 %). The decay is gradual rather than a cut-off at the receptive-field radius, while Life keeps 96-195 bits at tau = 32. P3 held in 10 of 10 draws at every board, including 16x16, where S puts Diamoeba 9 bits below Life. Diamoeba's horizons remain highly predictable at every tau (R^2 0.92-0.98 at 32x32, with 1.9-2.7 % of cells changing). Its lead over Life therefore arises in a ranking where frozen rules, whose horizons are more nearly duplicated, score higher still.

## 5. Gaussian vs Bernoulli

Reference rules, 60 rule x board means: Spearman rho = **0.008** (below the 0.9 agreement line).

| board | rho (12 rules) | Life / Diamoeba / Serviettes order, Gaussian | same, Bernoulli | reversals |
|---|---|---|---|---|
| 16 | -0.168 | Diamoeba > Life > Serviettes | Life > Serviettes > Diamoeba | Life/Diamoeba, Diamoeba/Serviettes |
| 24 | 0.021 | Diamoeba > Life > Serviettes | Life > Diamoeba > Serviettes | Life/Diamoeba |
| 32 | 0.056 | Diamoeba > Life > Serviettes | Diamoeba > Life > Serviettes | none |
| 48 | 0.056 | Diamoeba > Life > Serviettes | Diamoeba > Life > Serviettes | none |
| 64 | 0.056 | Diamoeba > Life > Serviettes | Diamoeba > Life > Serviettes | none |

ECA width 63, 88 rule means: Spearman rho = 0.574; rank of rule 110 under Bernoulli 1.

Schur-complement variant (intercept marginalised rather than plugged in) differs from the brief's Bernoulli KL by at most 12.9 % per draw.

*Reading.* The two likelihoods do not agree: rho = 0.008 over the 60 reference cells, between -0.17 and 0.06 within each board, and 0.57 over the 88 ECA rules. The disagreement sits mainly in the frozen and ordered rules. The Bernoulli arm puts Stains and Vote near the bottom (470-870 bits), because its curvature p(1-p) vanishes on confidently predicted cells; the Gaussian arm puts them at the top. From 32x32 up the Bernoulli order is Coral > DayNight > Diamoeba > Life > HighLife > Maze > Serviettes > LwoD > Vote > Seeds > Stains > Null. Among Life, Diamoeba and Serviettes, the arms reverse only at 16 and 24, where the Bernoulli arm puts Life above Diamoeba. Under the Bernoulli arm Serviettes stays below Life at every board, and Diamoeba is at or above Life from 32x32 up. In 1D the Bernoulli arm ranks rule 110 first.

## 6. Sample size, conditioning, floor

**n-sweep** (S_B, mean over 10 draws x 5 subsample seeds):

| board | n | Life | Diamoeba | Serviettes | Vote | order |
|---|---|---|---|---|---|---|
| 16 | 8064 | 3594 | 15449 | 705 | 14895 | Diamoeba > Vote > Life > Serviettes |
| 16 | 16128 | 4874 | 17990 | 954 | 16099 | Diamoeba > Vote > Life > Serviettes |
| 16 | 32256 | 6573 | 18516 | 1248 | 17239 | Diamoeba > Vote > Life > Serviettes |
| 24 | 8064 | 2427 | 10584 | 709 | 14920 | Vote > Diamoeba > Life > Serviettes |
| 24 | 16128 | 3393 | 11328 | 957 | 16099 | Vote > Diamoeba > Life > Serviettes |
| 24 | 32256 | 4705 | 12268 | 1243 | 17201 | Vote > Diamoeba > Life > Serviettes |
| 32 | 8064 | 2235 | 7504 | 706 | 14858 | Vote > Diamoeba > Life > Serviettes |
| 32 | 16128 | 3169 | 8651 | 961 | 16121 | Vote > Diamoeba > Life > Serviettes |
| 32 | 32256 | 4351 | 10146 | 1260 | 17205 | Vote > Diamoeba > Life > Serviettes |
| 48 | 8064 | 2285 | 5858 | 707 | 14820 | Vote > Diamoeba > Life > Serviettes |
| 48 | 16128 | 3160 | 6801 | 964 | 16078 | Vote > Diamoeba > Life > Serviettes |
| 48 | 32256 | 4372 | 8218 | 1252 | 17196 | Vote > Diamoeba > Life > Serviettes |
| 64 | 8064 | 2297 | 5079 | 708 | 14917 | Vote > Diamoeba > Life > Serviettes |
| 64 | 16128 | 3184 | 6207 | 953 | 16126 | Vote > Diamoeba > Life > Serviettes |
| 64 | 32256 | 4295 | 7600 | 1256 | 17195 | Vote > Diamoeba > Life > Serviettes |

Ordering stable across n: 16: yes, 24: yes, 32: yes, 48: yes, 64: yes.

**Conditioning** (full-data G; Spearman with published S over rule means):

| set | log10 cond(G) | effective rank | fraction of ‖W‖² in g_k < 100 lambda |
|---|---|---|---|
| ECA w63 (88) | -0.477 (n=52) | 0.451 (n=88) | 0.895 (n=80) |
| ECA w64 (88) | -0.394 (n=49) | 0.606 (n=88) | 0.907 (n=78) |
| 2D reference (rule x board) | -0.026 (n=60) | 0.055 (n=60) | 0.447 (n=55) |

In 1D, cond(G) is set by the float32 null space (rank <= 32 of 256), so log10 cond is ~15-17 for every live rule and carries no information about the dynamics.

**Floor sensitivity** (2D reference rules, S_B at sigma^2 floor 1e-6 vs 1e-4 x var(y_d)):

Cells (rule x board) whose mean S_B changes: 1 of 60; largest |change| 989.53 bits.
Ranking of the twelve rules: 16: unchanged, 24: unchanged, 32: unchanged, 48: unchanged, 64: unchanged.
Bernoulli arm: largest per-draw |change| 21.88 bits; 5 horizons re-fitted.

| board | rule | S_B (1e-6) | S_B (1e-4) | change | floor hits per draw (1e-6) |
|---|---|---|---|---|---|
| 16 | Diamoeba | 18636 | 17646 | -989.5 | 3.2 |

*Reading.* At every board the order of Life, Diamoeba, Serviettes and Vote is the same at n_fixed/4, n_fixed/2 and n_fixed. S_B itself grows with n for every live rule; at 32x32 Life rises from 2,235 to 4,351 bits for a fourfold increase in n. None of the three conditioning diagnostics tracks S in 2D beyond rho = 0.45 (fraction of ||W||^2 in poorly determined directions); the other two are within +-0.06. In 1D that fraction correlates with S at about 0.9 and effective rank at 0.45-0.61. log10 cond(G) is infinite for most 1D rules because G is singular. In 2D the floor matters in one cell, Diamoeba at 16x16 (3.2 floor-hit horizons per draw, -990 bits at 1e-4), and no ranking changes. The Bernoulli arm moves by at most 22 bits. In 1D (not requested) the floor shifts S_B by about 650 bits on average and moves rule 110 from 11th to 7th.

## 7. Non-converged fits and floor hits

| set | arm | horizon fits | non-converged | floor hits | alpha -> inf | degenerate (constant target) |
|---|---|---|---|---|---|---|
| ca2d | bern | 19200 | 181 | 0 | 1029 | 1600 |
| ca2d | bern_floor1e-4 | 5 | 0 | 5 | 0 | 0 |
| ca2d | gauss | 19200 | 170 | 32 | 1040 | 1600 |
| ca2d | gauss_floor1e-4 | 19200 | 170 | 108 | 1040 | 1600 |
| ca2d | gauss_shared | 19200 | 0 | 32 | 0 | 1600 |
| eca | bern | 28160 | 332 | 0 | 3617 | 2560 |
| eca | gauss | 56320 | 619 | 21622 | 6824 | 5760 |
| eca | gauss_floor1e-4 | 56320 | 619 | 21622 | 6824 | 5760 |
| eca | gauss_shared | 56320 | 0 | 19200 | 0 | 5760 |

2D reference rules, per rule (all boards and draws; Gaussian floor 1e-6 / Bernoulli):

| rule | Gaussian non-conv | Gaussian floor hits | Gaussian alpha->inf | Bernoulli non-conv | Bernoulli floor hits | degenerate |
|---|---|---|---|---|---|---|
| Life | 0 | 0 | 0 | 0 | 0 | 0 |
| HighLife | 0 | 0 | 0 | 0 | 0 | 0 |
| DayNight | 0 | 0 | 0 | 0 | 0 | 0 |
| Seeds | 87 | 0 | 600 | 94 | 0 | 0 |
| LwoD | 0 | 0 | 0 | 0 | 0 | 0 |
| Maze | 0 | 0 | 0 | 0 | 0 | 0 |
| Vote | 0 | 0 | 0 | 0 | 0 | 0 |
| Stains | 0 | 0 | 0 | 0 | 0 | 0 |
| Null | 0 | 0 | 0 | 0 | 0 | 1600 |
| Serviettes | 83 | 0 | 440 | 87 | 0 | 0 |
| Coral | 0 | 0 | 0 | 0 | 0 | 0 |
| Diamoeba | 0 | 32 | 0 | 0 | 0 | 0 |

ECA (Gaussian): non-converged horizons occur in 57 (width, rule) cells, at most 19 per cell; the full list is in per_horizon.csv (converged = 0). In a spot check (rule 30, w64, draw 0) running the two non-converged horizons to 20,000 iterations changed S_B by 3e-7 bits: they are slow drifts towards alpha -> inf with KL_d < 0.2 bits.

## 8. Wall clock

| stage | tasks | workers | wall clock |
|---|---|---|---|
| Step 0 tests (incl. 40-digit check) | 3 | 1 | 232 s |
| eca_w63 | 880 | 9 | 30.6 min |
| eca_w64 | 880 | 9 | 9.0 min |
| ca2d_reference | 600 | 9 | 132.7 min |

Apple M1 Max, CPU only: reservoir forward passes in float32 (the existing code's device), all readout algebra in float64. Each worker is single-threaded.
