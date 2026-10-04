# Step 0: does S_CR pay for the empty-survival constraint once per horizon?

S_CR refitted with last round's code (unchanged), 32x32, draws 0-2. Coefficients are on the centred lag columns (logit scale); sd is the Laplace posterior sd. 'Lag share' = KL_tau - KL of the same horizon without lags (S_PH^S). A coefficient of 0 with sd 0 means the lag group was capped. tau = 2 has no y_(tau-2) column in S_CR (its lags are y_1..y_(tau-1)). Refit vs saved stepC KL: max relative difference 1.1e-16.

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

Sum over the five horizons (mean over draws): Life KL 594 bits, lag share -55; Seeds KL 434 bits, lag share +309; Serviettes KL 574 bits, lag share +170.

*Reading.* The explanation holds for both empty-survival rules. Seeds and Serviettes carry a strongly negative coefficient on y_(tau-1) at every horizon, with consistent draws: -6.2 to -10.5 and -8.3 to -13.1 logits, shrinking slowly in magnitude as tau grows. Life's coefficient is +1.7 to +2.8. In both empty-survival rules the lag block's share of KL_tau rises with tau, to +151 and +159 bits at tau = 32, while Life's share is negative at tau <= 16 and +27 bits at tau = 32.

## Rule convention of the 611-rule scan (exp2d/b2_rule_scan.py), used below

- Random outer-totalistic rules with **B0 excluded** (B0 inverts the background each step) and a **nonempty
  birth set**: each of B1-B8 is included with probability 0.35 and each of S0-S8 with probability 0.4, using
  `numpy.random.default_rng(0)`, with duplicates rejected. The survival set may be empty. S0 is allowed.
  No other exclusions.
- 600 random rules, with the twelve reference rules appended unless already drawn (611 rows: one reference
  rule was among the 600).
- Activity = mean fraction of cells changing per step, and density = mean live fraction, both over the
  32 steps after burn-in 128 on 64 boards of 32x32 from `default_rng(17)` (SEED + 17) at initial density 0.5.
- Data seed SEED + idx + 100000 x run (idx = the rule's position in the scan list), reservoir seed
  SEED + 1000 x run.

Wall clock: 70 s.
