# Test bed T: synthetic properties of S_SL

Bits throughout. n = 32256, L = 8. Cases: DEVIATIONS.md section 3. Fit-level values in T_fits.csv, per-horizon values in T_per_horizon.csv.

## Pass / fail

| test | criterion | result |
|---|---|---|
| T1 (gated) | exact KL = log-det = decomposition to 1e-8 | PASS |
| T2 (gated) | global flip and rotation x5, relative change < 1e-6 | PASS |
| T3 | K^beta(32) - K^beta(4) <= 12 bits, every chain and feature set | FAIL |
| T4 | sum_(tau>=2) K^h + K^beta <= 79.9 bits | PASS |
| T5 | null reference (no criterion) | reported |
| T6 | inserted duplicate (report only) | reported |
| float64 1D check | S_CR within 1e-4 of saved, five rules | PASS |

## T1. Identity and decomposition (gated)

n = 1500, m = 6, D = 6, L = 3; converged True (9 updates). Exact KL from the joint Sigma 80.8554746311 nats; log-det formula 80.8554746311; sum K_tau^h + K^beta 80.8554746311. Relative differences 1.9e-14 and 1.9e-14: **PASS**. beta = [-1.543, 0.599, 0.369] (true -1.5, 0.6, 0.3), sd [0.059, 0.064, 0.071].

## T2. Exact invariances (gated)

| features | draw | transform | S_SL orig | S_SL transformed | relative change |
|---|---|---|---|---|---|
| 1D | 0.0 | flip_all | 4574.2266 | 4574.2266 | 9.7e-15 |
| 1D | 0.0 | rotate_x5 | 4574.2266 | 4574.2266 | 9.6e-14 |
| 1D | 1.0 | flip_all | 4736.5949 | 4736.5949 | 1.3e-15 |
| 1D | 1.0 | rotate_x5 | 4736.5949 | 4736.5949 | 4.8e-14 |
| 1D | 2.0 | flip_all | 4708.0908 | 4708.0908 | 5.4e-15 |
| 1D | 2.0 | rotate_x5 | 4708.0908 | 4708.0908 | 2.0e-13 |
| 2D | 0.0 | flip_all | 1783.2301 | 1783.2301 | 0.0e+00 |
| 2D | 0.0 | rotate_x5 | 1783.2301 | 1783.2301 | 9.5e-12 |
| 2D | 1.0 | flip_all | 1764.1223 | 1764.1223 | 1.3e-16 |
| 2D | 1.0 | rotate_x5 | 1764.1223 | 1764.1223 | 1.6e-13 |
| 2D | 2.0 | flip_all | 1719.3610 | 1719.3610 | 0.0e+00 |
| 2D | 2.0 | rotate_x5 | 1719.3610 | 1719.3610 | 4.7e-12 |

Worst 9.5e-12: **PASS** (pass < 1e-6). Features: 1D = rule 110 width 63, 2D = Life 32x32.

## T3. Stationary site dynamics (features uninformative)

Pass: mean K^beta(D = 32) - K^beta(D = 4) <= (L/2) log2 8 = 12 bits for every chain and feature set. Positive control: S_CR on the same targets (prefix sums of the D = 32 fit).

| chain | features | K^beta at D = 4 / 8 / 16 / 32 | growth 4 -> 32 | sum K^h at D = 4 / 8 / 16 / 32 | S_SL at D = 32 | S_CR at D = 4 / 8 / 16 / 32 | S_CR growth | beta_1 (mean ± sd over seeds) |
|---|---|---|---|---|---|---|---|---|
| no_survival | 1D | 25.7 / 56.8 / 63.7 / 68.7 | +43.0 | 2.6 / 5.3 / 9.7 / 19.6 | 88.2 | 31 / 166 / 709 / 2753 | x87.8 | -12.66 ± 0.00 |
| no_survival | 2D | 25.7 / 56.8 / 63.7 / 68.7 | +43.0 | 4.2 / 8.8 / 15.1 / 35.2 | 103.9 | 33 / 169 / 714 / 2769 | x84.8 | -12.66 ± 0.00 |
| persistent | 1D | 24.7 / 47.4 / 53.1 / 57.5 | +32.9 | 3.0 / 5.2 / 10.1 / 20.2 | 77.8 | 38 / 151 / 565 / 2042 | x53.5 | +4.39 ± 0.01 |
| persistent | 2D | 24.7 / 47.4 / 53.1 / 57.5 | +32.9 | 5.0 / 9.1 / 16.3 / 35.9 | 93.4 | 39 / 154 / 570 / 2057 | x52.2 | +4.39 ± 0.01 |

**FAIL**.

## T4. Frozen and period-2 targets

Pass: sum_(tau >= 2) K_tau^h + K^beta <= (L/2) log2(n D) = 79.9 bits.

| targets | features | draw | sum_(tau>=2) K^h + K^beta | K^beta | K_1^h | S_SL | S_CR (total) |
|---|---|---|---|---|---|---|---|
| frozen | 1D | 0.0 | 3.90 | 3.90 | 0.00 | 3.90 | 67.9 |
| frozen | 1D | 1.0 | 3.90 | 3.90 | 0.00 | 3.90 | 67.9 |
| frozen | 1D | 2.0 | 3.90 | 3.90 | 0.00 | 3.90 | 67.1 |
| frozen | 2D | 0.0 | 3.85 | 3.85 | 0.00 | 3.85 | 88.3 |
| frozen | 2D | 1.0 | 3.85 | 3.85 | 0.00 | 3.85 | 84.8 |
| frozen | 2D | 2.0 | 3.85 | 3.85 | 0.00 | 3.85 | 82.3 |
| period2 | 1D (rule 110) | 0.0 | 7.20 | 7.20 | 32.13 | 39.34 | 154.0 |
| period2 | 1D (rule 110) | 1.0 | 7.16 | 7.16 | 30.96 | 38.12 | 152.8 |
| period2 | 1D (rule 110) | 2.0 | 7.12 | 7.12 | 29.23 | 36.35 | 150.1 |

**PASS**.

## T5. Null reference (iid Bernoulli(p) targets and y_0, D = 32)

| features | p | fits | S_SL median / mean / 95th pct | K^beta median / mean / 95th pct | sum K^h median / mean / 95th pct | beta capped | separated horizons |
|---|---|---|---|---|---|---|---|
| 1D | 0.2 | 20 | 22.53 / 22.94 / 31.92 | 0.79 / 1.07 / 2.93 | 21.17 / 21.87 / 30.94 | 0.40 | 0.0 |
| 1D | 0.5 | 20 | 19.01 / 20.32 / 26.18 | 0.00 / 0.77 / 3.40 | 18.10 / 19.55 / 26.18 | 0.60 | 0.0 |
| 2D | 0.2 | 20 | 34.51 / 35.78 / 48.57 | 0.77 / 1.06 / 2.91 | 33.69 / 34.72 / 48.45 | 0.40 | 0.0 |
| 2D | 0.5 | 20 | 35.12 / 35.04 / 47.82 | 0.00 / 0.76 / 3.40 | 34.20 / 34.28 / 46.66 | 0.60 | 0.0 |

## T6. Inserted duplicate (rule 110, horizon 4 duplicated in place; report only)

| draw | S_SL orig | S_SL dup | change | change in K^beta | change in sum K^h | training log-loss change (bits) |
|---|---|---|---|---|---|---|
| 0.0 | 4574.2 | 4812.7 | +238.46 | +0.12 | +238.35 | +11864.4 |
| 1.0 | 4736.6 | 4990.3 | +253.68 | +0.08 | +253.59 | +11896.3 |
| 2.0 | 4708.1 | 4964.1 | +256.02 | +0.12 | +255.91 | +11668.7 |

## 1D float64 forward pass: S_CR check against saved values (draw 0)

| rule | saved S_CR (float32 features) | S_CR (float64 features) | relative difference |
|---|---|---|---|
| 54.0 | 4289.0575 | 4289.0599 | 5.5e-07 |
| 110.0 | 5964.4278 | 5964.4259 | 3.3e-07 |
| 184.0 | 2834.2408 | 2834.2409 | 3.1e-08 |
| 30.0 | 149.2736 | 149.2736 | 5.7e-08 |
| 90.0 | 153.0099 | 153.0099 | 7.4e-09 |

Pass at 1e-4: **PASS**.

Wall clock: 167.5 min (9 workers).
