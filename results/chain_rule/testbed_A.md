# Test bed A: 1D table reference

88 ECA rules, width 63, 10 draws, n_fixed = 32,256 (all samples at width 63), same subsamples as the main run. Per-horizon values in A_per_horizon.csv. Degenerate (constant-target) horizons are excluded from ratios and flagged.

## A1. Exact Beta-binomial reference

Sanity checks (32 windows, n_w = 1000):

- 32 deterministic windows, 12 mapping to 1: KL = 30.5418 bits (target 32 x H2(12/32) = 30.5419); a = 1.00e-08, b = 1.67e-08 (lower bound hit: 1).
- Windows sharing one rate (Binomial(1000, 0.3)): KL = 0.0000 bits; a = 4.30e+07, b = 1.00e+08 (upper bound hit: 1, treated as a concentrated prior).

Real data: 28160 horizon fits, 2560 degenerate. Lower-bound hits (a or b = 1e-8): 9012; upper-bound hits (KL set to 0): 2854; largest clipped negative KL term: -1.31e-06 nats.

## A2. Laplace accuracy (logistic-normal per horizon)

Exact type-II ML hyperparameters (mu0, alpha); KL(q_w || prior) summed over windows, exactly by quadrature and by per-window Laplace at those hyperparameters. 'MacKay' = the Laplace/MacKay fit with its own hyperparameters (flat intercept, Schur, one group on window indicators). Ratios exclude 0 horizons with exact KL <= 1e-6 bits. Hyperparameter bound hits: 13734.

| horizons | Laplace / exact (same hyperparameters) | MacKay-Laplace / exact |
|---|---|---|
| completely separated | median 1.748, IQR 1.582-1.938, range 1.544-2.056 (n = 10822) | median 1.601, IQR 1.580-1.627, range 1.347-1.717 (n = 10822) |
| not separated | median 1.000, IQR 1.000-1.000, range 0.800-1.003 (n = 14778) | median 0.957, IQR 0.863-0.990, range 0.000-112123.915 (n = 14778) |

Summed over the 32 horizons per (rule, draw): Laplace / exact median 1.264, IQR 1.033-1.585, range 0.973-2.051 (n = 800); MacKay / exact median 1.233, IQR 0.976-1.596, range 0.890-1.717 (n = 800).

*Reading.* Laplace matches the exact logistic-normal KL on non-separated horizons (median ratio 1.000, IQR 1.000-1.000) and overstates it on completely separated ones (median 1.75); the MacKay-Laplace fit with its own hyperparameters gives 1.60 and 0.957.

## A3. Basis effect (reservoir features vs 32 window indicators)

Spearman over the 88 rule means:

| pair | Spearman | median per-rule difference (first - second, bits) |
|---|---|---|
| S_PH: reservoir vs indicator | 0.941 | -77.6 |
| S_CR: reservoir vs indicator | 0.986 | -17.6 |
| indicator S_PH vs A1 (sum over horizons) | 0.981 | +47.0 |
| (also) S_PH^S: reservoir vs indicator | 0.941 | -79.3 |
| (also) indicator S_CR vs A1 | 0.596 | +81.4 |
| (also) reservoir S_CR vs A1 | 0.621 | +29.7 |

Coefficient of variation across draws (median over rules): A1_kl 0.011, ind_ph 0.011, ind_cr 0.004, res_ph 0.043, res_cr 0.006.
Rank of rule 110 (of 88): A1_kl 2, ind_ph 2, ind_cr 2, res_ph 1, res_cr 1.

*Reading.* The basis changes the scores little: S_PH 0.941 and S_CR 0.986 between reservoir and indicator features, and indicator S_PH correlates 0.981 with the exact Beta-binomial reference. S_CR correlates only about 0.6 with that per-horizon reference, which has no lag block. Rule 110 is 1st on the reservoir basis and 2nd on the indicator basis and under A1.

Per-rule means, CVs and differences: A3.csv.

Wall clock (Test bed A together with the Step C ECA fits): 245.3 min.
