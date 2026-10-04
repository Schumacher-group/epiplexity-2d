# Step 0: correctness tests

Overall: 0a PASS, 0b PASS, 0c PASS

## 0a. Synthetic identity

n = 4000, m = 64, correlated columns (log10 cond(G) = 6.51), 3 targets with different SNR; seed 20260929. Tolerance: relative 1e-08.

| target | converged (iters) | lambda_hat | KL direct vs 1/2 sum log(1+g/lam) | log ev vs E_q[ll] - KL | regret vs KL + gamma/2 | also: gamma direct vs sum g/(g+lam) |
|---|---|---|---|---|---|---|
| 0 | True (10) | 0.00611 | 2.15e-13 | 3.08e-16 | 6.75e-15 | 5.48e-14 |
| 1 | True (8) | 2.09295e-05 | 1.13e-11 | 4.22e-15 | 1.33e-14 | 4.18e-13 |
| 2 | True (21) | 3.04716 | 1.11e-11 | 0.00e+00 | 3.95e-15 | 3.81e-15 |

**0a: PASS**

## 0b. Ridge equivalence (rule 110, width 64, burn-in 1000, draw 0)

Seeds: reservoir 0, data 110. n = 32768, m = 256, D = 32.

- `bayes_ridge.normalize_design` on the same raw rows is bit-identical to the repository's `normalized_design`: **True**
- Gaussian posterior mean at lambda = 0.03 (eigen form) vs `ridge_least_squares` (float64 QR), max |dW| / max |W|: **2.48e-10** (tolerance 1e-08)
- Published S, float64 from the posterior mean: 63.217593319 bits; from the float64 repository readout: 63.217593319 bits
- Repository `reservoir.epiplexity` (float32 path): 63.221382141 bits; relative difference **5.99e-05** (pre-set tolerance 0.0001, float32 vs float64)

**0b: PASS**

## 0c. Real-data evidence check (rule 110, width 63, draw 0)

Seeds: reservoir 0, data 110. n = 32256, m = 256; numerical rank of G = 30 (eigenvalues below 1e-12 max(g) are set to 0; see note). All 32 horizons converged: True; floor hits: 2.

Criterion: log evidence (eigen formula) equals E_q[log lik] - KL to 1e-08 relative. Evaluated in float64 where cond(beta G + alpha I) <= 1e+10; above that, float64 carries O(m beta eps ||G|| / alpha) error on either side of the identity, so both sides are evaluated at 40 significant digits (mpmath) from the same float64 sufficient statistics (G, H^T y, y^T y).

| tau | cond(A) | floor hit | float64: log ev vs E_q - KL | 40-digit: log ev vs E_q - KL | float64: KL(Sigma) vs 1/2 sum log(1+g/lam) | float64: regret vs KL + gamma/2 | pass |
|---|---|---|---|---|---|---|---|
| 1 | 1.1e+11 | True | 1.2e-09 | 2.1e-36 | 2.0e-06 | 8.2e-07 | True |
| 2 | 3.4e+12 | True | 3.6e-08 | 5.6e-35 | 1.4e-03 | 2.2e-05 | True |
| 3 | 1.4e+07 | False | 1.8e-11 |  | 2.2e-06 | 1.9e-10 | True |
| 4 | 1.9e+06 | False | 1.9e-12 |  | 2.7e-07 | 3.1e-11 | True |
| 5 | 1.6e+07 | False | 7.6e-12 |  | 2.0e-06 | 2.1e-10 | True |
| 6 | 1.9e+07 | False | 1.1e-11 |  | 1.2e-06 | 2.5e-10 | True |
| 7 | 4.9e+06 | False | 2.8e-12 |  | 5.0e-07 | 7.3e-11 | True |
| 8 | 5.8e+06 | False | 2.6e-12 |  | 5.5e-07 | 8.7e-11 | True |
| 9 | 5.4e+06 | False | 2.4e-12 |  | 2.6e-07 | 8.0e-11 | True |
| 10 | 4.4e+06 | False | 1.5e-12 |  | 6.1e-07 | 6.4e-11 | True |
| 11 | 9.8e+05 | False | 3.3e-13 |  | 1.2e-07 | 1.7e-11 | True |
| 12 | 7.1e+06 | False | 1.8e-12 |  | 9.7e-07 | 9.9e-11 | True |
| 13 | 9.4e+06 | False | 2.8e-12 |  | 7.2e-07 | 1.3e-10 | True |
| 14 | 3.1e+06 | False | 8.9e-13 |  | 3.3e-07 | 4.6e-11 | True |
| 15 | 3.3e+06 | False | 8.9e-13 |  | 4.1e-07 | 4.9e-11 | True |
| 16 | 3.3e+06 | False | 8.8e-13 |  | 2.1e-07 | 5.0e-11 | True |
| 17 | 1.7e+06 | False | 4.2e-13 |  | 2.9e-07 | 2.7e-11 | True |
| 18 | 1.0e+06 | False | 2.6e-13 |  | 1.1e-07 | 1.7e-11 | True |
| 19 | 7.3e+06 | False | 1.6e-12 |  | 7.8e-07 | 1.0e-10 | True |
| 20 | 7.1e+06 | False | 1.6e-12 |  | 6.6e-07 | 1.0e-10 | True |
| 21 | 3.1e+06 | False | 6.8e-13 |  | 3.3e-07 | 4.6e-11 | True |
| 22 | 3.1e+06 | False | 6.7e-13 |  | 3.4e-07 | 4.6e-11 | True |
| 23 | 2.1e+06 | False | 4.3e-13 |  | 1.5e-07 | 3.3e-11 | True |
| 24 | 1.3e+06 | False | 2.6e-13 |  | 2.2e-07 | 2.1e-11 | True |
| 25 | 8.8e+05 | False | 1.8e-13 |  | 9.9e-08 | 1.5e-11 | True |
| 26 | 5.6e+06 | False | 1.1e-12 |  | 5.5e-07 | 7.8e-11 | True |
| 27 | 5.2e+06 | False | 1.1e-12 |  | 4.7e-07 | 7.6e-11 | True |
| 28 | 1.9e+06 | False | 3.7e-13 |  | 2.4e-07 | 3.0e-11 | True |
| 29 | 2.0e+06 | False | 3.9e-13 |  | 2.6e-07 | 3.2e-11 | True |
| 30 | 2.0e+06 | False | 3.9e-13 |  | 1.5e-07 | 3.3e-11 | True |
| 31 | 8.4e+05 | False | 1.5e-13 |  | 1.6e-07 | 1.5e-11 | True |
| 32 | 1.1e+06 | False | 2.2e-13 |  | 1.1e-07 | 1.9e-11 | True |

- tau = 1 at 40 digits: regret vs KL + gamma/2 1.5e-33; exact KL (all 256 eigen-directions) vs the scored KL (float32-noise directions clipped) differ by 2.0e-06 relative.
- tau = 2 at 40 digits: regret vs KL + gamma/2 3.4e-32; exact KL (all 256 eigen-directions) vs the scored KL (float32-noise directions clipped) differ by 1.4e-03 relative.

Note on clipping. The reservoir runs in float32; in 1D the observer sees a 5-cell window, so the exact feature matrix has at most 32 distinct rows, but float32 jitter makes the rows differ (16,041 distinct here) and leaves 226 eigenvalues of G between 1e-13 and 2e-9 (relative 1e-17 to 2e-13). A float64 reservoir forward pass puts all of them at <= 4e-14 relative, and the smallest genuine eigenvalue at >= 6.5e-6 relative (rules 30, 54, 90, 110, 204), so the 1e-12 relative threshold separates noise from signal. They matter only on floor-hit horizons, where lambda_hat is comparable to them.

**0c: PASS**

Wall clock: 232.1 s.
