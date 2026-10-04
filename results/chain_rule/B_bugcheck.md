# Bug check on the non-gated Test bed B failures

The brief asks for a bug found in B or A to be fixed and everything rerun from Step 0. The three
non-gated failures (B1, B2(i), B6) were examined before Test bed A started. None traces to an
implementation error, so the frozen specification was run unchanged.

**B6 (non-monotone at eps = 0).** Rule 110, draw 0, tau = 1, flips drawn with seed 1. The exact
references show the same rise from eps = 0 to 0.05, with no reservoir and no Laplace step:

| eps | A1 exact Beta-binomial KL (bits) | A2 exact logistic-normal KL | A2 Laplace KL |
|---|---|---|---|
| 0 | 29.85 | 29.87 | 61.04 |
| 0.05 | 128.52 | 121.49 | 121.36 |
| 0.1 | 128.25 | 122.78 | 122.72 |
| 0.3 | 100.73 | 99.59 | 99.52 |

A deterministic table costs about one entropy's worth of bits per window. A noisy table whose interior
rates are pinned down by thousands of samples costs about 1/2 log n per window. Monotone decrease from
eps = 0 is therefore not a property of the KL, so the pre-registered criterion fails for a reason other
than a bug. The Laplace step doubles the deterministic value (61.0 vs 29.9), a separate effect measured
in A2.

**B2(i) (+14 to +16 bits for a duplicated horizon).** Rule 110, draw 0. The duplicated horizon itself
costs 7.21 bits (alpha_h at the cap, alpha_y = 0.0069), within the 7.49-bit bound. Horizons 1-4 are
unchanged (difference 0). The remaining +7.54 bits come from later horizons, whose lag block now holds
two identical columns under one isotropic prior. The specification drops constant lag columns, not
duplicated ones. For comparison, a deterministic copy of one binary variable (two windows, n = 32,256)
costs 2.00 bits exactly (A1 and A2) and 3.31 bits under Laplace.

**B1 (median per-horizon KL 0.95-1.41 bits under the null).** Two isotropic groups, each able to fit
chance alignments. The h group is capped in 54-60 % of horizons and the y group in 50-53 %. 30-35 % of
horizons are exactly zero (both capped). The brief anticipated a nonzero null.
