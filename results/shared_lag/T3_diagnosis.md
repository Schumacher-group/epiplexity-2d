# T3 failure: bug check (before any Step H result was read)

T3's pre-registered bound, K^beta(D = 32) - K^beta(D = 4) <= (L/2) log2 8 = 12 bits, fails. The growth is
+43.0 bits for the no-survival chain and +32.9 bits for the persistent chain. This is not an
implementation error. The bound assumes that all L = 8 lag coefficients are present at D = 4, but lag l
enters only horizons tau >= l. At D = 4, lags 5-8 are zero columns with no curvature, so only four of the
eight coefficients contribute to K^beta.

The growth is concentrated where lags 5-8 first appear:

| chain | K^beta: D = 4 -> 8 | D = 8 -> 32 | (L/2) log2(32/8) |
|---|---|---|---|
| no survival | +31.1 | +11.9 | 8.0 |
| persistent | +22.7 | +10.1 | 8.0 |

With one isotropic prior on beta and a large beta_1 (-12.66 for the no-survival chain, +4.39 for the
persistent chain), alpha_beta is small. Each of the true-zero coefficients beta_2..beta_8 is then pinned
near zero at a cost of about 1/2 log2(n_eff / alpha_beta) bits once its lag exists. K^beta is the same for
1D and 2D features, as it should be when the features are uninformative. The positive control S_CR grows
x52 to x88 on the same targets (to 2,042-2,769 bits), while S_SL at D = 32 is 78-104 bits.
