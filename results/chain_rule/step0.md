# Step 0: implementation checks

Overall: 0a PASS, 0b PASS

## 0a. KL identity

n = 3000, m = 20 Gaussian features plus one centred binary lag; seed 20260930. Converged: True (9 updates); alpha_h = 5.81113, alpha_y = 0.394567; gamma_h = 19.7286, gamma_y = 0.9958.

- exact KL(N(mu, Sigma) || N(0, A^-1)) from Sigma: 46.035149066688 nats
- 1/2 log det(I + A^-1/2 S A^-1/2): 46.035149066689 nats
- relative difference **1.27e-14** (pass < 1e-8)

**0a: PASS**

## 0b. Reduction to the saved per-horizon Bernoulli arm

Engine with the lag block removed, run with the previous round's curvature and bounds (no Schur complement, floor 1e-6, alpha > 1e14 as infinite), on the identical subsample and retained eigenbasis. Also shown: the same with the frozen specification's Schur complement and bounds (S_PH^S).

| rule | board | draw | saved S_PH | reproduced | relative difference | saved fits converged | S_PH^S |
|---|---|---|---|---|---|---|---|
| Life (B3/S23) | 32 | 0 | 3169.157437 | 3169.157437 | 1.14e-10 | True | 3152.682 |
| Serviettes (B234/S) | 64 | 0 | 1227.363741 | 1227.363741 | 1.52e-10 | False | 1225.829 |
| Stains (B3678/S235678) | 16 | 3 | 806.088781 | 806.088781 | 5.09e-11 | True | 778.351 |
| Coral (B3/S45678) | 24 | 5 | 7975.704582 | 7975.704582 | 3.76e-11 | True | 7950.572 |
| Diamoeba (B35678/S5678) | 48 | 7 | 4202.438486 | 4202.438486 | 3.80e-12 | True | 4177.870 |

**0b: PASS** (pass < 1e-6 relative on every cell)

Wall clock: 236 s.
