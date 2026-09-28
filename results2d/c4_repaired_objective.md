# C4: the repaired objective

Two independent repairs, each targeting one half of the misalignment:

1. **Minimum over the burn-in sweep** instead of each rule's own optimum — removes the coarsening advantage, which is a caught transient (§10g).
2. **Variance weighting**, `S · (1 − residual)` — removes the chaotic advantage. The spectral log-volume charges for the readout's weights and ignores whether the readout predicts anything; chaos fills many independent readout directions while explaining almost no variance (residual 0.227 for Serviettes and 0.165 for Seeds, against 0.067 for Life). The residual is already computed by the estimator and discarded.

Both are computed from the 100-draw collection (32x32_c64, τ = 32, N = 512).

| rule | observed | as published (raw, best burn-in) | **repaired (weighted, min burn-in)** |
|---|---|---|---|
| Serviettes (B234/S) | chaotic | 17.13 | **13.09** |
| Life (B3/S23) | complex | 16.99 | **11.37** |
| Coral (B3/S45678) | coarsening | 19.83 | **10.86** |
| HighLife (B36/S23) | complex | 15.81 | **10.67** |
| Seeds (B2/S) | chaotic | 12.77 | **10.63** |
| DayNight (B3678/S34678) | complex | 23.03 | **9.19** |
| Diamoeba (B35678/S5678) | coarsening | 23.99 | **9.19** |
| Maze (B3/S12345) | frozen | 11.14 | **6.87** |
| Vote (B5678/S45678) | frozen | 12.97 | **6.58** |
| LwoD (B3/S012345678) | frozen | 9.67 | **6.46** |
| Stains (B3678/S235678) | frozen | 9.78 | **4.57** |
| Null (B/S) | dead | 0.00 | **0.00** |

## Outcome

Under the repaired objective the ordering is Serviettes > Life > Coral > HighLife > Seeds > DayNight …

Rules scoring above Life: **Serviettes**.

| rule | mean squared readout residual at burn-in 128 |
|---|---|
| Serviettes (B234/S) (chaotic) | 0.2265 |
| Seeds (B2/S) (chaotic) | 0.1653 |
| HighLife (B36/S23) (complex) | 0.0773 |
| DayNight (B3678/S34678) (complex) | 0.0706 |
| Life (B3/S23) (complex) | 0.0662 |
| Coral (B3/S45678) (coarsening) | 0.0312 |
| Diamoeba (B35678/S5678) (coarsening) | 0.0133 |
| Maze (B3/S12345) (frozen) | 0.0041 |
| LwoD (B3/S012345678) (frozen) | 0.0038 |
| Vote (B5678/S45678) (frozen) | 0.0014 |
| Stains (B3678/S235678) (frozen) | 0.0000 |
| Null (B/S) (dead) | 0.0000 |
