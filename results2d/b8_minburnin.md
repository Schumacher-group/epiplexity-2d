# B8: a burn-in-robust statistic repairs the coarsening half

From the 100-draw collection (32x32_c64, τ = 32, N = 512); per-cell standard error ≈ 0.14 bits.

Quoting each rule at its own best burn-in (the implicit choice everywhere above) flatters precisely those rules whose high score is a caught transient. The minimum over the burn-in sweep is the natural robust summary: score well everywhere, or not at all.

| rank | rule | observed | max over burn-in (at) | min over burn-in (at) | spread |
|---|---|---|---|---|---|
| 1 | Serviettes (B234/S) | chaotic | 17.13 (burn-in 0) | **16.92** (burn-in 1000) | 0.21 |
| 2 | Life (B3/S23) | complex | 16.99 (burn-in 128) | **13.31** (burn-in 0) | 3.68 |
| 3 | HighLife (B36/S23) | complex | 15.81 (burn-in 128) | **12.97** (burn-in 0) | 2.83 |
| 4 | Seeds (B2/S) | chaotic | 12.77 (burn-in 128) | **12.68** (burn-in 0) | 0.09 |
| 5 | DayNight (B3678/S34678) | complex | 23.03 (burn-in 1000) | **12.24** (burn-in 0) | 10.79 |
| 6 | Coral (B3/S45678) | coarsening | 19.83 (burn-in 32) | **10.96** (burn-in 1000) | 8.87 |
| 7 | Diamoeba (B35678/S5678) | coarsening | 23.99 (burn-in 128) | **9.19** (burn-in 1000) | 14.79 |
| 8 | Maze (B3/S12345) | frozen | 11.14 (burn-in 0) | **6.90** (burn-in 1000) | 4.24 |
| 9 | Vote (B5678/S45678) | frozen | 12.97 (burn-in 0) | **6.59** (burn-in 128) | 6.38 |
| 10 | LwoD (B3/S012345678) | frozen | 9.67 (burn-in 0) | **6.48** (burn-in 32) | 3.18 |
| 11 | Stains (B3678/S235678) | frozen | 9.78 (burn-in 0) | **4.57** (burn-in 1000) | 5.21 |
| 12 | Null (B/S) | dead | 0.00 (burn-in 0) | **0.00** (burn-in 0) | 0.00 |

## What the robust statistic fixes, and what it does not

* **Coral** (coarsening) falls from 19.83 at burn-in 32 to 10.96 at burn-in 1000 — **+2.35 bits relative to Life**.
* **Diamoeba** (coarsening) falls from 23.99 at burn-in 128 to 9.19 at burn-in 1000 — **+4.12 bits relative to Life**.
* HighLife (complex) → 12.97.
* DayNight (complex) → 12.24.
* **Seeds** (chaotic) → 12.68, spread only 0.09 bits: it is genuinely stationary, so the robust statistic does not touch it (**-0.64 vs Life**).
* **Serviettes** (chaotic) → 16.92, spread only 0.21 bits: it is genuinely stationary, so the robust statistic does not touch it (**+3.61 vs Life**).

Under the robust statistic Life (13.31) beats every coarsening rule (best: Coral at 10.96) and every frozen rule, but still loses to Serviettes (16.92). **The coarsening half of the misalignment is repaired for free; the chaotic half is not.**
