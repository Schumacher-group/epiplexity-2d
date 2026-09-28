# Round-two score tables

All values are mean ± sd over 10 independent draws (reservoir weights and input ensemble both resampled), N = 512 samples, initial density p = 0.5, ridge λ = 0.03. Groups are the observed classification from A4 (see `observed_groups2.py`).

**The score is not sample-count invariant** — it falls as N rises (ridge finite-sample bias: Life at 32×32/64ch, τ=32, burn-in 128 scores 20.2 at N=128, 18.6 at N=256, 17.3 at N=512). Absolute values are comparable only at fixed N; the ordering was stable across all three.

### A1 — 32×32 torus, 64 channels, τ = 32 (primary)

| rule | observed group | burn-in 0 | burn-in 32 | burn-in 128 | burn-in 1000 |
|---|---|---|---|---|---|
| Life (B3/S23) | complex | 12.73 ± 1.39 | 15.46 ± 1.77 | 16.93 ± 1.53 | 14.44 ± 1.45 |
| HighLife (B36/S23) | complex | 12.76 ± 1.15 | 14.98 ± 1.58 | 15.70 ± 1.55 | 14.38 ± 1.51 |
| DayNight (B3678/S34678) | complex | 11.98 ± 0.93 | 14.94 ± 1.65 | 17.32 ± 1.83 | 23.27 ± 2.21 |
| Seeds (B2/S) | chaotic | 12.51 ± 1.31 | 12.34 ± 1.36 | 12.58 ± 1.53 | 12.39 ± 1.38 |
| LwoD (B3/S012345678) | frozen | 9.39 ± 0.71 | 6.28 ± 0.76 | 6.28 ± 0.76 | 6.28 ± 0.76 |
| Maze (B3/S12345) | frozen | 10.95 ± 0.88 | 6.81 ± 0.80 | 6.81 ± 0.80 | 6.81 ± 0.80 |
| Vote (B5678/S45678) | frozen | 12.54 ± 1.11 | 6.58 ± 0.80 | 6.57 ± 0.80 | 6.57 ± 0.80 |
| Stains (B3678/S235678) | frozen | 9.58 ± 1.04 | 4.68 ± 0.50 | 4.68 ± 0.50 | 4.66 ± 0.51 |
| Null (B/S) | dead | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Serviettes (B234/S) | chaotic | 16.88 ± 1.20 | 16.49 ± 1.48 | 16.69 ± 1.45 | 16.65 ± 1.53 |
| Coral (B3/S45678) | coarsening | 16.59 ± 1.49 | 20.20 ± 1.76 | 15.35 ± 1.64 | 10.86 ± 1.06 |
| Diamoeba (B35678/S5678) | coarsening | 16.25 ± 1.34 | 22.17 ± 1.70 | 24.36 ± 2.23 | 8.68 ± 0.68 |

### A1 — 32×32 torus, 64 channels, τ = 16

| rule | observed group | burn-in 0 | burn-in 32 | burn-in 128 | burn-in 1000 |
|---|---|---|---|---|---|
| Life (B3/S23) | complex | 11.19 ± 1.24 | 13.74 ± 1.67 | 14.49 ± 1.43 | 12.13 ± 1.34 |
| HighLife (B36/S23) | complex | 10.90 ± 1.12 | 12.94 ± 1.44 | 13.29 ± 1.38 | 11.62 ± 1.30 |
| DayNight (B3678/S34678) | complex | 9.34 ± 0.80 | 12.24 ± 1.38 | 13.45 ± 1.54 | 17.86 ± 1.74 |
| Seeds (B2/S) | chaotic | 10.56 ± 1.19 | 10.49 ± 1.16 | 10.58 ± 1.27 | 10.45 ± 1.22 |
| LwoD (B3/S012345678) | frozen | 8.84 ± 0.71 | 5.78 ± 0.76 | 5.78 ± 0.76 | 5.78 ± 0.76 |
| Maze (B3/S12345) | frozen | 10.37 ± 0.87 | 6.13 ± 0.75 | 6.13 ± 0.75 | 6.13 ± 0.75 |
| Vote (B5678/S45678) | frozen | 11.83 ± 1.12 | 6.07 ± 0.79 | 6.06 ± 0.79 | 6.06 ± 0.79 |
| Stains (B3678/S235678) | frozen | 9.39 ± 1.04 | 4.05 ± 0.44 | 4.05 ± 0.44 | 4.04 ± 0.45 |
| Null (B/S) | dead | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Serviettes (B234/S) | chaotic | 15.12 ± 1.00 | 14.73 ± 1.44 | 14.85 ± 1.27 | 14.76 ± 1.36 |
| Coral (B3/S45678) | coarsening | 14.48 ± 1.33 | 16.51 ± 1.53 | 12.31 ± 1.41 | 9.18 ± 1.00 |
| Diamoeba (B35678/S5678) | coarsening | 14.49 ± 1.30 | 18.42 ± 1.49 | 18.60 ± 1.60 | 7.65 ± 0.61 |

### A1 — 32×32 torus, 64 channels, τ = 8 (round one)

| rule | observed group | burn-in 0 | burn-in 32 | burn-in 128 | burn-in 1000 |
|---|---|---|---|---|---|
| Life (B3/S23) | complex | 9.84 ± 1.05 | 11.69 ± 1.43 | 12.00 ± 1.28 | 10.12 ± 1.35 |
| HighLife (B36/S23) | complex | 9.45 ± 1.11 | 10.86 ± 1.25 | 10.85 ± 1.34 | 9.06 ± 1.05 |
| DayNight (B3678/S34678) | complex | 7.50 ± 0.84 | 9.94 ± 1.24 | 10.49 ± 1.31 | 12.74 ± 1.07 |
| Seeds (B2/S) | chaotic | 9.38 ± 1.01 | 9.29 ± 1.12 | 9.39 ± 1.14 | 9.32 ± 1.03 |
| LwoD (B3/S012345678) | frozen | 8.23 ± 0.70 | 5.28 ± 0.76 | 5.28 ± 0.76 | 5.28 ± 0.76 |
| Maze (B3/S12345) | frozen | 9.72 ± 0.86 | 5.52 ± 0.72 | 5.52 ± 0.72 | 5.52 ± 0.72 |
| Vote (B5678/S45678) | frozen | 10.91 ± 1.08 | 5.56 ± 0.79 | 5.56 ± 0.79 | 5.56 ± 0.79 |
| Stains (B3678/S235678) | frozen | 8.58 ± 0.90 | 3.47 ± 0.41 | 3.47 ± 0.41 | 3.47 ± 0.42 |
| Null (B/S) | dead | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

### A1 — 16×16 torus, 64 channels, τ = 32

| rule | observed group | burn-in 0 | burn-in 32 | burn-in 128 | burn-in 1000 |
|---|---|---|---|---|---|
| Life (B3/S23) | complex | 16.82 ± 1.26 | 18.45 ± 1.26 | 20.09 ± 1.70 | 11.47 ± 1.67 |
| HighLife (B36/S23) | complex | 16.82 ± 1.18 | 18.36 ± 1.53 | 19.48 ± 1.77 | 10.07 ± 1.02 |
| DayNight (B3678/S34678) | complex | 17.22 ± 1.38 | 19.49 ± 1.55 | 24.18 ± 2.23 | 25.83 ± 1.93 |
| Seeds (B2/S) | chaotic | 16.23 ± 1.24 | 19.18 ± 1.73 | 19.14 ± 1.60 | 19.39 ± 1.62 |
| LwoD (B3/S012345678) | frozen | 9.05 ± 0.56 | 6.02 ± 0.59 | 6.02 ± 0.59 | 6.02 ± 0.59 |
| Maze (B3/S12345) | frozen | 10.35 ± 0.72 | 6.42 ± 0.62 | 6.42 ± 0.62 | 6.42 ± 0.61 |
| Vote (B5678/S45678) | frozen | 12.36 ± 1.05 | 6.16 ± 0.59 | 6.16 ± 0.59 | 6.16 ± 0.59 |
| Stains (B3678/S235678) | frozen | 11.35 ± 0.99 | 4.21 ± 0.58 | 4.21 ± 0.58 | 4.21 ± 0.58 |
| Null (B/S) | dead | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Serviettes (B234/S) | chaotic | 20.70 ± 1.15 | 20.73 ± 1.68 | 20.68 ± 1.83 | 20.59 ± 1.81 |
| Coral (B3/S45678) | coarsening | 18.42 ± 1.34 | 21.79 ± 1.45 | 16.42 ± 1.39 | 13.30 ± 1.32 |
| Diamoeba (B35678/S5678) | coarsening | 17.96 ± 1.34 | 23.07 ± 1.51 | 11.13 ± 5.28 | 9.07 ± 2.15 |

### A1 — 32×32 torus, 16 channels, τ = 32

| rule | observed group | burn-in 0 | burn-in 32 | burn-in 128 | burn-in 1000 |
|---|---|---|---|---|---|
| Life (B3/S23) | complex | 4.14 ± 1.03 | 4.85 ± 1.38 | 5.05 ± 1.06 | 6.55 ± 1.40 |
| HighLife (B36/S23) | complex | 3.18 ± 0.87 | 4.88 ± 1.45 | 4.92 ± 1.16 | 5.38 ± 1.19 |
| DayNight (B3678/S34678) | complex | 3.23 ± 1.04 | 6.73 ± 1.51 | 7.73 ± 1.33 | 8.73 ± 1.86 |
| Seeds (B2/S) | chaotic | 2.95 ± 1.08 | 2.95 ± 1.27 | 2.97 ± 1.29 | 2.93 ± 1.29 |
| LwoD (B3/S012345678) | frozen | 5.76 ± 1.09 | 5.73 ± 1.14 | 5.73 ± 1.14 | 5.73 ± 1.14 |
| Maze (B3/S12345) | frozen | 6.06 ± 1.35 | 5.62 ± 1.32 | 5.62 ± 1.32 | 5.62 ± 1.32 |
| Vote (B5678/S45678) | frozen | 7.86 ± 1.47 | 6.50 ± 1.15 | 6.50 ± 1.15 | 6.50 ± 1.15 |
| Stains (B3678/S235678) | frozen | 3.53 ± 0.98 | 4.09 ± 1.17 | 4.09 ± 1.17 | 4.09 ± 1.17 |
| Null (B/S) | dead | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Serviettes (B234/S) | chaotic | 4.72 ± 1.21 | 4.60 ± 1.57 | 4.57 ± 1.55 | 4.59 ± 1.54 |
| Coral (B3/S45678) | coarsening | 6.55 ± 1.33 | 8.57 ± 1.13 | 6.98 ± 0.98 | 5.81 ± 0.96 |
| Diamoeba (B35678/S5678) | coarsening | 7.97 ± 1.62 | 10.16 ± 1.78 | 10.22 ± 1.68 | 7.93 ± 1.33 |

### A3 — static ensembles (target = state repeated τ = 32 times)

| ensemble | kind | density | epiplexity |
|---|---|---|---|
| grfd_L1.0 | grf | 0.519 | 6.93 ± 0.77 |
| ising_T2.5 | ising | 0.499 | 6.90 ± 0.86 |
| ising_T3.5 | ising | 0.500 | 6.90 ± 0.78 |
| ising_T2.269 | ising | 0.504 | 6.83 ± 0.86 |
| grfd_L2.0 | grf | 0.519 | 6.72 ± 0.84 |
| ising_T2.0 | ising | 0.497 | 6.64 ± 0.78 |
| grfd_L4.0 | grf | 0.519 | 6.42 ± 0.83 |
| grfd_L8.0 | grf | 0.519 | 6.24 ± 0.77 |
| ising_T1.5 | ising | 0.492 | 6.08 ± 0.50 |
| daynight_frozen | lifted | 0.493 | 5.90 ± 0.48 |
| grf_L2.0 | grf | 0.036 | 5.65 ± 0.85 |
| grf_L1.0 | grf | 0.036 | 5.59 ± 0.91 |
| grf_L4.0 | grf | 0.036 | 5.45 ± 0.83 |
| life_ash | lifted | 0.035 | 5.35 ± 0.93 |
| life_ash_perm | control | 0.035 | 5.33 ± 0.76 |
| grf_L8.0 | grf | 0.036 | 5.31 ± 0.79 |

### A6 — finite-size law (64ch, τ = 32, burn-in 128)

| rule | observed group | L = 16 | L = 24 | L = 32 | L = 48 | L = 64 |
|---|---|---|---|---|---|---|
| Life (B3/S23) | complex | 20.09 ± 1.70 | 18.05 ± 1.75 | 16.93 ± 1.53 | 16.29 ± 1.64 | 16.20 ± 1.73 |
| HighLife (B36/S23) | complex | 19.48 ± 1.77 | 16.65 ± 1.64 | 15.70 ± 1.55 | 14.68 ± 1.73 | 14.67 ± 1.79 |
| DayNight (B3678/S34678) | complex | 24.18 ± 2.23 | 18.79 ± 1.95 | 17.32 ± 1.83 | 15.67 ± 2.06 | 15.10 ± 1.94 |
| Seeds (B2/S) | chaotic | 19.14 ± 1.60 | 14.11 ± 1.48 | 12.58 ± 1.53 | 10.95 ± 1.31 | 10.17 ± 1.14 |
| LwoD (B3/S012345678) | frozen | 6.02 ± 0.59 | 6.20 ± 0.69 | 6.28 ± 0.76 | 6.38 ± 0.81 | 6.44 ± 0.83 |
| Maze (B3/S12345) | frozen | 6.42 ± 0.62 | 6.57 ± 0.68 | 6.81 ± 0.80 | 6.90 ± 0.83 | 6.98 ± 0.83 |
| Vote (B5678/S45678) | frozen | 6.16 ± 0.59 | 6.42 ± 0.71 | 6.57 ± 0.80 | 6.75 ± 0.91 | 6.85 ± 0.97 |
| Stains (B3678/S235678) | frozen | 4.21 ± 0.58 | 4.60 ± 0.36 | 4.68 ± 0.50 | 4.98 ± 0.56 | 4.98 ± 0.55 |
| Null (B/S) | dead | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Serviettes (B234/S) | chaotic | 20.68 ± 1.83 | 17.88 ± 1.60 | 16.69 ± 1.45 | 15.45 ± 1.42 | 14.89 ± 1.29 |
| Coral (B3/S45678) | coarsening | 16.42 ± 1.39 | 15.82 ± 1.41 | 15.35 ± 1.64 | 15.20 ± 1.69 | 15.13 ± 1.54 |
| Diamoeba (B35678/S5678) | coarsening | 11.13 ± 5.28 | 26.12 ± 2.04 | 24.36 ± 2.23 | 21.61 ± 1.69 | 20.87 ± 1.64 |

### A2 — per-rule criticality χ (measured on each rule's own states)

| rule | χ @ burn-in 0 | χ @ burn-in 32 | χ @ burn-in 128 | χ @ burn-in 1000 | gain for χ=1 (burn-in 128) |
|---|---|---|---|---|---|
| Life (B3/S23) | 1.039 | 1.054 | 1.060 | 1.063 | 0.67 |
| Null (B/S) | 1.039 | 1.069 | 1.069 | 1.069 | 0.78 |
| HighLife (B36/S23) | 1.039 | 1.050 | 1.058 | 1.065 | 0.66 |
| Serviettes (B234/S) | 1.039 | 1.036 | 1.037 | 1.037 | 0.55 |
| DayNight (B3678/S34678) | 1.039 | 1.041 | 1.051 | 1.046 | 0.58 |
| Coral (B3/S45678) | 1.038 | 1.051 | 1.039 | 1.043 | 1.73 |
| Seeds (B2/S) | 1.039 | 1.040 | 1.040 | 1.040 | 0.55 |
| Diamoeba (B35678/S5678) | 1.038 | 1.056 | 1.049 | 1.050 | 0.80 |
| LwoD (B3/S012345678) | 1.039 | 1.042 | 1.042 | 1.042 | 1.75 |
| Maze (B3/S12345) | 1.039 | 1.042 | 1.042 | 1.042 | 1.63 |
| Vote (B5678/S45678) | 1.038 | 1.046 | 1.046 | 1.046 | 0.58 |
| Stains (B3678/S235678) | 1.039 | 1.042 | 1.042 | 1.042 | 2.55 |

### A2 — ranking before vs after gain renormalisation (burn-in 128)

| rule | χ (gain 1) | score, default | score, χ=1 renormalised |
|---|---|---|---|
| Diamoeba (B35678/S5678) | 1.049 | 25.22 ± 1.64 | 27.44 ± 3.02 |
| DayNight (B3678/S34678) | 1.051 | 17.80 ± 1.14 | 20.61 ± 2.32 |
| Life (B3/S23) | 1.060 | 17.48 ± 1.10 | 20.95 ± 3.53 |
| Serviettes (B234/S) | 1.037 | 17.40 ± 0.99 | 21.57 ± 2.94 |
| HighLife (B36/S23) | 1.058 | 16.24 ± 0.91 | 19.78 ± 3.45 |
| Coral (B3/S45678) | 1.039 | 15.82 ± 1.44 | 18.65 ± 1.50 |
| Seeds (B2/S) | 1.040 | 12.85 ± 1.16 | 16.44 ± 2.77 |
| Maze (B3/S12345) | 1.042 | 6.78 ± 0.79 | 6.81 ± 0.65 |
| Vote (B5678/S45678) | 1.046 | 6.53 ± 0.71 | 6.64 ± 0.51 |
| LwoD (B3/S012345678) | 1.042 | 6.11 ± 0.66 | 6.18 ± 0.55 |
| Stains (B3678/S235678) | 1.042 | 4.55 ± 0.47 | 4.95 ± 0.76 |
| Null (B/S) | 1.069 | 0.00 ± 0.00 | 0.00 ± 0.00 |

### A5 — 100-draw means (32×32, 64ch, τ = 32)

| rule | observed group | burn-in 0 | burn-in 32 | burn-in 128 | burn-in 1000 |
|---|---|---|---|---|---|
| Life (B3/S23) | complex | 13.31 ± 1.33 | 15.59 ± 1.45 | 16.99 ± 1.42 | 14.23 ± 1.24 |
| HighLife (B36/S23) | complex | 12.97 ± 1.28 | 14.99 ± 1.39 | 15.81 ± 1.44 | 13.85 ± 1.30 |
| DayNight (B3678/S34678) | complex | 12.24 ± 1.22 | 15.19 ± 1.38 | 17.26 ± 1.56 | 23.03 ± 2.00 |
| Seeds (B2/S) | chaotic | 12.68 ± 1.24 | 12.75 ± 1.26 | 12.77 ± 1.27 | 12.73 ± 1.25 |
| LwoD (B3/S012345678) | frozen | 9.67 ± 0.86 | 6.48 ± 0.69 | 6.48 ± 0.69 | 6.48 ± 0.69 |
| Maze (B3/S12345) | frozen | 11.14 ± 0.94 | 6.90 ± 0.75 | 6.90 ± 0.75 | 6.90 ± 0.75 |
| Vote (B5678/S45678) | frozen | 12.97 ± 1.07 | 6.59 ± 0.58 | 6.59 ± 0.58 | 6.59 ± 0.58 |
| Stains (B3678/S235678) | frozen | 9.78 ± 1.18 | 4.57 ± 0.64 | 4.57 ± 0.64 | 4.57 ± 0.63 |
| Null (B/S) | dead | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Serviettes (B234/S) | chaotic | 17.13 ± 1.43 | 16.94 ± 1.38 | 16.94 ± 1.40 | 16.92 ± 1.40 |
| Coral (B3/S45678) | coarsening | 17.12 ± 1.28 | 19.83 ± 1.45 | 15.46 ± 1.38 | 10.96 ± 1.06 |
| Diamoeba (B35678/S5678) | coarsening | 16.73 ± 1.22 | 21.92 ± 1.51 | 23.99 ± 1.69 | 9.19 ± 1.15 |

### A7 — bimodality control (burn-in 128, all subsets at matched N = 128)

| rule | subset | mean subset size | epiplexity |
|---|---|---|---|
| Diamoeba (B35678/S5678) | full ensemble | 512 | 28.27 ± 2.15 |
| Diamoeba (B35678/S5678) | alive only | 158 | 26.11 ± 1.61 |
| Diamoeba (B35678/S5678) | dead or saturated only | 354 | 21.94 ± 1.93 |
| Life (B3/S23) | full ensemble | 512 | 20.07 ± 1.15 |
| Life (B3/S23) | alive only | 428 | 19.66 ± 1.10 |
| DayNight (B3678/S34678) | full ensemble | 512 | 22.34 ± 0.99 |
| DayNight (B3678/S34678) | alive only | 457 | 21.78 ± 0.86 |
| Serviettes (B234/S) | full ensemble | 512 | 21.45 ± 0.39 |
| Serviettes (B234/S) | alive only | 512 | 21.48 ± 0.90 |

### A4 — observed behaviour by initial density (32×32, activity = fraction of cells changing per step, last 8 steps of a 32-step window)

| rule | p = 0.05 | p = 0.1 | p = 0.3 | p = 0.5 |
|---|---|---|---|---|
| Life (B3/S23) | dead (act 0.004, dens 0.01) | complex (act 0.026, dens 0.04) | complex (act 0.053, dens 0.08) | complex (act 0.055, dens 0.08) |
| HighLife (B36/S23) | dead (act 0.001, dens 0.00) | coarsening (act 0.017, dens 0.03) | complex (act 0.079, dens 0.11) | complex (act 0.079, dens 0.10) |
| DayNight (B3678/S34678) | dead (act 0.000, dens 0.00) | dead (act 0.002, dens 0.00) | coarsening (act 0.012, dens 0.03) | complex (act 0.058, dens 0.52) |
| Seeds (B2/S) | chaotic (act 0.421, dens 0.21) | chaotic (act 0.422, dens 0.21) | chaotic (act 0.422, dens 0.21) | chaotic (act 0.420, dens 0.21) |
| LwoD (B3/S012345678) | frozen (act 0.000, dens 0.76) | frozen (act 0.000, dens 0.76) | frozen (act 0.000, dens 0.68) | frozen (act 0.000, dens 0.64) |
| Maze (B3/S12345) | frozen (act 0.000, dens 0.43) | frozen (act 0.000, dens 0.54) | frozen (act 0.000, dens 0.55) | frozen (act 0.000, dens 0.55) |
| Vote (B5678/S45678) | dead (act 0.000, dens 0.00) | dead (act 0.000, dens 0.00) | dead (act 0.000, dens 0.00) | frozen (act 0.000, dens 0.50) |
| Stains (B3678/S235678) | frozen (act 0.001, dens 0.07) | frozen (act 0.005, dens 0.67) | frozen (act 0.000, dens 0.99) | frozen (act 0.000, dens 0.99) |
| Null (B/S) | dead (act 0.000, dens 0.00) | dead (act 0.000, dens 0.00) | dead (act 0.000, dens 0.00) | dead (act 0.000, dens 0.00) |
| Serviettes (B234/S) | chaotic (act 0.746, dens 0.37) | chaotic (act 0.741, dens 0.37) | chaotic (act 0.742, dens 0.37) | chaotic (act 0.743, dens 0.37) |
| Coral (B3/S45678) | dead (act 0.000, dens 0.00) | dead (act 0.000, dens 0.00) | coarsening (act 0.012, dens 0.08) | coarsening (act 0.016, dens 0.76) |
| Diamoeba (B35678/S5678) | dead (act 0.000, dens 0.00) | dead (act 0.000, dens 0.00) | dead (act 0.000, dens 0.00) | coarsening (act 0.015, dens 0.59) |

---

## C7–C10: deflation and held-out validation of the proposed fix

### C8 — is the residual an activity penalty? (200 held-out rules, burn-in 128)

| model for the RESIDUAL | R² |
|---|---|
| activity alone | 0.763 |
| activity + density | 0.776 |
| activity + density + balance | 0.807 |
| cubic activity + log activity + density + balance | 0.967 |

r(activity, residual) = +0.874

| model for the SCORE | R² |
|---|---|
| activity + density terms | 0.760 |
| + residual | 0.760 (+0.000) |
| + residual orthogonalised to activity/density | 0.760 (+0.000) |

weighted score ~ raw score + activity/density terms: R² = 0.988

### C10 — held-out top-20 composition (classification by A4 criteria, score-blind)

| statistic | structured | chaotic | frozen/dead |
|---|---|---|---|
| raw, max over burn-in (as published) | 50% | 35% | 15% |
| raw, min over burn-in | 20% | 80% | 0% |
| weighted, max over burn-in | 50% | 20% | 30% |
| weighted, min over burn-in (proposed fix) | 35% | 35% | 30% |

The proposed fix is worse than the published statistic. Retracted.

### C9 — Wolfram-class agreement at both ring widths (burn-in 1000)

| statistic | width 64 (published) | width 63 |
|---|---|---|
| Spearman ρ(score, Wolfram class) | 0.395 | 0.411 |
| mean class 4 − mean class 3 | +11.76 | +12.37 |
| mean class 4 − mean class 2 | +17.40 | +18.61 |
| fraction class 4 in top 8 | 0.38 | 0.38 |

The paper's class-agreement claim is unaffected by the ring artifact.
