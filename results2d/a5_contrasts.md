# A5 hierarchical model: posterior contrasts

### Class-level contrasts (marginal over burn-in and config)

| contrast | posterior mean | 94% HDI | P(>0) |
|---|---|---|---|
| complex - chaotic | -0.45 | [-3.44, +2.92] | 0.371 |
| complex - coarsening | +0.03 | [-3.14, +3.24] | 0.508 |
| complex - frozen | +9.11 | [+6.25, +12.12] | 1.000 |

### Class contrasts per burn-in

| burn-in | contrast | posterior mean | 94% HDI | P(>0) |
|---|---|---|---|---|
| 0 | complex - chaotic | -1.38 | [-5.73, +2.85] | 0.266 |
| 0 | complex - coarsening | -1.93 | [-6.05, +2.53] | 0.191 |
| 0 | complex - frozen | +4.92 | [+0.87, +9.21] | 0.986 |
| 32 | complex - chaotic | -0.47 | [-4.55, +3.72] | 0.408 |
| 32 | complex - coarsening | -3.03 | [-7.52, +1.56] | 0.105 |
| 32 | complex - frozen | +10.24 | [+6.48, +13.99] | 1.000 |
| 128 | complex - chaotic | +0.97 | [-3.28, +4.98] | 0.672 |
| 128 | complex - coarsening | +1.51 | [-2.73, +5.74] | 0.755 |
| 128 | complex - frozen | +11.60 | [+7.66, +15.51] | 1.000 |
| 1000 | complex - chaotic | -0.93 | [-5.07, +3.16] | 0.330 |
| 1000 | complex - coarsening | +3.58 | [-0.75, +8.00] | 0.937 |
| 1000 | complex - frozen | +9.70 | [+6.09, +13.36] | 1.000 |

### Life vs the best rule of each other class, per burn-in

| burn-in | comparison | posterior mean | 94% HDI | P(>0) |
|---|---|---|---|---|
| 0 | Life - best chaotic | -3.94 | [-4.41, -3.44] | 0.000 |
| 0 | Life - best coarsening | -2.86 | [-3.36, -2.38] | 0.000 |
| 0 | Life - best frozen | +2.23 | [+1.91, +2.58] | 1.000 |
| 32 | Life - best chaotic | -1.74 | [-2.23, -1.25] | 0.000 |
| 32 | Life - best coarsening | -5.31 | [-5.82, -4.79] | 0.000 |
| 32 | Life - best frozen | +10.29 | [+9.94, +10.61] | 1.000 |
| 128 | Life - best chaotic | -0.45 | [-0.96, +0.03] | 0.044 |
| 128 | Life - best coarsening | +0.55 | [+0.04, +1.08] | 0.976 |
| 128 | Life - best frozen | +11.60 | [+11.28, +11.96] | 1.000 |
| 1000 | Life - best chaotic | -6.33 | [-6.83, -5.85] | 0.000 |
| 1000 | Life - best coarsening | +0.59 | [+0.07, +1.10] | 0.984 |
| 1000 | Life - best frozen | +5.72 | [+5.40, +6.07] | 1.000 |
