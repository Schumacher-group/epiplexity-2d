# A5 hierarchical model: posterior contrasts

### Class-level contrasts (marginal over burn-in and config)

| contrast | posterior mean | 94% HDI | P(>0) |
|---|---|---|---|
| complex - chaotic | +0.49 | [-2.82, +3.80] | 0.634 |
| complex - coarsening | -1.37 | [-4.48, +1.92] | 0.185 |
| complex - frozen | +7.72 | [+4.92, +10.51] | 1.000 |

### Class contrasts per burn-in

| burn-in | contrast | posterior mean | 94% HDI | P(>0) |
|---|---|---|---|---|
| 0 | complex - chaotic | -1.63 | [-5.64, +2.87] | 0.233 |
| 0 | complex - coarsening | -3.44 | [-7.55, +0.89] | 0.063 |
| 0 | complex - frozen | +2.63 | [-1.12, +6.41] | 0.912 |
| 32 | complex - chaotic | +0.35 | [-4.03, +4.49] | 0.560 |
| 32 | complex - coarsening | -4.44 | [-8.41, +0.18] | 0.029 |
| 32 | complex - frozen | +8.59 | [+4.88, +12.20] | 1.000 |
| 128 | complex - chaotic | +1.43 | [-2.82, +5.58] | 0.753 |
| 128 | complex - coarsening | -2.57 | [-6.85, +1.79] | 0.117 |
| 128 | complex - frozen | +9.65 | [+6.06, +13.54] | 1.000 |
| 1000 | complex - chaotic | +1.83 | [-2.50, +5.95] | 0.811 |
| 1000 | complex - coarsening | +4.97 | [+0.42, +9.57] | 0.976 |
| 1000 | complex - frozen | +10.00 | [+6.30, +13.72] | 1.000 |

### Life vs the best rule of each other class, per burn-in

| burn-in | comparison | posterior mean | 94% HDI | P(>0) |
|---|---|---|---|---|
| 0 | Life - best chaotic | -3.81 | [-4.19, -3.45] | 0.000 |
| 0 | Life - best coarsening | -3.80 | [-4.16, -3.42] | 0.000 |
| 0 | Life - best frozen | +0.34 | [+0.03, +0.65] | 0.977 |
| 32 | Life - best chaotic | -1.35 | [-1.74, -1.01] | 0.000 |
| 32 | Life - best coarsening | -6.32 | [-6.71, -5.96] | 0.000 |
| 32 | Life - best frozen | +8.68 | [+8.37, +8.98] | 1.000 |
| 128 | Life - best chaotic | +0.04 | [-0.31, +0.41] | 0.591 |
| 128 | Life - best coarsening | -6.98 | [-7.34, -6.60] | 0.000 |
| 128 | Life - best frozen | +10.08 | [+9.79, +10.39] | 1.000 |
| 1000 | Life - best chaotic | -2.68 | [-3.06, -2.32] | 0.000 |
| 1000 | Life - best coarsening | +3.28 | [+2.92, +3.66] | 1.000 |
| 1000 | Life - best frozen | +7.34 | [+7.03, +7.64] | 1.000 |
