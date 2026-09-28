# C10: held-out validation of the proposed fix

The statistic was chosen on twelve rules; this applies it unchanged to 200 rules that played no part in choosing it. Classification uses the pre-registered A4 criteria (activity and density only, never the score).

| group | top 20 (repaired) | bottom 20 (repaired) | top 20 (raw, as published) |
|---|---|---|---|
| complex | 5 | 0 | 7 |
| coarsening | 2 | 0 | 3 |
| chaotic | 7 | 0 | 7 |
| frozen | 5 | 5 | 3 |
| dead | 1 | 15 | 0 |

**Structured (complex or coarsening) in the top 20: 35% under the repaired statistic against 50% under the raw one. Chaotic in the top 20: 35% against 35%.**

| rule | group | activity | density | repaired statistic |
|---|---|---|---|---|
| `B378/S048` | frozen | 0.0026 | 0.036 | 14.68 |
| `B24568/S0578` | chaotic | 0.9903 | 0.496 | 14.59 |
| `B378/S057` | frozen | 0.0023 | 0.038 | 14.14 |
| `B3/S23` (Life) | complex | 0.0516 | 0.078 | 14.14 |
| `B36/S247` | dead | 0.0048 | 0.006 | 14.05 |
| `B38/S08` | frozen | 0.0022 | 0.031 | 13.62 |
| `B12356/S034678` | frozen | 0.0050 | 0.938 | 13.58 |
| `B36/S23` (HighLife) | complex | 0.0859 | 0.114 | 13.53 |
| `B34/S367` | coarsening | 0.0106 | 0.027 | 13.31 |
| `B234/S` (Serviettes) | chaotic | 0.7416 | 0.371 | 13.04 |
| `B28/S1246` | complex | 0.0605 | 0.427 | 12.95 |
| `B358/S023456` | coarsening | 0.0132 | 0.637 | 12.78 |
| `B18/S07` | chaotic | 0.4159 | 0.228 | 12.66 |
| `B1267/S28` | chaotic | 0.6557 | 0.370 | 12.46 |
| `B3/S04567` | frozen | 0.0018 | 0.022 | 12.45 |
| `B12/S067` | chaotic | 0.5798 | 0.326 | 12.37 |
| `B13456/S045` | chaotic | 0.6217 | 0.573 | 12.36 |
| `B128/S14567` | complex | 0.0552 | 0.609 | 12.31 |
| `B16/S07` | chaotic | 0.4380 | 0.241 | 12.29 |
| `B127/S23478` | complex | 0.0439 | 0.460 | 12.27 |
