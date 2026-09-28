# C8: is the residual an activity penalty in disguise?

200 held-out 2D rules at burn-in 128.

## Variance of the residual explained by activity and density

| model | R² |
|---|---|
| activity | 0.763 |
| activity + density | 0.776 |
| activity + density + balance | 0.807 |
| cubic activity + log activity + density + balance | 0.967 |

Pearson r(activity, residual) = +0.874.

## Does the residual add information about the score?

| model for the score | R² |
|---|---|
| activity + density terms | 0.760 |
| + residual | 0.760 |
| + residual orthogonalised to activity/density | 0.760 |

## Is the weighted score imitable by an activity penalty?

| weighted ~ score + activity/density terms | R² = 0.988 |
|---|---|
