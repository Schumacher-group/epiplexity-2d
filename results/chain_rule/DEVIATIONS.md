# Deviations and implementation choices

Logged before any Step C result was seen unless stated otherwise.

## 1. Definition of the baseline S_PH (before Step 0)

The brief calls the baseline "the per-horizon Bernoulli arm from the previous round (same code without
the w_y block)" and asks 0b to reproduce the saved S_PH to 1e-6. These two descriptions differ in one
respect. The previous round's arm scored KL and gamma from the plain Fisher block H^T R H, with the
intercept as a plug-in, floor 1e-6 and alpha > 1e14 as infinite. The frozen specification uses the
Schur complement of the intercept, floor 1e-8 and cap 1e10. The two differed by up to 12.9 % per draw
in the previous round.

Resolution: **S_PH** is the previous round's arm (reproduced to <= 1.5e-10 in 0b by the new engine with
`schur=False` and the old bounds). It is used for every S_PH comparison and for C3. **S_PH^S** is the
frozen specification with the lag block removed (Schur, 1e-8, 1e10). It is reported alongside where
computed, so that the effect of the lag block can be separated from the change of curvature.

## 2. Feature basis (implementation, before Step 0)

The penalised feature block is the standardised features projected onto the retained eigenbasis of
G = H^T H. Eigenvalues below 1e-12 max(g) are treated as float32 noise, as in the previous round. With
an isotropic prior this is a rotation of the retained subspace, plus removal of directions with zero
curvature. In 2D all 64 directions are retained. In 1D about 30 of 256 are retained (rank = distinct
windows - 1). m_h in the gamma update is the retained dimension. B4 tests the invariance through this
step, applying the rotation before the projection.

## 3. Row aggregation in 1D (implementation, before Step 0)

Rows are aggregated only when bit-identical. In 1D the float32 forward pass leaves about 1e-7 jitter
between sites that share a window, so reservoir-feature rows sharing a window are not merged, and 1D
fits run on up to n_fixed rows. The features are not snapped to per-window values, because that would
change the features. Indicator-basis fits (A3) aggregate fully.

## 4. Test bed B case construction (before Test bed B)

- "20 seeds per case" applies to synthetic randomness: B1 (iid targets) uses draw-0 features with 20
  target seeds. B6 (label flips) uses rule 110 draw-0 features and targets with 10 flip seeds.
- Deterministic cases have no seed to vary, so they use the 10 draws of the named feature set: B2(i)
  and B2(iii) use rule 110 at width 63. B2(ii) uses rule 30 at width 63 and Life at 32x32.
- B3 and B4 use rule 110 at width 63 (draws 0-2) and Life at 32x32 (draws 0-2), with real targets and
  3 flip or rotation seeds per draw.
- B5 applies each ECA rule's lookup, and 20 random 5-cell tables, to the rule-30 width-63 draw-0 input
  states (all 32 windows present). This gives every deterministic target the same features. D = 1, so
  S_CR equals S_PH^S here.
- B6 compares the eps = 0.5 mean with the B1 95th percentile for 1D features at p = 0.5. B1's 1D
  features come from rule 30 and B6's from rule 110, as the brief specifies.

## 5. Test bed A and ordering of Step C (before Test bed A)

- A2's "Laplace with MacKay, own hyperparameters" is the specification's single-group fit (flat intercept,
  Schur complement, one isotropic group) on window-indicator columns. That is the indicator-basis S_PH^S of
  A3, since centring is irrelevant under the Schur complement, so one computation serves both.
- A2 quadrature: piecewise Gauss-Legendre (24 nodes per piece). Breakpoints are geometric around each
  window's mode and around the likelihood transition (logit(k/n), or -+log n for a separated window),
  inside the mode +- (14/sqrt(alpha) + 40 s). Validated against 30-digit mpmath on 13 hard cases:
  agreement <= 3e-11 nats absolute except for KL ~ 1e-9 nats, where cancellation in E_q[log lik] - ln Z
  leaves <= 5e-9 nats absolute. A first version using adaptive Gauss-Hermite was off by up to 1e-2 on
  separated windows with diffuse priors, and was replaced before any Test bed A run.
- A2 hyperparameter bounds: alpha in [1e-8, 1e8] (as A1), |mu0| <= 1e4; hits are flagged.
- The Step C ECA computation (reservoir S_CR and S_PH^S) runs in the same worker as Test bed A, because it
  uses the same data and A3 needs it. The specification freeze therefore applies from Test bed A onwards.
  S_PH on reservoir features is the saved previous-round value (bernoulli.csv), reproduced in 0b.

## 6. Newton stopping test (observed after Step C; not changed)

The IRLS solver reports non-convergence when 100 Newton steps pass without meeting its stopping test.
That test is an absolute decrement threshold of 1e-22 when |objective| < 1. It was hit in 8,688 of
47,360 Step C horizon fits, almost all completely separated fits of frozen or periodic rules (LwoD, Maze,
Vote, ECA 51, 204, ...), where the objective is tiny. These are counted as "Newton non-convergence" in
SUMMARY.md section 7.

Check: in 4 hand-picked and 16 randomly sampled flagged horizons, the gradient at the flagged solves is
at most 1.6e-13 of its natural scale. Re-fitting with up to 2,000 Newton steps changes the KL by at most
6.2e-8 relative and leaves alpha unchanged. The flagged solves are therefore at the optimum to rounding
error, and no result is affected. Under the freeze rule the solver was not modified after Step C.
