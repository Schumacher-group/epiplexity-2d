# Deviations and implementation choices

Every entry was logged before the stage it affects. Entries 1-4 were logged before Test bed T.

## 1. Estimator implementation (exp2d/shared_lag.py)

- **Features.** The penalised window block is the standardised features projected onto the retained
  eigenbasis of G (eigenvalues < 1e-12 max treated as zero), as in the last two rounds. m = retained
  dimension: 64 in 2D, windows - 1 in 1D.
- **1D precision.** 1D uses the permitted float64 reservoir forward pass, so rows sharing a window are
  bit-identical. Each horizon's rows [h, lags] are aggregated when bit-identical, in 1D and 2D alike.
  2D keeps the float32 forward pass.
- **Lag columns.** Lag l of horizon tau is y_(tau-l) when tau - l >= 0 (y_0 = current state); otherwise
  the column is 0. Lag columns are centred per horizon. Unavailable lags (zero columns) carry no
  curvature and add nothing to gamma or K.
- **Joint mode.** Full Newton on (theta, w, beta) with block elimination of the arrowhead Hessian, and
  backtracking line search on the joint penalised log-likelihood. Stopping: once the Newton decrement
  is <= 1e-10 max(1, |objective|), one more full step is taken, then the solver stops. It also stops on a
  step below 1e-13 relative. Maximum 200 steps; otherwise non-convergence is recorded. The relative test
  replaces last round's absolute 1e-22 test, which flagged converged separated fits
  (results/chain_rule/DEVIATIONS.md section 6).
- **MacKay.** Every group starts at alpha = 1, and theta_tau at logit(mean y_tau). One update of all
  groups per iteration, then a warm-started re-solve of the mode. Convergence: relative change < 1e-10 in
  every uncapped group, or 500 updates. A group reaching alpha >= 1e10 is capped permanently: its
  coefficients are fixed at 0 and removed from later solves. Floor 1e-8. Hits are recorded.
- **Separated horizon.** Training accuracy 1 at threshold 0.5 at the joint mode (as in the Bernoulli
  diagnostics, results/bayes_ridge/diagnostics D1).
- **Training log-loss** (T6): sum over horizons and samples of -log p(y) at the joint mode.

## 2. Comparison scores

- S_CR: saved values (results/chain_rule/) where they exist. Otherwise last round's code (chain_rule.py,
  unchanged) on the same features as S_SL, so in 1D on the float64 features. The required check (S_CR on
  float64 features vs saved, five rules, 1e-4 relative) uses rules 30, 54, 90, 110 and 184, draw 0.
- S_PH: saved previous-round values. S: published spectral code at n_fixed, float64
  (results/bayes_ridge S_nfixed), computed the same way for the held-out rules.
- In T3 the S_CR positive control at D = 4, 8, 16 is the sum of the first D horizons of the D = 32 fit.
  S_CR fits each horizon independently, so this is exact.

## 3. Test bed T cases

- T1: synthetic Gaussian features (n = 1500, m = 6), D = 6, L = 3, y_0 Bernoulli(0.4), targets drawn
  sequentially from the model with shared beta = (-1.5, 0.6, 0.3); seed 1.
- T2: rule 110 width 63 (float64 features) and Life 32x32, draws 0-2. (a) flips every target and y_0.
  (b) applies a random orthogonal matrix and x5 to the standardised features, before the eigenbasis
  projection.
- T3: y_0 drawn from each chain's stationary distribution, independent of the features. Draw-0 features
  as specified; 10 seeds. "No survival": pi_1 = 0.4 / 1.4. "Persistent": pi_1 = 0.5.
- T4: draws 0-2. Fully frozen uses rule 30 width 63 and Life 32x32, with y_tau = y_0 = current cell.
  Period 2 uses rule 110 width 63: y_0 = current cell, y_1 = the real rule-110 step, y_tau = y_(tau-2).
  Last round's period-2 case used a real y_2 instead, so S_CR is recomputed on these targets rather than
  reused.
- T5: y_0 also iid Bernoulli(p), so the whole series is independent of the features.
- T6: rule 110 width 63, draws 0-2.

## 4. Held-out sets and statistics (Step H)

- H-random: 150 rules drawn without replacement from the 611-rule scan minus the twelve reference rules
  (599 candidates), with `numpy.random.default_rng(20261002)`. They keep their scan data seeds (scan
  idx).
- H-empty: 30 rules drawn without replacement with `default_rng(20261003)` from {B nonempty subset of
  1-8, S = {}} (255 rules), minus Seeds (B2/S), Serviettes (B234/S) and any rule already in H-random, so
  that the two sets are disjoint. A rule present in the 611 scan keeps its scan idx as data seed;
  otherwise idx = 10000 + its position in H-empty.
- Seeds: data SEED + idx + 100000 x run; reservoir SEED + 1000 x run; subsample
  `subsample_seed("ca2d", run, 100 + idx, 32)`. This range does not collide with the reference rules'
  subsample seeds.
- Activity and density: recomputed with the scan's definition (64 boards from default_rng(17), burn-in
  128, 32 steps). For H-random rules they are checked against the scan CSV.
- H1: per rule, the mean over its 2 draws of log(S_SL / S_CR). Rule-draws with S_SL = 0 or S_CR = 0
  (dead lattices) are excluded and counted. Bayesian bootstrap: Dirichlet(1, ..., 1) weights over the
  rules of each set, weighted median, 10,000 replicates (seed 20261004). The statistic is
  median(H-empty) - median(H-random), with an equal-tailed 95 % interval.
- H2: rule-draws in either held-out set whose rule activity is < 0.001; S_SL compared with the T5 2D
  null 95th percentile at p = 0.5.
- Step R: 2D draws 0-4 at boards 32 and 64. Saved S, S_PH and S_CR are taken for the same draws.

## 5. Performance change before the first complete Test bed T run (results unchanged)

The first Test bed T run hit the tool's background time limit after 6 of 143 tasks, and no results were
used. Before rerunning, `fit` was changed to reuse the Newton pass already computed at the returned mode
for the Schur blocks, instead of recomputing it. The maths is identical: T1 reproduces 80.85547463109964
nats exactly, and Life 32x32 draw 0 gives S_SL 1783.230 bits before and after. This removes about a
third of the passes. The pipeline now runs detached (nohup) as T -> T report (exits on a T1 or T2
failure) -> H -> R, so the gate is enforced before Step H starts.

## 6. Step H runtime cut waived (user instruction, before Step H)

The user stated that runs longer than 8 hours are acceptable. The pilot projection is still recorded in
stepH_runtime.json, but the sets are not cut: all 150 H-random and 30 H-empty rules are run.

## 7. Vectorised 2D pass for Steps H and R (before Step H; results unchanged to rounding)

In 2D every horizon uses the same feature rows. The 32 per-horizon Fisher blocks H^T diag(r_tau) H are
therefore computed as one GEMM against the Khatri-Rao matrix of feature pairs (n x m(m+1)/2), with the
lag products as batched BLAS matmuls (`build_horizons(..., aggregate=False)`, `SharedDesign`). Rows are
not aggregated on this path; in 2D aggregation merged almost no rows (31,471 of 32,256 distinct for Life).
The maths is unchanged. Checks against the aggregated per-horizon path used in Test bed T:

| case | S_SL relative difference | MacKay updates |
|---|---|---|
| Life 32x32 draw 0, full fit | 1.8e-16 | 74 / 74 |
| Life 32x32 draw 0, 8 updates after the BLAS change | 1.8e-16 (beta 2.2e-16 abs) | 8 / 8 |
| iid null, 8 horizons | 1.3e-14 | 500 / 500 |
| Stains 32x32 draw 0 (frozen) | 1.5e-8 | 18 / 19 (stops one update later) |

About 2x faster on real 2D rules. Test bed T was run on the aggregated path; Steps H and R use the
vectorised path in 2D and the aggregated path in 1D (float64 features aggregate to <= 32 x 2^8 rows).

## 8. Bug fix during Step H: rules whose every horizon is constant (no H result had been read)

The first Step H run reached a rule with a dead lattice (B7/S: every target constant). The specification
drops constant-target horizons from the joint fit; with all 32 dropped, `fit` was left with an empty model
and raised an exception. The exception stopped progress reporting, and the run would have discarded all
results at the end. The run was killed after the 20-draw pilot. Only its runtime projection (6.9 h) had
been read; no score was looked at.

Fix: with no live horizon, `fit` returns S_SL = 0 with all horizons flagged degenerate. That is the
specification's own consequence, not a change to the estimator: an empty joint model has zero KL. The
Step H and Step R runners now also write each row to disk as it completes and record a per-task exception
as an error row. Step H was restarted from the beginning, pilot included, with the same seeds. Null
(B/S) in Step R would have hit the same exception.

## 9. Convergence check (after Step R; report only, nothing changed)

MacKay hit the 500-update limit in many joint fits. 6 non-converged Step R 1D fits and 3 non-converged
Step H fits, drawn at random (seed 1), were continued to 3,000 updates. S_SL changed by at most 6.6e-5
relative (0.006 bits). 8 of the 9 converged within 3,000 updates. The limit is reached because a few
near-zero window groups drift slowly towards the cap. Log: convergence_check.log.
