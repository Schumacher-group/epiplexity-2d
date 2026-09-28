# Reservoir epiplexity in 2D: it does not recover the complexity hierarchy

**Rounds one and two combined.** Code: `exp2d/` on top of `learnable-novelty` (Zhang & Levin, arXiv:2607.18433). Hardware: Apple M1 Max, CPU, torch 2.10. Seeds: reservoir `SEED+1000·run`, data `SEED+rule_idx+100000·run`, `SEED=0`; every draw's seeds are in the CSVs.

---

## 1. The compute explanation for the paper's 2D omission does not exist

The authors' readout is **shared across lattice sites**. Reservoir features enter the ridge solve as `(B·sites × channels)` and targets as `(B·sites × τ)`, so

* `m` = channels, `D` = τ, `N` = B·sites;
* the readout is a **channels × τ** matrix — 64 × 32 here — and the SVD is over `min(channels, τ)` singular values;
* a larger board adds *rows* (samples), never readout dimensions.

The ridge solve therefore does not scale with the board at all. Going from a width-64 ring to a 64×64 torus multiplies the sample count by 64 and leaves the linear algebra untouched; the only cost is the CA rollout and the convolution forward pass. Everything in this report ran on a laptop CPU. **Whatever kept 2D out of the paper, it was not the cost of the estimator.**

Two consequences follow, and both were mis-specified in round one:

* Round one's τ = 8 capped the score at 8 spectral directions against the 1D case's 32. That was an unforced error — τ costs a rollout, not a dimension. Round two re-ran everything at τ ∈ {8, 16, 32}.
* The score is **not sample-count invariant**: it falls as N rises (Life at 32×32/64ch/τ=32/burn-in 128 scores 20.2 at N=128, 18.6 at N=256, 17.3 at N=512 — ridge finite-sample bias). Absolute bit values are comparable only at fixed N. The *ordering* was stable across all three, and everything reported here uses N = 512.

---

## 2. Headline: the estimator's 2D ranking tracks slow coherent relaxation, not computational class

At the primary configuration (32×32 torus, 64 channels, τ = 32, burn-in 128, 10 draws), the ranking is

| rank | rule | observed behaviour | score (bits) |
|---|---|---|---|
| 1 | **Diamoeba** B35678/S5678 | **coarsening** | **24.36 ± 2.24** |
| 2 | Day & Night B3678/S34678 | complex | 17.32 ± 1.83 |
| 3 | **Life** B3/S23 | complex | **16.93 ± 1.53** |
| 4 | **Serviettes** B234/S | **chaotic** | **16.69 ± 1.40** |
| 5 | HighLife B36/S23 | complex | 15.70 ± 1.53 |
| 6 | Coral B3/S45678 | coarsening | 15.35 ± 1.62 |
| 7 | Seeds B2/S | chaotic | 12.58 ± 1.50 |
| 8–11 | Maze, Vote, LwoD, Stains | frozen | 6.81 → 4.68 |
| 12 | Null B/S | dead | 0.00 ± 0.00 |

Life is **third**, beaten by a coarsening rule, and statistically tied with a chaotic one. At burn-in 1000 it is third again, behind Day & Night (23.27) and Serviettes (16.65). No pre-registered "transfer" criterion is met at any τ, any burn-in, or either prescribed configuration.

What the ranking *does* track is legible: **the top of the table is occupied by rules whose dynamics are slow, spatially coherent, and locally predictable** — a blob boundary eating its way across the lattice (Diamoeba), two-phase domains coarsening (Day & Night), coral fronts thickening. The bottom is occupied by rules that have stopped moving. Life's gliders sit in between, and so does full-blown chaos.

### Round one's "qualified transfer" verdict is withdrawn

It rested on one comparison (Life vs Seeds), at one burn-in, in a configuration chosen after seeing the sweep, with one sustained-chaotic rule and a τ that capped the estimator at rank 8. Every one of those props has now been removed:

* At τ = 32 the Life-vs-chaotic margin *widens* against Seeds (Δ2.6 → Δ4.4 bits from τ=8 to 32) but Serviettes — added in round two and by far the most violently chaotic rule in the set (activity 0.74 vs Seeds' 0.42) — sits level with Life at every τ.
* **The two prescribed settings still disagree at τ = 32.** 16×16/64ch puts Day & Night (24.18) and Serviettes (20.68) above Life (20.09); 32×32/16ch compresses everything into 3–10 bits with frozen rules above Life (Life 5.05, Vote 6.50, Diamoeba 10.22). Sixteen channels is simply too few, at any τ. The "narrow regime" conclusion **does not survive**.

---

## 3. Static texture is *not* the mechanism (A3) — the sharper claim is slow dynamics

The round-two brief proposed that the estimator "prices static spatial texture above Life's actual dynamics". **This is refuted, and the control is unambiguous.**

Scoring genuinely static ensembles — target = the state repeated τ = 32 times, the honest analogue of a frozen attractor — with the same observer and pipeline:

| ensemble | density | score (bits) |
|---|---|---|
| frozen Day & Night lifted from burn-in 1000 | 0.493 | 5.90 ± 0.49 |
| Life ash lifted from burn-in 1000 | 0.035 | 5.35 ± 0.93 |
| **the same ash, cells permuted (structure destroyed)** | 0.035 | **5.34 ± 0.76** |
| Ising at T = 1.5, 2.0, 2.269 (T_c), 2.5, 3.5 | ~0.50 | 6.08 → 6.90 |
| Gaussian random fields, correlation length 1 → 8 | 0.036 | 5.59 → 5.31 |
| Gaussian random fields, density-matched to Day & Night | 0.520 | 6.93 → 6.24 |
| *reference:* Life, live dynamics, burn-in 128 | — | *16.93* |
| *reference:* Day & Night, live dynamics, burn-in 1000 | — | *23.27* |

Every static ensemble lands in a narrow 5.3–6.9 band. Crossing the Ising critical point does nothing. Sweeping GRF correlation length over 8× does nothing. **Permuting Life's ash — destroying every spatial correlation while holding density fixed — changes the score by 0.01 bits.** Nothing static comes within 10 bits of Life.

This is exactly what the algebra predicts: with `y = x` repeated τ times, the readout's τ columns are identical, the matrix is rank 1, and the SVD log-volume sums a single singular value. A static ensemble cannot exceed the rank-1 ceiling however rich its texture. The frozen rules' constant scores (Vote 6.57, Maze 6.81, LwoD 6.28, Stains 4.68, identical at every burn-in ≥ 32) are that same identity floor, measured a second way.

So Day & Night's 23.27 at burn-in 1000 is **not** its texture. It is the 0.6%-of-cells-per-step of residual domain-wall motion, which is highly predictable from a 5×5 neighbourhood and generates τ genuinely distinct, individually learnable horizons. The correct statement of the counterexample is therefore stronger and more specific than the brief's:

> **In 2D the estimator prices slow, spatially coherent, locally predictable relaxation far above Life's sparse glider dynamics — while pricing the static end-states of that same relaxation at the floor.**

The quantity being maximised is not "how much structure is there" but "how many distinct, locally-learnable increments does the next τ steps contain". A coarsening front supplies τ of them. Ash supplies one. Gliders supply a few. This is a counterexample to the paper's central claim in the setting they chose not to publish, and it is not an artifact of texture, of τ, or of the observer's criticality (§5).

---

## 4. Behavioural ground truth (A4): folklore fails, and one hypothesis is refuted

All classification is from rendered rollouts and measured activity on the 32×32 torus in this exact protocol (`results2d/rollouts_density/`, 48 renders across 12 rules × 4 densities; criteria in `observed_groups2.py`). Groups: **chaotic** (activity ≥ 0.15), **complex** (0.02–0.15), **coarsening** (0.005–0.02), **frozen** (< 0.005), **dead** (density < 0.01), all read at burn-in 128.

* **Serviettes B234/S is a genuine second chaotic rule** — activity 0.74 at every density and burn-in, sustained board-filling turbulence. The chaotic arm is now real, and it is what breaks the Life-vs-chaos ordering.
* **Coral and Diamoeba are not chaotic here.** Both coalesce into blobs whose boundaries then move slowly; they are the *top scorers of the entire set*. Reclassified coarsening.
* **The low-density hypothesis is refuted.** Life-without-Death and Maze do **not** re-enter the chaotic group at p ∈ {0.05, 0.1}. LwoD does show its documented growth at p = 0.05 — but only in the burn-in-0 row: the growth fills a 32×32 torus and jams within ~30 steps, and activity is 0.000 from burn-in 32 on at *every* density tested. Their documented behaviour needs a board far larger than this protocol uses.
* Life itself dies outright at p = 0.05 (density 0.01 by burn-in 128), and the frozen/coarsening split had to be introduced because round one's single "ordered" class was hiding a fourfold score difference between a frozen maze (≈5 bits) and a creeping blob (≈24 bits).

The **frozen/coarsening distinction is the finding of §2 restated in behavioural terms**, and it is visible in the renders long before it is visible in the scores.

---

## 5. The criticality confound does not exist (A2)

χ measured by finite differences on **each rule's own burned-in states**, at every burn-in, in the primary 64-channel configuration:

* χ ranges over **1.036 – 1.069** across all 48 (rule, burn-in) cells — mean 1.046, sd 0.009. The PreActNorm holds the reservoir at the edge of chaos regardless of input distribution.
* **Pearson r(χ, score) = −0.14** — no meaningful correlation. Different rules are *not* being scored by observers at different effective criticality.
* Round one's alarming χ = 0.72 was the **16-channel** reservoir on real states; channel-axis normalisation is simply noisy with 16 channels. That is one more reason the 32×32/16ch setting is uninformative, and not a property of the estimator.

Renormalising the gain per input distribution to hold χ = 1 exactly (bisection on the PreActNorm gain) raises all scores by ~3 bits but **preserves the ranking**: Spearman ρ = 0.972 at burn-in 128, with Diamoeba still first (25.2 → 27.4) and Serviettes moving *above* Life (21.6 vs 21.0). The conclusion is unchanged in both directions.

One incidental observation worth recording: the score moves substantially (13.7 → 17.8 for Life at burn-in 0) under gain changes that barely move χ. χ is a first-order perturbation statistic; the score depends on the whole feature map, including where the ELU sits. **Holding χ = 1 does not pin the score.**

---

## 6. Burn-in remains a first-class axis, and the classes move in opposite directions

* **Frozen rules**: high at burn-in 0 (their coarsening transient is highly learnable), then collapse to the identity floor and stay *exactly* constant from burn-in 32 on.
* **Life / HighLife**: rise to a maximum at burn-in 128, then fall as the soup settles to ash (Life 16.93 → 14.44 at 32×32; 20.09 → 11.47 at 16×16). The scoring window is 32–128.
* **Chaotic rules**: flat at every burn-in — already on their attractor.
* **Day & Night**: rises monotonically to its maximum at burn-in 1000, where it is nearly frozen. **Coral and Diamoeba peak at burn-in 32–128 and then decay**, tracking their coarsening front as it runs out of lattice.

---

## 7. Finite-size law (A6): round one's reading was half right

Board size ∈ {16, 24, 32, 48, 64} at fixed observer (5×5 patch, 64 channels, τ = 32, burn-in 128); patch-to-board area fraction 9.8% → 0.6%.

* **Chaotic scores decay monotonically toward an asymptote**, as predicted: Seeds 19.14 → 10.17 (Δ −8.97), Serviettes 20.68 → 14.89 (Δ −5.79).
* **But complex scores do not hold flat** — they decay too: Life 20.09 → 16.20, HighLife 19.48 → 14.67, Day & Night 24.18 → 15.10. The prediction is therefore **not confirmed**; only the frozen rules are genuinely size-independent (Δ ≈ +0.5, sitting on the identity floor, which rises very slightly with N).
* Life-vs-Seeds separation *does* improve with board size (Δ0.95 at L=16 → Δ6.03 at L=64), which is the grain of truth in round one's two-point reading.
* At the most asymptotic board tested (L = 64) the ordering is still wrong: **Diamoeba 20.87 > Life 16.20** > Coral 15.13 ≈ Day & Night 15.10 ≈ Serviettes 14.89 ≈ HighLife 14.67 > Seeds 10.17 > frozen 5–7. Growing the board does not rescue the hierarchy.
* Diamoeba is non-monotone (11.13 at L=16, 26.12 at L=24, then decaying), with a large draw-to-draw spread at small L — its ensemble is bimodal there (some boards die, some fill). That heterogeneity is a genuine confound, and §7b rules it out.

### 7b. The top score is not an artifact of ensemble heterogeneity

A mixture of two outcomes (dead boards and full boards) gives the readout across-sample variance to explain, which could inflate Diamoeba's score for reasons unrelated to its dynamics. Restricting to a homogeneous, genuinely-alive sub-ensemble (density ∈ [0.05, 0.95]) tests this. **Every subset is scored at a matched sample count of N = 128**, since the score falls with N — comparing a 158-sample subset against a 512-sample ensemble would confound the control with that bias. Five draws, burn-in 128, 32×32/64ch/τ=32:

| rule | full ensemble | alive only | dead/saturated only |
|---|---|---|---|
| Diamoeba (coarsening) | 28.27 ± 2.15 | **26.11 ± 1.61** | 21.94 ± 1.93 |
| Day & Night (complex) | 22.34 ± 0.99 | 21.78 ± 0.86 | — |
| Serviettes (chaotic) | 21.45 ± 0.39 | 21.48 ± 0.90 | — |
| **Life (complex)** | 20.07 ± 1.15 | **19.66 ± 1.10** | — |

Heterogeneity does contribute about 2 bits to Diamoeba's raw score — but the homogeneous alive-only sub-ensemble still beats Life by **6.5 bits with non-overlapping error bars**, and the matched-N ordering is Diamoeba 26.1 > Day & Night 21.8 ≈ Serviettes 21.5 > **Life 19.7**, with Life *fourth*. The headline stands after the confound is removed.

---

## 8. Statistical footing (A5)

### 8a. The verdict is a rule-level comparison, and it needs no model

At 100 draws per cell, 32×32/64ch, τ = 32, burn-in 128:

| rule | observed behaviour | score (bits, 100 draws) |
|---|---|---|
| **Diamoeba** B35678/S5678 | coarsening | **23.99 ± 1.69** |
| Day & Night B3678/S34678 | complex | 17.26 ± 1.56 |
| **Life** B3/S23 | complex | **16.99 ± 1.42** |
| Serviettes B234/S | chaotic | 16.94 ± 1.40 |
| Seeds B2/S | chaotic | 12.77 ± 1.27 |
| Maze / Vote / LwoD / Stains | frozen | 6.90 → 4.57 |

The standard error of each cell mean over 100 draws is ≈ 0.14 bits. **Diamoeba beats Life by 7.00 bits, a gap of roughly fifty standard errors**, and Serviettes is level with Life to within 0.05 bits. That is the finding, and it is a direct measurement — no pooling, no model, no priors. A coarsening rule outscores Life overwhelmingly, and a violently chaotic rule matches it exactly.

The same comparison from the hierarchical fit agrees: Life − best coarsening = **−6.98** [−7.34, −6.60] at burn-in 128, and Life − best chaotic = **+0.04** [−0.31, +0.41]. Across burn-ins:

| burn-in | Life − best chaotic | Life − best coarsening | Life − best frozen |
|---|---|---|---|
| 0 | −3.81 [−4.19, −3.45] | −3.80 [−4.16, −3.42] | +0.34 [+0.03, +0.65] |
| 32 | −1.35 [−1.74, −1.01] | −6.32 [−6.71, −5.96] | +8.68 [+8.37, +8.98] |
| **128** | **+0.04** [−0.31, +0.41] | **−6.98** [−7.34, −6.60] | +10.08 [+9.79, +10.39] |
| 1000 | −2.68 [−3.06, −2.32] | +3.28 [+2.92, +3.66] | +7.34 [+7.03, +7.64] |

Life never credibly beats the best chaotic rule at any burn-in; at its own optimum it is a dead heat. It is credibly *below* the best coarsening rule at burn-ins 0, 32 and 128, recovering at 1000 only because Diamoeba has by then exhausted its lattice. The one comparison Life wins everywhere is against a frozen board.

### 8b. The class-level contrasts, and why they are not the evidence

The same model reports class-level contrasts (primary configuration, marginal over burn-in):

| contrast | posterior mean | 94% HDI | P(>0) |
|---|---|---|---|
| complex − chaotic | +0.49 | [−2.82, +3.80] | 0.634 |
| complex − coarsening | −1.37 | [−4.48, +1.92] | 0.185 |
| complex − frozen | +7.72 | [+4.92, +10.51] | 1.000 |

**These intervals should not be read as the study being underpowered.** Their width (±3.3 bits) is almost entirely *between-rule variance within a class of two or three members*, not measurement noise — the per-cell standard error is ≈0.14 bits, more than twenty times smaller. More draws would not narrow them by any visible amount; only more rules per class would. They are a statement about how heterogeneous a three-rule behavioural class is, not about how precisely each rule was measured.

They are reported because the brief asked for them and because the one wide-but-decisive contrast is informative: complex − frozen at +7.72 bits with P > 0 = 1.000 survives even that between-rule spread. The honest summary is that the estimator reliably separates **moving from not-moving**, and that its failure to separate complex from chaotic or from coarsening is established rule-by-rule in §8a rather than by these intervals.

### Model details

9,600 individual draws (100 per rule × burn-in × configuration, τ = 32, N = 512), fitted with a hierarchical model: scores partially pooled over draws, rule effects nested in behavioural-class effects, burn-in entering at both class and rule level, configuration as a predictor. NumPyro/NUTS, 4 chains × 2000 samples; max R̂ = 1.02, min ESS = 247.

Two model notes, both of which changed the answer and are worth recording:

* A **rule × burn-in interaction is required**. Without it the class-level burn-in profile averages Coral (peaks at 32) against Diamoeba (peaks at 128, crashes by 1000), and the fitted "best coarsening rule" does not match the observed data.
* The **additive-configuration assumption fails**. Diamoeba scores 23.99 at 32×32 and 11.13 at 16×16 — it collapses on small boards — so a single additive config offset averages a real qualitative difference away. Contrasts above are therefore fitted on the primary configuration (32×32/64ch); the pooled-configuration fit is in `a5_contrasts.md` and agrees on every class-level conclusion.

## 9. What stands from round one

Unchanged and re-confirmed: the **Step 0 1D regression** (rule 110 first over the 88 ECAs, 63.02 bits, runner-up rule 25 at 42.87); the **Appendix A.3 criticality validation** (normalised 2D reservoir χ ≈ 1.05 vs plain stack χ ≈ 0.54); the **reassignment of LwoD and Maze from rollouts**; and the **burn-in sweep as a first-class axis**. The estimator is correctly implemented and behaves exactly as advertised in 1D. The failure reported here is a failure of the 2D transfer, not of the reproduction.

## 10. Is this about 2D at all? (B1–B8)

The mechanism proposed in §3 — that the score tracks the amplitude of locally predictable change — is a property of a per-site readout predicting a τ-step future through a fixed local reservoir, and that architecture is identical in 1D. If activity and density explained most of the score variance, the critique would stop being about a failed 2D transfer and become a statement about what the estimator measures anywhere. **They do not, in either dimension, and the matched-activity test refutes the strong form of the mechanism.**

### 10a. Variance explained — and why the cross-dimension comparison is not usable

Functional form had to be controlled first: the 1D relationship is an inverted U in activity, the 2D one is roughly log-linear, so quoting a linear fit for one and a quadratic for the other compares different models. Every specification below is fitted to **both** datasets — 88 ECA rules at the paper's settings, 611 sampled 2D Life-like rules at the primary 2D configuration:

| specification | 1D R² | 2D R² | rule 110 residual |
|---|---|---|---|
| activity + density (linear) | 0.252 | 0.412 | +44.70 |
| + balance | 0.252 | 0.489 | +44.68 |
| + activity² (the inverted U) | 0.522 | 0.503 | +35.58 |
| + activity³ | **0.535** | 0.520 | **+36.73** |
| log activity + density + balance | 0.333 | 0.679 | +42.94 |
| cubic activity + log activity + density + balance | 0.537 | 0.762 | +36.27 |

**The cross-dimension R² comparison is reported here but is not used as evidence, because the two populations are not comparable.** The 88 ECA rules are the *complete* locally-unique set; the 611 are a *sample* of Life-like space, and that space is composed of a spike of near-dead rules at activity ~10⁻⁴ and a dense blob of chaotic ones near activity 1 (visible in `fig_b_mechanism.png`). Both clusters are trivially predicted by activity, so they inflate 2D R² mechanically. The 0.537-against-0.762 gap is most likely telling us about rule-space composition rather than about dimension, and no claim below rests on it.

What *is* composition-robust is residual **rank**, and that is what §10b and §10e use.

### 10b. Rule 110 is the largest positive residual against the best 1D model

Quoted against the best-fitting 1D specification (cubic activity, adj R² = 0.499), not the weak linear one:

| rank | rule | score | predicted | residual |
|---|---|---|---|---|
| **1** | **110** | **63.02** | **26.29** | **+36.73** |
| 2 | 25 | 42.87 | 19.72 | +23.15 |
| 3 | 73 | 37.37 | 17.60 | +19.77 |
| 4 | 22 | 35.54 | 17.05 | +18.49 |
| 5 | 54 | 36.63 | 20.34 | +16.29 |
| 6 | 9 | 34.77 | 19.06 | +15.71 |
| 7 | 41 | 33.64 | 17.95 | +15.69 |

The residual falls from +44.68 to **+36.73** once the model is allowed the inverted U, and rule 110 is **still rank 1 of 88**. It still scores 2.4× what activity and density predict. The conclusion is unchanged: rule 110's top position is not a coincidence of where it sits in activity space, it is the largest departure from that trend in the entire set.

### 10c. The matched-activity test refutes the strong mechanism

For each reference rule, its nearest neighbour in (activity, density) space among the 611 scanned rules, re-scored at 10 draws:

| rule | activity | density | score |
|---|---|---|---|
| **Diamoeba** B35678/S5678 | 0.0163 | 0.670 | **24.48 ± 1.95** |
| its nearest neighbour B348/S34567 | 0.0170 | 0.695 | **10.71 ± 1.00** |
| **Life** B3/S23 | 0.0529 | 0.075 | 17.08 ± 1.91 |
| its nearest neighbour B458/S25678 | 0.0107 | 0.072 | 15.22 ± 1.58 |
| **Serviettes** B234/S | 0.7426 | 0.371 | 16.68 ± 1.72 |
| its nearest neighbour B1247/S8 | 0.7397 | 0.370 | 14.63 ± 1.27 |
| **Day & Night** B3678/S34678 | 0.0698 | 0.487 | 17.39 ± 2.06 |
| its nearest neighbour B1/S3456 | 0.0444 | 0.476 | 12.74 ± 0.86 |

Two contrasts decide it:

* **Same activity and density, 13.8 bits apart.** Diamoeba and B348/S34567 agree on activity to within 4% and on density to within 0.025, and score 24.48 against 10.71 — roughly seven pooled standard deviations. Activity and density cannot be what the score is reading.
* **Activity 14× apart, same score.** Life (activity 0.053) and Serviettes (0.743) differ by more than an order of magnitude in activity and by 0.30 in density, yet score 17.08 and 16.68 — indistinguishable.

Across the whole scan, matched pairs have a median score gap of 0.87 bits against a typical per-rule sd of 0.98 — *most* matched pairs do score alike, which is why R² is as high as it is. The tail does not, and the tail is where the interesting rules live.

**A circularity to state plainly:** all four reference rules scoring above their nearest neighbour (by +1.9, +13.8, +2.1, +4.7) is weaker evidence than it reads, because those four were selected partly for being notable, and notability correlates with scoring highly. That collective statement should not be leaned on. **Diamoeba's +13.8 survives the objection on its own** — it is a single pre-identified pair matched on both statistics, at seven standard deviations — and §10e shows Diamoeba is the largest residual in the 611-rule sample under every specification tried, which is not a selected comparison.

### 10d. Heterogeneity control, and what it could not establish

B4's matched pair used Diamoeba's *batch-mean* statistics, but its ensemble at burn-in 128 is bimodal, so a mean density of 0.670 describes no actual board. Restricting every rule to surviving boards (density in [0.05, 0.95]) moves Diamoeba a long way — to activity 0.0464, density 0.276 — and it still scores **25.24 ± 1.48** at matched N = 128, essentially its full-ensemble value. **Diamoeba's score is not a heterogeneity artifact** (agreeing with §7b).

But **no rule in the 611-rule sample matches Diamoeba's controlled statistics on both axes at once**; density is the binding constraint. The nearest approaches:

| rule | activity | density | score |
|---|---|---|---|
| **Diamoeba, alive only** | **0.0464** | **0.276** | **25.24 ± 1.48** |
| B18/S13467 (activity matched to 4 dp) | 0.0463 | 0.389 | 14.22 |
| B28/S1246 | 0.0670 | 0.433 | 21.44 |
| B1/S3456 | 0.0449 | 0.473 | 13.54 |
| Life, alive only | 0.0697 | 0.092 | 20.39 |

B18/S13467 matches Diamoeba's activity to four decimal places and scores **11.0 bits lower**, at a higher density; density alone does not rescue the account either (B28/S1246 at density 0.433 scores 21.44 while B1/S3456 at 0.473 scores 13.54). The ideal specimen — matched on both controlled statistics *and* homogeneous — was not found in a 611-rule random sample. A targeted search over the full 262,144-rule space would settle it, but at seven pooled standard deviations the effect is already strong, and that search is lower value than the burn-in work in §10f.

### 10e. What survives of the unifying claim

The attractive version — "the estimator adds something above activity, and adds it precisely to rules with spatial structure, so the 1D success and the 2D failure are one phenomenon" — is **weaker than it first appears** and should be stated at reduced strength.

Two parts are robust, holding under every specification tried:

* **Diamoeba is the largest positive residual of all 611 2D rules, under every specification** (rank 1 of 611 in all six). It beats its own activity/density prediction by more than any other sampled rule.
* **Pure chaos gets no residual bonus.** Seeds's residual is +0.32, rank 218 of 611 under the cubic model, and it ranks 147–403 across specifications, going slightly negative under log-activity models. Chaos is fully explained by how much is changing.
* In 1D the leaderboard is likewise made of positive residuals: rules 110, 25, 73, 22, 54, 9, 41 carry +15.7 to +36.7, with 110 rank 1 of 88.

But the general claim "structure earns positive residual" **does not survive**, and the failure is specific: **Serviettes — violently chaotic, activity 0.74 — sits at rank 44 of 611 with a residual of +4.40, and under the best-fitting full specification it *matches* Life (+3.50 against +3.00)**. Life's residual rank also moves from 7–8 under polynomial specifications to 35 under the full one. So the estimator's above-activity component does not cleanly track structure; it is large for coarsening, small for the one pure-chaos rule, and ambiguous for everything in between.

The defensible statement is therefore narrower than the one that would have made the neater story: **the estimator measures something above activity in both dimensions, that something is maximised by coarsening in 2D, and it does not reliably distinguish structured dynamics from stationary chaos.** The 1D success and the 2D failure are still plausibly the same mechanism, but the residual analysis does not establish it.

### 10f. The protocol explanation, tested and refuted (B6/B9)

"ECA space has no coarsening class" was an assumption. A likelier explanation was sitting in the tables: Diamoeba scores 23.99 at burn-in 128 and 9.19 at 1000 because by 1000 it has *finished*, and a width-64 ring at burn-in 1000 has certainly finished. The paper's 1D protocol might simply run past the transient that causes the problem.

Tested directly: all 88 ECA rules at burn-in 0, 32 and 128 at the paper's exact settings (burn-in 1000 is the Step-0 run, verified identical to 5×10⁻⁷).

**Rule 110's profile is not flat — it rises.** 50.49 (b32) → 56.37 (b128) → **63.02 (b1000)**, gaining 12.5 bits with burn-in. That is the *opposite* of the coarsening signature: rule 110 gets better the longer you let it settle, because its gliders are its attractor rather than a transient on the way to one.

**Nothing overtakes rule 110 at its own optimum.** Scanning every rule at its own best burn-in, 110 peaks at 63.02 and the runner-up (rule 25, peaking at burn-in 32) reaches 49.10 — a 14-bit gap. Under the burn-in-robust minimum statistic of §10g, 110 is *still* first (50.49 against 42.87 for rule 25).

**The joint distribution of peak and collapse, with matched populations.** The claim that 1D and 2D differ in *shape* was originally carried by 88 complete ECA rules against 12 hand-picked 2D ones. Rerunning the burn-in sweep across 200 sampled Life-like rules (C2) puts both sides on the same footing, with burn-ins {32, 128, 1000} in both dimensions:

| | 1D (88 ECA rules, complete set) | 2D (200 Life-like rules, sample) |
|---|---|---|
| median peak | 6.63 | 12.31 |
| median collapse | 0.00 | 0.00 |
| **top decile by peak, collapsing >25% of peak** | **22%** | **50%** |

The difference is real but **not absolute**, and the earlier phrasing ("1D high scorers never collapse") overstated it: roughly a fifth of top-decile ECA rules do collapse substantially, against half of top-decile 2D rules. The statistic is stable — 22% against 50% whether or not burn-in 0 is included, and 22% at both ring widths (below). See `fig_c6_joint.png`.

### 10f-bis. A power-of-two ring artifact — in the paper's own published ranking

Rule 60 hitting *exactly* 0.00 was suspicious, and the suspicion was correct. **The mechanism is nilpotency of additive rules on power-of-two rings.** Rules 60 and 90 are *additive*: their update is a linear (XOR) function of the neighbourhood, so evolution is multiplication by a circulant matrix over GF(2). On a ring of length 2^k that matrix is nilpotent — (1+x)^(2^k) = 1 + x^(2^k) = 0 in GF(2)[x]/(x^L − 1) when L = 2^k — so *every* initial configuration reaches the all-zero state within L steps and stays there. The paper's width is 64 = 2^6, and its burn-in is 1000 ≫ 64, so these rules are scored on an ensemble of empty lattices. Re-running the whole sweep at **width 63** separates the artifact from the dynamics:

| rule | published (width 64, burn-in 1000) | width 63 | Δ |
|---|---|---|---|
| **60** | **0.00** | **23.19** | +23.19 |
| **90** | **0.00** | **24.57** | +24.57 |
| 150 | 26.99 | 26.41 | −0.58 |
| 170 | 19.46 | 19.39 | −0.07 |
| 204 | 2.98 | 2.98 | −0.00 |

**Rules 60 and 90 score exactly zero in the paper's protocol — joint last of 88, tied with the rules that die — purely because 64 is a power of two.** At width 63 they score 23.19 and 24.57, ranking 16th and 15th of 88. Rule 90 is the Sierpinski-triangle rule, a canonical Wolfram class III system; placing it at the very bottom of the ranking is an artifact of the ring size, not a statement about its dynamics.

**The paper's headline claim survives the artifact.** The agreement with Wolfram class, not rule 110's position, is what the ranking is *for*, so it has to be recomputed at width 63 before the artifact can be called harmless. Using the authors' own `WOLFRAM_CLASS` table (`src/plot/eca.py`), which classifies 20 of the 88 rules:

| statistic | width 64 (published) | width 63 |
|---|---|---|
| Spearman ρ(score, Wolfram class) | 0.395 | **0.411** |
| mean score, class 2 (n=11) | 22.31 | 21.76 |
| mean score, class 3 (n=5) | 27.95 | 27.99 |
| mean score, class 4 (n=4) | 39.71 | 40.37 |
| mean class 4 − mean class 3 | +11.76 | **+12.37** |
| mean class 4 − mean class 2 | +17.40 | **+18.61** |
| fraction class 4 in top 8 | 0.38 | 0.38 |

The class ordering is monotone (2 < 3 < 4) at both widths and every separation is *slightly wider* at 63. Two reasons the artifact leaves the headline untouched: rules 60 and 90 are not in the authors' classified subset at all, and the top of the ranking is unaffected (rule 110 first at both widths). With four class-4 rules these statistics are noisy — the top-4 purity moves 0.50 → 0.25 on a single swap — so only the aggregate ordering should be read.

So the finding is a defect in the published *ranking*, affecting two rules at the bottom, not a threat to the claim the ranking supports. That is worth reporting on the authors' behalf rather than against them.

Two consequences:

* **The claim "in 1D, collapsers are rules that die" was partly a statement about the ring.** Rule 60's 28.29-bit collapse — the largest in the 1D set, and prominently cited in the earlier draft — is entirely an artifact: at width 63 rule 60 is *flat* (23.12 → 23.58 → 23.19, collapse 0.39). The genuine 1D collapsers that survive the width change are rules 37, 62, 172, 41 and 35.
* **The aggregate conclusions are unaffected.** The top-decile collapse rate is 22% at both widths; the set of rules collapsing by more than 5 bits is nearly the same ({25,35,37,41,60,62,172} at width 64, {9,35,37,41,62,172} at width 63); and rule 110 remains first at width 63 with a *larger* score (67.92, runner-up rule 25 at 53.83).

So the protocol explanation for the 2D failure is still refuted, and the rule-space dependence still stands — but the paper's Figure 2 contains two rules misplaced at exactly zero by an inherited ring-size choice, which is worth reporting on its own account.

### 10g. A burn-in-robust statistic repairs the coarsening half — *retracted, see §11c*

> **Retraction.** The statistic below fixes coarsening on the twelve reference rules, but held-out validation (§11c) shows it does so by promoting chaos: on 200 rules it puts **80% chaotic** in its top 20, because chaos is burn-in-stable by construction and a minimum systematically favours whatever does not move with burn-in. It is not a repair. The diagnostic value of the burn-in *spread* survives; the ranking claim does not.

Every score above is quoted at each rule's own optimum over burn-in, which flatters exactly those rules whose high score is a caught transient. Taking the **minimum over the burn-in sweep** instead — score well everywhere, or not at all — is the natural robust summary. From the 100-draw collection (32×32/64ch, τ = 32; per-cell SE ≈ 0.14 bits):

| rank | rule | observed | max over burn-in | **min over burn-in** | spread |
|---|---|---|---|---|---|
| 1 | **Serviettes** B234/S | chaotic | 17.13 (b0) | **16.92** (b1000) | **0.21** |
| 2 | **Life** B3/S23 | complex | 16.99 (b128) | **13.31** (b0) | 3.68 |
| 3 | HighLife B36/S23 | complex | 15.81 (b128) | 12.97 (b0) | 2.83 |
| 4 | Seeds B2/S | chaotic | 12.77 (b128) | 12.68 (b0) | **0.09** |
| 5 | Day & Night B3678/S34678 | complex | 23.03 (b1000) | 12.24 (b0) | 10.79 |
| 6 | Coral B3/S45678 | coarsening | 19.83 (b32) | 10.96 (b1000) | 8.87 |
| 7 | **Diamoeba** B35678/S5678 | coarsening | 23.99 (b128) | **9.19** (b1000) | **14.79** |
| 8–11 | Maze, Vote, LwoD, Stains | frozen | 11.14 → 9.78 | 6.90 → 4.57 | 3.2–6.4 |
| 12 | Null B/S | dead | 0.00 | 0.00 | 0.00 |

**Both coarsening rules fall below Life, and Day & Night's long-horizon inflation disappears entirely.** Diamoeba drops 14.79 bits from its peak; Life drops 3.68. The burn-in spread is itself the diagnostic: a rule whose score depends heavily on where you stop reading is one whose score is a transient.

But the fix is exactly half a fix. **Serviettes has a spread of 0.21 bits and Seeds 0.09** — they are genuinely stationary, so the robust statistic does not touch them, and Serviettes stays on top by 3.61 bits over Life. Life also clears Seeds by only 0.64.

**On the burn-in set.** The 2D minimum above is taken over {0, 32, 128, 1000}, and burn-in 0 is exactly where Life's minimum falls. The 1D sweep now covers burn-in 0 as well, so the statistic is defined identically in both dimensions. But the choice is not innocent: burn-in 0 is a random soup rather than a state of the system, and including it changes what "collapse" measures — 1D median collapse is 0.00 over {32, 128, 1000} and 9.76 once burn-in 0 is admitted, simply because many rules peak on the soup itself. Wherever a burn-in set has to be chosen below, both variants are reported.

This is worth stating as a result in its own right: **the coarsening half of the misalignment is cheaply repairable — take the minimum over burn-in rather than the maximum — and the chaotic half is not.** A critique that identifies which half of the problem is fixable is a more useful contribution than one that only diagnoses. It also suggests the shape of any fix: the estimator needs a term that discounts predictable relaxation toward an attractor, and separately one that distinguishes structured dynamics from stationary chaos. The first is nearly free; the second is the hard one.

---

## 11. Toward a repaired objective (C1, C4, C5)

The diagnosis leaves two failure modes. §10g showed the coarsening one is cheaply repairable; this section looks for the second term and finds it — but not where it was expected.

### 11a. The horizon-slope candidate fails: chaos does not saturate, it climbs fastest

The natural candidate was horizon dependence: Serviettes should be unpredictable beyond a short Lyapunov horizon and so saturate as τ grows, while Life's gliders stay predictable arbitrarily far out and keep climbing. Tested at **256 channels** so the rank ceiling `min(channels, τ)` never binds, τ ∈ {8, 16, 32, 64, 128}, burn-in 128, 10 draws:

| rule | observed | τ=8 | τ=32 | τ=128 | dS/dlog₂τ | S(128)/S(64) |
|---|---|---|---|---|---|---|
| Diamoeba | coarsening | 26.3 | 76.3 | 172.5 | **37.09** | 1.401 |
| Day & Night | complex | 24.0 | 71.0 | 158.9 | 34.11 | 1.409 |
| **Seeds** | **chaotic** | 23.6 | 62.5 | 152.1 | **31.94** | **1.515** |
| **Serviettes** | **chaotic** | 27.9 | 65.8 | 155.4 | **31.61** | **1.511** |
| HighLife | complex | 26.0 | 67.2 | 140.6 | 28.81 | 1.390 |
| **Life** | **complex** | 27.5 | 66.4 | 135.4 | **27.08** | **1.383** |
| Coral | coarsening | 20.1 | 47.4 | 79.6 | 15.22 | 1.232 |
| frozen rules | frozen | 3.6–6.0 | 5.4–7.8 | 7.3–10.0 | 0.50–1.00 | 1.08–1.15 |

**The hypothesis is refuted, and backwards.** The two chaotic rules have the *highest* growth ratio of any rule tested (1.515 and 1.511 against Life's 1.383), and their slope exceeds Life's. Nothing saturates except the frozen rules.

The reason is structural, and it is the clearest statement yet of what the estimator actually charges for. The spectral log-volume prices the **readout's weights**, not its accuracy. Each additional horizon of a chaotic system is a fresh, nearly-independent direction that the readout must spend weight on; a glider's horizons are *correlated with each other*, because a glider at t+k is a shifted copy of the glider at t, so they fill fewer independent directions. **Chaos generates more independent readout directions per horizon than structured dynamics does — extending the horizon makes the problem worse, not better.**

This is a genuine negative result and worth reporting as one: the estimator's failure to distinguish structured dynamics from stationary chaos is *not* a horizon effect, so no choice of τ repairs it.

### 11b. The residual looked like the second term — and is an activity penalty in disguise

The same reasoning points at a candidate fix. If the pathology is charging for weights while ignoring prediction, the missing quantity is the **variance actually explained**, which the estimator already computes and discards: `RCEpiplexityOutput` returns a `residual` alongside the epiplexity, and every experiment above — including the authors' — throws it away.

On the twelve reference rules it looks decisive. Mean squared readout residual at burn-in 128: chaos 0.165–0.227 (Serviettes 0.2265, Seeds 0.1653), complex 0.067–0.077 (Life 0.0666), coarsening 0.013–0.031, frozen ~0. Weighting by explained variance, `S·(1−residual)`, drops Serviettes from 16.69 to 12.91 and puts Life above both chaotic rules.

**It does not survive the obvious deflationary check.** That residual ordering is monotone in activity (Serviettes 0.74, Life 0.05, Diamoeba 0.016), so the whole thing may be an activity penalty wearing different clothes. Regressing the residual on activity and density across 200 held-out rules at burn-in 128:

| model for the residual | R² |
|---|---|
| activity alone | **0.763** |
| activity + density | 0.776 |
| activity + density + balance | 0.807 |
| cubic activity + log activity + density + balance | **0.967** |

with r(activity, residual) = **+0.874**. And the decisive test — does the residual carry information about the *score* that activity and density do not?

| model for the score | R² |
|---|---|
| activity + density terms | 0.760 |
| + residual | 0.760 (**+0.000**) |
| + residual orthogonalised to activity and density | 0.760 (**+0.000**) |

**The residual adds exactly nothing.** Worse, the weighted score is reproducible from the raw score plus activity and density terms at R² = 0.988. So "one term the estimator already computes restores the ordering" is really "**penalising activity restores the ordering**" — less interesting, and more obviously ad hoc.

### 11c. The proposed fix does not survive held-out validation, and is retracted

The two-term statistic was selected from eight cells — {raw, weighted} × {best burn-in, min over burn-in} × {burn-in 0 in or out} — against a known target, on the same twelve rules used to diagnose the problem. The 0.94-bit margin measured whether the winning cell was reliably above Life, not whether that cell would have been chosen without knowing the answer. That is a forking-paths problem, and it fails when tested.

Applying each statistic unchanged to the 200-rule held-out sample, taking the top 20, and classifying those rules by the pre-registered A4 criteria (activity and density only — the score is never consulted):

| statistic | structured (complex or coarsening) | chaotic | frozen or dead |
|---|---|---|---|
| **raw, max over burn-in (as published)** | **50%** | 35% | 15% |
| raw, min over burn-in | 20% | **80%** | 0% |
| **weighted, max over burn-in** | **50%** | **20%** | 30% |
| **weighted, min over burn-in (the proposed fix)** | **35%** | 35% | 30% |

**The proposed fix is worse than the statistic it was meant to repair** — 35% structured against the published statistic's 50%, with chaos unchanged at 35%. It is retracted.

Two further corrections follow, and one of them applies to a claim made earlier in this document:

* **The burn-in minimum is actively harmful on a population.** It gives 80% chaotic in the top 20, because chaos is burn-in-stable by construction (Serviettes' spread is 0.21 bits, Seeds' 0.09) and a minimum systematically favours whatever does not move with burn-in. **§10g's claim that the burn-in minimum "repairs the coarsening half for free" holds only for the twelve reference rules and does not generalise** — it fixes coarsening by promoting chaos, which is not a repair. That claim should be read as retracted too.
* **Only the variance weighting helps, and only at a fixed burn-in.** Weighted-max is the one variant that beats the published statistic on held-out rules, cutting chaos in the top 20 from 35% to 20% while holding structured at 50%. But by §11b that weighting is an activity penalty at R² = 0.988, so the honest statement is "penalising activity modestly reduces how much chaos the score promotes", not "the estimator contains its own repair".

On the burn-in-0 question: the principled argument is that at burn-in 0 the ensemble is a sample from the initial distribution rather than from the rule's dynamics, so the score measures one-step learnability of random configurations — a different quantity. That argument is sound and would have been the right criterion to fix in advance. It is now moot, since the statistic it would have justified is retracted.

### 11d. What is left, and why it is the stronger result

The diagnosis stands and is untouched by any of the above: **the score is a function of the singular values of the readout alone, with the residual discarded, so a readout that is large and wrong scores highly.** Chaos climbing fastest with τ (§11a) follows directly from that, as does chaos matching Life at τ = 32 and coarsening beating both.

This is a structural property of the estimator, not a fact about Life-like rule space, and it is more likely to be the load-bearing result than the 2D transfer failure is. What this round establishes in addition is that the obvious repair — reinstating the discarded residual — is not available: the residual is ~97% explained by activity and density and adds nothing to the score, so the missing term is not sitting unused inside the estimator. **A genuine fix has to introduce information the current pipeline does not compute at all.**

---

## 12. Implication

The 2D NCA gradient-ascent experiment should **not** be run against this score as specified. Ascent maximises the objective, and the objective's 2D maximum is a slow coarsening front, not computation — Diamoeba already outscores Life by 7 bits without any optimisation, and the estimator cannot distinguish Life from full chaos at all.

**The load-bearing result is structural, not dimensional.** The score is a function of the singular values of the readout alone, with the residual discarded, so *a readout that is large and wrong scores highly*. Everything else follows: chaos matching Life at τ = 32, chaos climbing fastest as τ grows (§11a), coarsening beating both, and static texture pinned at the rank-1 floor (§3). That is a property of the estimator, not a fact about Life-like rule space, and it is the more likely headline of the two.

**No cheap repair is available, and this round closed the obvious one.** The residual — the one quantity the estimator computes and throws away — is ~97% explained by activity and density and adds *exactly zero* to a score model that already has them (§11b). Reinstating it amounts to penalising activity, and on held-out rules the resulting statistic is worse than the published one (§11c). The burn-in minimum, proposed in an earlier draft, is worse still: it promotes chaos to 80% of its top 20. Both are retracted. **A genuine fix has to introduce information the current pipeline does not compute at all** — most plausibly something that distinguishes *what* is being predicted, not merely how many independent directions the next τ steps span.

Two smaller results stand on their own and are worth reporting regardless of the above: the **power-of-two ring artifact** in the published 1D ranking (§10f-bis), which pins rules 60 and 90 at exactly zero and which the authors would want to know about; and the **static-texture control** (§3), which is a cheap, decisive test-bed for any proposed modification to the estimator.

## Deliverables

**Figures** — `fig_a1_ranking_tau32.png` (headline ranking) · `fig_b_mechanism.png` (1D vs 2D: score against activity) · `fig_b6_eca_burnin.png` (1D burn-in sweep) · `fig_c1_tau.png` (horizon sweep) · `fig_c6_joint.png` (peak vs collapse, matched populations) · `fig_a5_posterior.png` (contrast forest plot) · `fig_a3_static.png` (static control) · `fig_a1_tau_sweep.png` · `fig_a6_finite_size.png` · `fig_a2_criticality.png`.

**Tables** — `TABLES_ROUND2.md` (every sweep, both fits, the density classification) · `a5_contrasts.md` / `a5_primary_contrasts.md` (posterior contrasts) · `a5_params.csv` / `a5_primary_params.csv`.

**Raw data, all with per-draw seeds** — `b1_eca_activity.csv` (88 ECA rules) · `b2_rule_scan.csv` (611 2D rules) · `b3_mechanism.md` · `b4_matched_pairs.md` + `fig_b4_pair*.png` · `b5_matched_alive.csv`/`.md` · `b6_eca_burnin.csv` + `b9_eca_burnin.md` (88 ECA rules x burn-in) · `b7_common_spec.md` · `b8_minburnin.csv`/`.md` · `c1_tau_extension.csv` (τ to 128 at 256ch) · `c2_2d_burnin_scan.csv` (200 2D rules × burn-in) · `c3_eca_w63.csv` + `c3_eca_w64_b0.csv` (ring-size check) · `c4_repaired_objective.csv`/`.md` · `c5_eca_residual.csv` · `c6_joint.md` · `a1_*.csv` (τ sweeps, three configurations) · `a2_criticality.csv` · `a3_static_textures.csv` · `a5_draws.csv` (9,600 individual draws) · `a5*_posterior.nc` (posterior samples) · `a6_finite_size.csv` · `a7_bimodality_control.csv` · `rollouts_density/` (48 renders + metrics).

**Retained from round one** — `bars_2d*.png`, `burnin_sweep_2d*.png`, `rollouts/`, `chi_2d.json`, and the 1D regression in `learnable-novelty/results/eca/`.

**Code** — `exp2d/`. Two performance changes were made and verified against the originals before use: the CA step uses a 9-entry lookup table (bit-identical to the round-one `np.isin` path over 7 rules × 20 steps), and `RCEpiplexity2D` factorises the augmented ridge matrix once instead of once per target column (agrees with the authors' `vmap` path to 4×10⁻⁶ bits). Neither changes the estimator.

---

## Note on Part B

The brief states that round two splits into "work you run locally now (Part A) and work you write but do not run (Part B)", but the message ends after the Part A deliverables — **no Part B section was included**. Everything above is Part A, complete. Send the Part B specification and I will write it.
