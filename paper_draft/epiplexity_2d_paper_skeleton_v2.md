# Skeleton v2: replication and 2D extension of the reservoir epiplexity estimator

Target: short paper, 4 to 8 pages, four figures. Neutral replication and extension.
Every paragraph below is written as context, content, conclusion. Bullets carry the actual claims and
numbers, not instructions.

---

## Document-level CCC

**Context.** Zhang and Levin propose epiplexity, a measure of the learnable structure a bounded
observer can extract from a system, and show that it ranks the 88 elementary cellular automata in
agreement with Wolfram class, placing the Turing-complete rule 110 first. They also use it as a
training objective, driving a 1D neural cellular automaton into a soliton-bearing regime, and argue
that diverse systems exhibiting intelligence are maximising this quantity. The paper does not extend
either result to two dimensions, although a 2D convolutional observer appears in its criticality
appendix.

**Content.** We reproduce the 1D ranking, identify one defect in it, and extend the measurement to
2D Life-like rules under matched conditions. The intended ordering does not transfer: a coarsening
rule outscores Life by about seven bits and a chaotic rule matches it. Four candidate explanations
are tested and rejected. The behaviour follows instead from a structural property of the estimator,
and the nearest available repair is shown to fail.

**Conclusion.** The estimator measures something real and structural in both dimensions, but what it
measures is maximised by slow coherent relaxation and by unpredictability, not by computation. It
succeeds in 1D because elementary rule space happens to contain no coarsening class. The chaos
failure is a shortfall of this estimator against the concept of learnable novelty, which a better
estimator might repair; the coarsening failure is a limit on identifying epiplexity with computation,
which it would not. This bears directly on using epiplexity as a training objective.

---

## 1. Introduction (~1 pp, 5 paragraphs)

**¶1 Epiplexity and the claim built on it.**
- *Context.* Quantifying which dynamical systems are doing something interesting is a long-standing
  problem, and complexity measures generally fail by rewarding randomness, since a random sequence is
  maximally incompressible.
- *Content.* Zhang and Levin propose epiplexity, or learnable novelty: the amount of structure a
  bounded observer can learn from a system. By construction it should be low at both extremes, for
  trivial order, where there is nothing to learn, and for randomness, where what is there cannot be
  learned, and high only in between. They argue that diverse systems exhibiting intelligence are
  maximising this quantity, and use it directly as a training objective, driving a 1D neural cellular
  automaton into a soliton-bearing regime.
- *Conclusion.* If the claim holds, epiplexity is both a measure of computation and a route to
  producing it.

**¶2 The estimator and its 1D result.**
- *Context.* Epiplexity is defined relative to an observer, so any number attached to it depends on
  how that observer is built.
- *Content.* Zhang and Levin's estimate has three parts. A fixed random network, never trained and
  held at the edge of chaos, maps the current state of a system to a high-dimensional feature vector.
  A single linear regression, penalised to stop its coefficients growing without bound, is then fitted
  from those features to the system's next tau states; we call this fitted regression the *readout*
  throughout. The score is computed from the readout's coefficients alone, as ½ Σ log₂(1 + η sᵢ²)
  over their singular values, which measures how many independent directions of future behaviour a
  fixed observer can pick up and how strongly. On the 88 locally-unique ECA it places rule 110 first
  at 63.02 bits against 42.87 for the runner-up, and mean score increases monotonically across the
  Wolfram behavioural classes: class 2 rules settle into stable or periodic localised structures,
  class 3 rules produce chaotic aperiodic patterns with no persistent structure, and class 4 rules
  produce long-lived localised structures that move and interact, the class to which rule 110
  belongs.
- *Conclusion.* The estimate appears to price computation above both order and chaos, as the concept
  intends, which is what makes epiplexity a candidate objective rather than merely a descriptor.

**¶3 Why 2D, and why it is the sharp test.**
- *Context.* The estimator is architecture-agnostic: the reservoir is convolutional, the readout is
  shared across sites, and nothing in the construction is specific to one dimension. The original
  work implements a 2D convolutional reservoir and reports its criticality, but no 2D result.
- *Content.* Two-dimensional outer-totalistic rule space, the family of grid update rules that
  includes Conway's Life, in which a cell's next state depends only on its own state and the count of
  live neighbours rather than their arrangement, contains behavioural classes that elementary rule
  space does not, in particular slow coherent domain coarsening, and it contains a well-characterised
  computational rule in Life itself.
- *Conclusion.* If estimated epiplexity tracks computation rather than a correlate of it, the 1D
  ordering should reappear in 2D without modification.

**¶4 What we did.**
- *Context.* We reimplement the 2D observer as an exact analogue of the published 1D one and hold
  the estimator itself unchanged throughout.
- *Content.* We reproduce the 1D result, score twelve reference 2D rules plus a 611-rule scan,
  classify all rules from rollout statistics without reference to the score, and test four candidate
  explanations for the discrepancy we find.
- *Conclusion.* Everything reported is measurement on the published estimator; we propose no
  alternative measure, and where a result bears on epiplexity as a concept rather than on this
  estimate of it, we say so.

**¶5 Contributions.**
- *Context.* Two results stand independently of each other.
- *Content.* First, the 1D ranking contains an artifact: rules 60 and 90 score exactly zero purely
  because the published protocol simulates each rule on a circular row of 64 cells, so that the last
  cell wraps around to the first, and 64 is a power of two. Second, in 2D the ordering of estimated
  epiplexity inverts, and this follows from the score being a function of the readout's singular values with the regression
  residual discarded.
- *Conclusion.* The second result is a diagnosis rather than a proposal; we show that the obvious
  repair does not work.

## 2. Methods (~1 pp, 4 paragraphs)

**¶1 Zhang and Levin's estimator, as published.**
- *Context.* All settings follow the original ECA protocol unless stated.
- *Content.* Frozen random reservoir, depth 3, 256 channels, kernel 3 with kernel 1 in the final
  layer, ELU, ridge λ = 0.03, η = 1, α = ½. Inputs are burned-in states, targets are the stacked next
  tau states, N = 512 samples, 10 independent draws of reservoir weights and input ensemble. The
  pre-activation normalisation over the channel axis is what holds the reservoir critical: without
  it the stack sits at χ ≈ 0.54, in the ordered phase.
- *Conclusion.* The estimator is used unmodified; only the observer's dimensionality changes.

**¶2 The 2D observer and its validation.**
- *Context.* The 2D reservoir is a toroidal Conv2d stack of the same depth and kernel structure with
  the same normalisation.
- *Content.* Finite-difference χ measured on each rule's own burned-in states ranges 1.036 to 1.069
  across all twelve reference rules, r(χ, score) = −0.14, and renormalising the gain to χ = 1 exactly
  preserves the ranking (Spearman 0.972).
- *Conclusion.* Differences between rules are not attributable to rules being observed at different
  effective criticality.

**¶3 The readout is shared across lattice sites.**
- *Context.* This is a property of the published implementation and it constrains what any
  dimensional comparison can mean.
- *Content.* Features are (B·sites × channels) and targets (B·sites × tau), so m = channels, D = tau,
  and N = B·sites. Nothing is flattened over the lattice: a larger board contributes samples, not
  readout dimensions, and the readout rank is bounded by min(channels, tau). The score is therefore
  not sample-count invariant, falling from 20.2 to 18.6 to 17.3 bits for Life as N goes 128, 256, 512.
- *Conclusion.* The ridge solve does not scale with board size, so computational cost cannot explain
  the absence of a published 2D result; all comparisons below hold N fixed.

**¶4 Rule set and behavioural classification.**
- *Context.* Unlike the ECA, 2D Life-like rules have no agreed complexity-class table, so the ground
  truth must be constructed.
- *Content.* Twelve reference rules plus a 611-rule scan, all classified from two rollout statistics
  and never from the score: *activity*, the fraction of cells that change state from one time step to
  the next, and *density*, the fraction of cells that are alive, both averaged over the last 8 steps
  of a 32-step window. A frozen board has activity 0; Serviettes, where roughly three cells in four
  flip every step, has activity 0.74; Life's sparse gliders among static debris give about 0.05.
  Four classes were needed rather than three: an initial "ordered" class concealed a fourfold score
  gap between frozen rules at about 5 bits and coarsening rules at about 24. Two rules documented as
  chaotic, Life without Death and Maze, freeze within steps from a density-0.5 soup and were
  reassigned.
- *Conclusion.* Behavioural labels reflect observed behaviour under this protocol, not published
  descriptions of behaviour on an infinite plane.

## 3. Replication in 1D (~0.75 pp, 3 paragraphs) — Figure 1

**¶1 The published ranking reproduces.**
- *Context.* The original code was run unmodified at the published settings.
- *Content.* Rule 110 ranks first of 88 at 63.02 bits, runner-up rule 25 at 42.87. Spearman
  correlation with Wolfram class over the authors' 20-rule classified subset is 0.395, with mean
  scores 22.31, 27.95 and 39.71 for classes 2, 3 and 4.
- *Conclusion.* The 1D result is sound and the extension below rests on a working reproduction.

**¶2 Two rules are scored on empty lattices.**
- *Context.* Rules 60 and 90 tie for last of 88 at exactly 0.00 bits, which is the same score as the
  null rule.
- *Content.* Both are additive, so evolution is multiplication by a circulant matrix over GF(2), and
  on a ring of length 2^k that operator is nilpotent, since (1+x)^(2^k) = 1 + x^(2^k) in
  GF(2)[x]/(x^L − 1). The published width is 64 = 2⁶ and the burn-in of 1000 far exceeds it, so both
  rules are extinct before measurement. At width 63 they score 23.19 and 24.57, ranking 16th and 15th.
- *Conclusion.* Rule 90 is the Sierpinski rule; its placement at the bottom of the ranking is a
  property of the ring width, not of the dynamics.

**¶3 The defect does not reach the paper's claim.**
- *Context.* The claim the ranking supports is agreement with Wolfram class, not the position of any
  individual rule.
- *Content.* Neither rule appears in the classified subset. At width 63 the agreement improves
  slightly: ρ rises 0.395 to 0.411, class 4 minus class 3 widens from +11.76 to +12.37, class 4 minus
  class 2 from +17.40 to +18.61, and the ordering stays monotone. Rule 110 remains first with a
  higher score, 67.92.
- *Conclusion.* The artifact affects the bottom of the ranking and should be corrected, but the
  headline result survives it intact.

## 4. The 2D ordering (~1 pp, 3 paragraphs) — Figure 2

**¶1 The primary comparison.**
- *Context.* At 32×32, 64 channels, tau = 32, burn-in 128, N = 512, 100 draws, per-cell standard
  error is about 0.14 bits.
- *Content.* Diamoeba (B35678/S5678), a coarsening rule, scores 23.99 ± 1.69 against Life's
  16.99 ± 1.42. Serviettes (B234/S), a sustained-chaotic rule with activity 0.74, scores 16.94 and is
  indistinguishable from Life. Frozen rules occupy 4.6 to 6.9 bits and the null rule scores exactly
  zero.
- *Conclusion.* Estimated epiplexity separates whether anything is still moving, but among moving
  rules it places coarsening above computation and chaos level with it.

**¶2 The result is not an artifact of where it is read off.**
- *Context.* Scores vary with burn-in, so the choice of burn-in could in principle drive the
  ordering.
- *Content.* Coarsening rules show a peak-then-collapse profile, Diamoeba running 16.73, 21.92,
  23.99, 9.19 across burn-ins 0, 32, 128 and 1000, while Day and Night rises monotonically to 23.03
  at burn-in 1000 where its boards are nearly frozen. Life peaks at 128 and Serviettes is flat to
  within 0.21 bits everywhere.
- *Conclusion.* No single burn-in restores the intended ordering: coarsening beats Life at short
  horizons and chaos matches it at all of them.

**¶3 Robustness.**
- *Context.* Three axes were varied.
- *Content.* The finding holds across board sizes 16 to 64, survives restriction to surviving boards
  at matched sample count (Diamoeba 25.24 against Life 19.66), and is unchanged by criticality
  renormalisation. A hierarchical model over 9,600 draws is reported in supplement; its class-level
  intervals are dominated by between-rule variance within classes of two or three members and would
  not narrow with more draws.
- *Conclusion.* The rule-level comparison, roughly fifty standard errors, is the result; no model is
  required to state it.

## 5. Four explanations tested and rejected (~1.5 pp) — Figure 3

**5.1 Activity and density.**
- *Context.* The simplest and least interesting explanation is that the score tracks how much is
  changing.
- *Content.* In 1D, rule 110 is the largest positive residual of all 88 rules against every
  specification tried, +36.73 bits against the best-fitting model. In 2D, matched pairs are decisive
  in both directions: Diamoeba and B348/S34567 agree in activity to 0.0007 and in density to 0.025
  yet differ by 13.8 bits, while Life and Serviettes differ by a factor of 14 in activity and score
  within 0.4 bits of each other. Diamoeba is rank 1 of 611 by residual under every specification.
- *Conclusion.* Rejected. Rule 110's rank-1 position is emphatically not a coincidence of where it
  sits in activity space, and the 2D inversion is not an activity effect.

**5.2 Static spatial texture.**
- *Context.* Day and Night's score peaks when its boards are nearly frozen, suggesting the estimator
  might be pricing static texture.
- *Content.* Scoring genuinely static ensembles, with the target set to the state repeated tau
  times, puts every one of them in a 5.3 to 6.9 bit band: frozen Day and Night at 5.90, Ising
  configurations across the critical point, Gaussian random fields at every correlation length
  tested. Permuting Life's ash, which destroys all spatial structure at fixed density, changes the
  score by 0.01 bits, from 5.346 to 5.335.
- *Conclusion.* Rejected. Nothing static comes within ten bits of Life; what coarsening rules are
  being paid for is the residual motion, not the texture it produces.

**5.3 Protocol and burn-in.**
- *Context.* If the published 1D protocol simply runs past the transient that causes the problem, the
  discrepancy would be protocol-level rather than dimensional.
- *Content.* Rule 110's score rises monotonically with burn-in, 50.49 to 56.37 to 63.02, the opposite
  of the coarsening signature, and nothing overtakes it at any burn-in, the runner-up peaking at
  49.10. Comparing complete populations at matched burn-ins, 22 per cent of top-decile 1D rules
  collapse by more than a quarter of their peak against 50 per cent in 2D.
- *Conclusion.* Rejected. The dependence is on rule space, not on protocol: elementary rule space
  contains high scorers that do not collapse and collapsers that do not score highly.

**5.4 Computational cost.**
- *Context.* The natural explanation for an unpublished extension is that it was too expensive.
- *Content.* Because the readout is shared across sites, its dimensions are channels by tau
  regardless of board size.
- *Conclusion.* Rejected, from the estimator's construction rather than from measurement.

## 6. Mechanism (~0.75 pp, 3 paragraphs) — Figure 4a

**¶1 What the score charges for.**
- *Context.* The score is a function of the singular values of the fitted readout and of nothing
  else.
- *Content.* The regression residual is computed by the pipeline and discarded. The score therefore
  prices the readout's weights rather than its accuracy, so a readout that is large and wrong scores
  highly.
- *Conclusion.* The quantity being maximised is the log-volume spanned by the next tau steps, not the
  predictability of those steps, and the two are not the same thing: a readout can span many
  directions while learning little, which is precisely the case learnable novelty is meant to
  exclude.

**¶2 The horizon prediction, and its refutation.**
- *Context.* If chaos were being priced for short-horizon predictability, its score should saturate
  once tau exceeds its Lyapunov horizon while a glider's should keep climbing.
- *Content.* At 256 channels, so the rank ceiling never binds, extending tau to 128 gives
  S(128)/S(64) of 1.515 for Seeds and 1.511 for Serviettes against 1.383 for Life. Only frozen rules
  saturate.
- *Conclusion.* Chaos climbs fastest, because each additional horizon opens a fresh independent
  direction while a glider's successive horizons are correlated and fill fewer. No choice of tau
  repairs the ordering; longer horizons make it worse.

**¶3 One mechanism, both results.**
- *Context.* The 1D success and the 2D failure have looked like separate phenomena.
- *Content.* Slow coherent relaxation fills many independent directions with a large, smoothly
  varying readout, and unpredictable dynamics fill many with an inaccurate one. Elementary rule space
  contains neither at high score; 2D outer-totalistic space contains both.
- *Conclusion.* The estimator succeeds in 1D because of what elementary rule space happens to lack,
  which means the 1D result does not license the general claim built on it, that systems exhibiting
  intelligence are maximising epiplexity.

## 7. The nearest repair fails (~0.75 pp, 3 paragraphs) — Figure 4b

**¶1 The obvious candidate.**
- *Context.* If the pathology is charging for weights while ignoring accuracy, the missing quantity is
  explained variance.
- *Content.* The pipeline already returns the regression residual alongside the score, and every
  experiment including the original discards it. By inspection it separates the classes: chaos 0.17
  to 0.23, complex 0.067 to 0.077, coarsening 0.013 to 0.031.
- *Conclusion.* Reinstating it as a weighting term is the repair any reader would try first.

**¶2 The residual is an activity proxy.**
- *Context.* The class ordering of the residual is monotone in activity, which raises the
  possibility that it is measuring activity under another name rather than adding anything new.
- *Content.* Across 200 held-out rules, activity alone explains 76 per cent of the residual's
  variance and a full activity and density model explains 97 per cent, with r = +0.874. The residual
  adds exactly 0.000 to a score model that already contains activity and density, whether entered
  raw or orthogonalised, and the variance-weighted score is reproducible from the raw score plus
  activity terms at R² = 0.988.
- *Conclusion.* Reinstating the residual is equivalent to penalising activity, which is both ad hoc
  and, by 5.1, aimed at the wrong target.

**¶3 Held-out validation.**
- *Context.* Candidate statistics were compared on 200 rules that played no part in constructing
  them, classified without reference to any score, with labelling held identical across statistics.
- *Content.* Structured rules occupy 50 per cent of the top twenty under the published statistic,
  35 per cent under the variance-weighted burn-in minimum. A burn-in minimum alone reaches 80 per
  cent chaotic in its top twenty.
- *Conclusion.* The candidate repair is worse than the statistic it was meant to repair, and the
  burn-in minimum does not fix coarsening so much as trade it for chaos.

## 8. Discussion (~0.75 pp, 4 paragraphs)

**¶1 Two failures, with different standing.**
- *Context.* Everything reported is measured on one estimator of epiplexity, so the question is which
  failures belong to the estimator and which to the concept of learnable novelty itself.
- *Content.* The chaos failure is the estimator falling short of its own concept. Learnable novelty
  is defined to exclude novelty that cannot be learned, yet chaotic Serviettes scores level with Life
  and chaotic rules climb fastest as the horizon extends. The mechanism of Section 6 explains why: the
  score is the model-cost half of a description length, with the cost of what the readout fails to
  predict dropped. The coarsening failure is different in kind. Slow coherent relaxation genuinely
  contains learnable, non-trivial structure, so a faithful estimate of learnable novelty arguably
  should score it highly.
- *Conclusion.* A better estimator of epiplexity could plausibly remove the chaos failure; it would
  not remove the coarsening one, which is a limit on equating epiplexity with computation rather than
  on measuring it.

**¶2 What an estimator repair would need.**
- *Context.* The one quantity the pipeline computes beyond the score, the regression residual,
  carries no information beyond activity.
- *Content.* A repair for the chaos failure must therefore introduce a term the estimator does not
  currently compute, charging for what the readout fails to predict as well as for its size, as a
  two-part or prequential description length would. We have not tested such an estimator.
- *Conclusion.* We report a diagnosis of this estimate of epiplexity, not a replacement for it.

**¶3 Consequence for epiplexity as an objective.**
- *Context.* Zhang and Levin's most consequential claim is that intelligent systems maximise
  epiplexity, and their most direct use of it is as a training objective for neural cellular automata.
- *Content.* In 2D, a coarsening rule outscores Life by seven bits under the published estimator with
  no optimisation at all. Because the coarsening advantage is plausibly a property of the concept
  rather than of the estimate, it should be expected to survive a better estimator.
- *Conclusion.* Maximising epiplexity in 2D should be expected to find slow relaxation rather than
  computation, and any 2D optimisation result needs a control against it before it can be read as
  evidence that intelligent systems maximise epiplexity.

**¶4 Scope.**
- *Context.* The 1D results here confirm rather than undermine Zhang and Levin's.
- *Content.* Rule 110 remains first at both ring widths, class agreement is monotone and slightly
  improved at width 63, and no proposed alternative statistic outperforms the published one on
  held-out rules.
- *Conclusion.* What is at issue is the generality of the link between epiplexity and computation,
  not its 1D instantiation.

---

## Figures

![Figure 1](figures/fig1_replication.png)

**Figure 1. Replication, with one bounded defect.** (a) Estimated epiplexity S^φ of all 88
locally-unique elementary cellular automata under the published protocol (ring width 64, burn-in
1000, τ = 32, 256-channel reservoir, N = 512; mean ± s.d. over 10 draws), ranked. Colour gives
Wolfram class for the 20 rules in the authors' classification table; grey rules are unclassified.
Rule 110 ranks first at 63.02 bits against 42.87 for rule 25. Rules 60 and 90 score exactly 0.00.
(b) Score of each rule at ring width 63 against width 64. The additive rules 60 and 90 are nilpotent
on a ring of length 2^k and are extinct before measurement at width 64; at width 63 they score 23.19
and 24.57, ranking 16th and 15th of 88. Rule 110 remains first, at 67.92. The median absolute change
across rules is 0.04 bits; the other visible departures are rules 9 (34.77 to 16.32) and 25 (42.87 to
53.83). Agreement with Wolfram class over the classified subset improves slightly, Spearman ρ 0.395
to 0.411, and the class ordering is monotone at both widths.

*Point: the extension rests on a working reproduction, examined closely enough to find an artifact.*

![Figure 2](figures/fig2_2d_ordering.png)

**Figure 2. The 2D ordering.** (a) Example boards for six of the twelve reference rules (32×32
torus, initial density 0.5), from the random initial soup (t = 0) through the scored window (bold:
the reservoir input is the state at t = 128 and the targets are t = 129 to 160) to t = 1000. Border
colour gives observed behavioural class. Each row shows the first of 64 boards that is alive
(density between 0.05 and 0.95) at both t = 128 and t = 1000, or at t = 128 alone where no board
meets both (Diamoeba). (b) S^φ at burn-in 128 for all twelve reference rules (64 channels, τ = 32,
N = 512; mean ± s.d. over 100 draws, standard error of each mean ≈ 0.14 bits); Life is outlined.
Diamoeba (coarsening) scores 23.99 ± 1.69 against Life's 16.99 ± 1.42, and Serviettes (chaotic)
scores 16.94, level with Life. Frozen rules lie between 4.6 and 6.9 bits and the null rule scores
zero. (c) The same rules across burn-ins 0, 32, 128 and 1000 (mean ± s.e.; frozen rules, the null
rule and HighLife unlabelled). Coarsening rules peak and then collapse, Day & Night rises to 23.03 at
burn-in 1000 as its boards approach a frozen state, and the chaotic rules are flat. Life never
credibly exceeds the best chaotic rule at any burn-in, and exceeds the best coarsening rule only at
burn-in 1000.

*Point: the central result, and that no burn-in choice rescues it.*

![Figure 3](figures/fig3_rejected_explanations.png)

**Figure 3. Two rejected explanations.** (a) S^φ against mean activity, the fraction of cells
changing per step. Left: the 88 ECA rules at the published settings. Rule 110 is the largest positive
residual against the best-fitting activity and density model (cubic in activity, plus density
terms), at +36.7 bits, rank 1 of 88. Right: 611 randomly sampled 2D Life-like rules (32×32, 64
channels, τ = 32, burn-in 128, 3 draws each; activity floored at 10⁻⁴ for display). Highlighted rules
are shown at their 10-draw re-scores. Diamoeba and its nearest neighbour in activity and density,
B348/S34567, differ by 0.0007 in activity and 0.025 in density yet score 24.48 and 10.71 bits. Life
and Serviettes differ fourteenfold in activity and score 17.08 and 16.68. (b) Static ensembles,
scored with the target set to the current state repeated τ = 32 times: states lifted from CA
attractors (frozen Day & Night; Life ash at burn-in 1000), the same Life ash with its cells randomly
permuted, Ising configurations on both sides of T_c = 2.269, and Gaussian random fields at
correlation lengths ℓ = 1 to 8, density-matched to Life ash or to Day & Night. Mean ± s.d. over 10
draws. All fall in a 5.3 to 6.9 bit band (shaded), against 16.99 for Life's live dynamics (dashed);
permuting Life ash changes its score by 0.01 bits.

*Point: neither activity nor static texture accounts for the inversion.*

![Figure 4](figures/fig4_mechanism_repair.png)

**Figure 4. Mechanism, and the closed repair.** (a) S^φ against target horizon τ at 256 channels, so
that the rank ceiling min(channels, τ) never binds (32×32, burn-in 128, mean over 10 draws). Labels
give S(128)/S(64): the chaotic rules Seeds and Serviettes grow fastest, at 1.52 and 1.51, against
Life's 1.38, and only frozen rules saturate. Unlabelled lines are Day & Night and HighLife (complex)
and the null rule. (b) Behavioural composition of the top 20 of 200 held-out Life-like rules under
four statistics: the raw score or the variance-weighted score S^φ(1 − residual), each taken as the
maximum or the minimum over burn-ins 32, 128 and 1000. The raw maximum is the published statistic.
Classes are assigned from activity and density alone, never from any score. Structured rules
(complex or coarsening) make up 50 per cent of the top twenty under the published statistic and
under the weighted maximum, 35 per cent under the weighted minimum, and 20 per cent under the raw
minimum, whose top twenty is 80 per cent chaotic.

*Point: the score prices directions rather than accuracy, and the term that would fix that carries
nothing.*

## Supplement

![Figure S1](figures/figS_snapshots.png)

**Figure S1. Behaviour of all twelve reference rules.** Left: one board per rule (32×32 torus,
initial density 0.5), from the initial soup through the scored window (bold: input t = 128, targets
t = 129 to 160) to t = 1000, selected as in Figure 2a. Right: eight further boards from the same
64-board ensemble at t = 128. Rows are grouped by observed behavioural class (border colour),
assigned from activity and density at burn-in 128. The ensemble view shows the heterogeneity that
the matched-N surviving-board control addresses: Diamoeba boards at t = 128 are variously empty,
completely filled, or a single slowly moving blob.

Criticality validation in full, the hierarchical model, initial-density sweep, finite-size law,
bimodality control at matched N, the peak-versus-collapse joint distribution, sample-count dependence
of the score, and complete tables at every configuration and burn-in.

## Claims ledger

**Assert.** The ring artifact, with mechanism and bounded scope. The 2D rule-level ordering. The four
rejections. The structural mechanism. The failure of the residual repair.

**Do not assert.** That Life separates from chaos by residual (not specification-robust: +9.22 against
+4.40 under the cubic model, but +3.00 against +3.50 under the best-fitting one). That the burn-in
minimum repairs anything. That R² differs meaningfully between dimensions (a rule-space composition
effect, since the 2D sample is dominated by near-dead and near-saturated rules that activity predicts
trivially). That static texture explains the coarsening advantage.
