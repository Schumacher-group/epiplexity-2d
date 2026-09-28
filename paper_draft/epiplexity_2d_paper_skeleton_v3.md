# Skeleton v3: replication and 2D extension of the reservoir epiplexity estimator

Target: short paper, 4 to 8 pages, four figures. Neutral replication and extension.
Every paragraph below is written as context, content, conclusion. Bullets carry the actual claims and
numbers, not instructions.

---

## Document-level CCC

**Context.** Finzi et al. introduced epiplexity as the structural information a computationally
bounded observer can extract from data: the size of the best model it can fit, as distinct from the
unpredictable residual that no bounded model can compress, of which chaotic dynamics are a standard
example. Zhang and Levin read the same quantity as learnable novelty, a target to pursue rather than
a property of given data, and make it pursuable by giving epiplexity a cheap, closed-form,
differentiable estimator built on a random reservoir. With that estimator they show that epiplexity
ranks the 88 elementary cellular automata in agreement with Wolfram class, placing the
Turing-complete rule 110 first. They also pursue learnable novelty as a training objective, driving a
1D neural cellular automaton into a soliton-bearing regime, and argue that diverse expressions of
intelligence follow from that pursuit. Their paper does not extend either result to two dimensions,
although a 2D convolutional observer appears in its criticality appendix.

**Content.** We reproduce the 1D ranking, identify one defect in it, and extend the measurement to
2D Life-like rules under matched conditions. The intended ordering does not transfer: a coarsening
rule outscores Life by about seven bits and a chaotic rule matches it. Four candidate explanations
are tested and rejected. The behaviour follows instead from a structural property of the estimator,
and the nearest available repair is shown to fail.

**Conclusion.** The estimator measures something real and structural in both dimensions, but what it
measures is maximised by slow coherent relaxation and by unpredictability, not by computation. It
succeeds in 1D largely because high-scoring rules that relax and collapse are far rarer in elementary
rule space than in 2D. The chaos failure is a shortfall of this estimator against epiplexity as Finzi
et al. define it, which a better estimator might repair; the coarsening failure is a limit on
identifying epiplexity with computation, which it would not. This bears directly on pursuing
learnable novelty as a training objective.

---

## 1. Introduction (~1 pp, 5 paragraphs)

**¶1 Epiplexity and the claim built on it.**
- *Context.* Quantifying which dynamical systems are doing something interesting is a long-standing
  problem, and complexity measures generally fail by rewarding randomness, since a random sequence is
  maximally incompressible.
- *Content.* Finzi et al. define epiplexity by splitting a description of the data into a model and
  the residual that model cannot account for; epiplexity is the length of the model. By construction
  it is low at both extremes: for trivial order there is nothing to learn, and for randomness,
  including chaos, the unpredictable content falls into the residual instead. Zhang and Levin read the
  same quantity as learnable novelty, epiplexity pursued as a goal rather than measured on data
  already in hand. They argue that complexity generation, abstraction and exploration all follow from
  that pursuit, and drive a 1D neural cellular automaton into a soliton-bearing regime by gradient
  ascent on it.
- *Conclusion.* If the claim holds, epiplexity is a measure of computation, and pursuing it as
  learnable novelty is a route to producing computation.

**¶2 The estimator and its 1D result.**
- *Context.* Finzi et al. estimate epiplexity by training a neural network on each dataset, which is
  costly and passes no gradient back to the system being scored. Because the definition requires only
  a bounded learner, not a particular one, Zhang and Levin substitute a reservoir computer, whose
  optimal model has a closed form. Any number the estimate produces therefore depends on how that
  observer is built.
- *Content.* Their estimate has three parts. A fixed random network, never trained and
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
- *Conclusion.* The estimate appears to price computation above both order and chaos, as the
  definition intends, which is what makes pursuing it as learnable novelty a plausible training
  objective.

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
- *Content.* First, the 1D ranking is sensitive to the width of the lattice. The published protocol
  simulates each rule on a circular row of 64 cells, so that the last cell wraps around to the first,
  and because 64 is a power of two, rules 60 and 90 are extinct before measurement and score exactly
  zero; several other rules shift substantially at width 63. Second, in 2D the ordering of estimated
  epiplexity inverts, and this follows from the estimator's readout growing large on dynamics it
  predicts poorly.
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
  the next, averaged over the last 8 steps of the 32-step window that follows burn-in, and *density*,
  the fraction of cells that are alive at burn-in (details in Supplementary Methods). A frozen board
  has activity 0; Serviettes, where roughly three cells in four
  flip every step, has activity 0.74; Life's sparse gliders among static debris give about 0.05.
  Four classes were needed rather than three: an initial "ordered" class concealed a fourfold score
  gap between frozen rules at about 5 bits and coarsening rules at about 24. Two rules documented as
  chaotic, Life without Death and Maze, freeze within about 25 steps from a density-0.5 soup and were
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

**¶3 The width sensitivity is broader, but does not reach the paper's claim.**
- *Context.* The claim the ranking supports is agreement with Wolfram class, not the position of any
  individual rule.
- *Content.* Neither rule 60 nor rule 90 appears in the classified subset. Width sensitivity is not
  confined to them, however: most rules move by a few hundredths of a bit (median 0.04), but rule 9
  falls from 34.77 to 16.32 and rule 25, the runner-up, rises from 42.87 to 53.83. Neither is
  additive, so nilpotency does not explain them, and we have not diagnosed why they move. Rule 110
  remains first at 67.92, its margin over the runner-up narrowing from about 20 bits to 14. Agreement
  with Wolfram class improves slightly: ρ rises 0.395 to 0.411, class 4 minus class 3 widens from
  +11.76 to +12.37, class 4 minus class 2 from +17.40 to +18.61, and the ordering stays monotone.
- *Conclusion.* Nilpotency explains the two zero scores exactly, but the published ring width shifts
  other rules too, including near the top; the headline result survives, with a smaller margin.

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
- *Conclusion.* No single burn-in restores the intended ordering: coarsening beats Life at every
  burn-in short of 1000, and chaos matches or exceeds it at all of them.

**¶3 Robustness.**
- *Context.* Three axes were varied.
- *Content.* Life ranks first at no board size from 16 to 64. Diamoeba outscores it at every size
  from 24 up but collapses on 16×16 boards, where Day and Night and Serviettes lead instead; the tie
  with Serviettes loosens on larger boards, Life leading by 1.3 bits at 64×64 (10 draws). The
  coarsening advantage survives restriction to surviving boards at matched sample count (Diamoeba
  26.11 against Life 19.66, N = 128, 5 draws), and the ranking is unchanged by criticality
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
  49.10. Comparing the complete 1D population with a 200-rule 2D sample at matched burn-ins, 22 per
  cent of top-decile 1D rules collapse by more than a quarter of their peak against 50 per cent in
  2D.
- *Conclusion.* Rejected. The dependence is on rule space, not on protocol: high scorers that
  collapse exist in both dimensions, but are more than twice as common among the top decile in 2D.

**5.4 Computational cost.**
- *Context.* The natural explanation for an unpublished extension is that it was too expensive.
- *Content.* Because the readout is shared across sites, its dimensions are channels by tau
  regardless of board size.
- *Conclusion.* Rejected, from the estimator's construction rather than from measurement.

## 6. Mechanism (~0.75 pp, 3 paragraphs) — Figure 4a

**¶1 What the score charges for.**
- *Context.* The score is a function of the singular values of the fitted readout and of nothing
  else.
- *Content.* By definition, epiplexity reports only the length of the model, so the residual is
  correctly absent from the score. Its role in the definition is to determine which model is
  selected, because a model that grows to fit unpredictable content should lengthen the total
  description rather than shorten it. The reservoir estimator selects its readout by ridge regression
  at fixed regularisation, and on these rules that selection lets the readout grow large on dynamics
  it predicts poorly: the chaotic rules carry the largest residuals of any class (Section 7) yet score
  level with Life.
- *Conclusion.* The quantity being maximised is the log-volume spanned by the readout over the next
  tau steps, not the learnable structure in those steps, and the two can come apart: a readout can
  span many directions while predicting little, which is precisely the case epiplexity is defined to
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
  varying readout, and unpredictable dynamics fill many with an inaccurate one. In the complete
  elementary rule space, relaxing rules rarely reach the top (22 per cent of top-decile rules collapse
  by more than a quarter of their peak, against 50 per cent among sampled 2D rules) and chaotic rules
  score on average about 12 bits below complex ones. In 2D, a coarsening rule leads and a chaotic rule
  ties with Life.
- *Conclusion.* The estimator succeeds in 1D largely because of what elementary rule space rarely
  contains, which means the 1D result does not license the general claim built on it, that
  intelligence follows from the pursuit of learnable novelty.

## 7. The nearest repair fails (~0.75 pp, 3 paragraphs) — Figure 4b

**¶1 The obvious candidate.**
- *Context.* If the pathology is a readout that grows without predicting well, the obvious remedy is
  to bring prediction accuracy into the score.
- *Content.* The pipeline already returns the regression residual alongside the score, unused in
  the published experiments. By inspection it separates the classes: chaos 0.17
  to 0.23, complex 0.066 to 0.077, coarsening 0.013 to 0.031.
- *Conclusion.* Weighting the score by it is the repair any reader would try first, although it
  departs from the definition, which keeps the residual out of the reported length.

**¶2 The residual is an activity proxy.**
- *Context.* The class ordering of the residual is monotone in activity, which raises the
  possibility that it is measuring activity under another name rather than adding anything new.
- *Content.* Across the 200-rule sample, activity alone explains 76 per cent of the residual's
  variance and a full activity and density model explains 97 per cent, with r = +0.874. The residual
  adds exactly 0.000 to a score model that already contains activity and density, whether entered
  raw or orthogonalised, and the variance-weighted score is reproducible from the raw score plus
  activity terms at R² = 0.988.
- *Conclusion.* Reinstating the residual is equivalent to penalising activity, which is both ad hoc
  and, by 5.1, aimed at the wrong target.

**¶3 Held-out validation.**
- *Context.* The candidate statistics were constructed on the twelve reference rules and compared on
  a 200-rule sample, 188 of them random rules that played no part in constructing them, classified
  without reference to any score, with labelling held identical across statistics.
- *Content.* Structured rules occupy 50 per cent of the top twenty under the published statistic,
  35 per cent under the variance-weighted burn-in minimum. A burn-in minimum alone reaches 80 per
  cent chaotic in its top twenty. Restricted to the 188 random rules the ordering is unchanged: 35,
  30 and 10 per cent structured respectively, with the burn-in minimum 85 per cent chaotic.
- *Conclusion.* The candidate repair is worse than the statistic it was meant to repair, and the
  burn-in minimum does not fix coarsening so much as trade it for chaos.

## 8. Discussion (~0.75 pp, 4 paragraphs)

**¶1 Two failures, with different standing.**
- *Context.* Everything reported is measured on one estimator of epiplexity, so the question is which
  failures belong to the estimator and which to epiplexity as Finzi et al. define it.
- *Content.* The chaos failure is the estimator departing from the definition it estimates. Finzi
  et al. single out chaotic dynamics as a standard example of content that falls into the residual
  rather than into epiplexity, yet under the reservoir estimator chaotic Serviettes scores level with
  Life and chaotic rules climb fastest as the horizon extends. Zhang and Levin anticipate this
  sensitivity in their reinforcement-learning experiments, where they keep the reservoir narrow
  because a wide one can fit chaotic trajectories. Narrowing the 2D observer to 16 channels did not
  restore the intended ordering: chaotic rules fell below Life, but three of the four frozen rules rose
  above it and Diamoeba still scored twice as high. The coarsening failure is different in kind. Slow
  coherent relaxation genuinely contains learnable, non-trivial structure, so a faithful estimate of
  epiplexity arguably should score it highly.
- *Conclusion.* A better estimator of epiplexity could plausibly remove the chaos failure; it would
  not remove the coarsening one, which is a limit on equating epiplexity with computation rather than
  on measuring it.

**¶2 What an estimator repair would need.**
- *Context.* The one quantity the pipeline computes beyond the score, the regression residual,
  carries no information beyond activity, so reweighting by it is not a repair.
- *Content.* Nor is the ridge approximation obviously the source: Zhang and Levin's own appendix
  replaces it with an exact minimisation of the two-part description length and finds the 1D ranking
  essentially unchanged (Spearman ρ = 0.997). Whether that exact minimiser behaves differently on 2D
  rules is untested here. The genuinely different observers are Finzi et al.'s, which train a neural
  network on each dataset and estimate epiplexity from the course of its training; these are costly
  and pass no gradient, but they do not share the reservoir's fixed feature map.
- *Conclusion.* We report a diagnosis of this estimator of epiplexity, not a replacement for it.

**¶3 Consequence for learnable novelty as an objective.**
- *Context.* Zhang and Levin's most consequential claim is that intelligence follows from the pursuit
  of learnable novelty, and their most direct use of it is as a training objective for neural
  cellular automata.
- *Content.* In 2D, a coarsening rule outscores Life by seven bits of estimated epiplexity with no
  optimisation at all. Because the coarsening advantage is plausibly a property of epiplexity itself
  rather than of the estimator, it should be expected to survive a better estimator.
- *Conclusion.* Pursuing learnable novelty in 2D should be expected to find slow relaxation rather
  than computation, and any 2D optimisation result needs a control against it before it can be read
  as evidence that the pursuit produces computation.

**¶4 Scope.**
- *Context.* The 1D results here confirm rather than undermine Zhang and Levin's.
- *Content.* Rule 110 remains first at both ring widths, class agreement is monotone and slightly
  improved at width 63, and no proposed alternative statistic places more structured rules in
  its top twenty than the published one.
- *Conclusion.* What is at issue is the generality of the link between epiplexity and computation,
  not its 1D instantiation.

---

## Figures

![Figure 1](figures/fig1_replication.png)

**Figure 1. Replication, and its sensitivity to ring width.** (a) Estimated epiplexity S^φ of all 88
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
and the null rule. (b) Behavioural composition of the top 20 of a 200-rule sample (the twelve
reference rules plus 188 random Life-like rules) under four statistics: the raw score or the variance-weighted score S^φ(1 − residual), each taken as the
maximum or the minimum over burn-ins 32, 128 and 1000. The raw maximum is the published statistic.
Classes are assigned from activity and density alone, never from any score. Structured rules
(complex or coarsening) make up 50 per cent of the top twenty under the published statistic and
under the weighted maximum, 35 per cent under the weighted minimum, and 20 per cent under the raw
minimum, whose top twenty is 80 per cent chaotic.

*Point: the score prices directions rather than learnable structure, and reweighting by the residual
adds nothing beyond activity.*

## Supplementary Methods: the two-dimensional automata

**S1. Life-like cellular automata.** Every 2D system studied is a binary, outer-totalistic cellular
automaton on an L×L square lattice with periodic boundaries (a torus), updated synchronously. Each
cell is alive or dead and sees its Moore neighbourhood of eight surrounding cells. A rule is written
B*b*/S*s*, where *b* and *s* are sets of neighbour counts drawn from 0 to 8: a dead cell with *n* live
neighbours becomes alive if *n* ∈ *b*, a live cell with *n* live neighbours stays alive if *n* ∈ *s*,
and every other cell is dead at the next step. Conway's Life is B3/S23: birth on exactly three live
neighbours, survival on two or three. Because the update depends only on the cell's own state and
the count of live neighbours, not their arrangement, there are 2⁹ × 2⁹ = 262,144 such rules. The
implementation sums the eight periodic shifts of the lattice to obtain neighbour counts and applies
the rule through a nine-entry lookup table for births and another for survivals (`exp2d/lifelike.py`).
Initial conditions are independent Bernoulli soups: each cell is alive with probability p, where
p = 0.5 unless stated (the initial-density sweep uses p ∈ {0.05, 0.1, 0.3, 0.5}). The board is
32×32 unless stated; the finite-size analysis uses L ∈ {16, 24, 32, 48, 64}.

**S2. Scoring protocol.** A scored sample is one board. Its input is the state after a burn-in of B
steps from the soup, and its target is the stack of the next τ = 32 states, one per channel. N = 512
independent boards form one ensemble, and every board site contributes a row to the shared readout
(Methods ¶3). Burn-ins are B ∈ {0, 32, 128, 1000}, with B = 128 the primary setting. Each draw uses a
fresh reservoir (seed 1000·r for draw r) and a fresh ensemble of soups (seed i + 100000·r, where i
indexes the rule), so draws differ in both observer and data. The reference rules have 10 draws unless
stated and 100 draws at the primary setting; rules in the random scan have 3 draws. A
*surviving board* is one with live-cell density between 0.05 and 0.95 at burn-in; this criterion
defines the matched-N heterogeneity controls and the example boards in Figures 2a and S1.

**S3. Reference rules.** Nine rules were chosen at the outset to include Life and well-known
relatives, rules expected to be chaotic or ordered, and the null rule. Serviettes, Coral and Diamoeba
were added in a second round as further candidate chaotic rules. Their prior labels, assigned in the experimental plan
before any rollout was inspected, are listed below with the behaviour observed in this protocol; Coral and
Diamoeba were observed to coarsen, not to be chaotic, only after they had been added. Names follow
common usage in the Life-like rule literature [cite].

| name | rule | prior label | density at t = 128 | activity | observed class | S^φ (bits) |
|---|---|---|---|---|---|---|
| Diamoeba | B35678/S5678 | chaotic | 0.590 | 0.0146 | coarsening | 23.99 ± 1.70 |
| Day & Night | B3678/S34678 | complex | 0.520 | 0.0583 | complex | 17.26 ± 1.57 |
| Life | B3/S23 | complex | 0.084 | 0.0553 | complex | 16.99 ± 1.43 |
| Serviettes | B234/S | chaotic | 0.367 | 0.7427 | chaotic | 16.94 ± 1.41 |
| HighLife | B36/S23 | complex | 0.102 | 0.0786 | complex | 15.81 ± 1.45 |
| Coral | B3/S45678 | chaotic | 0.759 | 0.0161 | coarsening | 15.46 ± 1.38 |
| Seeds | B2/S | chaotic | 0.211 | 0.4203 | chaotic | 12.77 ± 1.28 |
| Maze | B3/S12345 | chaotic | 0.552 | 0.0003 | frozen | 6.90 ± 0.76 |
| Vote | B5678/S45678 | ordered | 0.498 | 0.0001 | frozen | 6.59 ± 0.58 |
| Life without Death | B3/S012345678 | chaotic | 0.635 | 0.0000 | frozen | 6.48 ± 0.70 |
| Stains | B3678/S235678 | ordered | 0.989 | 0.0000 | frozen | 4.57 ± 0.64 |
| Null | B/S | null | 0.000 | 0.0000 | dead | 0.00 |

Density and activity are ensemble means over 64 boards from a p = 0.5 soup on the 32×32 torus
(S4). S^φ is the mean ± s.d. over 100 draws at burn-in 128, 64 channels, τ = 32, N = 512
(Figure 2b). Rows are ordered by score.

**S4. Behavioural classification.** Classes are assigned from rollouts and never from any score.
For each rule, 64 boards are evolved from a p = 0.5 soup to t = 128. *Density* is the fraction of
live cells at t = 128. *Activity* is the fraction of cells that change state from one step to the
next, averaged over the last 8 steps of the following 32-step window (t = 152 to 160). The classes
are, in order of precedence:

| class | criterion | typical behaviour |
|---|---|---|
| dead | density < 0.01 | nothing survives |
| chaotic | activity ≥ 0.15 | sustained board-filling change |
| frozen | activity < 0.005 | static attractor |
| coarsening | 0.005 ≤ activity < 0.02 | large coherent domains whose boundaries move slowly |
| complex | otherwise (0.02 to 0.15) | localised persistent activity against a quiet background |

The frozen and coarsening classes were separated after the first round, when a single ordered class
was found to contain frozen rules near 5 bits and coarsening rules near 24; the thresholds were then
fixed and checked against rendered rollouts at all four initial densities (Figure S1 shows
p = 0.5). A class is a
property of a rule at a given initial density, and every main-text result uses p = 0.5. The
reference rules were classified from the metrics of the density sweep (ensemble seed 1); rules
in the 200-rule sample were classified by the same code with ensemble seed 17.

**S5. The random rule sample.** Random rules were drawn by including each birth count from 1 to 8
independently with probability 0.35, and each survival count from 0 to 8 with probability 0.4,
discarding duplicates and rules with no birth condition. B0 is excluded: under B0 an empty background does not stay empty,
because every dead cell with no live neighbours is born, and density loses its meaning as a
statistic. Six
hundred distinct rules were drawn (seed 0), and the eleven reference rules the draw did not already
contain were appended, giving 611; Seeds was drawn at random. For the activity and density regressions
over this scan (Section 5.1, Figure 3a), both statistics are averaged over the whole 32-step window
after burn-in 128 rather than defined as in S4, so the regression uses the full window rather than
its tail. The 200-rule sample used for the burn-in sweep, the residual regression and the top-twenty
comparison (Sections 5.3 and 7, Figure 4b) consists of the twelve reference rules plus 188 drawn
without replacement from the remaining scan (seed 0).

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

**Assert.** The ring-width sensitivity: an exact mechanism for rules 60 and 90, undiagnosed shifts in
rules 9 and 25, and the headline intact with a smaller margin. The 2D rule-level ordering. The four
rejections. The structural mechanism. The failure of the residual repair.

**Do not assert.** That Life separates from chaos by residual (not specification-robust: +9.22 against
+4.40 under the cubic model, but +3.00 against +3.50 under the best-fitting one). That the burn-in
minimum repairs anything. That R² differs meaningfully between dimensions (a rule-space composition
effect, since the 2D sample is dominated by near-dead and near-saturated rules that activity predicts
trivially). That static texture explains the coarsening advantage. That the residual belongs in the score (by
definition it does not; its role is in selecting the model). That ring-width sensitivity is confined
to additive rules. That elementary rule space contains no relaxing or chaotic high scorers (the
contrast is 22 against 50 per cent). That the exact two-part minimiser would give the same 2D
ordering (untested; cheap if the authors' code includes it).
