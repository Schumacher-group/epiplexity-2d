"""Observed behavioural groups, assigned from the rendered rollouts and
activity metrics in results2d/rollouts/ (32x32 and 16x16 torus, Bernoulli(1/2)
soup, this experiment's exact configuration) — NOT from published labels.

Reassignments relative to the brief's expected groups:
  * LwoD (B3/S012345678): expected chaotic/growth -> observed ORDERED. From a
    density-0.5 soup nearly no cell has exactly 3 live neighbours after the
    first step; the lattice freezes into a static dense labyrinth within ~2
    steps (activity = 0.000 from burn-in 32 on). Its famous unbounded growth
    needs sparse seeds, which this protocol never produces.
  * Maze (B3/S12345): expected chaotic -> observed ORDERED. Freezes into a
    static maze within ~10 steps (activity 0.0003 at burn-in 32).
  * DayNight (B3678/S34678): kept complex, with the caveat that on these small
    tori its domain-coarsening is transient; by burn-in 1000 boards are
    single-phase or frozen (activity 0.007).

Group definitions used for the figure:
  complex  - transient structured dynamics (gliders / coherent fronts) that
             decay toward ash or frozen domains: Life, HighLife, DayNight
  chaotic  - sustained spatiotemporal chaos at every burn-in: Seeds
  ordered  - frozen or near-frozen attractor reached quickly: LwoD, Maze,
             Vote, Stains
  null     - empty attractor: Null (B/S)
"""

OBSERVED_GROUP = {
    "Life (B3/S23)": "complex",
    "HighLife (B36/S23)": "complex",
    "DayNight (B3678/S34678)": "complex",
    "Seeds (B2/S)": "chaotic",
    "LwoD (B3/S012345678)": "ordered",   # reassigned (was: chaotic/growth)
    "Maze (B3/S12345)": "ordered",       # reassigned (was: chaotic)
    "Vote (B5678/S45678)": "ordered",
    "Stains (B3678/S235678)": "ordered",
    "Null (B/S)": "null",
}

GROUP_COLOR = {
    "complex": "#c23b22",   # red — structure-supporting
    "chaotic": "#e8a33d",   # amber — sustained chaos
    "ordered": "#4878a8",   # blue — frozen
    "null": "#9a9a9a",      # grey — dead
}

GROUP_ORDER = ["complex", "chaotic", "ordered", "null"]
