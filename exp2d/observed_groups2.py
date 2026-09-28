"""Round-two behavioural classification, from observed rollouts (A4).

Round one assigned one group per rule by eye from the renders. With density now
a swept axis (12 rules x 4 densities), hand-assignment stops being auditable, so
the same judgement is encoded as explicit thresholds on the measured batch
metrics in results2d/rollouts_density/rollout_density_metrics.csv, then checked
against the renders. Ground truth remains behaviour observed in THIS
configuration (32x32 torus), not published characterisations.

A group is a property of (rule, initial density). It is read off the burn-in-128
column -- the scoring window identified in round one -- using:

    dead       : density < 0.01                (nothing survives)
    chaotic    : activity_last8 >= 0.15        (sustained board-filling change)
    frozen     : activity_last8 <  0.005       (static attractor)
    coarsening : 0.005 <= activity < 0.02      (slow, large-scale, coherent
                                                domain motion)
    complex    : otherwise                     (localised persistent activity
                                                against a quiet background)

The frozen/coarsening split is forced by the scores themselves and is visible in
the rollouts: a frozen maze and a slowly-eaten blob boundary are different
objects. Lumping them (round one's single "ordered" class) hides a fourfold
score difference -- frozen rules sit at the ~5-bit identity floor while
coarsening rules are the highest scorers in the whole set.

"activity_last8" is the fraction of cells changing per step, averaged over the
last 8 steps of a 32-step window, over 64 samples.

Verified against the renders. Notable outcomes:
  * Serviettes (B234/S) is genuinely, sustainedly chaotic at every density
    (activity 0.74, higher than Seeds' 0.42): the chaotic arm is now two rules.
  * Coral and Diamoeba are NOT chaotic here -- both coalesce into blobs whose
    boundaries then move slowly. Reclassified coarsening, and they are the
    top scorers of the whole set.
  * LwoD and Maze do NOT re-enter the chaotic group at low p, contrary to the
    round-two hypothesis. At p = 0.05 LwoD does show its documented growth, but
    only in the burn-in-0 row: the growth fills a 32x32 torus and jams within
    ~30 steps (activity 0.000 from burn-in 32 on at every density tested).
    Its documented behaviour needs a board much larger than this protocol uses.
  * Life dies outright at p = 0.05 (density 0.01 by burn-in 128).
"""

from __future__ import annotations

import csv
import os

_HERE = os.path.dirname(os.path.abspath(__file__))
METRICS = os.path.join(_HERE, "..", "results2d", "rollouts_density",
                       "rollout_density_metrics.csv")

CLASSIFY_BURNIN = 128
DEAD_DENSITY = 0.01
CHAOTIC_ACTIVITY = 0.15
COARSENING_ACTIVITY = 0.02
FROZEN_ACTIVITY = 0.005

GROUP_COLOR = {
    "complex": "#c23b22",
    "chaotic": "#e8a33d",
    "coarsening": "#7b4173",
    "frozen": "#4878a8",
    "dead": "#9a9a9a",
}
GROUP_ORDER = ["complex", "chaotic", "coarsening", "frozen", "dead"]


def _classify(density: float, activity: float) -> str:
    if density < DEAD_DENSITY:
        return "dead"
    if activity >= CHAOTIC_ACTIVITY:
        return "chaotic"
    if activity < FROZEN_ACTIVITY:
        return "frozen"
    if activity < COARSENING_ACTIVITY:
        return "coarsening"
    return "complex"


def load_groups(path: str = METRICS) -> dict[tuple[str, float], str]:
    """(rule_name, p_init) -> observed group, from the burn-in-128 metrics."""
    groups: dict[tuple[str, float], str] = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            if int(row["burnin"]) != CLASSIFY_BURNIN:
                continue
            groups[(row["rule_name"], float(row["p_init"]))] = _classify(
                float(row["density"]), float(row["activity_last8"])
            )
    return groups


GROUPS = load_groups() if os.path.exists(METRICS) else {}


def group_of(rule_name: str, p_init: float = 0.5) -> str:
    return GROUPS.get((rule_name, float(p_init)), "unknown")


if __name__ == "__main__":
    by_rule: dict[str, list[str]] = {}
    for (rule, p), g in sorted(GROUPS.items()):
        by_rule.setdefault(rule, []).append(f"p={p}:{g}")
    print(f"Observed groups at burn-in {CLASSIFY_BURNIN} (32x32 torus)\n")
    for rule, entries in by_rule.items():
        print(f"  {rule:<26} " + "  ".join(entries))
