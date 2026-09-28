"""C9: does the ranking's agreement with Wolfram class survive width 63?

The paper's headline is not rule 110's position but the ranking's agreement
with the classical complexity classification. Since two additive rules are
pinned at exactly zero by the power-of-two ring at width 64 (C3), that
agreement statistic has to be recomputed at width 63 before the artifact can be
called harmless.

Wolfram classes are taken from the authors' own table in
src/plot/eca.py (WOLFRAM_CLASS), which covers the rules appearing in their
combined figure; rules outside it are excluded rather than guessed.
"""

from __future__ import annotations

import csv
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_SRC = os.path.join(_HERE, "..", "learnable-novelty", "src")
for _p in (_HERE, _REPO_SRC):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from plot.eca import WOLFRAM_CLASS  # the authors' own class table

RESULTS = os.path.join(_HERE, "..", "results2d")
STEP0 = os.path.join(_HERE, "..", "learnable-novelty", "results", "eca",
                     "eca_reservoir_scores.csv")


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def load_scores():
    w64 = {int(r["rule"]): float(r["reservoir_epiplexity"])
           for r in csv.DictReader(open(STEP0))
           if r.get("rule", "").strip().isdigit()}
    w63 = {}
    for r in csv.DictReader(open(os.path.join(RESULTS, "c3_eca_w63.csv"))):
        if int(r["burnin"]) == 1000:
            w63[int(r["rule"])] = float(r["epiplexity_mean"])
    return w64, w63


def main():
    w64, w63 = load_scores()
    rules = sorted(set(w64) & set(w63) & set(WOLFRAM_CLASS))
    cls = np.array([WOLFRAM_CLASS[r] for r in rules])
    s64 = np.array([w64[r] for r in rules])
    s63 = np.array([w63[r] for r in rules])
    print(f"{len(rules)} rules carry a Wolfram class in the authors' table: "
          f"{rules}\n")
    print(f"class counts: " +
          ", ".join(f"class {c}: {int((cls==c).sum())}" for c in sorted(set(cls))))

    lines = ["# C9: Wolfram-class agreement at width 64 and width 63", "",
             f"Classes from the authors' own `WOLFRAM_CLASS` table "
             f"(`src/plot/eca.py`), which covers {len(rules)} of the 88 rules. "
             f"Burn-in 1000, all other settings as published.", "",
             "| statistic | width 64 (published) | width 63 |", "|---|---|---|"]

    print(f"\n{'statistic':<44}{'width 64':>12}{'width 63':>12}")
    rho64, rho63 = spearman(s64, cls), spearman(s63, cls)
    print(f"{'Spearman rho(score, Wolfram class)':<44}{rho64:>12.3f}{rho63:>12.3f}")
    lines.append(f"| Spearman ρ(score, Wolfram class) | {rho64:.3f} | {rho63:.3f} |")

    for c in sorted(set(cls)):
        m64, m63 = s64[cls == c].mean(), s63[cls == c].mean()
        print(f"{'mean score, class ' + str(c):<44}{m64:>12.2f}{m63:>12.2f}")
        lines.append(f"| mean score, class {c} | {m64:.2f} | {m63:.2f} |")

    # class-4 vs class-3 separation: the paper's substantive claim
    for lo, hi in ((3, 4), (2, 4), (2, 3)):
        d64 = s64[cls == hi].mean() - s64[cls == lo].mean()
        d63 = s63[cls == hi].mean() - s63[cls == lo].mean()
        print(f"{f'mean class {hi} - mean class {lo}':<44}{d64:>12.2f}{d63:>12.2f}")
        lines.append(f"| mean class {hi} − mean class {lo} | {d64:+.2f} | {d63:+.2f} |")

    # top-k purity: are class-4 rules at the top?
    for k in (4, 8):
        t64 = [rules[i] for i in np.argsort(-s64)[:k]]
        t63 = [rules[i] for i in np.argsort(-s63)[:k]]
        p64 = np.mean([WOLFRAM_CLASS[r] == 4 for r in t64])
        p63 = np.mean([WOLFRAM_CLASS[r] == 4 for r in t63])
        print(f"{f'fraction class 4 in top {k}':<44}{p64:>12.2f}{p63:>12.2f}")
        lines.append(f"| fraction class 4 in top {k} | {p64:.2f} | {p63:.2f} |")
        print(f"{'   top ' + str(k) + ' rules':<44}{str(t64):>12}  {str(t63)}")

    lines += ["", "## Ranking of the classified rules", "",
              "| rank | width 64 (rule, class) | width 63 (rule, class) |",
              "|---|---|---|"]
    o64, o63 = np.argsort(-s64), np.argsort(-s63)
    for i in range(len(rules)):
        a, b = rules[o64[i]], rules[o63[i]]
        lines.append(f"| {i+1} | {a} (class {WOLFRAM_CLASS[a]}, {s64[o64[i]]:.1f}) "
                     f"| {b} (class {WOLFRAM_CLASS[b]}, {s63[o63[i]]:.1f}) |")

    with open(os.path.join(RESULTS, "c9_wolfram_agreement.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nwrote c9_wolfram_agreement.md")


if __name__ == "__main__":
    main()
