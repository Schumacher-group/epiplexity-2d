"""Assemble the round-two score tables into results2d/TABLES_ROUND2.md."""

from __future__ import annotations

import csv
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from observed_groups2 import group_of

RESULTS = os.path.join(_HERE, "..", "results2d")


def read(name: str) -> list[dict] | None:
    path = os.path.join(RESULTS, name)
    return list(csv.DictReader(open(path))) if os.path.exists(path) else None


def score_table(rows: list[dict], title: str, out: list[str]) -> None:
    burnins = sorted({int(r["burnin"]) for r in rows})
    out.append(f"\n### {title}\n")
    out.append("| rule | observed group | " +
               " | ".join(f"burn-in {b}" for b in burnins) + " |")
    out.append("|" + "---|" * (len(burnins) + 2))
    names = list(dict.fromkeys(r["rule_name"] for r in rows))
    for name in names:
        cells = []
        for b in burnins:
            match = [r for r in rows
                     if r["rule_name"] == name and int(r["burnin"]) == b]
            cells.append(
                f"{float(match[0]['epiplexity_mean']):.2f} ± "
                f"{float(match[0]['epiplexity_std']):.2f}" if match else "—")
        out.append(f"| {name} | {group_of(name)} | " + " | ".join(cells) + " |")


def main() -> None:
    out: list[str] = ["# Round-two score tables",
                      "",
                      "All values are mean ± sd over 10 independent draws "
                      "(reservoir weights and input ensemble both resampled), "
                      "N = 512 samples, initial density p = 0.5, ridge λ = 0.03. "
                      "Groups are the observed classification from A4 "
                      "(see `observed_groups2.py`).",
                      "",
                      "**The score is not sample-count invariant** — it falls "
                      "as N rises (ridge finite-sample bias: Life at 32×32/64ch, "
                      "τ=32, burn-in 128 scores 20.2 at N=128, 18.6 at N=256, "
                      "17.3 at N=512). Absolute values are comparable only at "
                      "fixed N; the ordering was stable across all three.",
                      ]

    for fname, title in [
        ("a1_32c64_tau32.csv", "A1 — 32×32 torus, 64 channels, τ = 32 (primary)"),
        ("a1_32c64_tau16.csv", "A1 — 32×32 torus, 64 channels, τ = 16"),
        ("scores_2d_32c64.csv", "A1 — 32×32 torus, 64 channels, τ = 8 (round one)"),
        ("a1_16c64_tau32.csv", "A1 — 16×16 torus, 64 channels, τ = 32"),
        ("a1_32c16_tau32.csv", "A1 — 32×32 torus, 16 channels, τ = 32"),
    ]:
        rows = read(fname)
        if rows:
            score_table(rows, title, out)

    static = read("a3_static_textures.csv")
    if static:
        out.append("\n### A3 — static ensembles (target = state repeated τ = 32 times)\n")
        out.append("| ensemble | kind | density | epiplexity |")
        out.append("|---|---|---|---|")
        for r in sorted(static, key=lambda r: -float(r["epiplexity_mean"])):
            out.append(f"| {r['ensemble']} | {r['kind']} | {float(r['density']):.3f} "
                       f"| {float(r['epiplexity_mean']):.2f} ± "
                       f"{float(r['epiplexity_std']):.2f} |")

    finite = read("a6_finite_size.csv")
    if finite:
        sizes = sorted({int(r["size"]) for r in finite})
        out.append("\n### A6 — finite-size law (64ch, τ = 32, burn-in 128)\n")
        out.append("| rule | observed group | " +
                   " | ".join(f"L = {s}" for s in sizes) + " |")
        out.append("|" + "---|" * (len(sizes) + 2))
        for name in dict.fromkeys(r["rule_name"] for r in finite):
            cells = []
            for s in sizes:
                m = [r for r in finite
                     if r["rule_name"] == name and int(r["size"]) == s]
                cells.append(f"{float(m[0]['epiplexity_mean']):.2f} ± "
                             f"{float(m[0]['epiplexity_std']):.2f}" if m else "—")
            out.append(f"| {name} | {group_of(name)} | " + " | ".join(cells) + " |")

    crit = read("a2_criticality.csv")
    if crit:
        burnins = sorted({int(r["burnin"]) for r in crit})
        out.append("\n### A2 — per-rule criticality χ (measured on each rule's own states)\n")
        out.append("| rule | " + " | ".join(f"χ @ burn-in {b}" for b in burnins) +
                   " | gain for χ=1 (burn-in 128) |")
        out.append("|" + "---|" * (len(burnins) + 2))
        for name in dict.fromkeys(r["rule_name"] for r in crit):
            cells = []
            for b in burnins:
                m = [r for r in crit
                     if r["rule_name"] == name and int(r["burnin"]) == b]
                cells.append(f"{float(m[0]['chi_mean']):.3f}" if m else "—")
            g = [r for r in crit
                 if r["rule_name"] == name and int(r["burnin"]) == 128]
            gain = f"{float(g[0]['gain_mean']):.2f}" if g else "—"
            out.append(f"| {name} | " + " | ".join(cells) + f" | {gain} |")

        out.append("\n### A2 — ranking before vs after gain renormalisation "
                   "(burn-in 128)\n")
        out.append("| rule | χ (gain 1) | score, default | score, χ=1 renormalised |")
        out.append("|---|---|---|---|")
        sub = sorted([r for r in crit if int(r["burnin"]) == 128],
                     key=lambda r: -float(r["score_default_mean"]))
        for r in sub:
            out.append(f"| {r['rule_name']} | {float(r['chi_mean']):.3f} | "
                       f"{float(r['score_default_mean']):.2f} ± "
                       f"{float(r['score_default_std']):.2f} | "
                       f"{float(r['score_renorm_mean']):.2f} ± "
                       f"{float(r['score_renorm_std']):.2f} |")

    draws = read("a5_draws.csv")
    if draws:
        import numpy as np
        out.append("\n### A5 — 100-draw means (32×32, 64ch, τ = 32)\n")
        burnins = sorted({int(r["burnin"]) for r in draws})
        out.append("| rule | observed group | " +
                   " | ".join(f"burn-in {b}" for b in burnins) + " |")
        out.append("|" + "---|" * (len(burnins) + 2))
        for name in dict.fromkeys(r["rule_name"] for r in draws):
            cells = []
            for b in burnins:
                v = np.array([float(r["epiplexity"]) for r in draws
                              if r["rule_name"] == name and int(r["burnin"]) == b
                              and r["setting"] == "32x32_c64"])
                cells.append(f"{v.mean():.2f} ± {v.std():.2f}" if v.size else "—")
            out.append(f"| {name} | {group_of(name)} | " + " | ".join(cells) + " |")

    bimodal = read("a7_bimodality_control.csv")
    if bimodal:
        out.append("\n### A7 — bimodality control (burn-in 128, all subsets at "
                   "matched N = 128)\n")
        out.append("| rule | subset | mean subset size | epiplexity |")
        out.append("|---|---|---|---|")
        for r in bimodal:
            out.append(f"| {r['rule_name']} | {r['subset']} | "
                       f"{float(r['mean_subset_size']):.0f} | "
                       f"{float(r['epiplexity_mean']):.2f} ± "
                       f"{float(r['epiplexity_std']):.2f} |")

    metrics = read(os.path.join("rollouts_density", "rollout_density_metrics.csv"))
    if metrics:
        out.append("\n### A4 — observed behaviour by initial density "
                   "(32×32, activity = fraction of cells changing per step, "
                   "last 8 steps of a 32-step window)\n")
        densities = sorted({float(r["p_init"]) for r in metrics})
        out.append("| rule | " + " | ".join(f"p = {p}" for p in densities) + " |")
        out.append("|" + "---|" * (len(densities) + 1))
        for name in dict.fromkeys(r["rule_name"] for r in metrics):
            cells = []
            for p in densities:
                m = [r for r in metrics if r["rule_name"] == name
                     and float(r["p_init"]) == p and int(r["burnin"]) == 128]
                if m:
                    cells.append(f"{group_of(name, p)} "
                                 f"(act {float(m[0]['activity_last8']):.3f}, "
                                 f"dens {float(m[0]['density']):.2f})")
                else:
                    cells.append("—")
            out.append(f"| {name} | " + " | ".join(cells) + " |")

    path = os.path.join(RESULTS, "TABLES_ROUND2.md")
    with open(path, "w") as f:
        f.write("\n".join(out) + "\n")
    print(f"wrote {path} ({len(out)} lines)")


if __name__ == "__main__":
    main()
