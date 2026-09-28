# Reservoir epiplexity in 2D

Replication and 2D extension of the reservoir epiplexity estimator of Zhang & Levin
(`Intelligence from Learnable Novelty`).

- `exp2d/`: experiment, analysis and figure scripts (2D Life-like rules, 1D controls)
- `results2d/`: result tables (CSV/Markdown), posterior samples and figures; `FINDINGS.md` is the running write-up
- `paper_draft/`: paper draft and main/supplementary figures (`exp2d/paper_figures.py` regenerates `paper_draft/figures/`)
- `*.log`: run logs

## Upstream dependency

The estimator and 1D code come from the authors' repository, which is not vendored here:

```bash
git clone https://github.com/Zhangyanbo/learnable-novelty
git -C learnable-novelty checkout 22541fa076c8dc11e182c5d611a1beec11662ad1
git -C learnable-novelty apply ../patches/learnable-novelty-wolfram-class-43.patch
```

The patch adds rule 43 (as class II) to the authors' `WOLFRAM_CLASS` table in
`src/plot/eca.py`; upstream classifies 19 rules. Class-agreement statistics in this
repository were computed with the patched 20-rule table.
