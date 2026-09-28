"""A5 stage 2: hierarchical Bayesian model of the 100-draw scores.

Replaces round one's "do mean +/- 1 sd bars overlap?" test with a posterior for
the contrasts of interest.

Model (partial pooling, rules nested in behavioural classes):

    score[i] ~ Normal(mu[i], sigma_class[class[i]])
    mu[i]    = class_effect[class[i]]
             + rule_effect[rule[i]]                    (centred on its class)
             + burnin_effect[class[i], burnin[i]]      (class-level profile)
             + rule_burnin_effect[rule[i], burnin[i]]  (rule-level deviation)
             + config_effect[config[i]]

    class_effect       ~ Normal(grand_mean, tau_class)
    rule_effect        ~ Normal(0, tau_rule)          non-centred
    burnin_effect      ~ Normal(0, tau_burnin)        per class x burn-in
    rule_burnin_effect ~ Normal(0, tau_rule_burnin)   per rule x burn-in
    config_effect      ~ Normal(0, tau_config)

Burn-in enters as a per-class effect, not a global one, because the classes
respond to burn-in in opposite directions (frozen rules collapse, Day & Night
climbs). A single global burn-in slope would average that away.

The rule x burn-in interaction is required, not optional: rules within a class
peak at different burn-ins (Coral at 32, Diamoeba at 128, and Diamoeba then
crashes by 1000 while Coral decays smoothly). Without it the class-level
profile is a poor summary and the fitted "best rule of class c at burn-in b"
does not match the observed data.

Reported: posteriors for complex - chaotic and complex - ordered, both marginal
and per burn-in, with 94% HDIs, plus the Life-specific contrasts (Life is the
rule the pre-registered criteria are about, and partial pooling shrinks it
toward its class, so the class contrast alone would not answer the question).
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

import arviz as az
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from observed_groups2 import group_of  # noqa: E402

RESULTS = os.path.join(_HERE, "..", "results2d")
CLASSES = ["complex", "chaotic", "coarsening", "frozen", "dead"]


def load_draws(csv_name: str, drop_dead: bool = True,
               only_config: str | None = None) -> dict:
    path = os.path.join(RESULTS, csv_name)
    rows = list(csv.DictReader(open(path)))
    records = []
    for r in rows:
        if only_config is not None and r["setting"] != only_config:
            continue
        group = group_of(r["rule_name"], float(r["p_init"]))
        if group == "unknown":
            continue
        if drop_dead and group == "dead":
            continue
        records.append({
            "score": float(r["epiplexity"]),
            "rule": r["rule_name"],
            "class": group,
            "burnin": int(r["burnin"]),
            "config": r["setting"],
        })
    rules = sorted({r["rule"] for r in records})
    burnins = sorted({r["burnin"] for r in records})
    configs = sorted({r["config"] for r in records})
    classes = [c for c in CLASSES if any(r["class"] == c for r in records)]
    rule_class = {}
    for r in records:
        rule_class[r["rule"]] = r["class"]
    return {
        "score": np.array([r["score"] for r in records]),
        "rule_idx": np.array([rules.index(r["rule"]) for r in records]),
        "class_idx": np.array([classes.index(r["class"]) for r in records]),
        "burnin_idx": np.array([burnins.index(r["burnin"]) for r in records]),
        "config_idx": np.array([configs.index(r["config"]) for r in records]),
        "rule_to_class": np.array([classes.index(rule_class[r]) for r in rules]),
        "rules": rules, "classes": classes, "burnins": burnins, "configs": configs,
    }


def model(score, rule_idx, class_idx, burnin_idx, config_idx, rule_to_class,
          n_rules, n_classes, n_burnins, n_configs, y=None):
    grand = numpyro.sample("grand_mean", dist.Normal(10.0, 10.0))
    tau_class = numpyro.sample("tau_class", dist.HalfNormal(10.0))
    tau_rule = numpyro.sample("tau_rule", dist.HalfNormal(5.0))
    tau_burnin = numpyro.sample("tau_burnin", dist.HalfNormal(5.0))
    tau_rule_burnin = numpyro.sample("tau_rule_burnin", dist.HalfNormal(5.0))
    tau_config = numpyro.sample("tau_config", dist.HalfNormal(5.0))

    with numpyro.plate("classes", n_classes):
        z_class = numpyro.sample("z_class", dist.Normal(0, 1))
        sigma = numpyro.sample("sigma", dist.HalfNormal(5.0))
    class_effect = numpyro.deterministic("class_effect", grand + tau_class * z_class)

    with numpyro.plate("rules", n_rules):
        z_rule = numpyro.sample("z_rule", dist.Normal(0, 1))
    rule_effect = numpyro.deterministic("rule_effect", tau_rule * z_rule)

    z_burnin = numpyro.sample(
        "z_burnin", dist.Normal(0, 1).expand((n_classes, n_burnins)).to_event(2))
    burnin_effect = numpyro.deterministic("burnin_effect", tau_burnin * z_burnin)

    z_rule_burnin = numpyro.sample(
        "z_rule_burnin", dist.Normal(0, 1).expand((n_rules, n_burnins)).to_event(2))
    rule_burnin_effect = numpyro.deterministic(
        "rule_burnin_effect", tau_rule_burnin * z_rule_burnin)

    with numpyro.plate("configs", n_configs):
        z_config = numpyro.sample("z_config", dist.Normal(0, 1))
    config_effect = numpyro.deterministic("config_effect", tau_config * z_config)

    mu = (class_effect[class_idx] + rule_effect[rule_idx]
          + burnin_effect[class_idx, burnin_idx]
          + rule_burnin_effect[rule_idx, burnin_idx]
          + config_effect[config_idx])
    numpyro.sample("obs", dist.Normal(mu, sigma[class_idx]), obs=y)


def _hdi(samples, prob: float = 0.94) -> tuple[float, float]:
    """94% HDI, across the arviz 0.x (`hdi_prob=`) / 1.x (`prob=`) rename."""
    try:
        lo, hi = az.hdi(np.asarray(samples), prob=prob)
    except TypeError:
        lo, hi = az.hdi(np.asarray(samples), hdi_prob=prob)
    return float(lo), float(hi)


def _worst(diagnostic, how: str) -> float:
    """Extreme value of an arviz diagnostic, across arviz 0.x / 1.x return types.

    arviz 1.x returns a DataTree (with a 'posterior' group); 0.x returns a
    Dataset exposing .to_array().
    """
    dataset = getattr(diagnostic, "posterior", diagnostic)
    dataset = getattr(dataset, "dataset", dataset)
    values = [np.asarray(dataset[name].values) for name in dataset.data_vars]
    flat = np.concatenate([v.ravel() for v in values])
    flat = flat[np.isfinite(flat)]
    return float(flat.max() if how == "max" else flat.min())


def summarize(idata, data, out_prefix: str) -> None:
    post = idata.posterior
    classes, rules, burnins = data["classes"], data["rules"], data["burnins"]
    ci = post["class_effect"].values.reshape(-1, len(classes))
    be = post["burnin_effect"].values.reshape(-1, len(classes), len(burnins))
    re = post["rule_effect"].values.reshape(-1, len(rules))
    rbe = post["rule_burnin_effect"].values.reshape(-1, len(rules), len(burnins))

    lines = []

    def hdi_line(label, samples):
        lo, hi = _hdi(samples)
        p_pos = float((np.asarray(samples) > 0).mean())
        lines.append(f"| {label} | {np.mean(samples):+.2f} | [{lo:+.2f}, {hi:+.2f}] "
                     f"| {p_pos:.3f} |")

    lines.append("### Class-level contrasts (marginal over burn-in and config)\n")
    lines.append("| contrast | posterior mean | 94% HDI | P(>0) |")
    lines.append("|---|---|---|---|")
    ic = {c: i for i, c in enumerate(classes)}
    marg = {c: ci[:, ic[c]] + be[:, ic[c], :].mean(axis=1) for c in classes}
    for other in ("chaotic", "coarsening", "frozen"):
        if other in ic and "complex" in ic:
            hdi_line(f"complex - {other}", marg["complex"] - marg[other])

    lines.append("\n### Class contrasts per burn-in\n")
    lines.append("| burn-in | contrast | posterior mean | 94% HDI | P(>0) |")
    lines.append("|---|---|---|---|---|")
    for b_i, b in enumerate(burnins):
        for other in ("chaotic", "coarsening", "frozen"):
            if other not in ic or "complex" not in ic:
                continue
            diff = ((ci[:, ic["complex"]] + be[:, ic["complex"], b_i])
                    - (ci[:, ic[other]] + be[:, ic[other], b_i]))
            lo, hi = _hdi(diff)
            lines.append(f"| {b} | complex - {other} | {diff.mean():+.2f} | "
                         f"[{lo:+.2f}, {hi:+.2f}] | {(diff > 0).mean():.3f} |")

    # Life-specific contrasts: the pre-registered criteria are about Life itself.
    if "Life (B3/S23)" in rules:
        life = rules.index("Life (B3/S23)")
        lines.append("\n### Life vs the best rule of each other class, per burn-in\n")
        lines.append("| burn-in | comparison | posterior mean | 94% HDI | P(>0) |")
        lines.append("|---|---|---|---|---|")
        rule_class = data["rule_to_class"]
        for b_i, b in enumerate(burnins):
            life_mu = (ci[:, ic["complex"]] + re[:, life]
                       + be[:, ic["complex"], b_i] + rbe[:, life, b_i])
            for other in ("chaotic", "coarsening", "frozen"):
                if other not in ic:
                    continue
                members = [i for i in range(len(rules)) if rule_class[i] == ic[other]]
                if not members:
                    continue
                other_mu = np.stack(
                    [ci[:, ic[other]] + re[:, m] + be[:, ic[other], b_i]
                     + rbe[:, m, b_i] for m in members], axis=1).max(axis=1)
                diff = life_mu - other_mu
                lo, hi = _hdi(diff)
                lines.append(f"| {b} | Life - best {other} | {diff.mean():+.2f} | "
                             f"[{lo:+.2f}, {hi:+.2f}] | {(diff > 0).mean():.3f} |")

    text = "\n".join(lines)
    with open(os.path.join(RESULTS, f"{out_prefix}_contrasts.md"), "w") as f:
        f.write(f"# A5 hierarchical model: posterior contrasts\n\n{text}\n")
    print(text)

    try:
        summary = az.summary(idata, var_names=["grand_mean", "tau_class",
                                               "tau_rule", "tau_burnin",
                                               "tau_rule_burnin", "tau_config",
                                               "sigma"])
        print("\n", summary)
        summary.to_csv(os.path.join(RESULTS, f"{out_prefix}_params.csv"))
    except Exception as exc:  # arviz API drift; contrasts above are the result
        print(f"\n(param summary table unavailable: {exc})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws-csv", type=str, default="a5_draws.csv")
    ap.add_argument("--out-prefix", type=str, default="a5")
    ap.add_argument("--samples", type=int, default=2000)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--chains", type=int, default=4)
    ap.add_argument("--only-config", type=str, default=None,
                    help="fit a single configuration (e.g. 32x32_c64). The "
                         "additive-config assumption fails for rules whose "
                         "behaviour changes qualitatively with board size.")
    args = ap.parse_args()

    numpyro.set_host_device_count(args.chains)
    data = load_draws(args.draws_csv, only_config=args.only_config)
    print(f"{len(data['score'])} draw rows | rules={len(data['rules'])} "
          f"classes={data['classes']} burnins={data['burnins']} "
          f"configs={data['configs']}")

    kernel = NUTS(model, target_accept_prob=0.95)
    mcmc = MCMC(kernel, num_warmup=args.warmup, num_samples=args.samples,
                num_chains=args.chains, progress_bar=False)
    mcmc.run(
        jax.random.PRNGKey(0),
        score=None,
        rule_idx=jnp.array(data["rule_idx"]),
        class_idx=jnp.array(data["class_idx"]),
        burnin_idx=jnp.array(data["burnin_idx"]),
        config_idx=jnp.array(data["config_idx"]),
        rule_to_class=jnp.array(data["rule_to_class"]),
        n_rules=len(data["rules"]), n_classes=len(data["classes"]),
        n_burnins=len(data["burnins"]), n_configs=len(data["configs"]),
        y=jnp.array(data["score"]),
    )
    idata = az.from_numpyro(mcmc)
    print(f"\nconvergence: max R-hat = {_worst(az.rhat(idata), 'max'):.4f}, "
          f"min ESS = {_worst(az.ess(idata), 'min'):.0f}")
    idata.to_netcdf(os.path.join(RESULTS, f"{args.out_prefix}_posterior.nc"))
    summarize(idata, data, args.out_prefix)


if __name__ == "__main__":
    main()
