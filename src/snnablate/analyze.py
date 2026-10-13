"""Factorial analysis of a finished grid.

Main effect of Mi: mean over runs with Mi on minus mean with Mi off (averaged over the others).
Interaction of Mi x Mj: "two together vs. the sum of each", i.e.
    y(Mi+Mj) - y(Mi) - y(Mj) + y(base), averaged over the third mechanism.
Every estimate is computed per seed (all 8 variants of a seed share data order and initial
weights), then summarised with a 95% bootstrap interval over seeds, a 95% t-interval (the percentile
bootstrap runs too narrow with only ~5 seeds, so read the wider of the two) and a one-sample t-test,
Holm-corrected across the 7 effects. P(improvement) is the paired probability that a variant beats
the baseline (Agarwal et al., 2021).
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from scipy import stats

MECHS = ("m1", "m2", "m3")
EFFECTS = [("m1",), ("m2",), ("m3",), ("m1", "m2"), ("m1", "m3"), ("m2", "m3"), ("m1", "m2", "m3")]


def load_runs(run_dir: str | Path) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(Path(run_dir).glob("*.json"))]


def value(run: dict, metric: str, split: str = "test") -> float:
    return float(run[split][metric])


def effect_name(effect) -> str:
    return " x ".join(m.upper() for m in effect)


def per_seed_effects(runs: list[dict], metric: str, split: str = "test") -> dict[int, dict[tuple, float]]:
    """{seed: {effect: estimate}} for seeds that have all 8 factorial variants (placebos ignored)."""
    cells: dict[int, dict[tuple, float]] = {}
    for r in runs:
        if r.get("m1_placebo") or r.get("m3_placebo") or r.get("spike_reg"):
            continue
        cells.setdefault(r["seed"], {})[tuple(int(r[m]) for m in MECHS)] = value(r, metric, split)
    out = {}
    for seed, grid in cells.items():
        if len(grid) != 8:
            continue
        est = {}
        for eff in EFFECTS:
            idx = [MECHS.index(m) for m in eff]
            # Yates contrast: sign = product over the effect's factors of (+1 on, -1 off)
            contrast = sum(np.prod([1 if lv[i] else -1 for i in idx]) * y for lv, y in grid.items())
            # main effect = contrast / 4 (mean difference); k-way interaction = contrast / 4 * 2^(k-1),
            # which equals the difference of differences averaged over the remaining factors
            est[eff] = contrast / 4 * 2 ** (len(eff) - 1)
        out[seed] = est
    return out


def bootstrap_ci(values: np.ndarray, n_boot: int = 10_000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = rng.choice(values, size=(n_boot, len(values)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def t_ci(values: np.ndarray) -> tuple[float, float]:
    m, se = float(values.mean()), float(stats.sem(values))
    if se == 0:
        return m, m
    lo, hi = stats.t.interval(0.95, len(values) - 1, loc=m, scale=se)
    return float(lo), float(hi)


def tost(diffs: np.ndarray, margin: float) -> float:
    """Equivalence test: p-value for "the mean difference lies within +-margin" (two one-sided t-tests).

    Small p means the two arms are equivalent within the margin; it is the larger of the two one-sided p's.
    """
    lower = stats.ttest_1samp(diffs, -margin, alternative="greater").pvalue
    upper = stats.ttest_1samp(diffs, margin, alternative="less").pvalue
    return float(max(lower, upper))


def holm(pvalues: list[float]) -> list[float]:
    order = np.argsort(pvalues)
    adjusted, running = np.empty(len(pvalues)), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted.tolist()


def factorial_table(runs: list[dict], metric: str = "acc", split: str = "test") -> list[dict]:
    per_seed = per_seed_effects(runs, metric, split)
    if len(per_seed) < 2:
        raise ValueError(f"need >= 2 seeds with all 8 variants; have {len(per_seed)}")
    rows, pvals = [], []
    for eff in EFFECTS:
        v = np.array([per_seed[s][eff] for s in sorted(per_seed)])
        p = float(stats.ttest_1samp(v, 0.0).pvalue) if v.std() > 0 else (0.0 if v.mean() != 0 else 1.0)
        lo, hi = bootstrap_ci(v)
        rows.append({"effect": effect_name(eff), "estimate": float(v.mean()), "ci95": (lo, hi), "ci95_t": t_ci(v), "p": p, "n_seeds": len(v)})
        pvals.append(p)
    for row, p_adj in zip(rows, holm(pvals)):
        row["p_holm"] = p_adj
    return rows


def paired_comparison(runs: list[dict], a: str, b: str, metric: str = "acc", split: str = "test") -> dict | None:
    """Variant a vs b on seeds where both exist: mean difference, 95% CI and P(a > b)."""
    by = {}
    for r in runs:
        by.setdefault(r["variant"], {})[r["seed"]] = value(r, metric, split)
    seeds = sorted(set(by.get(a, {})) & set(by.get(b, {})))
    if not seeds:
        return None
    d = np.array([by[a][s] - by[b][s] for s in seeds])
    return {"a": a, "b": b, "mean_diff": float(d.mean()), "ci95": bootstrap_ci(d), "ci95_t": t_ci(d),
            "p_improvement": float(np.mean((d > 0) + 0.5 * (d == 0))), "n_seeds": len(seeds)}


def _fmt(ci, scale) -> str:
    return f"   [{ci[0] * scale:>8.2f}, {ci[1] * scale:>8.2f}]"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", nargs="?", default="results/runs")
    ap.add_argument("--metric", default="acc", help="acc, eff_synaptic_ops, activation_sparsity, ...")
    ap.add_argument("--split", default="test", choices=["test", "val"])
    args = ap.parse_args(argv)
    runs = load_runs(args.run_dir)
    scale = 100 if args.metric.startswith("acc") else 1
    print(f"{len(runs)} runs; metric = {args.split} {args.metric}" + (" (points)" if scale == 100 else ""))
    print(f"\n{'effect':<14}{'estimate':>10}{'bootstrap 95% CI':>22}{'t 95% CI':>22}{'p (Holm)':>11}")
    for r in factorial_table(runs, args.metric, args.split):
        print(f"{r['effect']:<14}{r['estimate'] * scale:>10.2f}{_fmt(r['ci95'], scale)}{_fmt(r['ci95_t'], scale)}{r['p_holm']:>11.3f}")
    print(f"\n{'comparison':<22}{'mean diff':>10}{'bootstrap 95% CI':>22}{'t 95% CI':>22}{'P(a>b)':>9}")
    variants = sorted({r["variant"] for r in runs})
    # every variant vs base, and every placebo run vs its real counterpart (e.g. M1+M2 vs M1P+M2)
    pairs = [(v, "base") for v in variants if v != "base"] + [(v.replace("P", ""), v) for v in variants if "P" in v]
    for a, b in pairs:
        c = paired_comparison(runs, a, b, args.metric, args.split)
        if c:
            print(f"{a + ' vs ' + b:<22}{c['mean_diff'] * scale:>10.2f}{_fmt(c['ci95'], scale)}{_fmt(c['ci95_t'], scale)}{c['p_improvement']:>9.2f}")


if __name__ == "__main__":
    main()
