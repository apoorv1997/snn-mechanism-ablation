"""Print the markdown result tables used in notes.md, straight from the run files.

    python -m snnablate.tables [--grid results/runs] [--confirm results/confirm] [--confirm2 results/confirm2]

A folder that does not exist is skipped. Accuracy is in %, ops in millions per test sample.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .analyze import factorial_table, load_runs

ORDER = ["base", "M1", "M2", "M3", "M1+M2", "M1+M3", "M2+M3", "M1+M2+M3", "M1P", "M3P", "M1P+M2"]


def by_variant(runs: list[dict]) -> dict[str, dict[int, dict]]:
    out = {}
    for r in runs:
        out.setdefault(r["variant"], {})[r["seed"]] = r
    return out


def ordered(variants) -> list[str]:
    known = [v for v in ORDER if v in variants]
    return known + sorted(v for v in variants if v not in ORDER)


def summary_table(by: dict, title: str) -> list[str]:
    lines = [f"**{title}**", "",
             "| variant | test acc | best val | unseen spk | seen spk | eff. syn. ops | energy (µJ) "
             "| act. sparsity | hidden spikes | best epoch |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for v in ordered(by):
        runs = list(by[v].values())

        def mean(get):
            return float(np.mean([get(r) for r in runs]))

        lines.append(
            f"| {v} | {mean(lambda r: r['test']['acc']) * 100:.1f} | {mean(lambda r: r['val']['acc']) * 100:.1f} "
            f"| {mean(lambda r: r['test']['acc_unseen_speakers']) * 100:.1f} "
            f"| {mean(lambda r: r['test']['acc_seen_speakers']) * 100:.1f} "
            f"| {mean(lambda r: r['test']['eff_synaptic_ops']) / 1e6:.2f}M "
            f"| {mean(lambda r: r['test']['energy_pj']) / 1e6:.2f} "
            f"| {mean(lambda r: r['test']['activation_sparsity']):.3f} "
            f"| {mean(lambda r: r['test']['hidden_spikes']):.0f} | {mean(lambda r: r['best_epoch']):.1f} |")
    return lines


def per_seed_table(by: dict, metric: str, scale: float, digits: int, title: str) -> list[str]:
    seeds = sorted({s for runs in by.values() for s in runs})
    lines = [f"**{title}**", "",
             "| variant | " + " | ".join(f"s{s}" for s in seeds) + " | mean ± SD |",
             "|---" * (len(seeds) + 2) + "|"]
    for v in ordered(by):
        values = np.array([by[v][s]["test"][metric] * scale if s in by[v] else np.nan for s in seeds])
        cells = " | ".join("-" if np.isnan(x) else f"{x:.{digits}f}" for x in values)
        present = values[~np.isnan(values)]
        sd = f"{present.std(ddof=1):.{digits}f}" if len(present) > 1 else "-"  # no spread from one seed
        lines.append(f"| {v} | {cells} | {present.mean():.{digits}f} ± {sd} |")
    return lines


def factorial_section(runs: list[dict], metric: str, scale: float, unit: str) -> list[str]:
    lines = [f"**Factorial effects on test {metric} ({unit}; Holm over 7 effects)**", "",
             "| effect | estimate | bootstrap 95% CI | t 95% CI | p | p (Holm) |",
             "|---|---|---|---|---|---|"]
    for r in factorial_table(runs, metric):
        b, t = r["ci95"], r["ci95_t"]
        lines.append(f"| {r['effect']} | {r['estimate'] * scale:+.2f} | [{b[0] * scale:+.2f}, {b[1] * scale:+.2f}] "
                     f"| [{t[0] * scale:+.2f}, {t[1] * scale:+.2f}] | {r['p']:.3f} | {r['p_holm']:.3f} |")
    return lines


def run_set_tables(runs: list[dict], name: str) -> list[str]:
    """Summary and per-seed tables for one folder of runs."""
    by = by_variant(runs)
    sections = [summary_table(by, f"{name}: mean over seeds (test split; ops and energy per test sample)"),
                per_seed_table(by, "acc", 100, 1, f"{name}: test accuracy (%) per seed"),
                per_seed_table(by, "acc_unseen_speakers", 100, 1, f"{name}: unseen-speaker test accuracy (%) per seed"),
                per_seed_table(by, "eff_synaptic_ops", 1e-6, 2, f"{name}: effective synaptic ops (millions) per seed")]
    return [line for section in sections for line in section + [""]]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grid", default="results/runs")
    ap.add_argument("--confirm", default="results/confirm")
    ap.add_argument("--confirm2", default="results/confirm2")
    args = ap.parse_args(argv)

    out = []
    if Path(args.grid).exists():
        grid = load_runs(args.grid)
        out += run_set_tables(grid, "Grid")
        for metric, scale, unit in (("acc", 100, "points"), ("acc_unseen_speakers", 100, "points"),
                                    ("eff_synaptic_ops", 1e-6, "millions of ops"),
                                    ("activation_sparsity", 100, "percentage points")):
            out += factorial_section(grid, metric, scale, unit) + [""]
    for folder, name in ((args.confirm, "Confirmation 1"), (args.confirm2, "Confirmation 2")):
        if Path(folder).exists():
            out += run_set_tables(load_runs(folder), name)
    print("\n".join(out).rstrip())


if __name__ == "__main__":
    main()
