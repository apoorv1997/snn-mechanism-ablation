"""Report figures, drawn straight from the run files.

    python -m snnablate.figures [--out figures]

Writes each figure as PDF (for the report) and PNG (for slides). Colours follow the variant across
every figure: M1+M2 blue, M1 orange, M2 aqua, base dark grey, everything else light grey.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .analyze import factorial_table, load_runs, t_ci

INK, INK_2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
CONTEXT = "#c3c2b7"  # variants that are not the point of a figure
COLOR = {"M1+M2": "#2a78d6", "M1": "#eb6834", "M2": "#1baf7a", "base": INK_2}

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "axes.labelcolor": INK_2,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.labelcolor": INK_2, "ytick.labelcolor": INK_2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": False, "grid.color": GRID, "grid.linewidth": 0.6,
    "legend.frameon": False, "figure.dpi": 100, "savefig.bbox": "tight", "lines.linewidth": 1.5,
})


def save(fig, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=200)
    plt.close(fig)


def by_variant(runs):
    out = {}
    for r in runs:
        out.setdefault(r["variant"], {})[r["seed"]] = r
    return out


def paired_diffs(by, a, b, metric="acc", scale=100.0, key="test"):
    """Per-seed a - b. key: "test" = best-validation checkpoint, "test_last" = final-epoch weights."""
    seeds = sorted(set(by.get(a, {})) & set(by.get(b, {})))
    return np.array([(by[a][s][key][metric] - by[b][s][key][metric]) * scale for s in seeds])


def dot_whisker_row(ax, y, values, color, show_seeds=True):
    """Per-seed dots (small, faded), mean (large) and its 95% t-interval at height y."""
    lo, hi = t_ci(values)
    if show_seeds:
        jitter = np.linspace(-0.12, 0.12, len(values))
        ax.scatter(values, y + jitter, s=10, color=color, alpha=0.35, linewidths=0, zorder=2)
    ax.plot([lo, hi], [y, y], color=color, linewidth=1.5, solid_capstyle="round", zorder=3)
    ax.scatter([values.mean()], [y], s=36, color=color, edgecolors="white", linewidths=1.2, zorder=4)


def zero_line(ax):
    ax.axvline(0, color=AXIS, linewidth=0.8, zorder=1)


# ----------------------------------------------------------------------------------------------
PROTOCOL = {"test": "best-validation checkpoint", "test_last": "final-epoch weights"}


def fig_effects(grid, out, key="test_last", name="fig_effects"):
    """Main effects and interactions (seeds 1-5), accuracy and synaptic ops side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.6), sharey=True)
    for ax, (metric, scale, label) in zip(axes, [("acc", 100, "Effect on test accuracy (points)"),
                                                  ("eff_synaptic_ops", 1e-6, "Effect on synaptic ops (millions per sample)")]):
        rows = factorial_table(grid, metric, split=key)
        for i, r in enumerate(rows):
            lo, hi = (x * scale for x in r["ci95_t"])
            ax.plot([lo, hi], [i, i], color=INK_2, linewidth=1.5, solid_capstyle="round")
            ax.scatter([r["estimate"] * scale], [i], s=36, color=INK_2, edgecolors="white", linewidths=1.2, zorder=3)
        zero_line(ax)
        ax.set_xlabel(label)
        ax.grid(axis="x")
        ax.set_yticks(range(len(rows)), [r["effect"].replace(" x ", " × ") for r in rows])
    axes[0].invert_yaxis()
    axes[0].set_title(f"Factorial effects, seeds 1-5, {PROTOCOL[key]} (95% t-intervals)", loc="left", color=INK)
    save(fig, out, name)


def fig_vs_base(grid, out, key="test_last", highlight="M2"):
    """Every variant minus base, per seed (seeds 1-5); one variant highlighted."""
    by = by_variant(grid)
    order = ["M1", "M2", "M3", "M1+M2", "M1+M3", "M2+M3", "M1+M2+M3", None, "M1P", "M3P", "M1P+M2"]
    order = [v for v in order if v is None or v in by]  # skip variants without runs
    fig, ax = plt.subplots(figsize=(4.8, 3.4))
    labels, y = [], 0
    for v in order:
        if v is None:  # gap between mechanisms and controls
            y += 0.6
            continue
        dot_whisker_row(ax, y, paired_diffs(by, v, "base", key=key), COLOR[highlight] if v == highlight else MUTED)
        labels.append((y, v.replace("M1P", "M1 placebo").replace("M3P", "M3 placebo")))
        y += 1
    zero_line(ax)
    ax.set_yticks([p for p, _ in labels], [n for _, n in labels])
    ax.invert_yaxis()
    ax.grid(axis="x")
    ax.set_xlabel("Test accuracy minus base, same seed (points)")
    ax.set_title(f"Every variant against base (seeds 1-5, {PROTOCOL[key]})", loc="left", color=INK, fontsize=9)
    save(fig, out, "fig_vs_base")


def fig_replication(grid, confirm, confirm2, out):
    """M1+M2 minus base in the discovery grid and both confirmations."""
    sets = [("Discovery grid\nseeds 1-5", grid, MUTED), ("Confirmation 1\nseeds 6-10", confirm, MUTED),
            ("Confirmation 2, pre-registered\nseeds 11-22", confirm2, COLOR["M1+M2"])]
    fig, ax = plt.subplots(figsize=(4.8, 2.4))
    for i, (name, runs, color) in enumerate(sets):
        d = paired_diffs(by_variant(runs), "M1+M2", "base")
        dot_whisker_row(ax, i, d, color)
        lo, hi = t_ci(d)
        # numbers in a fixed column right of the plot, so they never sit on a seed dot
        ax.text(1.02, i, f"{d.mean():+.1f}  [{lo:+.1f}, {hi:+.1f}]", transform=ax.get_yaxis_transform(),
                va="center", fontsize=8, color=INK_2)
    ax.text(1.02, -0.42, "mean  [95% t-CI]", transform=ax.get_yaxis_transform(), fontsize=8, color=MUTED)
    zero_line(ax)
    ax.set_yticks(range(len(sets)), [s[0] for s in sets])
    ax.invert_yaxis()
    ax.grid(axis="x")
    ax.set_xlabel("M1+M2 minus base, same seed (test accuracy points)")
    ax.set_title("M1+M2 against base: discovery and confirmation", loc="left", color=INK)
    save(fig, out, "fig_replication")


def fig_acc_vs_ops(grid, out, key="test_last"):
    """Mean test accuracy against mean synaptic ops per variant (seeds 1-5)."""
    by = by_variant(grid)
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    # label offsets in points, placed by hand for the final-epoch positions so no label covers a point
    nudge = {"base": (7, -9), "M3": (7, 5), "M3P": (-7, -9), "M1": (7, 2), "M1P": (7, -9), "M1+M3": (7, 3),
             "M2": (-7, 6), "M2+M3": (-7, -9), "M1+M2": (7, -7), "M1+M2+M3": (-7, 4), "M1P+M2": (7, -6)}
    key_variants = ("base", "M2", "M1+M2")
    for v in sorted(by, key=lambda v: v in key_variants):
        runs = list(by[v].values())
        x = np.mean([r[key]["eff_synaptic_ops"] for r in runs]) / 1e6
        y = np.mean([r[key]["acc"] for r in runs]) * 100
        color = COLOR[v] if v in key_variants else CONTEXT
        ax.scatter([x], [y], s=40, color=color, edgecolors="white", linewidths=1.2, zorder=3)
        name = v.replace("M1P", "M1 placebo").replace("M3P", "M3 placebo")
        dx, dy = nudge.get(v, (6, 4))
        ax.annotate(name, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=8,
                    ha="right" if dx < 0 else "left", color=INK if v in key_variants else INK_2)
    ax.grid(True)
    ax.margins(x=0.12, y=0.12)
    ax.set_xlabel("Effective synaptic ops per test sample (millions)")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title(f"Accuracy against cost, seeds 1-5, {PROTOCOL[key]}", loc="left", color=INK, fontsize=9)
    save(fig, out, "fig_acc_vs_ops")


def fig_learning_curves(grid, out):
    """Validation accuracy per epoch, mean over seeds 1-5."""
    by = by_variant(grid)
    fig, ax = plt.subplots(figsize=(4.8, 3.0))
    for v in ["base", "M1", "M2", "M1+M2"]:
        curves = np.array([[e["val_acc"] for e in r["history"]] for r in by[v].values()]) * 100
        ax.plot(np.arange(1, curves.shape[1] + 1), curves.mean(0), color=COLOR[v], linewidth=1.5, label=v)
    ax.grid(axis="y")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation accuracy (%)")
    ax.set_ylim(20, 75)
    ax.legend(loc="lower right", ncols=2)
    ax.set_title("Validation accuracy while training (seeds 1-5)", loc="left", color=INK)
    save(fig, out, "fig_learning_curves")


def fig_baseline_fix(no_fix_run, capped_run, out):
    """Largest gradient norm per epoch without and with the recurrent gain cap (seed 1)."""
    fig, ax = plt.subplots(figsize=(4.8, 2.8))
    for run, name, color in [(no_fix_run, "no fix (recurrent weights learn freely)", MUTED),
                             (capped_run, "recurrent gain capped at 0.25", INK)]:
        h = run["history"]
        ax.plot([e["epoch"] for e in h], [e["grad_norm_max"] for e in h], color=color, marker="o",
                markersize=4, markeredgecolor="white", label=name)
    ax.set_yscale("log")
    ax.grid(axis="y")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Largest gradient norm in the epoch")
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.33))  # empty band between the two lines
    ax.set_title("Exploding gradients before and after the gain cap", loc="left", color=INK)
    save(fig, out, "fig_baseline_fix")


def fig_confirmation3(runs, out):
    """The three pre-registered tests of confirmation 3 (final-epoch weights, seeds 35-46)."""
    by = by_variant(runs)
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.5, 2.2), gridspec_kw={"width_ratios": [1.4, 1]})
    left.axvspan(-1.5, 1.5, ymin=0.0, ymax=0.5, color=GRID, alpha=0.6, linewidth=0)  # equivalence margin (row 1)
    dot_whisker_row(left, 0, paired_diffs(by, "M2", "base", key="test_last"), COLOR["M2"])
    dot_whisker_row(left, 1, paired_diffs(by, "M1+M2", "M2", key="test_last"), COLOR["M1+M2"])
    left.set_yticks([0, 1], ["M2 - base", "M1+M2 - M2"])
    left.set_xlabel("Test accuracy difference (points)")
    left.set_title("Accuracy (shaded: equivalence margin)", loc="left", color=INK, fontsize=9)
    dot_whisker_row(right, 0, paired_diffs(by, "M1+M2", "M2", "eff_synaptic_ops", 1e-6, key="test_last"), COLOR["M1+M2"])
    right.set_yticks([0], ["M1+M2 - M2"])
    right.set_xlabel("Synaptic ops difference (millions)")
    right.set_title("Cost", loc="left", color=INK, fontsize=9)
    for ax in (left, right):
        zero_line(ax)
        ax.grid(axis="x")
        ax.invert_yaxis()
    right.set_ylim(0.6, -0.6)
    left.set_ylim(1.5, -0.5)
    fig.subplots_adjust(wspace=0.55)  # room for the right panel's row label
    save(fig, out, "fig_confirmation3")


def fig_confirmation4(c4_dir: Path, out):
    """Confirmation 4: M2 against the lr-tuned and the regularised base (final-epoch weights, seeds 47-58)."""
    def arm(variant, k):
        return {r["seed"]: r for r in load_runs(c4_dir / variant / f"setting{k}")}

    def diff(a, b, metric="acc", scale=100.0):
        return np.array([(a[s]["test_last"][metric] - b[s]["test_last"][metric]) * scale for s in sorted(a)])

    b5, br, m2, m12 = arm("base", 0), arm("base", 1), arm("M2", 0), arm("M1+M2", 0)
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.5, 2.6), gridspec_kw={"width_ratios": [1.4, 1]})
    left.axvspan(-1.5, 1.5, ymin=0.0, ymax=1 / 3, color=GRID, alpha=0.6, linewidth=0)  # equivalence margin (row 2)
    dot_whisker_row(left, 0, diff(m2, b5), COLOR["M2"])
    dot_whisker_row(left, 1, diff(m2, br), COLOR["M2"])
    dot_whisker_row(left, 2, diff(m12, m2), COLOR["M1+M2"])
    left.set_yticks([0, 1, 2], ["M2 - base (lr 0.0005)", "M2 - base + dropout", "M1+M2 - M2"])
    left.set_xlabel("Test accuracy difference (points)")
    left.set_title("Accuracy (shaded: equivalence margin)", loc="left", color=INK, fontsize=9)
    dot_whisker_row(right, 0, diff(m12, m2, "eff_synaptic_ops", 1e-6), COLOR["M1+M2"])
    right.set_yticks([0], ["M1+M2 - M2"])
    right.set_xlabel("Synaptic ops difference (millions)")
    right.set_title("Cost", loc="left", color=INK, fontsize=9)
    for ax in (left, right):
        zero_line(ax)
        ax.grid(axis="x")
        ax.invert_yaxis()
    right.set_ylim(0.6, -0.6)
    left.set_ylim(2.5, -0.5)
    fig.subplots_adjust(wspace=0.7)
    save(fig, out, "fig_confirmation4")


def fig_robustness(c4_dir: Path, out):
    """Test accuracy under corrupted input spikes, confirmation 4 models (mean and 95% t-interval, 12 seeds)."""
    arms = [("base", 0, "base (lr 0.0005)"), ("M2", 0, "M2"), ("M1+M2", 0, "M1+M2")]
    runs = {v: [json.loads(p.read_text()) for p in sorted((c4_dir / v / f"setting{k}" / "robustness").glob("*.json"))]
            for v, k, _ in arms}
    kinds = [("deletion", "Spikes deleted (fraction)"), ("jitter", "Spike-time jitter (bins)"),
             ("insertion", "Spikes inserted (x own count)")]
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.3), sharey=True)
    for ax, (kind, xlabel) in zip(axes, kinds):
        levels = list(runs["base"][0][kind])
        xs = [0.0] + [float(lv) for lv in levels]
        for v, _, label in arms:
            accs = np.array([[r["clean"]["acc"]] + [r[kind][lv]["acc"] for lv in levels] for r in runs[v]]) * 100
            lo, hi = zip(*(t_ci(accs[:, j]) for j in range(accs.shape[1])))
            ax.fill_between(xs, lo, hi, color=COLOR[v], alpha=0.15, linewidth=0)
            ax.plot(xs, accs.mean(0), color=COLOR[v], marker="o", markersize=3, label=label)
        ax.set_xlabel(xlabel)
        ax.grid(axis="y")
    axes[0].set_ylabel("Test accuracy (%)")
    axes[0].legend(loc="lower left", fontsize=7)
    save(fig, out, "fig_robustness")


def fig_checkpoint(run_sets, out):
    """Mean test accuracy at the best-validation checkpoint vs the final epoch (same runs)."""
    fig, ax = plt.subplots(figsize=(4.8, 2.4))
    rows = [(v, name, runs) for name, runs in run_sets for v in ("base", "M2", "M1+M2")]
    labels = []
    for i, (v, name, runs) in enumerate(rows):
        rs = [r for r in runs if r["variant"] == v]
        best = np.mean([r["test"]["acc"] for r in rs]) * 100
        last = np.mean([r["test_last"]["acc"] for r in rs]) * 100
        ax.plot([best, last], [i, i], color=AXIS, linewidth=1.5, zorder=1)
        ax.scatter([best], [i], s=36, color="white", edgecolors=COLOR[v], linewidths=1.5, zorder=3)
        ax.scatter([last], [i], s=36, color=COLOR[v], edgecolors="white", linewidths=1.2, zorder=3)
        labels.append(f"{v}, {name}")
    ax.set_yticks(range(len(rows)), labels)
    ax.invert_yaxis()
    ax.grid(axis="x")
    ax.set_xlabel("Mean test accuracy (%)")
    ax.scatter([], [], s=36, color="white", edgecolors=INK_2, linewidths=1.5, label="best-validation checkpoint")
    ax.scatter([], [], s=36, color=INK_2, edgecolors="white", label="final epoch")
    ax.legend(loc="lower left", bbox_to_anchor=(0.03, 0.0), fontsize=8)  # empty area left of the lower rows
    ax.set_title("Checkpoint choice moves accuracy unevenly", loc="left", color=INK)
    save(fig, out, "fig_checkpoint")


def fig_m3_check(m3check_dir: Path, out):
    """Validation accuracy (mean of last 5 epochs) minus base, for stronger M3 gates."""
    def last5(r):
        return np.mean([e["val_acc"] for e in r["history"][-5:]]) * 100

    base = {r["seed"]: r for r in load_runs(m3check_dir / "base" / "setting0")}
    settings = [("gain 1 (tuned)", 0), ("gain 4", 1), ("gain 8", 2), ("gain 4, reversed", 3)]
    fig, ax = plt.subplots(figsize=(4.8, 2.4))
    for i, (name, k) in enumerate(settings):
        runs = {r["seed"]: r for r in load_runs(m3check_dir / "M3" / f"setting{k}")}
        d = np.array([last5(runs[s]) - last5(base[s]) for s in sorted(base)])
        dot_whisker_row(ax, i, d, INK_2)
    zero_line(ax)
    ax.set_yticks(range(len(settings)), [s[0] for s in settings])
    ax.invert_yaxis()
    ax.grid(axis="x")
    ax.set_xlabel("Validation accuracy minus base (points; 3 seeds, 10 epochs)")
    ax.set_title("Stronger astrocyte gates only lower accuracy", loc="left", color=INK)
    save(fig, out, "fig_m3_check")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="figures")
    args = ap.parse_args(argv)
    res, out = Path(args.results), Path(args.out)
    grid, confirm, confirm2 = (load_runs(res / d) for d in ("runs", "confirm", "confirm2"))
    grid_rerun = load_runs(res / "runs_rerun")  # identical training, plus final-epoch metrics
    fig_effects(grid_rerun, out)
    fig_effects(grid, out, key="test", name="fig_effects_bestval")
    fig_vs_base(grid_rerun, out)
    fig_replication(grid, confirm, confirm2, out)
    fig_acc_vs_ops(grid_rerun, out)
    fig_learning_curves(grid, out)
    fig_baseline_fix(json.loads((res / "diag/clip0/base_s1.json").read_text()),
                     json.loads((res / "diag/cap0.25/base_s1.json").read_text()), out)
    fig_m3_check(res / "m3check", out)
    confirm3 = load_runs(res / "confirm3")
    fig_confirmation3(confirm3, out)
    fig_checkpoint([("seeds 11-22", load_runs(res / "confirm2_rerun")), ("seeds 35-46", confirm3)], out)
    fig_confirmation4(res / "confirm4", out)
    fig_robustness(res / "confirm4", out)
    print(f"wrote {len(list(out.glob('*.pdf')))} figures to {out}/")


if __name__ == "__main__":
    main()
