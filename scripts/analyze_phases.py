"""Analyses for the strengthening phases (Part A, A10.11 onwards in notes.md).

    python scripts/analyze_phases.py confirm4|confirm5|factorial|m2mech|robustness|robustness5|fstrong|fsota|loss_control|loss_control2|loss_control_pooled|energy|generality|m3tau|h3

Each command reads one results folder written by snnablate.tune (or snnablate.continual) and prints
markdown tables. Arms are identified by (variant, setting index) from the folder layout
<out>/<variant>/setting<i>/<variant>_s<seed>.json; all comparisons are paired by seed and use the
final-epoch weights (test_last) unless stated.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import yaml
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from snnablate.analyze import factorial_table, holm, t_ci, tost  # noqa: E402

MARGIN = 1.5  # equivalence margin in accuracy points (as pre-registered in confirmation 3)


def arms(out: str, config: str) -> dict[tuple[str, int], dict[int, dict]]:
    """{(variant, setting index): {seed: run}} for a tune-style results folder."""
    spec = yaml.safe_load(Path(config).read_text())
    found = {}
    for variant, settings in spec["search"].items():
        for i in range(len(settings)):
            folder = Path(out) / variant / f"setting{i}"
            runs = {json.loads(p.read_text())["seed"]: json.loads(p.read_text()) for p in folder.glob("*.json")}
            found[(variant, i)] = runs
    return found


def diff(a: dict, b: dict, metric="acc", scale=100.0, key="test_last") -> np.ndarray:
    seeds = sorted(set(a) & set(b))
    return np.array([(a[s][key][metric] - b[s][key][metric]) * scale for s in seeds])


def line(name: str, d: np.ndarray, unit="points") -> str:
    lo, hi = t_ci(d)
    p = stats.ttest_1samp(d, 0).pvalue
    return f"| {name} | {d.mean():+.2f} {unit} | [{lo:+.2f}, {hi:+.2f}] | {p:.4f} | {(d > 0).sum()}/{len(d)} |"


def mean(runs: dict, metric="acc", scale=100.0, key="test_last") -> float:
    return float(np.mean([r[key][metric] for r in runs.values()]) * scale)


def confirm4():
    A = arms("results/confirm4", "configs/confirm4.yaml")
    B5, BR, B10, M2, M12 = A[("base", 0)], A[("base", 1)], A[("base", 2)], A[("M2", 0)], A[("M1+M2", 0)]
    print("| arm | final-epoch test | unseen spk | ops | best-val ckpt test |\n|---|---|---|---|---|")
    for name, r in (("base lr 0.0005", B5), ("base + dropout 0.1", BR), ("base lr 0.001", B10), ("M2", M2), ("M1+M2", M12)):
        print(f"| {name} | {mean(r):.2f} | {mean(r, 'acc_unseen_speakers'):.2f} | {mean(r, 'eff_synaptic_ops', 1e-6):.3f}M "
              f"| {mean(r, key='test'):.2f} |")
    p1, p2, p3 = diff(M2, B5), diff(M2, BR), diff(M12, M2, "eff_synaptic_ops", 1e-6)
    ps = [stats.ttest_1samp(d, 0).pvalue for d in (p1, p2, p3)]
    print("\n| pre-registered test | mean | t95 | p | wins |\n|---|---|---|---|---|")
    for name, d, unit in (("P1 M2 - base(lr 0.0005)", p1, "points"), ("P2 M2 - base+dropout", p2, "points"),
                          ("P3 M1+M2 - M2 ops", p3, "M ops")):
        print(line(name, d, unit))
    print(f"Holm-corrected p: P1 {holm(ps)[0]:.4g}, P2 {holm(ps)[1]:.4g}, P3 {holm(ps)[2]:.4g}")
    d = diff(M12, M2)
    lo, hi = stats.t.interval(0.90, len(d) - 1, loc=d.mean(), scale=stats.sem(d))
    print(f"\nSecondary: M1+M2 vs M2 accuracy {d.mean():+.2f}, 90% CI [{lo:+.2f}, {hi:+.2f}], TOST p {tost(d, MARGIN):.4f}")
    print(line("base lr 0.0005 - base lr 0.001 (tuning gain)", diff(B5, B10)))
    print(line("M2 - base(lr 0.0005), unseen speakers", diff(M2, B5, "acc_unseen_speakers")))


def confirm5():
    A = arms("results/confirm5", "configs/confirm5.yaml")
    B, M2, M12 = A[("base", 0)], A[("M2", 0)], A[("M1+M2", 0)]
    print("| arm | final-epoch test | unseen spk | ops | best-val ckpt test |\n|---|---|---|---|---|")
    for name, r in (("strong base", B), ("M2", M2), ("M1+M2", M12)):
        print(f"| {name} | {mean(r):.2f} | {mean(r, 'acc_unseen_speakers'):.2f} | {mean(r, 'eff_synaptic_ops', 1e-6):.3f}M "
              f"| {mean(r, key='test'):.2f} |")
    s1, s3 = diff(M2, B), diff(M12, M2, "eff_synaptic_ops", 1e-6)
    ps = [stats.ttest_1samp(s1, 0).pvalue, tost(s1, MARGIN), stats.ttest_1samp(s3, 0).pvalue]
    lo90, hi90 = stats.t.interval(0.90, len(s1) - 1, loc=s1.mean(), scale=stats.sem(s1))
    print("\n| pre-registered test | mean | t95 | p | wins |\n|---|---|---|---|---|")
    print(line("S1 M2 - base accuracy", s1))
    print(f"| S2 M2 = base within +-{MARGIN} (TOST) | {s1.mean():+.2f} points | 90% [{lo90:+.2f}, {hi90:+.2f}] | {ps[1]:.4f} | - |")
    print(line("S3 M1+M2 - M2 ops", s3, "M ops"))
    print(f"Holm-corrected p: S1 {holm(ps)[0]:.4g}, S2 {holm(ps)[1]:.4g}, S3 {holm(ps)[2]:.4g}")
    print(f"S3 relative: {s3.mean() / mean(M2, 'eff_synaptic_ops', 1e-6) * 100:+.1f}% of M2 ops")
    print("\nSecondary\n\n| comparison | mean | t95 | p | wins |\n|---|---|---|---|---|")
    print(line("M1+M2 - base accuracy", diff(M12, B)))
    print(line("M1+M2 - M2 accuracy", diff(M12, M2)))
    print(line("M2 - base, unseen speakers", diff(M2, B, "acc_unseen_speakers")))
    print(line("M2 - base ops", diff(M2, B, "eff_synaptic_ops", 1e-6), "M ops"))
    print(line("M1+M2 - base ops", diff(M12, B, "eff_synaptic_ops", 1e-6), "M ops"))
    print(line("M2 - base, best-val ckpt", diff(M2, B, key="test")))
    print(line("M1+M2 - M2, best-val ckpt", diff(M12, M2, key="test")))


def factorial():
    runs = [r for (v, i), rs in arms("results/factorial_tuned", "configs/factorial_tuned.yaml").items() for r in rs.values()]
    for metric, scale, unit in (("acc", 100, "points"), ("acc_unseen_speakers", 100, "points"), ("eff_synaptic_ops", 1e-6, "M ops")):
        print(f"\nFactorial, {metric} ({unit}; tuned learning rates; final epoch; Holm over 7)\n")
        print("| effect | estimate | t95 | p (Holm) | TOST p (+-1.5) |\n|---|---|---|---|---|")
        from snnablate.analyze import per_seed_effects
        pe = per_seed_effects(runs, metric, split="test_last")
        for r in factorial_table(runs, metric, split="test_last"):
            eff = [k for k in next(iter(pe.values())) if " x ".join(m.upper() for m in k) == r["effect"]][0]
            d = np.array([pe[s][eff] for s in sorted(pe)]) * scale
            eq = f"{tost(d, MARGIN):.3f}" if metric != "eff_synaptic_ops" else "-"
            print(f"| {r['effect']} | {r['estimate'] * scale:+.2f} | [{r['ci95_t'][0] * scale:+.2f}, {r['ci95_t'][1] * scale:+.2f}] "
                  f"| {r['p_holm']:.4f} | {eq} |")


def m2mech():
    A = arms("results/m2_mechanism", "configs/m2_mechanism.yaml")
    spec = yaml.safe_load(Path("configs/m2_mechanism.yaml").read_text())["search"]["M2"]
    base = A[("base", 0)]
    print(f"base (lr 0.0005): final-epoch test {mean(base):.2f}, ops {mean(base, 'eff_synaptic_ops', 1e-6):.3f}M\n")
    print("| M2 setting | test | M2 - base | t95 | p | wins | ops |\n|---|---|---|---|---|---|---|")
    for i, st in enumerate(spec):
        d = diff(A[("M2", i)], base)
        lo, hi = t_ci(d)
        print(f"| {st} | {mean(A[('M2', i)]):.2f} | {d.mean():+.2f} | [{lo:+.2f}, {hi:+.2f}] | "
              f"{stats.ttest_1samp(d, 0).pvalue:.4f} | {(d > 0).sum()}/{len(d)} | {mean(A[('M2', i)], 'eff_synaptic_ops', 1e-6):.3f}M |")


def robustness():
    res = {}
    for p in Path("results/confirm4").rglob("robustness/*.json"):
        r = json.loads(p.read_text())
        arm = (r["variant"], p.parent.parent.name)
        res.setdefault(arm, {})[r["seed"]] = r
    names = {("base", "setting0"): "base lr 0.0005", ("M2", "setting0"): "M2", ("M1+M2", "setting0"): "M1+M2"}
    for kind in ("deletion", "insertion", "jitter"):
        print(f"\n{kind}\n\n| level | " + " | ".join(names.values()) + " | M2 - base | t95 | p |\n|---|---|---|---|---|---|---|")
        levels = list(next(iter(res[("base", "setting0")].values()))[kind])
        for lv in ["clean"] + levels:
            def acc(arm):
                return {s: (r["clean"] if lv == "clean" else r[kind][lv])["acc"] for s, r in res[arm].items()}
            accs = {arm: acc(arm) for arm in names}
            seeds = sorted(set.intersection(*(set(a) for a in accs.values())))
            d = np.array([accs[("M2", "setting0")][s] - accs[("base", "setting0")][s] for s in seeds]) * 100
            lo, hi = t_ci(d)
            cells = " | ".join(f"{np.mean([accs[a][s] for s in seeds]) * 100:.1f}" for a in names)
            print(f"| {lv} | {cells} | {d.mean():+.2f} | [{lo:+.2f}, {hi:+.2f}] | {stats.ttest_1samp(d, 0).pvalue:.4f} |")


def robustness5():
    res = {}
    for p in Path("results/confirm5").rglob("robustness/*.json"):
        r = json.loads(p.read_text())
        res.setdefault(r["variant"], {})[r["seed"]] = r
    names = ("base", "M2", "M1+M2")
    for kind in ("deletion", "insertion", "jitter"):
        print(f"\n{kind}\n\n| level | " + " | ".join(names) + " | M2 - base | t95 | p | M2 wins | M1+M2 - M2 | t95 |"
              "\n|---|---|---|---|---|---|---|---|---|---|")
        for lv in ["clean"] + list(next(iter(res["base"].values()))[kind]):
            accs = {a: {s: (r["clean"] if lv == "clean" else r[kind][lv])["acc"] for s, r in res[a].items()} for a in names}
            seeds = sorted(set.intersection(*(set(a) for a in accs.values())))
            d = np.array([accs["M2"][s] - accs["base"][s] for s in seeds]) * 100
            e = np.array([accs["M1+M2"][s] - accs["M2"][s] for s in seeds]) * 100
            (lo, hi), (elo, ehi) = t_ci(d), t_ci(e)
            cells = " | ".join(f"{np.mean([accs[a][s] for s in seeds]) * 100:.1f}" for a in names)
            print(f"| {lv} | {cells} | {d.mean():+.2f} | [{lo:+.2f}, {hi:+.2f}] | {stats.ttest_1samp(d, 0).pvalue:.4f} "
                  f"| {(d > 0).sum()}/{len(d)} | {e.mean():+.2f} | [{elo:+.2f}, {ehi:+.2f}] |")


def factorial_report(out: str, config: str, label: str, extra_tests: bool) -> None:
    """Factorial with the M1 placebo arm: arm table, pre-registered tests, secondaries, factorial tables.

    label is the test prefix ("F" or "G"); extra_tests adds G6 (M2 main effect on ops) and the
    base-accuracy headline pre-registered for the new-baseline factorial.
    """
    from snnablate.analyze import per_seed_effects
    A = arms(out, config)
    runs = [r for rs in A.values() for r in rs.values()]
    rob = {}
    for p in Path(out).rglob("robustness/*.json"):
        r = json.loads(p.read_text())
        rob.setdefault(r["variant"], {})[r["seed"]] = r

    def rdiff(a, b, kind, level):
        seeds = sorted(set(rob[a]) & set(rob[b]))
        return np.array([rob[a][s][kind][level]["acc"] - rob[b][s][kind][level]["acc"] for s in seeds]) * 100

    print("| arm | test | unseen spk | ops | best-val ckpt | insert 0.5x | jitter 40 ms | delete 50% |\n"
          "|---|---|---|---|---|---|---|---|")
    for (v, _), r in A.items():
        cell = lambda k, l: np.mean([x[k][l]["acc"] for x in rob[v].values()]) * 100
        print(f"| {v} | {mean(r):.2f} | {mean(r, 'acc_unseen_speakers'):.2f} | {mean(r, 'eff_synaptic_ops', 1e-6):.3f}M "
              f"| {mean(r, key='test'):.2f} | {cell('insertion', '0.5'):.1f} | {cell('jitter', '10'):.1f} "
              f"| {cell('deletion', '0.5'):.1f} |")

    pe = per_seed_effects(runs, "acc", split="test_last")
    m3 = np.array([pe[s][("m3",)] for s in sorted(pe)]) * 100
    L = label
    f = {f"{L}1 M3 main effect = 0 within +-1.5 (TOST)": (m3, tost(m3, MARGIN)),
         f"{L}2 M1+M2 - M2, insert 0.5x": (rdiff("M1+M2", "M2", "insertion", "0.5"), None),
         f"{L}3 M1+M2 - M2, jitter 40 ms": (rdiff("M1+M2", "M2", "jitter", "10"), None),
         f"{L}4 M1+M2 - M1P+M2, insert 0.5x": (rdiff("M1+M2", "M1P+M2", "insertion", "0.5"), None),
         f"{L}5 M2 - base, delete 50%": (rdiff("M2", "base", "deletion", "0.5"), None)}
    if extra_tests:
        po = per_seed_effects(runs, "eff_synaptic_ops", split="test_last")
        f[f"{L}6 M2 main effect on ops, M"] = (np.array([po[s][("m2",)] for s in sorted(po)]) / 1e6, None)
    ps = [p if p is not None else stats.ttest_1samp(d, 0).pvalue for d, p in f.values()]
    print("\n| pre-registered test | mean | t95 | p | Holm p | wins |\n|---|---|---|---|---|---|")
    for (name, (d, _)), p, q in zip(f.items(), ps, holm(ps)):
        lo, hi = t_ci(d)
        print(f"| {name} | {d.mean():+.2f} | [{lo:+.2f}, {hi:+.2f}] | {p:.4f} | {q:.4f} | {(d > 0).sum()}/{len(d)} |")
    lo, hi = stats.t.interval(0.90, len(m3) - 1, loc=m3.mean(), scale=stats.sem(m3))
    print(f"{L}1 90% CI [{lo:+.2f}, {hi:+.2f}]")

    if extra_tests:  # base accuracy against the clean state of the art (93.18 +- 0.74, Baronig et al.)
        print()
        for key, name in (("test_last", "final epoch"), ("test", "best-validation epoch")):
            a = np.array([r[key]["acc"] for r in A[("base", 0)].values()]) * 100
            lo, hi = t_ci(a)
            print(f"base accuracy, {name}: {a.mean():.2f} +- {a.std(ddof=1):.2f} (t95 [{lo:.2f}, {hi:.2f}], n {len(a)})")

    print("\nSecondary")
    for d, name in ((rdiff("M1P+M2", "M2", "insertion", "0.5"), "M1P+M2 - M2, insert 0.5x"),
                    (rdiff("M1P+M2", "M2", "jitter", "10"), "M1P+M2 - M2, jitter 40 ms"),
                    (rdiff("M1+M2", "M1P+M2", "jitter", "10"), "M1+M2 - M1P+M2, jitter 40 ms"),
                    (rdiff("M1", "base", "insertion", "0.5"), "M1 - base, insert 0.5x"),
                    (rdiff("M1", "base", "jitter", "10"), "M1 - base, jitter 40 ms"),
                    (diff(A[("M2", 0)], A[("base", 0)]), "M2 - base clean"),
                    (diff(A[("M2", 0)], A[("base", 0)], "eff_synaptic_ops", 1e-6), "M2 - base ops, M"),
                    (diff(A[("M1+M2", 0)], A[("M2", 0)]), "M1+M2 - M2 clean"),
                    (diff(A[("M1+M2", 0)], A[("M2", 0)], key="test"), "M1+M2 - M2 best-val ckpt")):
        print(line(name, d))
    if extra_tests:
        d = diff(A[("M2", 0)], A[("base", 0)])
        print(f"M2 - base clean, TOST +-1.5 p {tost(d, MARGIN):.4f}")
    for metric, scale, unit in (("acc", 100, "points"), ("acc_unseen_speakers", 100, "points"),
                                ("eff_synaptic_ops", 1e-6, "M ops")):
        print(f"\nFactorial, {metric} ({unit}; final epoch; Holm over 7)\n\n| effect | estimate | t95 | p (Holm) |\n|---|---|---|---|")
        for r in factorial_table(runs, metric, split="test_last"):
            print(f"| {r['effect']} | {r['estimate'] * scale:+.2f} | [{r['ci95_t'][0] * scale:+.2f}, "
                  f"{r['ci95_t'][1] * scale:+.2f}] | {r['p_holm']:.4f} |")


def fstrong():
    """Strong-baseline factorial: pre-registered F1-F5 (notes.md Part B, 2026-11-29)."""
    factorial_report("results/factorial_strong", "configs/factorial_strong.yaml", "F", extra_tests=False)


def fsota():
    """New-baseline factorial: pre-registered G1-G6 and the accuracy headline (notes.md Part B, 2026-12-04)."""
    factorial_report("results/factorial_sota", "configs/factorial_sota.yaml", "G", extra_tests=True)


def loss_report(log_outs: list[str], sum_outs: list[str], seeds: list[int], label: str = "L") -> None:
    """Log-mean loss runs against their sum-loss twins (same seed, same arm).

    Every comparison uses the given seeds that have both runs; the table shows each cell's seed count.
    """
    def load(outs):
        runs, rob = {}, {}
        for out in outs:
            for p in Path(out).glob("*/setting0/*.json"):
                r = json.loads(p.read_text())
                if r["seed"] in seeds:
                    runs.setdefault(r["variant"], {})[r["seed"]] = r
            for p in Path(out).glob("*/setting0/robustness/*.json"):
                r = json.loads(p.read_text())
                if r["seed"] in seeds:
                    rob.setdefault(r["variant"], {})[r["seed"]] = r
        return runs, rob

    log_runs, log_rob = load(log_outs)
    sum_runs, sum_rob = load(sum_outs)

    def acc(r, kind, level):
        return r["test_last"]["acc"] if kind is None else r[kind][level]["acc"]

    def pair(x, a, y, b, kind=None, level=None):  # x[a] - y[b] per shared seed, in points
        common = sorted(set(x.get(a, {})) & set(y.get(b, {})))
        return np.array([acc(x[a][s], kind, level) - acc(y[b][s], kind, level) for s in common]) * 100

    def gap(runs, rob, kind, level):  # M1+M2 - M2 per seed
        return pair(rob, "M1+M2", rob, "M2", kind, level)

    def gap_change(kind, level):  # the M1+M2 - M2 gap with log_mean minus with sum, per seed
        both = sorted(set(log_rob["M1+M2"]) & set(log_rob["M2"]) & set(sum_rob["M1+M2"]) & set(sum_rob["M2"]))
        g = lambda rob, s: rob["M1+M2"][s][kind][level]["acc"] - rob["M2"][s][kind][level]["acc"]
        return np.array([g(log_rob, s) - g(sum_rob, s) for s in both]) * 100

    print("| arm | loss | clean | ops | insert 0.5x | jitter 40 ms | delete 50% |\n|---|---|---|---|---|---|---|")
    for v in ("base", "M1", "M2", "M1+M2"):
        for name, runs, rob in (("log_mean", log_runs, log_rob), ("sum", sum_runs, sum_rob)):
            have = sorted(rob.get(v, {}))
            c = lambda k, l: np.mean([rob[v][s][k][l]["acc"] for s in have]) * 100
            a = np.mean([runs[v][s]["test_last"]["acc"] for s in have]) * 100
            ops = np.mean([runs[v][s]["test_last"]["eff_synaptic_ops"] for s in have]) / 1e6
            n = "" if len(have) == len(seeds) else f" (n {len(have)})"
            print(f"| {v} | {name}{n} | {a:.2f} | {ops:.3f}M | {c('insertion', '0.5'):.1f} | {c('jitter', '10'):.1f} "
                  f"| {c('deletion', '0.5'):.1f} |")

    L = label
    tests = {f"{L}1 log_mean: M1+M2 - M2, insert 0.5x": gap(log_runs, log_rob, "insertion", "0.5"),
             f"{L}2 (M1+M2 - M2) log_mean - sum, insert 0.5x": gap_change("insertion", "0.5"),
             f"{L}3 log_mean: M1 - base clean": pair(log_runs, "M1", log_runs, "base")}
    ps = [stats.ttest_1samp(d, 0).pvalue for d in tests.values()]
    print("\n| pre-registered test | mean | t95 | p | Holm p | wins |\n|---|---|---|---|---|---|")
    for (name, d), p, q in zip(tests.items(), ps, holm(ps)):
        lo, hi = t_ci(d)
        print(f"| {name} | {d.mean():+.2f} | [{lo:+.2f}, {hi:+.2f}] | {p:.4f} | {q:.4f} | {(d > 0).sum()}/{len(d)} |")

    print("\nSecondary")
    for d, name in ((gap(log_runs, log_rob, "jitter", "10"), "log_mean: M1+M2 - M2, jitter 40 ms"),
                    (gap_change("jitter", "10"), "(M1+M2 - M2) log_mean - sum, jitter 40 ms"),
                    (pair(log_rob, "M1", log_rob, "base", "insertion", "0.5"), "log_mean: M1 - base, insert 0.5x"),
                    (pair(log_rob, "M2", log_rob, "base", "deletion", "0.5"), "log_mean: M2 - base, delete 50%"),
                    (pair(log_runs, "M1+M2", log_runs, "M2"), "log_mean: M1+M2 - M2 clean"),
                    (pair(log_runs, "base", sum_runs, "base"), "base log_mean - sum clean")):
        print(line(name, d))


def loss_control():
    """One-change loss control, seeds 111-115 (notes.md Part B, 2026-12-05)."""
    loss_report(["results/loss_control"], ["results/factorial_sota"], list(range(111, 116)))


def loss_control2():
    """Loss control on 10 fresh seeds 116-125: confirmatory (notes.md Part B, 2026-12-05)."""
    loss_report(["results/loss_control2"], ["results/factorial_sota", "results/loss_control2_sum"],
                list(range(116, 126)), label="L'")


def loss_control_pooled():
    """Loss control, all 15 seeds 111-125 (secondary: the first 5 were seen before the extension)."""
    loss_report(["results/loss_control", "results/loss_control2"],
                ["results/factorial_sota", "results/loss_control2_sum"], list(range(111, 126)), label="pooled L")


def energy():
    A = arms("results/energy_tradeoff", "configs/energy_tradeoff.yaml")
    spec = yaml.safe_load(Path("configs/energy_tradeoff.yaml").read_text())["search"]
    print("| arm | test | ops | hidden spikes |\n|---|---|---|---|")
    for (v, i), runs in A.items():
        st = spec[v][i]
        label = v + (f" strength {st['spike_reg_strength']}" if "spike_reg_strength" in st else "")
        print(f"| {label} | {mean(runs):.2f} | {mean(runs, 'eff_synaptic_ops', 1e-6):.3f}M | {mean(runs, 'hidden_spikes', 1):.0f} |")


def generality():
    A = arms("results/generality", "configs/generality.yaml")
    spec = yaml.safe_load(Path("configs/generality.yaml").read_text())["search"]["base"]
    print("| condition | base | M2 | M1+M2 | M2 - base (t95, wins) | M1+M2 - M2 ops |\n|---|---|---|---|---|---|")
    for i, st in enumerate(spec):
        b, m2, m12 = A[("base", i)], A[("M2", i)], A[("M1+M2", i)]
        d = diff(m2, b)
        lo, hi = t_ci(d)
        o = diff(m12, m2, "eff_synaptic_ops", 1e-6)
        label = {k: v for k, v in st.items() if k != "lr"}
        print(f"| {label} | {mean(b):.2f} | {mean(m2):.2f} | {mean(m12):.2f} | {d.mean():+.2f} ([{lo:+.2f}, {hi:+.2f}], "
              f"{(d > 0).sum()}/{len(d)}) | {o.mean():+.3f}M |")


def m3tau():
    A = arms("results/m3_timescale", "configs/m3_timescale.yaml")
    spec = yaml.safe_load(Path("configs/m3_timescale.yaml").read_text())["search"]["M3"]
    base = A[("base", 0)]
    print("| tau (steps) | M3 test | M3 - base | t95 | p | wins |\n|---|---|---|---|---|---|")
    for i, st in enumerate(spec):
        d = diff(A[("M3", i)], base)
        lo, hi = t_ci(d)
        print(f"| {st['m3_tau_steps']} | {mean(A[('M3', i)]):.2f} | {d.mean():+.2f} | [{lo:+.2f}, {hi:+.2f}] | "
              f"{stats.ttest_1samp(d, 0).pvalue:.4f} | {(d > 0).sum()}/{len(d)} |")


def h3():
    runs = {}
    for p in Path("results/continual").glob("*/*.json"):
        r = json.loads(p.read_text())
        runs.setdefault(p.parent.name, {})[r["seed"]] = r
    print("| condition | task-IL ACC | task-IL forgetting | class-IL ACC |\n|---|---|---|---|")
    for name, rs in sorted(runs.items()):
        print(f"| {name} | {np.mean([r['acc_task_il'] for r in rs.values()]) * 100:.1f} | "
              f"{np.mean([r['forgetting_task_il'] for r in rs.values()]) * 100:.1f} | "
              f"{np.mean([r['acc_class_il'] for r in rs.values()]) * 100:.1f} |")
    print("\n| comparison (task-IL ACC) | mean | t95 | p | wins |\n|---|---|---|---|---|")
    for a, b in (("protect_tau1000", "floor"), ("protect_tau1000", "placebo_tau1000"), ("protect_tau100", "floor"),
                 ("tuned_dir+1", "floor")):
        if a in runs and b in runs:
            seeds = sorted(set(runs[a]) & set(runs[b]))
            d = np.array([runs[a][s]["acc_task_il"] - runs[b][s]["acc_task_il"] for s in seeds]) * 100
            print(line(f"{a} - {b}", d))


if __name__ == "__main__":
    {"confirm4": confirm4, "confirm5": confirm5, "factorial": factorial, "m2mech": m2mech, "robustness": robustness, "robustness5": robustness5, "fstrong": fstrong, "fsota": fsota, "loss_control": loss_control, "loss_control2": loss_control2, "loss_control_pooled": loss_control_pooled, "energy": energy,
     "generality": generality, "m3tau": m3tau, "h3": h3}[sys.argv[1]]()
