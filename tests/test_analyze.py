import itertools

import numpy as np
import pytest

from snnablate.analyze import factorial_table, holm, paired_comparison, per_seed_effects, tost

TRUE = {"m2": 0.02, "m1": 0.01, "m3": 0.01, "m1m3": -0.008}  # accuracy, as fractions


def synthetic_runs(n_seeds=5, noise=0.001, placebos=True):
    rng = np.random.default_rng(0)
    runs = []
    for seed in range(1, n_seeds + 1):
        seed_offset = rng.normal(0, 0.01)  # shared by all variants of a seed (paired design)
        for m1, m2, m3 in itertools.product([0, 1], repeat=3):
            acc = 0.70 + seed_offset + TRUE["m1"] * m1 + TRUE["m2"] * m2 + TRUE["m3"] * m3 + TRUE["m1m3"] * m1 * m3
            name = "+".join(n for n, on in zip(["M1", "M2", "M3"], [m1, m2, m3]) if on) or "base"
            runs.append({"variant": name, "seed": seed, "m1": m1, "m2": m2, "m3": m3,
                         "test": {"acc": acc + rng.normal(0, noise)}})
        if placebos:
            runs.append({"variant": "M3P", "seed": seed, "m1": 0, "m2": 0, "m3": 1, "m3_placebo": True,
                         "test": {"acc": 0.70 + seed_offset + rng.normal(0, noise)}})
    return runs


def test_recovers_main_effects_and_interaction():
    table = {r["effect"]: r for r in factorial_table(synthetic_runs())}
    assert table["M2"]["estimate"] == pytest.approx(0.02, abs=0.002)
    # M1's main effect averages over M3 on/off: 0.01 + 0.5 * (-0.008)
    assert table["M1"]["estimate"] == pytest.approx(0.006, abs=0.002)
    # interaction = y(M1+M3) - y(M1) - y(M3) + y(base) = -0.008
    assert table["M1 x M3"]["estimate"] == pytest.approx(-0.008, abs=0.002)
    assert table["M1 x M2"]["estimate"] == pytest.approx(0.0, abs=0.002)
    assert table["M2"]["p_holm"] < 0.01 and table["M1 x M2"]["p_holm"] > 0.05
    for key in ("ci95", "ci95_t"):
        lo, hi = table["M2"][key]
        assert lo < 0.02 < hi


def test_placebos_are_excluded_from_the_factorial():
    with_p, without = per_seed_effects(synthetic_runs(), "acc"), per_seed_effects(synthetic_runs(placebos=False), "acc")
    assert with_p[1].keys() == without[1].keys()


def test_spike_reg_runs_are_excluded_from_the_factorial():
    runs = synthetic_runs(placebos=False)
    extra = {"variant": "M2+SR", "seed": 1, "m1": 0, "m2": 1, "m3": 0, "spike_reg": True, "test": {"acc": 0.0}}
    assert per_seed_effects(runs + [extra], "acc") == per_seed_effects(runs, "acc")


def test_paired_comparison_vs_baseline_and_placebo():
    runs = synthetic_runs()
    c = paired_comparison(runs, "M2", "base")
    assert c["mean_diff"] == pytest.approx(0.02, abs=0.002) and c["p_improvement"] == 1.0
    assert paired_comparison(runs, "M3", "M3P")["mean_diff"] == pytest.approx(0.01, abs=0.002)


def test_incomplete_seeds_are_skipped_and_too_few_rejected():
    runs = [r for r in synthetic_runs(n_seeds=2) if not (r["seed"] == 2 and r["variant"] == "M2")]
    assert list(per_seed_effects(runs, "acc")) == [1]
    with pytest.raises(ValueError):
        factorial_table(runs)


def test_t_interval_wider_than_bootstrap_with_few_seeds():
    c = paired_comparison(synthetic_runs(n_seeds=3, noise=0.01), "M2", "base")
    assert c["ci95_t"][1] - c["ci95_t"][0] > c["ci95"][1] - c["ci95"][0]


def test_holm():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_tost_equivalence():
    rng = np.random.default_rng(0)
    near_zero = rng.normal(0.0, 0.5, 30)
    assert tost(near_zero, margin=1.5) < 0.001           # clearly inside the margin
    assert tost(near_zero + 3.0, margin=1.5) > 0.5       # clearly outside
