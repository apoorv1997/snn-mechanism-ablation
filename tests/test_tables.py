from snnablate.tables import by_variant, ordered, per_seed_table, summary_table


def fake_run(variant, seed, acc):
    test = {"acc": acc, "acc_unseen_speakers": acc - 0.1, "acc_seen_speakers": acc + 0.1,
            "eff_synaptic_ops": 2.5e6, "energy_pj": 2.25e6, "activation_sparsity": 0.9, "hidden_spikes": 3000.0}
    return {"variant": variant, "seed": seed, "test": test, "val": {"acc": acc}, "best_epoch": 10}


RUNS = [fake_run("M1+M2", 1, 0.74), fake_run("base", 1, 0.70), fake_run("base", 2, 0.72)]


def test_variants_follow_the_report_order():
    assert ordered({"M1+M2", "base", "zzz"}) == ["base", "M1+M2", "zzz"]


def test_per_seed_table_rows_and_missing_seeds():
    lines = per_seed_table(by_variant(RUNS), "acc", 100, 1, "t")
    assert "| base | 70.0 | 72.0 | 71.0 ± 1.4 |" in lines
    assert lines[-1].startswith("| M1+M2 | 74.0 | - |")


def test_summary_table_means():
    row = [line for line in summary_table(by_variant(RUNS), "t") if line.startswith("| base")][0]
    assert row.startswith("| base | 71.0 | 71.0 | 61.0 | 81.0 | 2.50M | 2.25 | 0.900 | 3000 | 10.0 |")
