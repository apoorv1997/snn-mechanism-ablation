import dataclasses
import json
from pathlib import Path

from snnablate.config import Config
from snnablate.tune import load_search, plan, setting_dir, summarize

SEARCH = {"M3": [{"m3_direction": 1}, {"m3_direction": -1}]}


def fake_run(path, val_accs):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"history": [{"val_acc": a} for a in val_accs]}))


def test_plan_skips_finished_runs(tmp_path):
    fake_run(setting_dir(tmp_path, "M3", 0) / "M3_s101.json", [0.5])
    todo = plan(SEARCH, [101, 102], tmp_path)
    assert ("M3", 0, 101) not in todo and len(todo) == 3


def test_summary_scores_last_epochs_and_needs_every_seed(tmp_path):
    # setting 0 has one great early epoch but ends weak; setting 1 is steady and should win
    for s in (101, 102):
        fake_run(setting_dir(tmp_path, "M3", 0) / f"M3_s{s}.json", [0.9] + [0.5] * 5)
        fake_run(setting_dir(tmp_path, "M3", 1) / f"M3_s{s}.json", [0.4] + [0.6] * 5)
    best = summarize(SEARCH, [101, 102], tmp_path)
    assert best["M3"]["setting"] == {"m3_direction": -1}
    assert abs(best["M3"]["score"] - 0.6) < 1e-9
    (setting_dir(tmp_path, "M3", 1) / "M3_s102.json").unlink()  # incomplete settings cannot win
    assert summarize(SEARCH, [101, 102], tmp_path)["M3"]["setting"] == {"m3_direction": 1}


def test_tune_file_uses_real_keys_and_separate_seeds():
    seeds, _, search = load_search(Path(__file__).parents[1] / "configs" / "tune.yaml")
    assert not set(seeds) & {1, 2, 3, 4, 5}
    fields = {f.name for f in dataclasses.fields(Config)}
    for settings in search.values():
        for setting in settings:
            assert set(setting) <= fields
