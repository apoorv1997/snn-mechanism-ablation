"""Tune each mechanism's own settings with the same budget, scored on validation.

Every setting in configs/tune.yaml is trained on the tuning seeds, which are kept apart from the
evaluation seeds (1-5) so the final grid is never tuned on its own seeds. A setting's score is its
validation accuracy averaged over the last 5 epochs and over seeds, which is steadier than one best
epoch. Test accuracy is never read here.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import yaml

from .grid import run_parallel, train_command

LAST_EPOCHS = 5


def load_search(path) -> tuple[list[int], int, dict[str, list[dict]]]:
    spec = yaml.safe_load(Path(path).read_text())
    return spec["seeds"], spec["epochs"], spec["search"]


def setting_dir(out: Path, variant: str, i: int) -> Path:
    return out / variant / f"setting{i}"


def plan(search: dict, seeds: list[int], out: Path) -> list[tuple[str, int, int]]:
    """(variant, setting index, seed) for every run without a result file yet."""
    return [(v, i, s) for v, settings in search.items() for i in range(len(settings)) for s in seeds
            if not (setting_dir(out, v, i) / f"{v}_s{s}.json").exists()]


def score(run: dict) -> float:
    return float(np.mean([e["val_acc"] for e in run["history"][-LAST_EPOCHS:]]))


def summarize(search: dict, seeds: list[int], out: Path) -> dict[str, dict]:
    """Print every setting's score; return the best complete setting per mechanism."""
    best = {}
    for v, settings in search.items():
        print(f"\n{v}")
        for i, setting in enumerate(settings):
            files = [setting_dir(out, v, i) / f"{v}_s{s}.json" for s in seeds]
            scores = [score(json.loads(f.read_text())) for f in files if f.exists()]
            if not scores:
                print(f"  {setting}: no runs yet")
                continue
            mean = float(np.mean(scores))
            per_seed = " ".join(f"{x * 100:.1f}" for x in scores)
            print(f"  {setting}: val {mean * 100:.1f}  (per seed {per_seed})")
            complete = len(scores) == len(seeds)
            if complete and mean > best.get(v, {"score": -1.0})["score"]:
                best[v] = {"setting": setting, "score": mean}
    print("\nbest settings (copy into configs/base.yaml):")
    for v, b in best.items():
        values = ", ".join(f"{k}: {val}" for k, val in b["setting"].items())
        print(f"  {v}: {values}   # val {b['score'] * 100:.1f}")
    return best


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tune", default="configs/tune.yaml")
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--out", default="results/tune")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    seeds, epochs, search = load_search(args.tune)
    out = Path(args.out)
    todo = plan(search, seeds, out)
    print(f"{sum(len(s) for s in search.values())} settings x {len(seeds)} seeds; {len(todo)} runs to do")
    if args.dry_run:
        for v, i, s in todo:
            print(f"  {v} {search[v][i]} seed {s}")
        return
    threads = max(1, (os.cpu_count() or 2) // args.workers)
    jobs = []
    for v, i, s in todo:
        overrides = [f"epochs={epochs}"] + [f"{k}={val}" for k, val in search[v][i].items()]
        cmd = train_command(args.config, v, s, setting_dir(out, v, i), threads, overrides)
        jobs.append((f"{v}_setting{i}_s{s}", cmd))
    failed = run_parallel(jobs, args.workers, out / "logs") if jobs else 0
    summarize(search, seeds, out)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
