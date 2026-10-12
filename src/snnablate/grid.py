"""Run every variant x seed as separate processes. Finished runs are skipped, so an interrupted grid
(e.g. the laptop went to sleep) resumes where it stopped."""
from __future__ import annotations

import argparse
import itertools
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

FACTORIAL = ["base", "M1", "M2", "M3", "M1+M2", "M1+M3", "M2+M3", "M1+M2+M3"]
PLACEBOS = ["M1P", "M3P"]


def plan(seeds, placebos: bool, out: Path, variants: list[str] | None = None):
    variants = variants or FACTORIAL + (PLACEBOS if placebos else [])
    todo = [(v, s) for v, s in itertools.product(variants, seeds) if not (out / f"{v}_s{s}.json").exists()]
    return variants, todo


def train_command(config, variant: str, seed: int, out, threads: int, overrides: list[str]) -> list[str]:
    cmd = [sys.executable, "-m", "snnablate.train", "--config", str(config), "--variant", variant,
           "--seed", str(seed), "--out", str(out), "--threads", str(threads)]
    return cmd + (["--set", *overrides] if overrides else [])


def run_parallel(jobs: list[tuple[str, list[str]]], workers: int, log_dir: Path) -> int:
    """Run (name, command) jobs as separate processes, `workers` at a time. Returns the number that failed."""
    log_dir.mkdir(parents=True, exist_ok=True)

    def launch(job):
        name, cmd = job
        with open(log_dir / f"{name}.log", "w") as f:
            code = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT)
        print(f"{'done' if code == 0 else f'FAILED ({code})'}: {name}", flush=True)
        return code

    with ThreadPoolExecutor(workers) as pool:
        codes = list(pool.map(launch, jobs))
    return sum(code != 0 for code in codes)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--placebos", action="store_true", help="also run M1P and M3P")
    ap.add_argument("--variants", nargs="+", help="run only these variants (default: all 8, plus placebos)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--out", default="results/runs")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    out = Path(args.out)
    variants, todo = plan(args.seeds, args.placebos, out, args.variants)
    print(f"{len(variants)} variants x {len(args.seeds)} seeds; {len(todo)} runs to do")
    if args.dry_run or not todo:
        for v, s in todo:
            print(f"  {v} seed {s}")
        return
    # every run gets the same thread count: results differ slightly between thread counts
    threads = max(1, (os.cpu_count() or 2) // args.workers)
    jobs = [(f"{v}_s{s}", train_command(args.config, v, s, out, threads, args.set)) for v, s in todo]
    logs = out.parent / "logs"
    failed = run_parallel(jobs, args.workers, logs)
    print(f"finished: {len(jobs) - failed} ok, {failed} failed (logs in {logs})")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
