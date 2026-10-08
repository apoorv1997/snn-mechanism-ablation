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


def plan(seeds, placebos: bool, out: Path):
    variants = FACTORIAL + (PLACEBOS if placebos else [])
    todo = [(v, s) for v, s in itertools.product(variants, seeds) if not (out / f"{v}_s{s}.json").exists()]
    return variants, todo


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--placebos", action="store_true", help="also run M1P and M3P")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--out", default="results/runs")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    out = Path(args.out)
    variants, todo = plan(args.seeds, args.placebos, out)
    print(f"{len(variants)} variants x {len(args.seeds)} seeds; {len(todo)} runs to do")
    if args.dry_run or not todo:
        for v, s in todo:
            print(f"  {v} seed {s}")
        return
    threads = max(1, (os.cpu_count() or 2) // args.workers)
    logs = out.parent / "logs"
    logs.mkdir(parents=True, exist_ok=True)

    def launch(job):
        v, s = job
        cmd = [sys.executable, "-m", "snnablate.train", "--config", args.config, "--variant", v,
               "--seed", str(s), "--out", str(out), "--threads", str(threads)]
        if args.set:
            cmd += ["--set", *args.set]
        with open(logs / f"{v}_s{s}.log", "w") as f:
            code = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT)
        print(f"{'done' if code == 0 else f'FAILED ({code})'}: {v} seed {s}", flush=True)
        return code

    with ThreadPoolExecutor(args.workers) as pool:
        codes = list(pool.map(launch, todo))
    failed = sum(c != 0 for c in codes)
    print(f"finished: {len(codes) - failed} ok, {failed} failed (logs in {logs})")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
