"""Table for a tune-style screen: validation (last-5 mean, used for selection) and final-epoch test (information).

    python scripts/screen_table.py configs/acc_screen.yaml results/acc_screen
"""
import json
import sys
from pathlib import Path

import numpy as np
import yaml

spec = yaml.safe_load(Path(sys.argv[1]).read_text())
every = [st for settings in spec["search"].values() for st in settings]
common = {k: v for k, v in every[0].items() if all(st.get(k) == v for st in every)}  # shared by all settings
print("| setting | val last-5 | test (info) | unseen spk | ops | seeds |\n|---|---|---|---|---|---|")
for variant, settings in spec["search"].items():
    for i, st in enumerate(settings):
        runs = [json.loads(p.read_text()) for p in sorted((Path(sys.argv[2]) / variant / f"setting{i}").glob("*.json"))]
        if not runs:
            continue
        val = np.mean([np.mean([h["val_acc"] for h in r["history"][-5:]]) for r in runs]) * 100
        test = np.mean([r["test_last"]["acc"] for r in runs]) * 100
        unseen = np.mean([r["test_last"]["acc_unseen_speakers"] for r in runs]) * 100
        ops = np.mean([r["test_last"]["eff_synaptic_ops"] for r in runs]) / 1e6
        label = {k: v for k, v in st.items() if k not in common} or "control"
        print(f"| {variant} {label} | {val:.1f} | {test:.1f} | {unseen:.1f} | {ops:.2f}M | {len(runs)} |")
