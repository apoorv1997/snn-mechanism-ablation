"""Robustness of trained networks to corrupted input spikes.

    python -m snnablate.robustness results/robust

For every saved model (<dir>/models/<variant>_s<seed>.pt, with its run file <dir>/<variant>_s<seed>.json),
score the test set under three corruptions at three strengths each. The random corruption is seeded by
(corruption, strength, batch), so every model sees exactly the same corrupted inputs (paired):
- deletion: each input spike is dropped with probability p
- insertion: random spikes are added, as many as q x the recording's own spike count (on average)
- jitter: each input spike moves by a random whole number of time bins in [-k, k]
"""
from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

import numpy as np
import torch

from .config import Config
from .data import batches, make_splits
from .model import SNN

CORRUPTIONS = {"deletion": [0.1, 0.25, 0.5], "insertion": [0.1, 0.25, 0.5], "jitter": [1, 2, 4]}


def corrupt(x: torch.Tensor, kind: str, level: float, gen: torch.Generator) -> torch.Tensor:
    """x: [batch, time, channels] binary spikes. Returns a corrupted binary copy."""
    if kind == "deletion":
        return x * (torch.rand(x.shape, generator=gen) >= level)
    if kind == "insertion":
        rate = level * x.sum(dim=(1, 2), keepdim=True) / (x.shape[1] * x.shape[2])  # per recording
        return torch.maximum(x, (torch.rand(x.shape, generator=gen) < rate).float())
    if kind == "jitter":
        b, t, c = x.nonzero(as_tuple=True)
        shift = torch.randint(-int(level), int(level) + 1, t.shape, generator=gen)
        out = torch.zeros_like(x)
        out[b, (t + shift).clamp(0, x.shape[1] - 1), c] = 1.0  # spikes landing in the same cell merge
        return out
    raise ValueError(f"unknown corruption {kind!r}")


@torch.no_grad()
def score(model, test, seen, kind=None, level=None, batch_size: int = 256) -> dict:
    model.eval()
    correct = []
    kind_id = list(CORRUPTIONS).index(kind) if kind else 0
    for k, (x, y) in enumerate(batches(test, batch_size)):
        if kind is not None:
            gen = torch.Generator().manual_seed(10_000 * kind_id + int(100 * level) * 100 + k)
            x = corrupt(x, kind, level, gen)
        correct.append((model(x)[0].argmax(1) == y).numpy())
    correct = np.concatenate(correct)
    unseen = ~np.isin(test.speakers, seen)
    return {"acc": float(correct.mean()), "acc_unseen_speakers": float(correct[unseen].mean())}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args(argv)
    torch.set_num_threads(args.threads)
    run_dir = Path(args.run_dir)
    out_dir = run_dir / "robustness"
    out_dir.mkdir(exist_ok=True)
    data = None
    for model_path in sorted((run_dir / "models").glob("*.pt")):
        out = out_dir / f"{model_path.stem}.json"
        if out.exists():
            continue
        run = json.loads((run_dir / f"{model_path.stem}.json").read_text())
        cfg = Config(**run["config"])
        if data is None:  # every run shares the data settings
            train, _, test = make_splits(cfg)
            seen = sorted(set(train.speakers.tolist()))
            data = (test, seen)
        model = SNN(cfg)
        model.load_state_dict(torch.load(model_path))
        result = {"variant": run["variant"], "seed": run["seed"], "clean": score(model, *data)}
        for kind, levels in CORRUPTIONS.items():
            result[kind] = {str(level): score(model, *data, kind=kind, level=level) for level in levels}
        out.write_text(json.dumps(result, indent=1))
        print(f"{model_path.stem}: clean {result['clean']['acc']:.3f}  "
              + "  ".join(f"{k} {result[k][str(v[-1])]['acc']:.3f}" for k, v in CORRUPTIONS.items()), flush=True)


if __name__ == "__main__":
    main()
