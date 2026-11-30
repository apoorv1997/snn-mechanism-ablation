"""Robustness of trained networks to corrupted input spikes.

    python -m snnablate.robustness results/robust

For every saved model (<dir>/models/<variant>_s<seed>.pt, with its run file <dir>/<variant>_s<seed>.json),
score the test set under three corruptions at three strengths each. The random corruption is seeded by
(corruption, strength, batch), so every model sees exactly the same corrupted inputs (paired):
- deletion: each input spike is dropped with probability p
- insertion: random spikes are added, as many as q x the recording's own spike count (on average)
- jitter: each input spike moves by a random whole number of time bins in [-k, k]
Binary input (one cell holds at most one spike) and spike-count input (pooled channels) get the same
three corruptions applied to each spike: thinning, Poisson extra spikes, and per-spike shifts. Count
input runs at 4 ms bins, so its jitter levels are in 4 ms bins (1, 2, 3, 5, 10 = 4 to 40 ms).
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
COUNT_CORRUPTIONS = {"deletion": [0.1, 0.25, 0.5], "insertion": [0.1, 0.25, 0.5], "jitter": [1, 2, 3, 5, 10]}


def levels_for(cfg) -> dict:
    return COUNT_CORRUPTIONS if cfg.input_counts else CORRUPTIONS


def corrupt(x: torch.Tensor, kind: str, level: float, gen: torch.Generator, counts: bool = False) -> torch.Tensor:
    """x: [batch, time, channels] binary spikes (or spike counts if counts). Returns a corrupted copy."""
    if counts:
        return corrupt_counts(x, kind, level, gen)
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


def corrupt_counts(x: torch.Tensor, kind: str, level: float, gen: torch.Generator) -> torch.Tensor:
    """Spike-count version: every spike in a cell is treated on its own."""
    if kind == "deletion":  # each spike kept with probability 1 - p
        return torch.binomial(x, torch.full_like(x, 1 - level), generator=gen)
    if kind == "insertion":  # Poisson extra spikes, q x the recording's own count on average
        rate = level * x.sum(dim=(1, 2), keepdim=True) / (x.shape[1] * x.shape[2])
        return x + torch.poisson(rate.expand_as(x).contiguous(), generator=gen)
    if kind == "jitter":  # each spike gets its own shift; nothing merges
        b, t, c = x.nonzero(as_tuple=True)
        n = x[b, t, c].long()
        b, t, c = b.repeat_interleave(n), t.repeat_interleave(n), c.repeat_interleave(n)
        shift = torch.randint(-int(level), int(level) + 1, t.shape, generator=gen)
        out = torch.zeros_like(x)
        out.index_put_((b, (t + shift).clamp(0, x.shape[1] - 1), c), torch.ones_like(t, dtype=x.dtype), accumulate=True)
        return out
    raise ValueError(f"unknown corruption {kind!r}")


@torch.no_grad()
def score(model, test, seen, kind=None, level=None, batch_size: int = 256, counts: bool = False) -> dict:
    model.eval()
    correct = []
    kind_id = list(CORRUPTIONS).index(kind) if kind else 0
    for k, (x, y) in enumerate(batches(test, batch_size)):
        if kind is not None:
            gen = torch.Generator().manual_seed(10_000 * kind_id + int(100 * level) * 100 + k)
            x = corrupt(x, kind, level, gen, counts)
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
        table = levels_for(cfg)
        result = {"variant": run["variant"], "seed": run["seed"], "clean": score(model, *data, counts=cfg.input_counts)}
        for kind, levels in table.items():
            result[kind] = {str(level): score(model, *data, kind=kind, level=level, counts=cfg.input_counts)
                            for level in levels}
        out.write_text(json.dumps(result, indent=1))
        print(f"{model_path.stem}: clean {result['clean']['acc']:.3f}  "
              + "  ".join(f"{k} {result[k][str(v[-1])]['acc']:.3f}" for k, v in table.items()), flush=True)


if __name__ == "__main__":
    main()
