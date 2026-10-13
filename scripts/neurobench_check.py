"""Cross-check our synaptic-operation counts against NeuroBench's own counting function.

Needs an environment with the neurobench package (kept separate from the experiment environment so
its dependencies cannot change the training results):
    <env with neurobench>/bin/python scripts/neurobench_check.py results/confirm4 --samples 512

For each saved model, the network is replayed step by step on the same test recordings and every
layer's input is passed to neurobench's single_layer_MACs (spiking inputs -> accumulate operations;
bias not counted). M2's input layer is two masked weight matrices, so both are counted. The result is
compared with snnablate.metrics.synaptic_ops on the same recordings. Expected small gap: our formula
also counts the last time step's spikes into the recurrent layer, a step that never runs.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from neurobench.metrics.utils.layers import single_layer_MACs

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from snnablate.config import Config  # noqa: E402
from snnablate.data import make_splits  # noqa: E402
from snnablate.metrics import synaptic_ops  # noqa: E402
from snnablate.model import SNN  # noqa: E402


def masked_linear(weight: torch.Tensor) -> nn.Linear:
    layer = nn.Linear(weight.shape[1], weight.shape[0], bias=False)
    layer.weight.data = weight.clone()
    return layer


@torch.no_grad()
def neurobench_ops(model: SNN, x: torch.Tensor) -> tuple[float, float]:
    """(total ACs per sample by NeuroBench, of which recurrent ACs at the last step are absent)."""
    b, t_steps, _ = x.shape
    h = model.fc_rec.in_features
    mem = torch.zeros(b, h)
    spk = torch.zeros(b, h)
    w_lin = w_sat = None
    in_layers = [model.fc_in]
    if model.m2:
        w_lin = model.fc_in.weight * (~model.branch)
        w_sat = model.fc_in.weight * model.branch
        in_layers = [masked_linear(w_lin), masked_linear(w_sat)]
    total = 0
    for t in range(t_steps):
        xt = x[:, t]
        total += sum(single_layer_MACs(xt, layer)[0] for layer in in_layers)
        total += single_layer_MACs(spk, model.fc_rec)[0]  # previous step's spikes into the recurrent layer
        cur = model.input_current(xt, w_lin, w_sat) + model.fc_rec(spk)
        spk, mem = model.lif(cur, mem)
        total += single_layer_MACs(spk, model.fc_out)[0]
    last_step_recurrent = spk.sum().item() * h  # what our formula adds for the step that never runs
    return total / b, last_step_recurrent / b


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", help="folder whose subfolders contain <variant>_s<seed>.json and models/")
    ap.add_argument("--samples", type=int, default=512)
    args = ap.parse_args(argv)
    rows, data = [], None
    for model_path in sorted(Path(args.run_dir).rglob("models/*.pt")):
        run = json.loads((model_path.parent.parent / f"{model_path.stem}.json").read_text())
        cfg = Config(**run["config"])
        if data is None:
            _, _, test = make_splits(cfg)
            idx = np.random.default_rng(0).choice(len(test), size=args.samples, replace=False)
            x = test.dense(np.sort(idx))
            data = x
        model = SNN(cfg)
        model.load_state_dict(torch.load(model_path))
        model.eval()
        with torch.no_grad():
            _, st = model(data)
        ours = synaptic_ops(st["input_spikes"], st["hidden_spikes"], cfg.hidden, 20).mean().item()
        nb, last = neurobench_ops(model, data)
        rows.append((model_path.parent.parent.name, run["variant"], run["seed"], ours, nb, last))
        print(f"{run['variant']:<7} s{run['seed']}  ours {ours / 1e6:.4f}M  neurobench {nb / 1e6:.4f}M  "
              f"difference {(ours - nb) / ours * 100:+.3f}%  (last-step recurrent {last / 1e6:.4f}M)", flush=True)
    diffs = np.array([(r[3] - r[4] - r[5]) / r[3] for r in rows])
    print(f"\n{len(rows)} models; after removing the last-step term, max relative difference "
          f"{np.abs(diffs).max() * 100:.4f}%")


if __name__ == "__main__":
    main()
