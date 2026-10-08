"""Accuracy and cost metrics. Cost metrics follow NeuroBench's definitions (Yik et al., 2025).

- effective synaptic operations: each spike x the synapses it feeds (binary activations -> accumulates)
- dense operations: what hardware without sparsity support would compute
- activation sparsity: fraction of (hidden neuron, time step) slots without a spike
- footprint: bytes needed to store the model (parameters and buffers)
"""
from __future__ import annotations

import numpy as np
import torch

from .data import batches

PJ_PER_AC = 0.9  # 45 nm accumulate (Horowitz, 2014); a secondary, illustrative energy estimate


def synaptic_ops(input_spikes, hidden_spikes, n_hidden: int, n_out: int):
    """Effective ACs per sample: input spikes feed every hidden neuron; hidden spikes feed the
    recurrent layer and the readout."""
    return input_spikes * n_hidden + hidden_spikes.sum(dim=1) * (n_hidden + n_out)


def dense_ops(model, n_steps: int) -> int:
    n_in, h, n_out = model.fc_in.in_features, model.fc_rec.in_features, model.fc_out.out_features
    return n_steps * (n_in * h + h * h + h * n_out)


def footprint_bytes(model) -> int:
    return sum(t.numel() * t.element_size() for t in list(model.parameters()) + list(model.buffers()))


@torch.no_grad()
def evaluate(model, data, batch_size: int = 256, device: str = "cpu", seen_speakers=None) -> dict:
    """Accuracy and cost on a split. With seen_speakers, accuracy is also split into recordings from
    speakers seen in training vs unseen ones (SHD's test set is mostly unseen speakers)."""
    model.eval()
    correct, ops, spikes, inputs = [], [], [], []
    n_steps = None
    for x, y in batches(data, batch_size):
        logits, st = model(x.to(device))
        n_steps = st["n_steps"]
        correct.append((logits.argmax(1).cpu() == y).numpy())
        ops.append(synaptic_ops(st["input_spikes"], st["hidden_spikes"], model.fc_rec.in_features,
                                model.fc_out.out_features).cpu().numpy())
        spikes.append(st["hidden_spikes"].sum(1).cpu().numpy())
        inputs.append(st["input_spikes"].cpu().numpy())
    model.train()
    correct, ops, spikes = np.concatenate(correct), np.concatenate(ops), np.concatenate(spikes)
    slots = model.fc_rec.in_features * n_steps
    out = {
        "acc": float(correct.mean()),
        "eff_synaptic_ops": float(ops.mean()),
        "dense_ops": dense_ops(model, n_steps),
        "hidden_spikes": float(spikes.mean()),
        "activation_sparsity": float(1 - spikes.mean() / slots),
        "energy_pj": float(PJ_PER_AC * ops.mean()),
    }
    if seen_speakers is not None:
        seen = np.isin(data.speakers, seen_speakers)
        out["acc_seen_speakers"] = float(correct[seen].mean()) if seen.any() else None
        out["acc_unseen_speakers"] = float(correct[~seen].mean()) if (~seen).any() else None
    return out
