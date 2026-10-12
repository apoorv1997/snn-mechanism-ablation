"""M1 (neuromodulation) and M3 (astrocyte gate), each with a placebo control.

Both are normalised to mean 1, so they change WHICH samples / clusters drive learning, never the
overall step size. Otherwise they would be confounded with a learning-rate change.
"""
from __future__ import annotations

import math

import torch


def surprise_weights(logits: torch.Tensor, labels: torch.Tensor, placebo: bool = False,
                     generator: torch.Generator | None = None) -> torch.Tensor:
    """M1: per-sample loss weights |reward - confidence|, mean 1, no gradient.

    reward = 1 if the sample is classified correctly, else 0; confidence = top softmax probability.
    Confident mistakes count most; confident correct answers barely count.
    Placebo: the same weights shuffled across the batch (right sizes, wrong samples).
    """
    with torch.no_grad():
        confidence = logits.softmax(dim=1).max(dim=1).values
        reward = (logits.argmax(dim=1) == labels).float()
        w = (reward - confidence).abs()
        if w.mean() < 1e-6:  # nothing surprising in this batch: fall back to plain averaging
            return torch.ones_like(w)
        w = w / w.mean()
        if placebo:
            w = w[torch.randperm(len(w), generator=generator, device=w.device)]
    return w


class AstroGate:
    """M3: one slow scalar per cluster of hidden neurons, scaling how fast its incoming synapses learn.

    state_c <- state_c + (drive_c - state_c) / tau, with drive_c the cluster's firing rate (placebo: a
    random level per cluster, drawn once per seed).
    gate_c = sigmoid(direction * gain * zscore(state)), rescaled to mean 1.
    It is applied AFTER the optimizer step (w <- w_old + gate * (w_new - w_old)): applied to the
    gradient instead, Adam's per-weight normalisation erases a slow gate (see notes.md).
    """

    def __init__(self, cfg, model, generator: torch.Generator | None = None):
        h = model.fc_rec.in_features
        self.cluster_of = torch.arange(h) // cfg.m3_cluster_size
        self.state = torch.zeros(math.ceil(h / cfg.m3_cluster_size))
        self.rate = 1.0 / cfg.m3_tau_steps
        self.sign_gain = cfg.m3_direction * cfg.m3_gain
        self.placebo = cfg.m3_placebo
        # placebo drive: fixed, so its cluster ranking is as persistent as the real gate's,
        # but unrelated to activity
        self.placebo_drive = torch.rand(len(self.state), generator=generator) if self.placebo else None
        # incoming synapses of hidden neuron i = row i of these (bias entry i too)
        self.params = [model.fc_in.weight, model.fc_in.bias, model.fc_rec.weight]

    def update(self, hidden_spikes: torch.Tensor, n_steps: int) -> None:
        """hidden_spikes: [batch, hidden] spike counts for the current batch."""
        if self.placebo:
            drive = self.placebo_drive
        else:
            rate = hidden_spikes.detach().float().mean(dim=0).cpu() / n_steps
            drive = torch.zeros_like(self.state).index_add_(0, self.cluster_of, rate) / torch.bincount(self.cluster_of)
        self.state += self.rate * (drive - self.state)

    def gates(self) -> torch.Tensor:
        z = (self.state - self.state.mean()) / (self.state.std(unbiased=False) + 1e-8)
        g = torch.sigmoid(self.sign_gain * z)
        return g / g.mean()

    def snapshot(self) -> list[torch.Tensor]:
        return [p.detach().clone() for p in self.params]

    @torch.no_grad()
    def apply(self, before: list[torch.Tensor]) -> None:
        g = self.gates()[self.cluster_of].to(before[0].device)  # per hidden neuron
        for p, old in zip(self.params, before):
            scale = g if p.dim() == 1 else g[:, None]
            p.copy_(old + scale * (p - old))
