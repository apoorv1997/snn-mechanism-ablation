"""Recurrent LIF network. M2 (dendrites) changes how each hidden neuron combines its inputs."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import snntorch as snn
from snntorch import surrogate

from .data import N_CHANNELS, N_CLASSES


class SNN(nn.Module):
    """Input -> one recurrent layer of LIF neurons -> leaky (non-spiking) readout.

    M2: every input synapse of a hidden neuron belongs to one of two dendritic branches (a fixed
    random split). Branch currents are summed at the soma, but one branch first passes through a
    saturating curve s * tanh(I / s). The split is a boolean mask, not new weights, so the
    parameter count equals the baseline's.
    """

    def __init__(self, cfg, n_in: int = N_CHANNELS, n_out: int = N_CLASSES):
        super().__init__()
        h = cfg.hidden
        self.fc_in = nn.Linear(n_in, h)
        self.fc_rec = nn.Linear(h, h, bias=False)
        self.fc_out = nn.Linear(h, n_out)
        with torch.no_grad():
            self.fc_rec.weight.mul_(cfg.rec_init_scale)  # 1.0 = PyTorch's default init
        self.lif = snn.Leaky(beta=cfg.beta, spike_grad=surrogate.atan())
        self.beta, self.readout = cfg.beta, cfg.readout
        self.dropout = nn.Dropout(cfg.dropout) if cfg.dropout > 0 else None
        self.m2, self.sat = cfg.m2, cfg.m2_saturation
        if cfg.m2:
            g = torch.Generator().manual_seed(cfg.seed)
            self.register_buffer("branch", torch.rand(h, n_in, generator=g) < cfg.m2_branch_frac)

    def input_current(self, x_t: torch.Tensor, w_lin=None, w_sat=None) -> torch.Tensor:
        if not self.m2:
            return self.fc_in(x_t)
        return F.linear(x_t, w_lin, self.fc_in.bias) + self.sat * torch.tanh(F.linear(x_t, w_sat) / self.sat)

    def forward(self, x: torch.Tensor):
        """x: [batch, time, n_in] binary spikes. Returns (logits, stats)."""
        b, t_steps, _ = x.shape
        h = self.fc_rec.in_features
        mem = torch.zeros(b, h, device=x.device)
        spk = torch.zeros(b, h, device=x.device)
        out_mem = torch.zeros(b, self.fc_out.out_features, device=x.device)
        w_lin = w_sat = None
        if self.m2:  # split the weights once per forward pass, not every time step
            w_lin = self.fc_in.weight * (~self.branch)
            w_sat = self.fc_in.weight * self.branch
        agg = torch.full_like(out_mem, -torch.inf) if self.readout == "max" else torch.zeros_like(out_mem)
        hidden_spikes = torch.zeros(b, h, device=x.device)
        spike_sum = torch.zeros((), device=x.device)  # keeps its gradient, for the SR penalty
        for t in range(t_steps):
            cur = self.input_current(x[:, t], w_lin, w_sat) + self.fc_rec(spk)
            spk, mem = self.lif(cur, mem)
            hidden_spikes = hidden_spikes + spk.detach()
            spike_sum = spike_sum + spk.sum()
            if self.dropout is not None:  # dropped spikes reach neither the readout nor the recurrent layer
                spk = self.dropout(spk)
            out_mem = self.beta * out_mem + self.fc_out(spk)
            agg = torch.maximum(agg, out_mem) if self.readout == "max" else agg + out_mem
        logits = agg if self.readout == "max" else agg / t_steps
        stats = {
            "input_spikes": x.detach().sum(dim=(1, 2)),   # [batch]
            "hidden_spikes": hidden_spikes,              # [batch, hidden], counts over time
            "n_steps": t_steps,
            "spike_rate": spike_sum / (b * h * t_steps),  # mean firing probability, differentiable
        }
        return logits, stats

    @torch.no_grad()
    def cap_recurrent_gain(self, max_gain: float) -> None:
        """Clamp the recurrent matrix's singular values at max_gain.

        A singular value is how much the matrix can amplify activity along one direction. Clamping
        only the large ones keeps every other learned direction unchanged.
        """
        w = self.fc_rec.weight
        try:
            u, s, vh = torch.linalg.svd(w)
        except torch.linalg.LinAlgError:
            # rare float32 non-convergence; float64 SVD converges and runs that never fail are unchanged
            u, s, vh = (t.to(w.dtype) for t in torch.linalg.svd(w.double()))
        if s[0] > max_gain:
            w.copy_(u @ torch.diag(s.clamp(max=max_gain)) @ vh)

    def recurrent_gain(self) -> float:
        """Largest singular value of the recurrent matrix."""
        return torch.linalg.matrix_norm(self.fc_rec.weight.detach(), ord=2).item()

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())
