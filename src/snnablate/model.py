"""Recurrent spiking network. M2 (dendrites) changes how each hidden neuron combines its inputs.

Two hidden-neuron models: snnTorch's leaky integrate-and-fire with one fixed decay (the original
baseline), or the adaptive LIF of Baronig et al. (2025), "SE-adLIF": every neuron learns its own membrane
and adaptation time constants and its adaptation strengths.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import snntorch as snn
from snntorch import surrogate

from .data import N_CHANNELS, N_CLASSES


class SlayerSpike(torch.autograd.Function):
    """Heaviside step forward; SLAYER surrogate c * alpha / (2 exp(alpha |v|)) backward."""
    ALPHA = 5.0

    @staticmethod
    def forward(ctx, v, c):
        ctx.save_for_backward(v)
        ctx.c = c
        return (v > 0).float()

    @staticmethod
    def backward(ctx, grad):
        (v,) = ctx.saved_tensors
        a = SlayerSpike.ALPHA
        return grad * ctx.c * a / (2 * torch.exp(a * v.abs())), None


class AdLIF(nn.Module):
    """Adaptive LIF neurons, symplectic-Euler form (Baronig et al. 2025, eqs. 7, 8, 10):

        u_hat = alpha * u + (1 - alpha) * (I - w)
        s     = step(u_hat - 1)
        u     = u_hat * (1 - s)                        (reset; s detached)
        w     = beta * w + (1 - beta) * (a * u + b * s)  (uses the reset u)

    alpha = exp(-1/tau_u), beta = exp(-1/tau_w), time constants in steps. Each neuron learns tau_u,
    tau_w, a and b, stored as numbers in [0, 1] (or [0, 2] for b) mapped onto their ranges, so Adam
    sees parameters of similar size. clamp() keeps them in range after every update.
    """

    def __init__(self, cfg, h: int):
        super().__init__()
        steps = lambda ms: [t / cfg.dt_ms for t in ms]  # noqa: E731
        self.tau_u_range, self.tau_w_range = steps(cfg.tau_u_ms), steps(cfg.tau_w_ms)
        self.q = cfg.adlif_q
        self.c = cfg.surrogate_c
        self.theta_u = nn.Parameter(torch.rand(h))
        self.theta_w = nn.Parameter(torch.rand(h))
        self.a_hat = nn.Parameter(torch.rand(h))
        self.b_hat = nn.Parameter(2 * torch.rand(h))

    def decays(self):
        (u0, u1), (w0, w1) = self.tau_u_range, self.tau_w_range
        alpha = torch.exp(-1 / (u0 + self.theta_u * (u1 - u0)))
        beta = torch.exp(-1 / (w0 + self.theta_w * (w1 - w0)))
        return alpha, beta

    def step(self, cur, u, w, alpha, beta):
        u_hat = alpha * u + (1 - alpha) * (cur - w)
        s = SlayerSpike.apply(u_hat - 1.0, self.c)
        u = u_hat * (1 - s.detach())
        w = beta * w + (1 - beta) * (self.q * self.a_hat * u + self.q * self.b_hat * s)
        return s, u, w

    @torch.no_grad()
    def clamp(self):
        self.theta_u.clamp_(0, 1)
        self.theta_w.clamp_(0, 1)
        self.a_hat.clamp_(0, 1)
        self.b_hat.clamp_(0, 2)


class SNN(nn.Module):
    """Input -> one recurrent layer of LIF neurons -> leaky (non-spiking) readout.

    M2: every input synapse of a hidden neuron belongs to one of two dendritic branches (a fixed
    random split). Branch currents are summed at the soma, but one branch first passes through a
    saturating curve s * tanh(I / s). The split is a boolean mask, not new weights, so the
    parameter count equals the baseline's.
    """

    def __init__(self, cfg, n_in: int | None = None, n_out: int = N_CLASSES):
        super().__init__()
        n_in = n_in or N_CHANNELS // cfg.input_pool
        h = cfg.hidden
        self.fc_in = nn.Linear(n_in, h)
        self.fc_rec = nn.Linear(h, h, bias=False)
        self.fc_out = nn.Linear(h, n_out)
        self.neuron = cfg.neuron
        if cfg.neuron == "adlif":
            nn.init.orthogonal_(self.fc_rec.weight)  # as in Baronig et al. (2025)
            self.adlif = AdLIF(cfg, h)
        else:
            with torch.no_grad():
                self.fc_rec.weight.mul_(cfg.rec_init_scale)  # 1.0 = PyTorch's default init
            self.lif = snn.Leaky(beta=cfg.beta, spike_grad=surrogate.atan())
        self.gamma = float(torch.exp(torch.tensor(-cfg.dt_ms / cfg.tau_out_ms)))  # li_softmax readout decay
        self.skip = cfg.readout_skip_steps
        self.readout_loss, self.valid_only = cfg.readout_loss, cfg.readout_valid_only
        self.min_steps = int(round(cfg.readout_min_s * 1000 / cfg.dt_ms))
        self.beta, self.readout = cfg.beta, cfg.readout
        self.dropout = nn.Dropout(cfg.dropout) if cfg.dropout > 0 else None
        self.drop_rec = cfg.dropout_recurrent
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
        if self.neuron == "adlif":
            w_adapt = torch.zeros(b, h, device=x.device)
            alpha, beta = self.adlif.decays()
        hidden_spikes = torch.zeros(b, h, device=x.device)
        if self.valid_only:  # steps that count: up to each recording's last input spike, at least min_steps
            active = x.detach().sum(2) > 0
            last = torch.where(active.any(1), t_steps - active.flip(1).float().argmax(1), torch.zeros(b, dtype=torch.long))
            length = last.clamp(min=min(self.min_steps, t_steps))
        else:
            length = torch.full((b,), t_steps, device=x.device)
        spike_sum = torch.zeros((), device=x.device)  # keeps its gradient, for the SR penalty
        for t in range(t_steps):
            cur = self.input_current(x[:, t], w_lin, w_sat) + self.fc_rec(spk)
            if self.neuron == "adlif":
                spk, mem, w_adapt = self.adlif.step(cur, mem, w_adapt, alpha, beta)
            else:
                spk, mem = self.lif(cur, mem)
            hidden_spikes = hidden_spikes + spk.detach()
            spike_sum = spike_sum + spk.sum()
            spk_out = self.dropout(spk) if self.dropout is not None else spk
            if self.drop_rec:  # dropped spikes reach neither the readout nor the recurrent layer
                spk = spk_out
            if self.readout == "li_softmax":  # leaky integrator; average its softmax over time
                out_mem = self.gamma * out_mem + (1 - self.gamma) * self.fc_out(spk_out)
                if t >= self.skip:
                    agg = agg + out_mem.softmax(dim=1) * (t < length).unsqueeze(1)
                continue
            out_mem = self.beta * out_mem + self.fc_out(spk_out)
            agg = torch.maximum(agg, out_mem) if self.readout == "max" else agg + out_mem
        if self.readout == "li_softmax":
            # log of the mean class probability: cross-entropy on it is Baronig et al.'s loss
            if self.readout_loss == "sum":
                logits = agg
            else:
                logits = torch.log(agg / (length - self.skip).clamp(min=1).unsqueeze(1) + 1e-12)
        else:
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
