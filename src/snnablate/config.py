"""Run configuration: YAML defaults + a variant string + command-line overrides."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path

import yaml

# Variant tokens. "P" marks a placebo control (see mechanisms.py).
# SR is not a mechanism: a firing-rate penalty used as a control for M1's effect on activity.
TOKENS = {"M1", "M2", "M3", "M1P", "M3P", "SR"}


@dataclass
class Config:
    # data
    data_dir: str = "data"
    dt_ms: float = 10.0
    max_time_s: float = 1.2
    val_speakers: list[int] = field(default_factory=lambda: [3, 10])
    val_fraction: float = 0.0  # > 0: validation = this random share of training recordings (seed 42), not whole speakers
    input_pool: int = 1        # merge groups of this many neighbouring input channels (700 -> 700 / pool)
    input_counts: bool = False # feed spike counts per time bin instead of 1 if any spike
    # network
    hidden: int = 256
    beta: float = 0.95
    readout: str = "mean"      # mean | max over time of the readout membrane | li_softmax (see model.py)
    neuron: str = "lif"        # lif (snnTorch Leaky, fixed decay) | adlif (adaptive LIF, Baronig et al. 2025)
    tau_u_ms: list[float] = field(default_factory=lambda: [20.0, 100.0])    # adlif: membrane time constant range
    tau_w_ms: list[float] = field(default_factory=lambda: [240.0, 1200.0])  # adlif: adaptation time constant range
    tau_out_ms: float = 60.0   # li_softmax readout time constant
    adlif_q: float = 120.0     # adlif: a = q * a_hat (a_hat in [0, 1]), b = q * b_hat (b_hat in [0, 2])
    readout_skip_steps: int = 0  # li_softmax: ignore the readout's first steps (it has seen too little yet)
    readout_loss: str = "log_mean"  # li_softmax only: log_mean = log of the mean probability; sum = sum of
                                    # per-step probabilities used as logits (Baronig et al.'s loss)
    readout_valid_only: bool = False  # li_softmax only: count only steps up to the recording's last input
                                      # spike (at least readout_min_s), not the trailing silence
    readout_min_s: float = 1.0
    rec_init_scale: float = 1.0
    rec_max_gain: float = 0.0  # cap on the recurrent weights' singular values; 0 = no cap
    # training
    epochs: int = 50
    batch_size: int = 128
    lr: float = 1e-3
    dropout: float = 0.0       # share of hidden spikes dropped during training (0 = off)
    dropout_recurrent: bool = True  # dropped spikes also miss the recurrent input (False: readout only, as Baronig et al.)
    weight_decay: float = 0.0  # decoupled weight decay (AdamW); 0 = plain Adam
    rec_lr_scale: float = 1.0  # learning rate of the recurrent weights = lr * rec_lr_scale
    grad_clip: float = 0.0     # rescale the gradient when its norm exceeds this (0 = off)
    lr_schedule: str = "constant"  # constant | cosine (decays to zero over the run, per epoch)
    aug_shift: int = 0         # training only: shift each recording by up to +-k input channels (0 = off)
    surrogate_c: float = 0.4   # adLIF surrogate-gradient scale c (SLAYER)
    device: str = "cpu"
    save_model: bool = False   # write the final-epoch weights to <out>/models/<variant>_s<seed>.pt
    seed: int = 0
    # mechanisms on/off
    m1: bool = False
    m1_placebo: bool = False
    m2: bool = False
    m3: bool = False
    m3_placebo: bool = False
    spike_reg: bool = False
    # mechanism settings
    m2_branch_frac: float = 0.5
    m2_saturation: float = 1.0
    m3_cluster_size: int = 32
    m3_tau_steps: float = 100.0
    m3_direction: int = 1
    m3_gain: float = 2.0
    # SR: loss += spike_reg_strength * mean firing probability of the hidden neurons
    spike_reg_strength: float = 0.0

    @property
    def n_bins(self) -> int:
        return int(round(self.max_time_s * 1000 / self.dt_ms))

    @property
    def variant(self) -> str:
        """Canonical variant name, e.g. 'base', 'M1+M3', 'M1P'."""
        parts = []
        if self.m1:
            parts.append("M1P" if self.m1_placebo else "M1")
        if self.m2:
            parts.append("M2")
        if self.m3:
            parts.append("M3P" if self.m3_placebo else "M3")
        if self.spike_reg:
            parts.append("SR")
        return "+".join(parts) or "base"


def parse_variant(spec: str) -> dict:
    """'M1+M3' -> {'m1': True, 'm3': True}; 'base' -> {}; 'M3P' -> M3 with its placebo."""
    if spec in ("", "base"):
        return {}
    flags = {}
    for tok in spec.upper().split("+"):
        if tok not in TOKENS:
            raise ValueError(f"unknown mechanism {tok!r}; use base or a '+'-joined subset of {sorted(TOKENS)}")
        if tok == "SR":
            flags["spike_reg"] = True
            continue
        mech = tok[:2].lower()
        flags[mech] = True
        if tok.endswith("P"):
            flags[f"{mech}_placebo"] = True
    return flags


def _coerce(value: str, current):
    if isinstance(current, bool):
        return value.lower() in ("1", "true", "yes")
    if isinstance(current, list):
        return [type(current[0])(v) for v in value.split(",")] if current else value.split(",")
    return type(current)(value)


def load_config(path: str | Path | None = None, variant: str = "base", overrides: list[str] | None = None) -> Config:
    """Defaults < YAML file < variant flags < key=value overrides."""
    cfg = Config()
    if path:
        values = yaml.safe_load(Path(path).read_text()) or {}
        unknown = set(values) - {f.name for f in dataclasses.fields(Config)}
        if unknown:
            raise ValueError(f"unknown config keys in {path}: {sorted(unknown)}")
        cfg = dataclasses.replace(cfg, **values)
    cfg = dataclasses.replace(cfg, **parse_variant(variant))
    for item in overrides or []:
        key, _, value = item.partition("=")
        if not hasattr(cfg, key):
            raise ValueError(f"unknown override {key!r}")
        cfg = dataclasses.replace(cfg, **{key: _coerce(value, getattr(cfg, key))})
    return cfg
