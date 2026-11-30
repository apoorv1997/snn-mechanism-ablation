import json

import numpy as np
import pytest
import torch

from snnablate.config import Config, load_config
from snnablate.grid import FACTORIAL, plan
from snnablate.metrics import footprint_bytes, synaptic_ops
from snnablate.model import SNN
from snnablate.train import run
from test_data import write_fake_shd


def test_synaptic_ops_by_hand():
    # 3 input spikes feed 4 hidden neurons; 2 hidden spikes feed 4 recurrent + 20 readout synapses
    ops = synaptic_ops(torch.tensor([3.0]), torch.tensor([[1.0, 1.0, 0.0, 0.0]]), n_hidden=4, n_out=20)
    assert ops.item() == 3 * 4 + 2 * (4 + 20)


def test_footprint_counts_m2_mask():
    base, m2 = SNN(Config(hidden=8)), SNN(Config(hidden=8, m2=True))
    assert footprint_bytes(m2) - footprint_bytes(base) == 8 * 700  # one byte per synapse for the bool mask


@pytest.fixture
def tiny_shd(tmp_path):
    rng = np.random.default_rng(0)
    def recs(n):
        return [(np.sort(rng.uniform(0, 1.1, 50)), rng.integers(0, 700, 50)) for _ in range(n)]
    write_fake_shd(tmp_path / "shd_train.h5", recs(24), rng.integers(0, 20, 24), np.tile([0, 1, 3, 10], 6))
    write_fake_shd(tmp_path / "shd_test.h5", recs(8), rng.integers(0, 20, 8), [4, 5, 0, 1] * 2)
    return tmp_path


@pytest.mark.parametrize("variant", ["base", "M1", "M2", "M3", "M1+M2+M3", "M1P", "M3P", "M2+SR", "adlif:M1+M2+M3"])
def test_run_end_to_end(tiny_shd, tmp_path, variant):
    extra = []
    if variant.startswith("adlif:"):  # same mechanisms on the adaptive-neuron network
        variant = variant.split(":")[1]
        extra = ["neuron=adlif", "readout=li_softmax", "readout_skip_steps=2", "rec_max_gain=0", "grad_clip=1.5"]
    cfg = load_config(None, variant, [f"data_dir={tiny_shd}", "hidden=8", "epochs=2", "batch_size=8", "seed=3",
                                      "spike_reg_strength=1.0", *extra])
    res = run(cfg, tmp_path / "runs", log=lambda *_: None)
    saved = json.loads((tmp_path / "runs" / f"{variant}_s3.json").read_text())
    assert saved["variant"] == variant and len(saved["history"]) == 2
    for key in ("acc", "eff_synaptic_ops", "activation_sparsity", "acc_unseen_speakers"):
        assert key in res["test"] and key in res["test_last"]
    assert 0 <= res["test"]["activation_sparsity"] <= 1
    if "M3" in variant:
        assert all(0 < e["gate_min"] <= 1 <= e["gate_max"] for e in saved["history"])


def test_same_seed_same_result(tiny_shd, tmp_path):
    cfg = load_config(None, "M1+M3", [f"data_dir={tiny_shd}", "hidden=8", "epochs=1", "batch_size=8"])
    a, b = run(cfg, None, log=lambda *_: None), run(cfg, None, log=lambda *_: None)
    assert a["test"] == b["test"]


def test_grid_plan_skips_finished_runs(tmp_path):
    (tmp_path / "M2_s1.json").write_text("{}")
    variants, todo = plan([1, 2], placebos=True, out=tmp_path)
    assert len(variants) == 10 and ("M2", 1) not in todo and len(todo) == 19
    assert variants[:8] == FACTORIAL


def test_grid_plan_runs_only_listed_variants(tmp_path):
    variants, todo = plan([6, 7], placebos=False, out=tmp_path, variants=["base", "M1P+M2"])
    assert variants == ["base", "M1P+M2"] and len(todo) == 4


def test_shift_channels_moves_whole_recordings():
    import torch
    from snnablate.train import shift_channels
    x = torch.zeros(64, 5, 10); x[:, :, 4] = 1.0
    y = shift_channels(x, 2, torch.Generator().manual_seed(0))
    pos = y[:, 0].argmax(1)
    assert torch.equal(y.sum(dim=(1, 2)), x.sum(dim=(1, 2)))  # nothing lost away from the edges
    assert set(pos.tolist()) == {2, 3, 4, 5, 6}                 # every shift in [-2, 2] occurs
    assert torch.equal(y[:, 1:], y[:, :1].expand(-1, 4, -1))    # same shift at every time step


def test_surrogate_scale_scales_the_gradient():
    import torch
    from snnablate.model import SlayerSpike
    v = torch.tensor([0.1, -0.3], requires_grad=True)
    SlayerSpike.apply(v, 0.4).sum().backward()
    g4 = v.grad.clone(); v.grad = None
    SlayerSpike.apply(v, 0.1).sum().backward()
    assert torch.allclose(v.grad * 4, g4)
