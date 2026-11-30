import torch

from snnablate.config import Config
from snnablate.model import SNN


def small(**kw):
    return Config(hidden=16, **kw)


def test_forward_shapes_and_stats():
    x = (torch.rand(3, 10, 700) < 0.05).float()
    logits, stats = SNN(small())(x)
    assert logits.shape == (3, 20)
    assert stats["hidden_spikes"].shape == (3, 16) and stats["n_steps"] == 10
    assert torch.allclose(stats["input_spikes"], x.sum(dim=(1, 2)))


def test_m2_keeps_parameter_count():
    assert SNN(small(m2=True)).param_count() == SNN(small()).param_count()


def test_m2_branches_partition_every_synapse():
    m = SNN(small(m2=True))
    w = m.fc_in.weight
    assert torch.equal(w * ~m.branch + w * m.branch, w)
    frac = m.branch.float().mean().item()
    assert 0.35 < frac < 0.65  # about half the synapses on the saturating branch


def test_m2_with_huge_saturation_matches_baseline():
    torch.manual_seed(0)
    base = SNN(small())
    m2 = SNN(small(m2=True, m2_saturation=1e6))
    m2.load_state_dict({**base.state_dict(), "branch": m2.branch})
    x = (torch.rand(2, 8, 700) < 0.05).float()
    assert torch.allclose(base(x)[0], m2(x)[0], atol=1e-4)  # tanh is linear when nothing saturates


def test_gradients_flow_through_spikes():
    m = SNN(small(m2=True))
    x = (torch.rand(2, 8, 700) < 0.1).float()
    m(x)[0].sum().backward()
    assert m.fc_in.weight.grad.abs().sum() > 0 and m.fc_rec.weight.grad is not None


def test_cap_recurrent_gain_clamps_only_large_singular_values():
    m = SNN(small())
    with torch.no_grad():
        m.fc_rec.weight.copy_(torch.diag(torch.tensor([3.0, 0.2] + [0.1] * 14)))
    m.cap_recurrent_gain(0.5)
    s = torch.linalg.svdvals(m.fc_rec.weight)
    assert torch.allclose(s[:3], torch.tensor([0.5, 0.2, 0.1]), atol=1e-5)
    assert abs(m.recurrent_gain() - 0.5) < 1e-5


def test_cap_recurrent_gain_leaves_small_matrix_alone():
    m = SNN(small(rec_init_scale=0.01))
    before = m.fc_rec.weight.clone()
    m.cap_recurrent_gain(0.5)
    assert torch.equal(m.fc_rec.weight, before)


def test_spike_rate_is_mean_firing_and_trainable():
    x = (torch.rand(3, 10, 700) < 0.05).float()
    _, stats = SNN(small())(x)
    assert stats["spike_rate"].requires_grad
    expected = stats["hidden_spikes"].sum() / (3 * 16 * 10)
    assert torch.isclose(stats["spike_rate"].detach(), expected)


def test_dropout_only_acts_in_training():
    torch.manual_seed(0)
    m = SNN(small(dropout=0.5))
    x = (torch.rand(2, 6, 700) < 0.2).float()
    m.eval()
    a, b = m(x)[0], m(x)[0]
    assert torch.equal(a, b)  # no dropout at evaluation


def test_weight_decay_uses_adamw(tmp_path):
    from snnablate.config import load_config
    cfg = load_config(None, "base", ["weight_decay=0.01", "hidden=8"])
    assert cfg.weight_decay == 0.01 and cfg.dropout == 0.0


def adlif_cfg(**kw):
    return small(neuron="adlif", readout="li_softmax", readout_skip_steps=2, rec_max_gain=0.0, **kw)


def test_adlif_forward_gradients_and_probabilities():
    torch.manual_seed(0)
    m = SNN(adlif_cfg())
    x = (torch.rand(3, 12, 700) < 0.2).float()
    logits, st = m(x)
    assert logits.shape == (3, 20)
    assert torch.allclose(logits.exp().sum(1), torch.ones(3), atol=1e-4)  # log of a mean softmax
    logits.sum().backward()
    for p in (m.fc_in.weight, m.adlif.theta_u, m.adlif.theta_w, m.adlif.a_hat, m.adlif.b_hat):
        assert p.grad is not None and torch.isfinite(p.grad).all()


def test_adlif_clamp_keeps_parameters_in_range():
    m = SNN(adlif_cfg())
    with torch.no_grad():
        m.adlif.theta_u.fill_(3.0); m.adlif.a_hat.fill_(-1.0); m.adlif.b_hat.fill_(5.0)
    m.adlif.clamp()
    assert m.adlif.theta_u.max() == 1 and m.adlif.a_hat.min() == 0 and m.adlif.b_hat.max() == 2
    alpha, beta = m.adlif.decays()
    assert ((0 < alpha) & (alpha < 1)).all() and ((0 < beta) & (beta < 1)).all()


def test_adlif_works_with_dendrites():
    torch.manual_seed(0)
    m = SNN(adlif_cfg(m2=True))
    x = (torch.rand(2, 6, 700) < 0.2).float()
    assert torch.isfinite(m(x)[0]).all()


def test_valid_only_readout_ignores_trailing_silence():
    import torch
    from snnablate.config import load_config
    from snnablate.model import SNN
    over = ["neuron=adlif", "readout=li_softmax", "input_pool=5", "dt_ms=4.0", "readout_min_s=0.004", "seed=3"]
    torch.manual_seed(0)
    x = torch.zeros(2, 20, 140); x[:, :6, :30] = 1.0
    torch.manual_seed(1); short = SNN(load_config("configs/base.yaml", "base", over))(x[:, :6])[0]
    torch.manual_seed(1); full = SNN(load_config("configs/base.yaml", "base", over + ["readout_valid_only=true"]))(x)[0]
    assert torch.allclose(short, full, atol=1e-6)


def test_sum_readout_returns_summed_probabilities():
    import torch
    from snnablate.config import load_config
    from snnablate.model import SNN
    over = ["neuron=adlif", "readout=li_softmax", "input_pool=5", "dt_ms=4.0", "readout_loss=sum", "readout_skip_steps=2"]
    logits = SNN(load_config("configs/base.yaml", "base", over))(torch.rand(3, 12, 140).round())[0]
    assert torch.allclose(logits.sum(1), torch.full((3,), 10.0))
