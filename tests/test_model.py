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
