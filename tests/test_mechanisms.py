import torch

from snnablate.config import Config
from snnablate.mechanisms import AstroGate, surprise_weights
from snnablate.model import SNN


def test_surprise_weights_mean_one_no_grad_and_ordering():
    labels = torch.tensor([0, 0, 0, 0])
    logits = torch.tensor([[5.0, 0, 0],    # confident and right   -> small weight
                           [0, 5.0, 0],    # confident and wrong   -> large weight
                           [0.2, 0, 0.1],  # unsure and right      -> medium weight
                           [0, 0.2, 0.1]], requires_grad=True)
    w = surprise_weights(logits, labels)
    assert not w.requires_grad
    assert torch.isclose(w.mean(), torch.tensor(1.0))
    assert w[1] > w[2] > w[0]


def test_surprise_placebo_is_a_shuffle():
    logits, labels = torch.randn(32, 20), torch.randint(0, 20, (32,))
    real = surprise_weights(logits, labels)
    fake = surprise_weights(logits, labels, placebo=True, generator=torch.Generator().manual_seed(0))
    assert torch.allclose(real.sort().values, fake.sort().values) and not torch.allclose(real, fake)


def gate_setup(**kw):
    cfg = Config(hidden=8, m3=True, m3_cluster_size=4, m3_tau_steps=1.0, **kw)  # tau=1: state = latest drive
    model = SNN(cfg)
    return model, AstroGate(cfg, model, torch.Generator().manual_seed(0))


def test_gate_starts_neutral_and_has_mean_one():
    _, gate = gate_setup()
    assert torch.allclose(gate.gates(), torch.ones(2))
    gate.update(torch.tensor([[9.0] * 4 + [1.0] * 4]), n_steps=10)
    assert torch.isclose(gate.gates().mean(), torch.tensor(1.0))


def test_gate_direction():
    busy_first = torch.tensor([[9.0] * 4 + [1.0] * 4])
    _, up = gate_setup(m3_direction=1)
    _, down = gate_setup(m3_direction=-1)
    up.update(busy_first, 10)
    down.update(busy_first, 10)
    assert up.gates()[0] > up.gates()[1] and down.gates()[0] < down.gates()[1]


def test_gate_scales_each_neurons_update_after_the_step():
    model, gate = gate_setup()
    gate.update(torch.tensor([[9.0] * 4 + [1.0] * 4]), 10)
    before = gate.snapshot()
    with torch.no_grad():
        for p in gate.params:
            p.add_(1.0)  # stand-in for an optimizer step: every weight moves by +1
    gate.apply(before)
    g = gate.gates()[gate.cluster_of]
    assert torch.allclose(model.fc_in.weight - before[0], g[:, None].expand_as(before[0]))
    assert torch.allclose(model.fc_rec.weight - before[2], g[:, None].expand_as(before[2]))


def test_placebo_gate_ignores_activity():
    _, a = gate_setup(m3_placebo=True)
    _, b = gate_setup(m3_placebo=True)
    a.update(torch.tensor([[9.0] * 4 + [1.0] * 4]), 10)
    b.update(torch.tensor([[1.0] * 4 + [9.0] * 4]), 10)
    assert torch.allclose(a.gates(), b.gates())  # same noise seed, opposite activity, same gates


def test_placebo_gate_stays_fixed_while_activity_changes():
    _, gate = gate_setup(m3_placebo=True)
    gate.update(torch.rand(1, 8) * 10, 10)
    first = gate.gates()
    for _ in range(20):
        gate.update(torch.rand(1, 8) * 10, 10)
        assert torch.allclose(gate.gates(), first)
