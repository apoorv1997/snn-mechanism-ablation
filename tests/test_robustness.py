import torch

from snnablate.robustness import corrupt


def spikes(seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.rand(4, 20, 50, generator=g) < 0.1).float()


def test_deletion_removes_about_the_right_share():
    x = spikes()
    y = corrupt(x, "deletion", 0.5, torch.Generator().manual_seed(1))
    assert ((y == 1) <= (x == 1)).all()                       # only removes
    assert 0.4 < y.sum() / x.sum() < 0.6


def test_insertion_only_adds_and_scales_with_level():
    x = spikes()
    y = corrupt(x, "insertion", 0.5, torch.Generator().manual_seed(1))
    assert ((x == 1) <= (y == 1)).all()                       # only adds
    added = (y.sum() - x.sum()) / x.sum()
    assert 0.3 < added < 0.6                                  # about half as many again (minus collisions)


def test_jitter_keeps_spikes_within_k_bins():
    x = torch.zeros(1, 10, 3); x[0, 5, 1] = 1.0
    y = corrupt(x, "jitter", 2, torch.Generator().manual_seed(0))
    t = y[0, :, 1].nonzero().item()
    assert y.sum() == 1 and 3 <= t <= 7 and y[0, :, [0, 2]].sum() == 0


def test_same_seed_same_corruption():
    x = spikes()
    a = corrupt(x, "jitter", 4, torch.Generator().manual_seed(7))
    b = corrupt(x, "jitter", 4, torch.Generator().manual_seed(7))
    assert torch.equal(a, b)


def counts(seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.poisson(torch.full((4, 20, 50), 0.5), generator=g)


def test_count_deletion_thins_each_spike():
    x = counts()
    y = corrupt(x, "deletion", 0.25, torch.Generator().manual_seed(1), counts=True)
    assert (y <= x).all() and torch.equal(y, y.round())
    assert 0.7 < y.sum() / x.sum() < 0.8


def test_count_insertion_adds_about_q_times_the_count():
    x = counts()
    y = corrupt(x, "insertion", 0.5, torch.Generator().manual_seed(1), counts=True)
    assert (y >= x).all()
    assert 0.4 < (y.sum() - x.sum()) / x.sum() < 0.6           # additive, no collisions lost


def test_count_jitter_keeps_every_spike_in_its_channel():
    x = torch.zeros(1, 20, 3); x[0, 10, 1] = 3.0
    y = corrupt(x, "jitter", 2, torch.Generator().manual_seed(0), counts=True)
    assert y.sum() == 3 and y[0, :, 1].sum() == 3
    assert y[0, :8, 1].sum() == 0 and y[0, 13:, 1].sum() == 0  # within +-2 bins
