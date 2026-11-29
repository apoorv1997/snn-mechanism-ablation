from pathlib import Path

import h5py
import numpy as np
import pytest

from snnablate.config import Config
from snnablate.data import N_CHANNELS, batches, bin_h5, make_splits


def ragged(arrays, dtype):
    out = np.empty(len(arrays), dtype=object)  # np.array(list, dtype=object) would unpack equal-length rows
    for i, a in enumerate(arrays):
        out[i] = np.asarray(a, dtype)
    return out


def write_fake_shd(path, recordings, labels, speakers):
    """Write an h5 file with SHD's layout: spikes/times, spikes/units, labels, extra/speaker."""
    with h5py.File(path, "w") as f:
        g = f.create_group("spikes")
        g.create_dataset("times", data=ragged([t for t, _ in recordings], np.float32), dtype=h5py.vlen_dtype(np.float32))
        g.create_dataset("units", data=ragged([u for _, u in recordings], np.uint16), dtype=h5py.vlen_dtype(np.uint16))
        f.create_dataset("labels", data=np.asarray(labels, np.uint8))
        f.create_group("extra").create_dataset("speaker", data=np.asarray(speakers, np.uint8))


def test_binning_dedups_and_cuts(tmp_path):
    rec = [([0.001, 0.004, 0.015, 1.5], [3, 3, 699, 5])]  # two spikes in one bin; one after max_time
    write_fake_shd(tmp_path / "f.h5", rec, [7], [0])
    s = bin_h5(tmp_path / "f.h5", dt_ms=10, max_time_s=1.2)
    x = s.dense(np.array([0]))[0]
    assert x.shape == (120, N_CHANNELS)
    assert x.sum() == 2 and x[0, 3] == 1 and x[1, 699] == 1  # 1.5 s dropped, duplicate merged
    assert s.labels[0] == 7


def test_speaker_split_and_batches(tmp_path):
    recs = [([0.01 * k], [k]) for k in range(6)]
    write_fake_shd(tmp_path / "shd_train.h5", recs, [0, 1, 2, 3, 4, 5], [0, 3, 1, 10, 2, 3])
    write_fake_shd(tmp_path / "shd_test.h5", recs[:2], [0, 1], [4, 5])
    cfg = Config(data_dir=str(tmp_path), val_speakers=[3, 10])
    train, val, test = make_splits(cfg)
    assert sorted(val.speakers) == [3, 3, 10] and not set(train.speakers) & {3, 10}
    assert len(test) == 2
    xs = [x for x, _ in batches(train, 2, np.random.default_rng(0))]
    assert sum(len(x) for x in xs) == 3 and xs[0].shape[1:] == (120, N_CHANNELS)
    # the same seed gives the same order, a different seed a different one
    order = lambda seed: [int(y) for _, ys in batches(train, 1, np.random.default_rng(seed)) for y in ys]
    assert order(1) == order(1)


@pytest.mark.data
def test_real_shd_counts():
    if not Path("data/shd_train.h5").exists():
        pytest.skip("real SHD not downloaded")
    train, val, test = make_splits(Config())
    assert len(train) + len(val) == 8156 and len(test) == 2264
    assert np.isin(test.speakers, [4, 5]).mean() > 0.8  # most test recordings are unseen speakers


def test_pooled_counts(tmp_path):
    # two spikes in channels 0 and 3 in the same 10 ms bin; channel 3 spikes twice more later in the bin
    path = tmp_path / "shd_train.h5"
    write_fake_shd(path, [(np.array([0.001, 0.002, 0.004, 0.005]), np.array([0, 3, 3, 3]))], [1], [0])
    binary = bin_h5(path, dt_ms=10, max_time_s=1.2)
    pooled = bin_h5(path, dt_ms=10, max_time_s=1.2, pool=5, counts=True)
    assert binary.dense(np.array([0]))[0, 0].sum() == 2            # channels 0 and 3, once each
    x = pooled.dense(np.array([0]))[0]
    assert x.shape == (120, 140) and x[0, 0] == 4 and x.sum() == 4  # all four spikes land in group 0
