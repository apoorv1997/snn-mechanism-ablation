"""Spiking Heidelberg Digits: download, bin into time steps, split by speaker, batch.

Each recording is stored sparsely as the flat indices (bin * 700 + channel) where at least one
spike fell; batches are made dense only when needed. A dense copy of the training set at
120 bins would need ~685 MB of RAM.
"""
from __future__ import annotations

import gzip
import shutil
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import torch

N_CHANNELS, N_CLASSES = 700, 20
URL = "https://zenkelab.org/datasets/shd_{split}.h5.gz"


def download_shd(data_dir: str | Path) -> None:
    """Fetch and unzip shd_train.h5 / shd_test.h5 into data_dir, unless already there."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "test"):
        h5 = data_dir / f"shd_{split}.h5"
        if h5.exists():
            continue
        gz = h5.with_suffix(".h5.gz")
        print(f"downloading {URL.format(split=split)} ...")
        urllib.request.urlretrieve(URL.format(split=split), gz)
        with gzip.open(gz, "rb") as src, open(h5, "wb") as dst:
            shutil.copyfileobj(src, dst)
        gz.unlink()


@dataclass
class SpikeSet:
    """Sparse binned recordings. Sample i's active (bin, channel) cells are flat[offsets[i]:offsets[i+1]]."""
    flat: np.ndarray      # int32, bin * N_CHANNELS + channel
    offsets: np.ndarray   # int64, length n + 1
    labels: np.ndarray    # int64
    speakers: np.ndarray  # int64
    n_bins: int

    def __len__(self) -> int:
        return len(self.labels)

    def subset(self, idx: np.ndarray) -> "SpikeSet":
        pieces = [self.flat[self.offsets[i]:self.offsets[i + 1]] for i in idx]
        lengths = np.array([len(p) for p in pieces], dtype=np.int64)
        offsets = np.concatenate([[0], np.cumsum(lengths)])
        flat = np.concatenate(pieces) if pieces else np.zeros(0, np.int32)
        return SpikeSet(flat, offsets, self.labels[idx], self.speakers[idx], self.n_bins)

    def dense(self, idx: np.ndarray) -> torch.Tensor:
        """Binary tensor [batch, n_bins, N_CHANNELS] for the given samples."""
        cells = self.n_bins * N_CHANNELS
        out = np.zeros(len(idx) * cells, dtype=np.float32)
        for k, i in enumerate(idx):
            out[k * cells + self.flat[self.offsets[i]:self.offsets[i + 1]]] = 1.0
        return torch.from_numpy(out.reshape(len(idx), self.n_bins, N_CHANNELS))


def bin_h5(path: str | Path, dt_ms: float, max_time_s: float) -> SpikeSet:
    """Read an SHD-format h5 file and bin spikes into dt_ms steps up to max_time_s."""
    n_bins = int(round(max_time_s * 1000 / dt_ms))
    with h5py.File(path, "r") as f:
        times, units = f["spikes"]["times"], f["spikes"]["units"]
        labels = np.asarray(f["labels"], dtype=np.int64)
        speakers = np.asarray(f["extra"]["speaker"], dtype=np.int64)
        pieces = []
        for i in range(len(labels)):
            t, u = np.asarray(times[i]), np.asarray(units[i]).astype(np.int64)
            keep = t < max_time_s
            b = (t[keep] * 1000 / dt_ms).astype(np.int64)
            pieces.append(np.unique(b * N_CHANNELS + u[keep]).astype(np.int32))  # several spikes in one bin count once
    lengths = np.array([len(p) for p in pieces], dtype=np.int64)
    return SpikeSet(np.concatenate(pieces), np.concatenate([[0], np.cumsum(lengths)]), labels, speakers, n_bins)


def load_split(data_dir: str | Path, split: str, dt_ms: float, max_time_s: float) -> SpikeSet:
    """Binned 'train' or 'test' split, cached as .npz next to the raw file."""
    data_dir = Path(data_dir)
    cache = data_dir / f"shd_{split}_dt{dt_ms:g}_T{max_time_s:g}.npz"
    if cache.exists():
        z = np.load(cache)
        return SpikeSet(z["flat"], z["offsets"], z["labels"], z["speakers"], int(z["n_bins"]))
    download_shd(data_dir)
    s = bin_h5(data_dir / f"shd_{split}.h5", dt_ms, max_time_s)
    np.savez(cache, flat=s.flat, offsets=s.offsets, labels=s.labels, speakers=s.speakers, n_bins=s.n_bins)
    return s


def make_splits(cfg) -> tuple[SpikeSet, SpikeSet, SpikeSet]:
    """(train, val, test). Validation = whole speakers held out of the training file."""
    full = load_split(cfg.data_dir, "train", cfg.dt_ms, cfg.max_time_s)
    test = load_split(cfg.data_dir, "test", cfg.dt_ms, cfg.max_time_s)
    held = np.isin(full.speakers, cfg.val_speakers)
    return full.subset(np.where(~held)[0]), full.subset(np.where(held)[0]), test


def batches(data: SpikeSet, batch_size: int, rng: np.random.Generator | None = None, drop_last: bool = False):
    """Yield (x [B, T, C], y [B]); shuffled when rng is given (the seed sets the data order)."""
    order = rng.permutation(len(data)) if rng is not None else np.arange(len(data))
    stop = len(order) - (len(order) % batch_size if drop_last else 0)
    for start in range(0, stop, batch_size):
        idx = order[start:start + batch_size]
        if len(idx):
            yield data.dense(idx), torch.from_numpy(data.labels[idx])
