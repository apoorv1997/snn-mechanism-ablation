"""Train one (variant, seed) and write results/runs/<variant>_s<seed>.json.

Model selection uses the validation speakers only; the test set is evaluated once, at the end,
with the best-on-validation weights.
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import functools
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .config import load_config
from .data import batches, make_splits
from .mechanisms import AstroGate, surprise_weights
from .metrics import evaluate, footprint_bytes
from .model import SNN


def shift_channels(x: torch.Tensor, k: int, gen: torch.Generator) -> torch.Tensor:
    """Move each recording up or down the channel (frequency) axis by a random 0..k channels; the
    channels that fall off one edge are lost and the other edge is filled with silence."""
    out = torch.zeros_like(x)
    c = x.shape[2]
    for i, d in enumerate(torch.randint(-k, k + 1, (x.shape[0],), generator=gen).tolist()):
        if d >= 0:
            out[i, :, d:] = x[i, :, :c - d]
        else:
            out[i, :, :d] = x[i, :, -d:]
    return out


def run(cfg, out_dir: str | Path | None = "results/runs", log=print) -> dict:
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)                      # data order: part of the paired seed
    placebo_gen = torch.Generator().manual_seed(cfg.seed + 10_000)
    train, val, test = make_splits(cfg)
    model = SNN(cfg).to(cfg.device)
    # the recurrent weights can learn at their own rate (lr * rec_lr_scale)
    others = [p for name, p in model.named_parameters() if name != "fc_rec.weight"]
    groups = [{"params": others}, {"params": [model.fc_rec.weight], "lr": cfg.lr * cfg.rec_lr_scale}]
    if cfg.weight_decay > 0:
        opt = torch.optim.AdamW(groups, lr=cfg.lr, weight_decay=cfg.weight_decay)
    else:
        opt = torch.optim.Adam(groups, lr=cfg.lr)
    gate = AstroGate(cfg, model, placebo_gen) if cfg.m3 else None
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.epochs) if cfg.lr_schedule == "cosine" else None
    aug_gen = torch.Generator().manual_seed(cfg.seed + 20_000)

    history, best = [], (-1.0, None, -1)
    for epoch in range(1, cfg.epochs + 1):
        t0, losses, hits, n, norms = time.time(), 0.0, 0, 0, []
        for x, y in batches(train, cfg.batch_size, rng):
            if cfg.aug_shift:
                x = shift_channels(x, cfg.aug_shift, aug_gen)
            x, y = x.to(cfg.device), y.to(cfg.device)
            logits, st = model(x)
            per_sample = F.cross_entropy(logits, y, reduction="none")
            if cfg.m1:
                per_sample = per_sample * surprise_weights(logits, y, cfg.m1_placebo, placebo_gen)
            loss = per_sample.mean()
            if cfg.spike_reg:
                loss = loss + cfg.spike_reg_strength * st["spike_rate"]
            opt.zero_grad()
            loss.backward()
            norms.append(torch.nn.utils.get_total_norm([p.grad for p in model.parameters() if p.grad is not None]).item())
            if cfg.grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            before = gate.snapshot() if gate else None
            opt.step()
            if gate:
                gate.update(st["hidden_spikes"], st["n_steps"])
                gate.apply(before)
            if cfg.rec_max_gain:
                model.cap_recurrent_gain(cfg.rec_max_gain)
            if cfg.neuron == "adlif":
                model.adlif.clamp()
            losses += loss.item() * len(y)
            hits += (logits.argmax(1) == y).sum().item()
            n += len(y)
        if sched:
            sched.step()
        val_acc = evaluate(model, val, device=cfg.device)["acc"]
        history.append({"epoch": epoch, "train_loss": losses / n, "train_acc": hits / n,
                        "val_acc": val_acc, "grad_norm_median": float(np.median(norms)),
                        "grad_norm_max": max(norms), "rec_gain": model.recurrent_gain(), "seconds": round(time.time() - t0, 2)})
        log(f"[{cfg.variant} s{cfg.seed}] epoch {epoch:3d}  loss {losses / n:.3f}  "
            f"train {hits / n:.3f}  val {val_acc:.3f}  grad norm {np.median(norms):.2f} / max {max(norms):.1f}  "
            f"rec gain {model.recurrent_gain():.2f}  "
            f"({time.time() - t0:.1f}s)")
        if gate:  # how far apart the clusters' learning rates are at the end of the epoch
            g = gate.gates()
            history[-1].update({"gate_min": float(g.min()), "gate_max": float(g.max())})
        if val_acc > best[0]:
            best = (val_acc, copy.deepcopy(model.state_dict()), epoch)

    seen = sorted(set(train.speakers.tolist()))
    test_last = evaluate(model, test, device=cfg.device, seen_speakers=seen)  # final-epoch weights
    if cfg.save_model and out_dir is not None:
        model_dir = Path(out_dir) / "models"
        model_dir.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), model_dir / f"{cfg.variant}_s{cfg.seed}.pt")
    model.load_state_dict(best[1])
    result = {
        "variant": cfg.variant, "seed": cfg.seed,
        "m1": cfg.m1, "m2": cfg.m2, "m3": cfg.m3, "m1_placebo": cfg.m1_placebo, "m3_placebo": cfg.m3_placebo,
        "spike_reg": cfg.spike_reg,
        "best_epoch": best[2], "val": evaluate(model, val, device=cfg.device),
        "test": evaluate(model, test, device=cfg.device, seen_speakers=seen),
        "test_last": test_last,
        "param_count": model.param_count(), "footprint_bytes": footprint_bytes(model),
        "history": history, "config": dataclasses.asdict(cfg),
    }
    if out_dir is not None:
        out = Path(out_dir) / f"{cfg.variant}_s{cfg.seed}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=1))
        log(f"wrote {out}")
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--variant", default="base", help="base, M1, M2, M3, M1+M3, ..., M1P, M3P")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="results/runs")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override config values")
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = default)")
    args = ap.parse_args(argv)
    if args.threads:
        torch.set_num_threads(args.threads)
    cfg = load_config(args.config, args.variant, [f"seed={args.seed}", *args.set])
    run(cfg, args.out, log=functools.partial(print, flush=True))  # flush: grid.py tails these logs


if __name__ == "__main__":
    main()
