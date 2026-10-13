"""H3: does the astrocyte gate help memory? Continual learning on Split SHD.

    python -m snnablate.continual --variant M3 --seed 601 --set m3_direction=-1

The 20 classes are cut into 5 tasks of 4 (class order set by the seed). Tasks are learned one after
another with no replay; after each task the current weights are tested on every task:
- class-incremental: prediction over all 20 classes (no task hint)
- task-incremental: prediction restricted to the task's own 4 classes (task identity given)
R[t][j] = accuracy on task j after training task t. ACC = mean of the last row; forgetting = for each
earlier task, best accuracy before the end minus final accuracy, averaged.
The network, mechanisms and placebos are exactly those of the main study.
"""
from __future__ import annotations

import argparse
import dataclasses
import functools
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .config import load_config
from .data import N_CLASSES, batches, make_splits
from .mechanisms import AstroGate, surprise_weights
from .model import SNN


def task_classes(seed: int, n_tasks: int) -> list[list[int]]:
    order = np.random.default_rng(seed).permutation(N_CLASSES)
    k = N_CLASSES // n_tasks
    return [sorted(order[i * k:(i + 1) * k].tolist()) for i in range(n_tasks)]


def with_classes(data, classes):
    return data.subset(np.where(np.isin(data.labels, classes))[0])


@torch.no_grad()
def accuracies(model, sets, tasks) -> tuple[list[float], list[float]]:
    """Class-incremental and task-incremental accuracy on each task's recordings."""
    model.eval()
    class_il, task_il = [], []
    for s, cls in zip(sets, tasks):
        hits_all, hits_task, n = 0, 0, 0
        idx = torch.tensor(cls)
        for x, y in batches(s, 256):
            logits = model(x)[0]
            hits_all += (logits.argmax(1) == y).sum().item()
            hits_task += (idx[logits[:, idx].argmax(1)] == y).sum().item()
            n += len(y)
        class_il.append(hits_all / n)
        task_il.append(hits_task / n)
    model.train()
    return class_il, task_il


def forgetting(R: np.ndarray) -> float:
    T = len(R)
    return float(np.mean([R[:T - 1, j].max() - R[T - 1, j] for j in range(T - 1)]))


def run(cfg, n_tasks: int, epochs_per_task: int, out_dir="results/continual", log=print) -> dict:
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    placebo_gen = torch.Generator().manual_seed(cfg.seed + 10_000)
    train, _, test = make_splits(cfg)
    tasks = task_classes(cfg.seed, n_tasks)
    test_sets = [with_classes(test, c) for c in tasks]
    model = SNN(cfg)
    others = [p for name, p in model.named_parameters() if name != "fc_rec.weight"]
    opt = torch.optim.Adam([{"params": others}, {"params": [model.fc_rec.weight], "lr": cfg.lr * cfg.rec_lr_scale}],
                           lr=cfg.lr)
    gate = AstroGate(cfg, model, placebo_gen) if cfg.m3 else None
    R_class, R_task = [], []
    for k, cls in enumerate(tasks):
        task_train = with_classes(train, cls)
        for _ in range(epochs_per_task):
            for x, y in batches(task_train, cfg.batch_size, rng):
                logits, st = model(x)
                per_sample = F.cross_entropy(logits, y, reduction="none")
                if cfg.m1:
                    per_sample = per_sample * surprise_weights(logits, y, cfg.m1_placebo, placebo_gen)
                loss = per_sample.mean()
                opt.zero_grad()
                loss.backward()
                before = gate.snapshot() if gate else None
                opt.step()
                if gate:
                    gate.update(st["hidden_spikes"], st["n_steps"])
                    gate.apply(before)
                if cfg.rec_max_gain:
                    model.cap_recurrent_gain(cfg.rec_max_gain)
        class_il, task_il = accuracies(model, test_sets, tasks)
        R_class.append(class_il)
        R_task.append(task_il)
        log(f"[{cfg.variant} s{cfg.seed}] after task {k + 1}: task-IL " + " ".join(f"{a:.2f}" for a in task_il))
    Rc, Rt = np.array(R_class), np.array(R_task)
    result = {"variant": cfg.variant, "seed": cfg.seed, "tasks": tasks, "epochs_per_task": epochs_per_task,
              "R_class_il": R_class, "R_task_il": R_task,
              "acc_class_il": float(Rc[-1].mean()), "acc_task_il": float(Rt[-1].mean()),
              "forgetting_class_il": forgetting(Rc), "forgetting_task_il": forgetting(Rt),
              "config": dataclasses.asdict(cfg)}
    if out_dir is not None:
        out = Path(out_dir) / f"{cfg.variant}_s{cfg.seed}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=1))
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--variant", default="base")
    ap.add_argument("--seed", type=int, default=601)
    ap.add_argument("--tasks", type=int, default=5)
    ap.add_argument("--epochs-per-task", type=int, default=10)
    ap.add_argument("--out", default="results/continual")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args(argv)
    if args.threads:
        torch.set_num_threads(args.threads)
    cfg = load_config(args.config, args.variant, [f"seed={args.seed}", *args.set])
    run(cfg, args.tasks, args.epochs_per_task, args.out, log=functools.partial(print, flush=True))


if __name__ == "__main__":
    main()
