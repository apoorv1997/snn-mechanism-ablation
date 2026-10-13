# snn-mechanism-ablation

**Idea 1 (Brain-Inspired Computing course project):** do three brain-inspired mechanisms help a spiking neural network
when combined, or do they overlap and interfere?

| Mechanism | What it changes | How it is built |
|---|---|---|
| **M1** neuromodulation | which samples drive learning | each sample's loss is weighted by its surprise, `|reward − confidence|` |
| **M2** dendrites | how a neuron combines inputs | two branches per neuron, one saturating; same weight count as the baseline |
| **M3** astrocyte gate | how fast each neuron cluster learns | slow, activity-based gate per cluster, applied after Adam's step |

All 2³ = 8 combinations are trained the same way (surrogate-gradient BPTT with Adam) on the
Spiking Heidelberg Digits (SHD), 5 paired seeds each, and compared on accuracy and energy
(effective synaptic operations). A factorial analysis gives each mechanism's main effect and each
interaction, with bootstrap confidence intervals.

## Results

Confirmed in a pre-registered test on 12 fresh seeds (final-epoch weights):

- **Dendrites (M2) add +4.8 test-accuracy points over the baseline on every seed**, almost all on
  speakers never seen in training.
- **Neuromodulation (M1) adds no accuracy but cuts the dendrites' synaptic operations by 15%**, so
  M1+M2 has M2's accuracy at the baseline's cost. Most of that saving comes from reweighting the
  training samples (a shuffled-weight placebo reproduces it), not from surprise.
- **The astrocyte gate (M3) has no effect**; stronger gates only hurt.
- An apparent M1 × M2 synergy at best-validation checkpoints was produced by checkpoint selection on
  two validation speakers.

![Pre-registered confirmation](figures/fig_confirmation3.png)

Full write-up: [`report/main.pdf`](report/main.pdf). Every number, method detail and decision:
[`notes.md`](notes.md). Every run's results are in `results/`, and
`python -m snnablate.tables` / `python -m snnablate.figures` rebuild all tables and figures.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest                      # unit tests use synthetic data; no download needed
```

SHD downloads automatically into `data/` on first use (~350 MB).

## Run

```bash
# one run: a variant and a seed
python -m snnablate.train --variant M1+M3 --seed 1

# tune each mechanism's own settings first (equal budget, validation only, seeds 101-102)
python -m snnablate.tune --workers 4

# the full grid: 8 variants (+ placebos) x seeds
python -m snnablate.grid --seeds 1 2 3 4 5 --placebos --workers 4

# factorial analysis of everything in results/runs
python -m snnablate.analyze results/runs

# every results table in notes.md (markdown)
python -m snnablate.tables

# every report figure (PDF + PNG) into figures/
python -m snnablate.figures
```

Variants: `base`, any `+`-joined subset of `M1 M2 M3`, and the placebo controls `M1P`
(shuffled surprise weights) and `M3P` (a gate driven by noise instead of activity).

## Layout

```
configs/base.yaml        shared settings (one place to change a hyperparameter for every variant)
src/snnablate/
  config.py              Config dataclass, variant parsing, overrides
  data.py                SHD download, binning, speaker-held-out validation split
  model.py               recurrent LIF network; M2 dendritic branches
  mechanisms.py          M1 surprise weighting, M3 astrocyte gate, and their placebos
  metrics.py             accuracy, synaptic operations, activation sparsity, footprint
  train.py               one run -> results/runs/<variant>_s<seed>.json
  grid.py                all variants x seeds, in parallel
  tune.py                equal-budget tuning of each mechanism's settings (configs/tune.yaml)
  analyze.py             main effects, interactions, bootstrap + t CIs, Holm, P(improvement)
  tables.py              markdown results tables for notes.md and reports
  figures.py             report figures from the run files -> figures/
tests/                   unit tests (synthetic data)
notes.md                 running log: decisions, results, open questions
```
