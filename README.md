# snn-mechanism-ablation

**Idea 1 (Brain-Inspired Computing course project):** do three brain-inspired mechanisms help a
spiking neural network when combined, or do they overlap and interfere?

| Mechanism | What it changes | How it is built |
|---|---|---|
| **M1** neuromodulation | which samples drive learning | each sample's loss is weighted by its surprise, `|reward − confidence|` |
| **M2** dendrites | how a neuron combines inputs | two branches per neuron, one saturating; same weight count as the baseline |
| **M3** astrocyte gate | how fast each neuron cluster learns | slow, activity-based gate per cluster, applied after Adam's step |

All 2³ = 8 combinations (plus placebo controls) are trained on the Spiking Heidelberg Digits (SHD) with
paired seeds and compared on test accuracy, cost (effective synaptic operations, NeuroBench
definitions) and robustness to corrupted input spikes. Every confirmatory test was written down and
pushed before its runs started.

## Status

**All experiments are done. The report (`report/`) still describes only the first, weak network
and must be rewritten.** What it needs is listed in [`notes.md`](notes.md) section A14.

## Results

The mechanisms were tested on three training recipes, each stronger than the last:

| Recipe | Network and training | Base test accuracy |
|---|---|---|
| W (weak) | plain LIF neurons, 700 binary input channels at 10 ms | 71.8 ± 1.7% |
| S (strong) | adaptive LIF neurons (SE-adLIF), 140 pooled spike-count channels at 4 ms | 90.4 ± 0.9% |
| R (reference) | S plus the published SE-adLIF recipe (sum-of-probabilities loss over valid steps, readout-only dropout, 150 epochs) | **93.40 ± 0.47%** (93.20 ± 0.40 at the best-validation epoch) |

Recipe R **matches the clean-protocol SHD state of the art** for a single recurrent layer (93.18 ± 0.74,
Baronig et al. 2025) over 10 seeds, with 108k parameters.

**Main finding: the loss that gives state-of-the-art accuracy also decides which mechanisms look
useful.**

- **Dendrites (M2)** add +4.75 points on the weak network. On the strong networks they give **equal
  accuracy at 9–15% fewer synaptic operations** and, on R, **+14 points when half the input spikes are
  deleted** (10/10 seeds).
- **Neuromodulation (M1)** makes the strong network robust to noise spikes (+4.6) and timing jitter
  (+3.8), and the real surprise signal beats a shuffled placebo. On R that benefit disappears and M1
  costs 2.2 points. Switching only R's loss back brings the benefit back (+5.85 under noise, +1.57
  clean; confirmed on 10 fresh seeds).
- **The astrocyte gate (M3)** never helps: it is statistically equivalent to no gate on every recipe.

The full story, every number and every caveat are in [`notes.md`](notes.md):

- **A2 "Current story"**: the summary, with a mechanism-by-recipe table.
- **A10.21–A10.25**: result tables for recipes S and R.
- **A10.26**: every pre-registered test, with its commit and verdict.
- **A12 / A13**: deviations from the proposal, and limitations.
- **A14**: report hand-off, covering what the rewrite needs and two known errors in the current draft.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-lock.txt   # exact versions used for every run (optional)
pip install -e ".[dev]"
pytest                                 # 76 unit tests on synthetic data; no download needed
```

SHD downloads automatically into `data/` on first use (~350 MB). Runs use the CPU. Every experiment
used 4 workers × 2 threads (results depend slightly on the thread count).

## Reproduce

Each experiment is a config in `configs/` run by the tuner, then an analysis command that prints the
tables in `notes.md`. Example: the recipe-R factorial (90 runs, about 20–25 h on an 11-core laptop):

```bash
python -m snnablate.tune --tune configs/factorial_sota.yaml --out results/factorial_sota --workers 4
for d in results/factorial_sota/*/setting0; do python -m snnablate.robustness "$d"; done
python scripts/analyze_phases.py fsota
```

| Experiment | Config | Analysis (`python scripts/analyze_phases.py …`) |
|---|---|---|
| Confirmation 5 + robustness (S) | `confirm5.yaml` | `confirm5`, `robustness5` |
| Strong factorial (S) | `factorial_strong.yaml` | `fstrong` |
| Accuracy screens | `acc_screen.yaml`, `acc_screen2.yaml` | `python scripts/screen_table.py <config> <out>` |
| Replication of the reference recipe | `acc_repro.yaml` | `screen_table.py` (and the run JSONs) |
| Recipe-R factorial | `factorial_sota.yaml` | `fsota` |
| Loss control, 5 seeds | `loss_control.yaml` | `loss_control` |
| Loss control, 10 fresh seeds | `loss_control2.yaml`, `loss_control2_sum.yaml` | `loss_control2` (confirmatory), `loss_control_pooled` |

Recipe-W commands (grid, confirmations 1–4, phases 2–7b, H3) are in `notes.md` A15. For W only,
`python -m snnablate.tables` and `python -m snnablate.figures` rebuild the tables and the figures in
`figures/`. No figures exist yet for recipes S and R.

Every run's result JSON (config, per-epoch history, validation and test metrics) is committed under
`results/<experiment>/<arm>/setting0/`, with robustness scores in its `robustness/` folder. Model
weights (`*.pt`), logs and the dataset are not committed, so re-scoring robustness needs a re-run.

## Layout

```
configs/                 one YAML per experiment (base.yaml = shared defaults)
src/snnablate/
  config.py              Config dataclass (every setting, with comments), variant parsing, overrides
  data.py                SHD download, binning, pooling, validation split (held-out speakers or random share)
  model.py               recurrent network: LIF or SE-adLIF neurons, readouts, M2 dendritic branches
  mechanisms.py          M1 surprise weighting, M3 astrocyte gate, and their placebos
  metrics.py             accuracy, synaptic operations, activation sparsity, footprint
  train.py               one run -> <out>/<variant>_s<seed>.json
  tune.py                runs every setting x seed of a config in parallel
  grid.py                all variants x seeds (recipe W)
  robustness.py          scores saved models under spike deletion, insertion and jitter
  continual.py           H3: continual learning on Split SHD
  analyze.py             main effects, interactions, CIs, Holm, TOST equivalence
  tables.py, figures.py  recipe-W tables and figures
scripts/
  analyze_phases.py      analyses for every phase after the grid (pre-registered tests and tables)
  screen_table.py        validation/test table for a screen
  neurobench_check.py    cross-check of op counts against NeuroBench (separate environment)
results/                 every run's JSON (committed)
figures/                 recipe-W figures
report/                  LaTeX report (recipe W only; to be rewritten)
notes.md                 Part A: reference (methods, all results, limitations); Part B: dated log
tests/                   unit tests (synthetic data)
```
