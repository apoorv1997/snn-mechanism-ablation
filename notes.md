# Project log (append-only)

## 2026-10-08: scaffold

Decisions carried over from the proposal and the pilot runs (Oct 4–5):
- Time bins: 10 ms over 1.2 s (120 bins). SHD recordings end by 1.19 s, 99% by 1.09 s.
- Validation: speakers 3 and 10 held out from training (18.5% of train). SHD's test set is 81%
  speakers 4 and 5, never seen in training, so a random split would look easier than the test.
- M1 definition: weight = |reward − confidence|, reward = 1 if correct, confidence = max softmax
  probability; computed without gradient, normalised to mean 1 per batch. Pilot (5 seeds): the
  running-accuracy and true-class-probability alternatives cost ~4 and ~15 val points; confidence
  cost none measurable and cut spikes ~25%.
- M3 is applied AFTER the optimizer step. Replaying real SHD gradients through Adam showed that a
  constant per-cluster gate applied to the gradient is erased completely (delivered 1.00 for every
  level 0.1–1.0).
- Seed-to-seed SD of test accuracy in the pilot: ~0.8 points -> 5 seeds detect ~1-point effects.
- Pilot compute: ~4 s per SHD epoch on a laptop CPU (2-layer feed-forward, 256 hidden).

Open questions:
- Does the pilot's ~77% (feed-forward) hold for the recurrent baseline?
- M3 gate normalisation: gates are rescaled to mean 1 so M3 changes WHICH clusters learn, not the
  overall step size (the pilot's raw sigmoid gate averaged ~0.5 and silently lowered the LR).

## 2026-10-08: recurrent baseline would not train — gradient explosion through the recurrent weights

Symptom: base run (1 recurrent layer, lr 1e-3) at 36% val / 44% test after 15 epochs; loss jumped
above chance (4.8 at epoch 7) and val collapsed 32% -> 9%. The pilot's 2-layer feed-forward net
reaches 58% val in 2 epochs on the same data pipeline, so the data is fine.

Mechanism: Adam grows the recurrent matrix fast (spectral norm 0 -> 0.54 in 10 batches at lr 1e-3).
With beta = 0.95 the membrane already passes gradient back almost undamped, so a small recurrent
gain pushes the per-step backward gain above 1, and 120 steps compound it. Gradient norms: median
~100, single batches 1e5 to 1e11. Each spike inflates Adam's second-moment estimate, which then
shrinks every later step -> slow learning between the spikes.

Ruled out (seed 1, killed by):
- data pipeline: pilot 2-layer FF net on this pipeline = 35% / 58% val after 1 / 2 epochs (pilot had 40 / 56)
- runaway activity at init: firing at init is 2% per step, ~55% silent neurons, the same at
  recurrent scale 1.0, 0.1, 0 and in the pilot's first layer
- lr 3e-3: worse and noisier (25% val at epoch 15)
- grad-norm clipping at 1.0: worse (pre-clip norms reached 1e9). Adam is scale-invariant, so
  clipping only kept steps at full size and pushed the recurrence further into the unstable regime.
- recurrent lr = 0.1 x lr: stable for 1 epoch, exploded in epoch 2 (max 1.8e4, then 1e11)

Fix: recurrent weights learn at lr x 0.01 (rec_lr_scale), start at 0.1 x default init (rec_init_scale).
First 40 batches, max fc_in gradient: learned at 1e-3 = 32,850; frozen = 34; learned at 1e-4 = 35.

10 epochs, seed 1, rec_init_scale 0.1:
| recurrent lr | best val | test | test seen / unseen speakers | max grad norm |
|---|---|---|---|---|
| 0.01 x lr | 62.3% | 65.7% | 82.9% / 62.6% | 37 |
| frozen (0) | 61.7% | 68.4% | 86.4% / 65.1% | 37 |

Open questions:
- At 0.01 x the recurrence learns no better than a frozen random one (one seed). Is "recurrent
  baseline" meaningful if recurrence does not learn? Options: keep 0.01 (stable, as proposed);
  constrain the recurrent spectral norm and allow a larger rate; or lower beta for more headroom.
  Affects M3, which gates the recurrent weights' updates too.
- Train 89% vs val 60% at epoch 10: large speaker gap. Target 71% test may need regularisation
  (dropout, weight decay) or more epochs; the 50-epoch default is untested.

## 2026-10-08: cap on the recurrent gain replaces the slow recurrent learning rate

At 0.01 x lr the recurrence learned nothing measurable (equal to frozen), so the 0.01 fix kept
training stable by switching recurrent learning off. New option: rec_max_gain clamps the recurrent
matrix's singular values after each update, so it can learn at the full rate without exploding.

10 epochs, rec_init_scale 0.1, full recurrent lr unless noted:
| recurrence | seeds | mean best val | mean test | max grad norm |
|---|---|---|---|---|
| frozen | 1, 2, 3 | 61.4% | 68.8% (68.4 / 71.1 / 67.0) | 41 |
| cap 0.25 | 1, 2, 3 | 64.3% | 69.6% (71.0 / 68.7 / 69.0) | 295 |
| cap 0.5 | 1 | 55.5% | 57.9% | ~4,200 (val collapsed 48% -> 27% at epoch 6) |
| 0.01 x lr | 1 | 62.3% | 65.7% | 37 |

Cap 0.25 minus frozen, per seed: +2.7, -2.4, +2.0 test points -> no reliable difference.
Default is now cap 0.25 at full rate: it keeps the proposed design (recurrence learns), uses twice
the frozen gain (0.25 vs 0.12, pinned at the cap), and gives M3 a learned recurrent matrix to gate.

Open questions:
- 50-epoch default untested. Val plateaus ~60-65% from epoch 7 while train reaches 86-89%; best-val
  checkpointing guards against overfitting, but 20 epochs may give the same result in 40% of the time.
- The cap binds the whole run (gain stays at 0.25); worth one check at 0.35.

## 2026-10-11: cap 0.35 ruled out; 50 epochs kept

Cap 0.35 (10 epochs, seeds 1-3): test 64.4 / 60.4 / 58.4 (mean 61.1) vs cap 0.25 mean 69.6; every
seed lower, gradient spikes back (max 4,281). Cap stays at 0.25.

50-epoch baseline (defaults, seed 1): best val 66.5% at epoch 49, test 72.0% (seen speakers 94.2%,
unseen 68.0%), train 99.8%. Mean val per 10-epoch block: 55.8, 61.4, 63.1, 62.8, 63.6 -> about 2
points gained after epoch 20. Single-epoch val is noisy (66.5% at 49, 58.6% at 50).
Run time alone with 2 threads: 201 s for 50 epochs -> the full 50-run grid is ~2 h on this laptop.
Kept epochs = 50: cheap, and it clears the 71% target.

Reproducibility: the same seed at a different CPU thread count gives different numbers (epoch-1 val
38.7% at 3 threads vs 41.3% at 2). Paired comparisons must use one thread count; grid.py already
gives every run the same count.

Open: the speaker gap (94% seen vs 68% unseen) is the main limit on accuracy. Regularisation would
apply to every variant equally, so it is optional for the ablation itself.

## 2026-10-11: mechanism smoke runs (10 epochs, seed 1, 2 threads, one seed: not effects)

| variant | best val | test | eff. synaptic ops | max grad |
|---|---|---|---|---|
| base | 60.8% | 66.3% | 2.61M | 113 |
| M1 | 64.1% | 68.8% | 2.52M | 133 |
| M1P | 59.1% | 66.5% | 2.51M | 121 |
| M2 | 68.3% | 71.6% | 2.94M | 259 |
| M3 (direction +1) | 57.2% | 61.8% | 2.43M | 124 |
| M3 (direction -1) | 61.1% | 67.8% | 2.70M | - |
| M3P | 61.5% | 64.9% | 2.45M | 151 |
All variants train stably. M2 is ~25% slower per epoch (9.6 vs 7.6 s with 6 runs in parallel).

M3 with direction +1 freezes the quietest clusters for the whole run. Gate trace over 3 epochs: clusters
3 and 5 (64 of 256 neurons) stayed at 0.09-0.15x learning rate, and the lowest-gated cluster never
changed (0 switches in 156 steps). Slow learning keeps them quiet: rich-get-richer.
The placebo is not matched on this: its noise-driven ranking rotates (lowest cluster switched 31 times),
so no cluster stays frozen. M3 vs M3P would partly measure "persistent vs rotating freezing".

Open (decide before the full grid):
- M3 direction: +1 hurt in this run, -1 did not. The proposal promises equal tuning budgets, so
  direction (and gain) should be picked on validation like every other mechanism setting.
- M3 placebo: a fixed random cluster ranking (drawn once per seed) would match the real gate's
  persistence and spread while ignoring activity.
- Tuning budget per mechanism (e.g. N settings x 1 seed x 10 epochs on validation) not yet fixed.

## 2026-10-11: M3 placebo fixed; mechanism tuning (equal budget)

M3P now uses a fixed random level per cluster (drawn once per seed): as persistent as the real gate,
unrelated to activity. The old noise-driven placebo rotated its slow clusters.

Tuning: 4 settings each for M2 and M3, seeds 101-102, 10 epochs, score = mean val over the last 5
epochs (python -m snnablate.tune). Test accuracy not read.
| M2 saturation | val (seeds 101 / 102) |      | M3 direction, gain | val (101 / 102) |
|---|---|---|---|---|
| 0.25 | 59.8 (58.9 / 60.6) | | +1, 1.0 | 62.4 (62.3 / 62.5) |
| 0.5  | 63.1 (59.8 / 66.3) | | +1, 2.0 | 61.2 (60.1 / 62.4) |
| 1.0  | 63.8 (61.8 / 65.9) | | -1, 1.0 | 61.7 (62.9 / 60.5) |
| 2.0  | 61.4 (62.1 / 60.7) | | -1, 2.0 | 59.5 (57.4 / 61.6) |
Picked by the rule (best val): M2 saturation 1.0 (unchanged), M3 direction +1 with gain 1.0 (was 2.0).
Margins are smaller than the per-seed spread (up to 6.5 points), so the choice is close to arbitrary
among the top settings; the rule was fixed before the sweep. The earlier hint that direction -1 is
better came from test accuracy on seed 1 and did not hold on validation.
M1 has no free setting (definition chosen from 3 candidates in the pilot).
