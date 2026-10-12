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

## 2026-10-12: full grid (8 variants + 2 placebos x seeds 1-5, 50 epochs) + M1P+M2 control

All 50 runs ok (python -m snnablate.grid --seeds 1 2 3 4 5 --placebos --workers 4, 2 threads each).
The Mac slept on battery mid-grid; runs paused and resumed, results unaffected.

Test accuracy, mean ± SD over 5 seeds; effective synaptic ops per sample:
| variant | test acc | unseen spk | seen spk | ops |
|---|---|---|---|---|
| base | 71.6 ± 0.8 | 68.0 | 91.8 | 2.78M |
| M1 | 71.8 ± 2.5 | 68.3 | 91.0 | 2.43M |
| M2 | 73.1 ± 0.4 | 70.1 | 89.5 | 3.17M |
| M3 | 71.7 ± 1.5 | 68.6 | 89.1 | 2.74M |
| M1+M2 | 76.2 ± 2.8 | 73.3 | 92.3 | 2.78M |
| M1+M3 | 72.9 ± 1.3 | 69.6 | 91.6 | 2.47M |
| M2+M3 | 72.9 ± 2.3 | 69.9 | 89.5 | 3.13M |
| M1+M2+M3 | 75.4 ± 5.4 | 72.8 | 89.6 | 2.81M |
| M1P (placebo) | 70.9 | 67.5 | - | 2.46M |
| M3P (placebo) | 71.0 | 67.4 | - | 2.76M |
| M1P+M2 (control, added after the grid) | 74.0 ± 2.6 | 71.2 | - | 2.98M |

Factorial (test points, Holm over 7 effects): M1 +1.7 (p 0.105), M2 +2.4 (p 0.64), M3 +0.1, M1xM2 +2.1,
others ~0; no effect significant after correction. Ops: M1 -0.33M (p<0.001), M2 +0.37M (p 0.004).
Vs base (paired t, Holm over 7): M1+M2 +4.6 acc (all 5 seeds +2.1..+7.5, p 0.059); M2 +1.5 (all 5
seeds positive, p 0.087); M1 ops -12% (p 0.001); M2 ops +14% (p 0.007); M1+M2 ops +0.00M.

Placebos:
- M1's energy saving is NOT surprise-specific: M1P (shuffled weights) cuts ops as much (-0.32M vs
  -0.35M; M1 vs M1P -0.03M, p 0.38). Any per-sample loss reweighting with that spread does it.
- M3 = M3P on every metric. M3 has no measurable effect.
- Control M1P+M2 (exploratory, designed after seeing the grid): M1+M2 vs M1P+M2 = +2.2 acc (all 5
  seeds +0.9..+4.1, p 0.016), +2.1 on unseen speakers (p 0.031), -0.20M ops (p 0.064).
  M1P+M2 vs M2 = +0.9 acc (p 0.49). Reading: of M1+M2's +4.6 over base, ~1.5 from M2, ~0.9 from
  reweighting itself (not significant), ~2.2 specific to surprise.

Caveats:
- Power: the pilot's seed SD (0.8) held for base (0.8) but not for the mechanism variants (SD up to 5.4).
  With 5 seeds only effects >~3 points survive correction.
- The M1P+M2 control and its p-value are post hoc. Confirm on fresh seeds before claiming it.

Next: confirmatory run on new seeds 6-10 for base, M2, M1+M2, M1P+M2 (20 runs, ~50 min awake), with the
hypotheses fixed now: (1) M1+M2 > base, (2) M1+M2 > M1P+M2. Analyse the new seeds on their own.

## 2026-10-12: confirmatory run, fresh seeds 6-10 (base, M2, M1+M2, M1P+M2) -> NOT confirmed

python -m snnablate.grid --seeds 6 7 8 9 10 --variants base M2 M1+M2 M1P+M2 --workers 4 --out results/confirm
| variant | test acc (seeds 6-10) | unseen spk | ops |
|---|---|---|---|
| base | 72.3 ± 0.7 | 68.8 | 2.74M |
| M2 | 73.4 ± 4.7 | 70.5 | 3.22M |
| M1+M2 | 74.8 ± 2.6 | 72.3 | 2.88M |
| M1P+M2 | 73.4 ± 2.1 | 70.6 | 2.97M |

Pre-registered tests (seeds 6-10 only, paired two-sided t, Holm over 2):
- M1+M2 vs base: +2.5 points, 4/5 seeds, t95 [-1.3, +6.4], Holm p 0.29 -> not confirmed
- M1+M2 vs M1P+M2: +1.4 points, 4/5 seeds, t95 [-3.0, +5.8], Holm p 0.42 -> not confirmed
Same direction as the first grid, about half the size (4.6 -> 2.5, 2.2 -> 1.4): the first estimates
were inflated by picking the best-looking result.

M2 seed 8 (test 65.0%) is not a training failure: best val 71.1% (other M2 seeds 70.7-73.6%), normal
gradients. Its checkpoint generalised badly from the 2 validation speakers to the test speakers.
Validation on 2 speakers is a weak guide to test; this adds run-to-run noise.

Pooled seeds 1-10 (descriptive only; seeds 1-5 were the discovery set):
- M1+M2 vs base: +3.6 points, t95 [+1.6, +5.5], 9/10 seeds
- M1+M2 vs M1P+M2: +1.8 points, t95 [+0.0, +3.7], 9/10 seeds
- M2 vs base: +1.3, t95 [-0.8, +3.4]; M1P+M2 vs M2: +0.5, t95 [-1.4, +2.3]

Seeds needed (approx., normal approximation, 80% power, alpha 0.025): M1+M2 vs base (effect ~2.5,
SD of differences ~2.7) ~12 seeds; M1+M2 vs M1P+M2 (effect ~1.5, SD ~2.5) ~26 seeds.

## 2026-10-12: pre-registration, second confirmatory run (written before any run started)

Hypothesis: M1+M2 has higher test accuracy than base.
Data: fresh seeds 11-22 only (12 seeds), variants base and M1+M2, current configs/base.yaml, 50 epochs,
4 workers x 2 threads (python -m snnablate.grid --seeds 11 ... 22 --variants base M1+M2 --workers 4
--out results/confirm2).
Test: paired two-sided t-test on test accuracy (M1+M2 minus base, per seed), alpha 0.05, one test,
no correction. Also reported: mean difference with 95% t-interval, P(improvement), seeds won.
A failed run is rerun with the same seed; no run is dropped. Seeds 1-10 are not pooled into the test.
