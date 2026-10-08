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
