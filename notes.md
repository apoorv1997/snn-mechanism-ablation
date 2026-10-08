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
