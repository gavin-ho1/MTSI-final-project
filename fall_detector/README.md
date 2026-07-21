# Streaming Pre-Impact Fall Alarm Detector

A causal streaming alarm that fires **before impact** when a fall is happening,
using only IMU samples that have arrived so far (no lookahead). Built on the
`data/` recordings logged by `merged_log_IMU.py` — 50 fall clips vs ~100 ADL
clips (walk, standing, jog, sitdown, getup, stairs, elevator, run, dance).

This is the [SOTERIA](../) streaming seizure-alarm architecture ported from
frozen 512-d pose embeddings to raw 10-channel wearable IMU. The clinical framing
is the same: **it is not a clip classifier — it is a real-time alarm**, evaluated
on whether it fires early enough and how often it false-alarms on normal activity.

```
run:   python -m fall_detector.run
```

---

## Problem mapping (SOTERIA → falls)

| SOTERIA (seizure) | This work (falls) |
|---|---|
| 512-d frozen STCNN pose embeddings | 10 raw IMU channels: `ax ay az gx gy gz roll pitch yaw tilt` |
| TCS vs FOS clips | fall vs ADL (activities of daily living) |
| Seizure onset time | **impact** = peak \|acceleration\| (labelled near the `toggle→True` mark) |
| Patient-disjoint 10-fold CV | stratified 5-fold CV over clips (no subject IDs in this dataset) |
| 15 Hz, 20 s window / 24 tokens | ~10 Hz, whole-clip causal streaming (falls are ~2–4 s) |
| L2-normalise per token | **per-channel z-score** (L2-norm would erase the impact magnitude) |
| Fire *before* tonic phase | Fire *before* impact (deploy a protector mid-fall) |

### Why "before impact" is achievable from IMU

A real fall has a stereotyped acceleration signature: a brief **free-fall dip**
(|a| → ~0 g during the descent) immediately followed by the **impact spike**.
The dip precedes impact by ~0.2–0.5 s, so there is a genuine pre-impact window to
fire in. The hazard target and the pre-impact detection metric are both anchored
to the impact token so the model is rewarded for firing *during the descent*, not
at the spike.

---

## Architecture

### Step 1 — Features (per token)
10 raw IMU channels, **z-scored per channel** using train-fold statistics only.
No PCA (only 10 dims).

`kinematics.py` can append 4 engineered channels (`accel_mag`, `gyro_mag`,
`accel_jerk`, a causal rolling-RMS `accel_energy`) computed identically offline
(`data.py`) and in live streaming (`infer.py` -- verified byte-identical).
Motivation: the LRU recurrence is linear (see `model.py`), so it can't
synthesise a magnitude or derivative from the raw axes on its own. Tested via
CV (`DataConfig.use_engineered_features`, `run.py --no-engineered-features`)
and currently **off by default**: ROC-AUC was identical with/without (0.99808
both -- no discriminative gain) and decision-level metrics got worse (ADL FA
rate ~4x under `hmm4_early`; pre-impact rate 86%->70% and lead ->0.0s under
`threshold`). Rotation-invariant features like `|a|` mainly pay off across
varied sensor mounting/orientation, and this dataset is effectively one
subject/one mounting setup (no subject IDs, two recording dates) -- worth
retrying once there's more diverse data.

### Step 2 — Causal streaming
The LRU is recurrent, so it streams the whole clip token-by-token carrying hidden
state — exactly how it would run on-device. No fixed window is needed (falls are
short), but `DataConfig.window_sec > 0` enables a bounded lookback for parity.

### Step 3 — LRU backbone
`Linear(10→32) → LN → Dropout → LRUCell(d_state=32 complex) → LN → Dropout →
Linear(32→1) → sigmoid`. Each of the 32 complex eigenvalues tracks an oscillatory
timescale; magnitudes are parameterised through a double-exponential so the
recurrence is unconditionally stable. Alternative backbones (`gru`, `lstm`, `tcn`,
`transformer`) are available for ablation. (`d_model`/`d_state` default to 32,
not 64 — with only 10 input channels and ~175 clips, 64 was overparameterised
relative to how few independent clips the model actually sees.)

### Step 4 — Augmentation (training only)
Feature-channel dropout `p=0.1`: zero whole input channels each forward pass so
the projection can't over-rely on one axis. (Lighter than SOTERIA's 0.2 because
there are only 10 channels, not 512.)

### Step 5 — Training objective
```
Focal-BCE(γ=2)  ×  GroupDRO(η=0.01, groups = activity class)
  + 0.5 · AlarmMarginLoss   (peak pre-impact fall risk > peak ADL risk + margin)
  + 0.3 · HazardLoss        (smooth sigmoid ramp peaking ~0.3 s before impact)
Adam, lr=1e-3, wd=1e-3, up to 120 epochs, full-batch.
```
GroupDRO groups by **activity** (fall, walk, standing, …) and upweights the
hardest activities so the FA gate holds across the diverse ADL set rather than
just the majority class.

**Early stopping.** A stratified `val_frac` (default 0.15) of the training clips
is held out purely to monitor per-token val loss; training stops after
`patience` (default 15) epochs with no improvement (once `min_epochs`, default
20, have run), and the best-val-loss weights are kept. `run.py`'s CV folds hold
out this val split from each fold's train set. `train_final.py` (which by design
trains on *every* clip, so it has no val set of its own) runs a throwaway probe
pass on an internal split first to pick a non-overfit epoch count, then retrains
fresh on all clips for exactly that many epochs. Set `TrainConfig.patience = 0`
to disable and always run the fixed `epochs` count.

### Step 6 — Alarm filter (default `hmm4_early`)
The scalar risk stream feeds a 4-state HMM with skip transitions
(`baseline → prodrome → preonset → impact`). Gaussian emissions are fit on the
train fold by supervised hard windows (robust at ~40 fall clips/fold); the firing
threshold is calibrated on the train fold to maximise F1. The alarm fires when
`P(preonset) + P(impact) > h` — including the pre-impact state is what gives the
early lead. `--alarm-mode threshold` (raw risk + persistence) and `hmm4` (impact
state only, more conservative) are the alternatives.

All calibration (normaliser stats, HMM emissions, thresholds) is fit on the
**train fold only**, disjoint from the test fold.

---

## Metrics (alarm-level, not classification)

| Metric | Meaning |
|---|---|
| **Fall detection rate** | fraction of fall clips where the alarm fired |
| **Pre-impact rate** | fraction where it fired **at or before impact** (the deployment-relevant number) |
| **ADL false-alarm rate** | fraction of ADL clips where it fired |
| **FA / hour** | false alarms per hour of ADL footage (operator/wearer burden) |
| **Median lead** | seconds before impact the alarm fires (positive = earlier) |
| **ROC/PR-AUC** | on peak per-clip risk, for a classification-style sanity check |

---

## Usage

```bash
pip install -r requirements.txt          # torch, numpy, scikit-learn

python -m fall_detector.run              # full 5-fold CV, default config
python -m fall_detector.run --smoke      # 2 folds, few epochs (quick check)

# Ablations
python -m fall_detector.run --backbone gru
python -m fall_detector.run --alarm-mode threshold
python -m fall_detector.run --hazard-loss-weight 0 --alarm-loss-weight 0   # bare
python -m fall_detector.run --seed 1 --output fall_detector/results/seed1.json
```

### CLI reference
| Flag | Default | Description |
|---|---|---|
| `--backbone` | `lru` | `lru` \| `gru` \| `lstm` \| `tcn` \| `transformer` |
| `--d-model` | `32` | hidden / projection width |
| `--epochs` | `120` | max training epochs per fold (early stopping usually stops sooner -- see `TrainConfig.patience`) |
| `--alarm-mode` | `hmm4_early` | `threshold` \| `hmm2` \| `hmm4_early` \| `hmm4` \| `kalman` \| `cusum` |
| `--alarm-loss-weight` | `0.5` | alarm-margin loss weight (0 = off) |
| `--hazard-loss-weight` | `0.3` | hazard ramp loss weight (0 = off) |
| `--folds` | `5` | CV folds |
| `--seed` | `0` | random seed |
| `--smoke` | — | quick 2-fold run |

---

## Deployment: train once, run live on the Pi

`run.py` is for cross-validation (5 throwaway models, used only to estimate
performance). To get one deployable model:

```bash
# 1. Train on ALL clips and save a self-contained checkpoint
#    (weights + z-score normalizer + calibrated alarm filter, all in one .pt)
python -m fall_detector.train_final --out fall_detector/fall_model.pt

# 2. Replay a recorded CSV through the checkpoint to sanity-check it
python -m fall_detector.infer fall_detector/fall_model.pt data/fall/back/imu_log_....csv

# 3. On the Raspberry Pi: stream the Arduino serial IMU feed through the
#    checkpoint and buzz the buzzer the moment the alarm fires
python -m fall_detector.live_alarm --checkpoint fall_detector/fall_model.pt
```

(See the root `README.md` for the full train → sanity-check → live-test
workflow and threshold-tuning notes.)

`live_alarm.py` reuses the exact buzzer wiring/PWM pattern from
`merged_log_IMU.py` (`GPIO.PWM` on `BUZZER_PIN=23`, `ChangeFrequency` +
`start(50)` + `stop()`), but sounds a distinct low/high siren warble (not the
single-tone button beeps) so a fall alarm is unmistakable. It re-arms itself
(`detector.reset()`) after each firing so it keeps watching for the next event.

---

## Alarm modes (fixing false alarms)

If the deployed alarm is firing too often on normal activity, the fix is
usually the **alarm filter**, not the network -- the same risk stream can be
turned into a decision six different ways:

| Mode | Fires on | False-alarm behavior |
|---|---|---|
| `threshold` | raw risk >= threshold, N consecutive tokens | debounced, but reacts to any brief spike that lasts `persistence` tokens |
| `hmm2` | 2-state HMM (not-falling / falling), posterior of "falling" | simple, but fires as soon as risk transiently favors "falling" -- prone to brief-spike false alarms |
| `hmm4_early` (default) | 4-state HMM, P(preonset)+P(impact) | most sensitive / earliest lead time, but also most false-alarm-prone -- a brief energetic-ADL spike can push posterior mass into "preonset" |
| `hmm4` | 4-state HMM, P(impact) only | conservative -- needs to reach the terminal state, rejects brief spikes better than the early variants |
| `kalman` | Kalman-**filtered** (smoothed) risk >= threshold | averages out brief noise/spikes before thresholding; tune smoothness via `kalman_q_over_r` (lower = smoother = fewer false alarms, more lag) |
| `cusum` | cumulative sum of (risk - baseline - slack) crosses a threshold | classic changepoint detector -- needs a **sustained** rise above baseline to accumulate, ignores brief spikes by design; tune slack via `cusum_k_std` |

Note: state *count* isn't the deciding factor here -- `hmm2` behaves like
`hmm4_early`, both firing on "is risk currently elevated at all", which is
exactly what a brief jog/sit-down spike can trigger. `hmm4` (impact-only),
`kalman`, and `cusum` all require **sustained** elevated risk before firing,
which is the structural property that suppresses transient false alarms.

### Generate all 6 checkpoints for A/B testing

```bash
python -m fall_detector.train_all_alarms
# -> fall_detector/checkpoints/{threshold,hmm2,hmm4_early,hmm4,kalman,cusum}.pt
```

This trains the backbone **once** and fits all six alarm filters on the same
risk streams, so every checkpoint shares identical weights -- only the alarm
decision logic differs. It prints a train-set comparison table (optimistic,
not held-out) to help you narrow down candidates before testing live:

```bash
# replay a walk/jog/sitdown clip through each candidate -- look for "did not fire"
python -m fall_detector.infer fall_detector/checkpoints/kalman.pt data/jog/<clip>.csv
python -m fall_detector.infer fall_detector/checkpoints/cusum.pt data/sitdown/<clip>.csv

# then run whichever fires least on the Pi with the real buzzer
python -m fall_detector.live_alarm --checkpoint fall_detector/checkpoints/cusum.pt
```

Only train one model with `--alarm-mode <mode>` if you want to skip the
comparison and commit to a single mode (`train_final.py`), or pick `--modes`
in `train_all_alarms.py` to fit a subset.

### Already have a trained model? Don't retrain -- just refit the alarm

The alarm filter is calibrated on the model's *output* (the risk stream), not
baked into its weights. If you already ran `train_final.py` (even from an
older version of this code, before these alarm modes existed), reuse those
weights instead of retraining from scratch:

```bash
python -m fall_detector.train_all_alarms --from-checkpoint fall_detector/fall_model.pt
# only refits the alarm filters -- forward pass per clip, no backprop, seconds not minutes

# or just one mode:
python -m fall_detector.train_all_alarms --from-checkpoint fall_detector/fall_model.pt --modes cusum
```

This loads the existing checkpoint's weights + normalizer, re-streams every
clip through the (unchanged) model, and fits new alarm filter(s) on those
streams -- the old checkpoint's `--alarm-mode` at training time doesn't
matter, it gets replaced. Only needs the checkpoint's base fields (weights,
normalizer, architecture config), so it works on checkpoints saved before the
`kalman`/`cusum`/`hmm2` modes existed.

---

## Files
| File | Purpose |
|---|---|
| `config.py` | all hyperparameters (`DataConfig`, `ModelConfig`, `TrainConfig`, `AlarmConfig`, `EvalConfig`) |
| `data.py` | CSV loader, impact detection, token/hazard labels, z-score, stratified folds |
| `model.py` | `LRUCell`, shared head, GRU/LSTM/TCN/Transformer backbones |
| `train_final.py` | trains one model on all clips, saves a deployable `.pt` checkpoint |
| `train_all_alarms.py` | trains once, fits all 6 alarm modes, saves one checkpoint per mode for A/B testing |
| `infer.py` | `RealTimeFallDetector` — loads a checkpoint, streams samples one at a time |
| `live_alarm.py` | Pi entrypoint: serial IMU -> `RealTimeFallDetector` -> buzzer alarm |
| `train.py` | focal-BCE, GroupDRO, hazard + alarm-margin losses, channel dropout, loop |
| `evaluate.py` | risk streaming, threshold/hmm2/hmm4/kalman/cusum alarm filters, alarm-level metrics |
| `run.py` | 5-fold CV loop + CLI |

## Notes & limitations
- **Onset labelling.** The impact is located as peak \|a\|; the `toggle` button is
  released slightly late (see project README), so peak-acceleration is a more
  precise anchor than the toggle for lead-time measurement.
- **No subject IDs.** Splits are clip-stratified, not subject-disjoint. If you
  record multiple wearers, add a subject column and switch to grouped CV to avoid
  optimistic leakage.
- **Small data.** ~50 falls / ~100 ADL. Report multiple seeds before trusting
  small deltas; the HMM uses a robust supervised emission fit rather than
  unsupervised Baum-Welch (which is unreliable at this sample size).
- **Class balance.** ADL is dominated by walk/standing; GroupDRO mitigates this
  but adding more varied near-fall negatives (sitting hard, jumping) would most
  improve the false-alarm rate.
