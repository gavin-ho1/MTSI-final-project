"""All hyperparameters for the streaming fall detector, as dataclasses.

Ported from SOTERIA (streaming pre-ictal seizure alarm) to IMU fall detection.
The defaults here are the "best-guess" configuration; nothing needs flags to run
`run.py`. See README.md for the mapping between the two problems.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


# The raw signal channels we read out of each IMU CSV row and feed to the model.
# (time / dt / loopFreq / toggle are metadata, not model inputs.)
#
# roll/pitch/yaw/tilt (fused absolute orientation) are DELIBERATELY excluded.
# A whole-day holdout test (train on every recording day except one, test once
# on that day) collapsed to AUC 0.35 (worse than random) with all 10 channels,
# and dropping only yaw made it worse still (AUC 0.30) -- meaning roll/pitch/
# tilt carry just as much session-dependent bias as yaw, not just yaw alone.
# Likely cause: these are fused from the gyro+accel, and during exactly the
# high-acceleration events we care about (falls, jumps), the accelerometer's
# gravity component is corrupted by real motion, making the "absolute angle"
# noisy/session-biased right when it matters most -- with no magnetometer,
# there's no true anchor to correct it either. Dropping all four fixed the
# holdout collapse (AUC 0.998) without reintroducing jump false alarms.
FEATURE_COLUMNS: List[str] = [
    "ax", "ay", "az",      # accelerometer (g)
    "gx", "gy", "gz",      # gyroscope (deg/s) -- angular velocity, no absolute
                            # reference needed, unlike fused orientation
]

# Accelerometer columns, used to locate the impact (peak |a|) and the free-fall dip.
ACCEL_COLUMNS: List[str] = ["ax", "ay", "az"]
GYRO_COLUMNS: List[str] = ["gx", "gy", "gz"]

# Directory name under data/ that holds the positive (fall) class. Everything
# else under data/ is treated as ADL (negative).
FALL_CLASS_DIR = "fall"


@dataclass
class DataConfig:
    data_root: str = "data"
    feature_columns: List[str] = field(default_factory=lambda: list(FEATURE_COLUMNS))
    fall_class_dir: str = FALL_CLASS_DIR

    # Effective logging rate is ~10 Hz. We estimate it per-clip from timestamps,
    # but fall back to this when a clip is too short to estimate.
    default_fs: float = 10.0

    # Pre-impact descent window (seconds). Tokens from (impact - preimpact_sec)
    # up to the impact are the region we WANT the alarm to fire in. Fall tokens
    # before this are labelled 0 (the wearer still looks like an ADL there);
    # tokens from here to end of clip are labelled 1.
    preimpact_sec: float = 0.5

    # Standardisation: z-score each channel using train-fold statistics.
    # (SOTERIA L2-normalised per token; that erases the impact magnitude, which
    # is exactly the fall signal, so we do NOT do that here.)
    normalize: str = "zscore"  # "zscore" | "none"

    # Causal windowing. The LRU is recurrent so it can stream a full clip, but a
    # bounded lookback keeps deployment memory/latency fixed. window_sec <= 0
    # means "stream the entire clip" (default).
    window_sec: float = 0.0

    # Cap on tokens per clip. Long ADL clips (walk/standing can be >1000 tokens)
    # are truncated to their LAST max_tokens tokens (causal, most-recent context)
    # so the padded batch length stays bounded. Falls are ~40 tokens, unaffected.
    # 0 disables the cap.
    max_tokens: int = 400

    # Engineered kinematic channels appended after feature_columns (see
    # kinematics.py): accel magnitude, gyro magnitude, accel jerk, and a
    # causal rolling-RMS "energy" of accel magnitude. The LRU backbone's
    # recurrence is linear (see model.py), so it can't synthesise a magnitude
    # or derivative from the raw axes on its own -- these hand it directly.
    # Computed identically offline (data.py, at load time) and online
    # (infer.py, streaming) from the same raw ax/ay/az/gx/gy/gz.
    #
    # Default OFF: CV showed identical ROC-AUC with/without (0.99808 both --
    # no discriminative gain) and worse decision-relevant metrics (ADL FA rate
    # ~4x under hmm4_early; pre-impact rate 86%->70% and median lead ->0.0s
    # under threshold mode). Rotation-invariant features like |a| mainly pay
    # off across varied sensor mounting/orientation, which this small,
    # effectively single-setup dataset doesn't exercise yet -- worth
    # revisiting once there's more diverse (multi-person/multi-mounting) data.
    use_engineered_features: bool = False
    # Trailing window (seconds) for the rolling-RMS accel_energy feature.
    energy_window_sec: float = 0.4

    # ADL sliding-window chunking: replace the old "keep only the LAST
    # max_tokens tokens" single crop with MULTIPLE overlapping windows per
    # long ADL clip, so training sees many different alignments into a
    # continuous activity (matching what continuous live deployment sees),
    # not just the tail. 0 disables (falls back to the single max_tokens tail
    # crop). Only applied to ADL clips -- fall clips are already short
    # (median ~37 tokens) and naturally well-aligned to the fall event, so
    # chunking them risks diluting the positive region with mostly-baseline
    # crops instead of adding useful diversity.
    chunk_window_tokens: int = 0
    chunk_stride_tokens: int = 0


@dataclass
class ModelConfig:
    backbone: str = "lru"          # lru | gru | tcn | lstm | cnn_lstm | transformer
    d_model: int = 32              # hidden / projection width
    d_state: int = 32              # LRU complex state size (== d_model by default)
    dropout: float = 0.2
    # Feature-channel dropout (training only): zero whole input channels.
    # 10 channels is small, so a lighter rate than SOTERIA's 0.2 on 512-d.
    feat_channel_drop_p: float = 0.1
    tcn_kernel: int = 3
    tcn_layers: int = 4
    transformer_heads: int = 4
    transformer_layers: int = 2
    # cnn_lstm backbone only: layer count for its (shallower) causal CNN
    # frontend -- the LSTM backend handles longer-range dependencies, so this
    # doesn't need as much dilated depth as the standalone tcn backbone.
    hybrid_cnn_layers: int = 2

    # LRU eigenvalue magnitude bounds (r = exp(-exp(nu_log)) in [r_min, r_max)).
    # These only shape the INIT distribution -- gradients can still move r
    # anywhere in [0,1) during training, this just bounds the search space.
    # Effective memory (e-folding time) at magnitude r is -1/ln(r) samples:
    #   r=0.99 -> ~100 samples (~10s @10Hz)   [default -- long memory allowed]
    #   r=0.90 -> ~10 samples  (~1s @10Hz)
    #   r=0.82 -> ~5 samples   (~0.5s @10Hz)
    lru_r_min: float = 0.0
    lru_r_max: float = 0.99


@dataclass
class TrainConfig:
    epochs: int = 120
    lr: float = 1e-3
    weight_decay: float = 1e-3
    focal_gamma: float = 2.0
    use_focal: bool = True
    use_group_dro: bool = True
    group_dro_eta: float = 0.01
    alarm_loss_weight: float = 0.5
    alarm_margin: float = 1.0      # logit space
    hazard_loss_weight: float = 0.3
    hazard_tau: float = 0.3        # seconds-before-impact where hazard target = 0.5
    hazard_k: float = 6.0          # steepness of the hazard sigmoid (per second)
    grad_clip: float = 1.0

    # Early stopping: hold out val_frac of the training clips (stratified on
    # is_fall) to monitor per-token validation loss during training. Stop once
    # `patience` consecutive epochs pass with no improvement (after min_epochs
    # have run) and restore the best-val-loss weights. Set patience=0 to
    # disable (train the fixed `epochs` count with no held-out monitoring).
    val_frac: float = 0.15
    patience: int = 15
    min_epochs: int = 20


@dataclass
class AlarmConfig:
    # threshold | hmm2 | hmm4_early | hmm4 | kalman | cusum
    # streaming decision filter over the risk stream.
    #
    #   threshold  persistence-gated raw risk >= threshold
    #   hmm2       2-state HMM (not-falling / falling). Simpler than hmm4 --
    #              fewer intermediate states for energetic ADL (jogging, hard
    #              sit-downs) to accidentally drift probability mass into.
    #   hmm4_early 4-state HMM (baseline/prodrome/preonset/impact), fires on
    #              preonset+impact. Most sensitive but most false-alarm-prone.
    #   hmm4       same 4-state HMM, fires on impact state only (conservative).
    #   kalman     scalar Kalman filter smooths the risk stream; fires when the
    #              FILTERED estimate crosses a threshold. Averages out brief
    #              noise spikes from ADL, which is likely what a 4-state HMM
    #              is falsely reacting to.
    #   cusum      cumulative-sum changepoint detector. Requires a SUSTAINED
    #              rise above the baseline (by more than a slack k) to
    #              accumulate before firing -- classic false-alarm suppressor,
    #              insensitive to single-sample spikes.
    mode: str = "hmm4_early"
    # Persistence for the raw-threshold alarm: require this many consecutive
    # tokens above threshold before firing (debounces single-sample spikes).
    # Also used by kalman mode on the filtered estimate.
    persistence: int = 2
    # HMM stay probabilities for states 0..2 (state 3 = impact is absorbing).
    # hmm2 only uses hmm_stay[0] as its single stay probability.
    hmm_stay: List[float] = field(default_factory=lambda: [0.90, 0.70, 0.70])
    hmm_skip: bool = True          # allow skip transitions (relax strict chain)
    # Fire when P(preonset)+P(impact) exceeds this (hmm4_early) / P(impact) (hmm4).
    hmm_fire_h: float = 0.5
    # Threshold policy for calibrating the firing threshold on the train fold.
    threshold_policy: str = "f1"   # f1 | youden | fa_budget
    fa_budget: float = 0.15        # target ADL false-alarm rate for fa_budget policy

    # Kalman filter: process noise is this fraction of the observation noise
    # (observation noise = variance of the risk stream during ADL/baseline).
    # Lower = smoother/slower filter -> fewer false alarms but more lag.
    # Higher = more responsive -> faster but noisier (closer to raw threshold).
    kalman_q_over_r: float = 0.05

    # CUSUM: slack k = kalman_k_std * (std of ADL/baseline risk). The
    # cumulative sum must climb above (baseline_mean + k) and keep climbing to
    # fire -- a bigger slack means it takes a longer sustained rise to trigger,
    # which suppresses brief energetic-ADL spikes.
    cusum_k_std: float = 0.5


@dataclass
class EvalConfig:
    n_folds: int = 5
    seed: int = 0


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    alarm: AlarmConfig = field(default_factory=AlarmConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
