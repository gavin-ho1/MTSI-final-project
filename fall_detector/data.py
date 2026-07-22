"""Data loading, labelling, and patient/clip-disjoint splits for the fall detector.

A "clip" is one IMU CSV recording. Each clip carries:
  - features:  (T, C) float array of the C model input channels
  - token labels y_t: 1 in the pre-impact->end region of a fall, else 0
  - clip label:  1 (fall) / 0 (ADL)
  - impact_idx:  the token of peak |acceleration| (used for lead-before-impact)
  - descent_idx: impact_idx - preimpact_sec*fs (start of the "fire here" region)
  - fs:          per-clip sample rate estimated from timestamps
  - activity:    the class directory name (fall, walk, standing, ...), used as
                 the GroupDRO group.

Falls are marked in the CSV by the `toggle` column flipping to True; every fall
recording contains a True and no ADL recording does. We locate the impact as the
peak acceleration magnitude, which is more precise than the (late-released)
toggle for measuring lead time.
"""

from __future__ import annotations

import csv
import glob
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from tqdm import tqdm

from .config import ACCEL_COLUMNS, Config, DataConfig
from .kinematics import compute_engineered_offline


@dataclass
class Clip:
    path: str
    activity: str            # class dir name, e.g. "fall", "walk"
    is_fall: bool
    features: np.ndarray     # (T, C) raw (un-normalised) channel values
    accel_mag: np.ndarray    # (T,) |acceleration| in g
    times: np.ndarray        # (T,) seconds from clip start
    fs: float
    impact_idx: int          # token of peak |a| (only meaningful for falls)
    descent_idx: int         # first token of the pre-impact "fire here" region
    onset_idx: Optional[int] # toggle->True token, if any

    @property
    def n_tokens(self) -> int:
        return self.features.shape[0]

    def token_labels(self) -> np.ndarray:
        """Per-token binary label. Fall: 1 from descent_idx to end, else 0."""
        y = np.zeros(self.n_tokens, dtype=np.float32)
        if self.is_fall:
            y[self.descent_idx:] = 1.0
        return y

    def hazard_target(self, tau: float, k: float) -> np.ndarray:
        """Smooth pre-impact ramp target in (0,1).

        target_t = sigmoid(k * (tau - time_to_impact_t)); rises through 0.5 at
        tau seconds before impact and saturates near/after impact. ADL -> 0.
        """
        if not self.is_fall:
            return np.zeros(self.n_tokens, dtype=np.float32)
        t_to_impact = (self.impact_idx - np.arange(self.n_tokens)) / self.fs
        return (1.0 / (1.0 + np.exp(-k * (tau - t_to_impact)))).astype(np.float32)


def _read_csv(path: str, retries: int = 5) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    """Returns ({column: float array}, toggle bool array).

    Reads are retried on transient OSErrors (e.g. errno 89 ECANCELED, which
    on-access antivirus scanners like Sophos raise when they intercept a file
    open). The whole file is read into memory first so a scanner cancellation
    can't tear a read mid-stream.
    """
    import time as _time

    last_err: Optional[OSError] = None
    text = None
    for attempt in range(retries):
        try:
            with open(path, newline="") as fh:
                text = fh.read()
            break
        except OSError as e:
            last_err = e
            _time.sleep(0.1 * (attempt + 1))
    if text is None:
        raise last_err if last_err else OSError(f"could not read {path}")

    rows = list(csv.DictReader(text.splitlines()))
    if not rows:
        raise ValueError(f"empty CSV: {path}")
    cols: Dict[str, List[float]] = {}
    toggle: List[bool] = []
    for r in rows:
        for k, v in r.items():
            if k == "toggle":
                toggle.append(str(v).strip() == "True")
                continue
            try:
                cols.setdefault(k, []).append(float(v))
            except (TypeError, ValueError):
                cols.setdefault(k, []).append(np.nan)
    arr = {k: np.asarray(v, dtype=np.float64) for k, v in cols.items()}
    return arr, np.asarray(toggle, dtype=bool)


def load_clip(path: str, activity: str, cfg: DataConfig) -> Clip:
    cols, toggle = _read_csv(path)

    # Per-clip sample rate from timestamps (ms). Fall back to default if degenerate.
    if "time" in cols and len(cols["time"]) > 1:
        t_ms = cols["time"]
        times = (t_ms - t_ms[0]) / 1000.0
        dt = np.median(np.diff(times))
        fs = 1.0 / dt if dt > 0 else cfg.default_fs
    else:
        n = len(next(iter(cols.values())))
        fs = cfg.default_fs
        times = np.arange(n) / fs

    feats = np.stack([cols[c] for c in cfg.feature_columns], axis=1).astype(np.float32)
    # Guard against occasional NaNs from malformed rows.
    feats = np.nan_to_num(feats, nan=0.0)

    accel = np.stack([cols[c] for c in ACCEL_COLUMNS], axis=1)
    accel_mag = np.linalg.norm(accel, axis=1).astype(np.float32)

    if cfg.use_engineered_features:
        # Computed over the FULL clip (true t=0) before any truncation below,
        # so jerk/energy at the kept tail already reflect real history --
        # matching what a live stream would see, not a cold restart.
        eng = compute_engineered_offline(cols, accel_mag, fs, cfg.energy_window_sec)
        eng = np.nan_to_num(eng, nan=0.0)
        feats = np.concatenate([feats, eng], axis=1)

    is_fall = activity == cfg.fall_class_dir
    onset_idx = int(np.argmax(toggle)) if toggle.any() else None

    # Cap length: keep the LAST max_tokens tokens (most-recent, causal). Falls
    # are short and untouched; this only trims very long ADL recordings.
    # Skipped for ADL clips when chunking is enabled -- load_all_clips needs
    # the FULL clip to slice into multiple overlapping windows instead.
    chunking = cfg.chunk_window_tokens and not is_fall
    if (not chunking) and cfg.max_tokens and feats.shape[0] > cfg.max_tokens:
        start = feats.shape[0] - cfg.max_tokens
        feats = feats[start:]
        accel_mag = accel_mag[start:]
        times = times[start:] - times[start]
        onset_idx = max(0, onset_idx - start) if onset_idx is not None else None

    if is_fall:
        # Impact = peak |a|. Search from a bit before the toggle onward when we
        # have one (toggle is released slightly late, so impact may precede it).
        impact_idx = int(np.argmax(accel_mag))
        win = max(1, int(round(cfg.preimpact_sec * fs)))
        descent_idx = max(0, impact_idx - win)
    else:
        impact_idx = -1
        descent_idx = feats.shape[0]  # no positive region

    return Clip(
        path=path, activity=activity, is_fall=is_fall,
        features=feats, accel_mag=accel_mag, times=times.astype(np.float32),
        fs=float(fs), impact_idx=impact_idx, descent_idx=descent_idx,
        onset_idx=onset_idx,
    )


def load_all_clips(cfg: DataConfig) -> List[Clip]:
    """Load every CSV under data_root, one Clip each. Class = top-level dir."""
    tasks: List[Tuple[str, str]] = []  # (path, activity)
    for activity in sorted(os.listdir(cfg.data_root)):
        adir = os.path.join(cfg.data_root, activity)
        if not os.path.isdir(adir):
            continue
        for path in sorted(glob.glob(os.path.join(adir, "**", "*.csv"), recursive=True)):
            tasks.append((path, activity))

    clips: List[Clip] = []
    for path, activity in tqdm(tasks, desc="loading clips", unit="clip"):
        try:
            c = load_clip(path, activity, cfg)
        except ValueError:
            continue  # skip empty/corrupt files
        if cfg.chunk_window_tokens and not c.is_fall and c.n_tokens > cfg.chunk_window_tokens:
            clips.extend(_chunk_clip(c, cfg.chunk_window_tokens, cfg.chunk_stride_tokens))
        else:
            clips.append(c)
    if not clips:
        raise RuntimeError(f"no CSV clips found under {cfg.data_root}")
    return clips


def _chunk_clip(c: Clip, window: int, stride: int) -> List[Clip]:
    """Split a long ADL clip into overlapping `window`-token windows, `stride`
    tokens apart, last window right-aligned to the clip's end (so the most
    recent data is always included). Each chunk is itself a valid causal ADL
    clip -- is_fall=False, no positive region -- giving the model many
    different alignments into one continuous recording instead of a single
    tail crop."""
    stride = max(1, stride)
    n = c.n_tokens
    starts = list(range(0, n - window + 1, stride))
    if not starts or starts[-1] != n - window:
        starts.append(n - window)
    chunks = []
    for start in starts:
        end = start + window
        chunks.append(Clip(
            path=f"{c.path}#[{start}:{end}]", activity=c.activity, is_fall=False,
            features=c.features[start:end], accel_mag=c.accel_mag[start:end],
            times=(c.times[start:end] - c.times[start]).astype(np.float32),
            fs=c.fs, impact_idx=-1, descent_idx=window, onset_idx=None,
        ))
    return chunks


# ----------------------------------------------------------------------------
# Normalisation (fit on train fold only)
# ----------------------------------------------------------------------------

@dataclass
class Normalizer:
    mean: np.ndarray
    std: np.ndarray

    def apply(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.std


def fit_normalizer(clips: List[Clip], mode: str) -> Normalizer:
    if mode == "none":
        c = clips[0].features.shape[1]
        return Normalizer(mean=np.zeros(c, np.float32), std=np.ones(c, np.float32))
    stacked = np.concatenate([c.features for c in clips], axis=0)
    mean = stacked.mean(axis=0)
    std = stacked.std(axis=0)
    std[std < 1e-6] = 1.0
    return Normalizer(mean.astype(np.float32), std.astype(np.float32))


# ----------------------------------------------------------------------------
# Splits: stratified k-fold over clips (fall vs ADL preserved in each fold)
# ----------------------------------------------------------------------------

def _clip_group(c: Clip) -> str:
    """Groups sibling chunks from the same source recording together (see
    _chunk_clip, which tags each chunk's path as '{original_path}#[a:b]').
    Un-chunked clips are each their own group."""
    return c.path.split("#[")[0]


def stratified_folds(clips: List[Clip], n_folds: int, seed: int) -> List[np.ndarray]:
    """Return a list of test-index arrays, one per fold, stratified on
    is_fall. Grouped by source recording (StratifiedGroupKFold) so that
    overlapping chunks from the same original clip (see _chunk_clip) never
    split across the train/test boundary -- otherwise a test-fold chunk can
    share up to (window-stride) raw samples with a sibling chunk in the train
    fold, which inflates CV without reflecting real generalization."""
    from sklearn.model_selection import StratifiedGroupKFold

    y = np.array([1 if c.is_fall else 0 for c in clips])
    groups = np.array([_clip_group(c) for c in clips])
    skf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return [test_idx for _, test_idx in skf.split(np.zeros(len(y)), y, groups)]


def split_train_val(clips: List[Clip], val_frac: float,
                    seed: int) -> Tuple[List[Clip], List[Clip]]:
    """Stratified (on is_fall) clip-level train/val split, for early stopping.
    Grouped by source recording (see stratified_folds) so sibling chunks from
    the same clip can't leak across the train/val boundary either.

    val_frac <= 0 returns (clips, []) -- i.e. no held-out monitoring set.
    """
    if val_frac <= 0:
        return clips, []
    from sklearn.model_selection import StratifiedGroupKFold

    y = np.array([1 if c.is_fall else 0 for c in clips])
    groups = np.array([_clip_group(c) for c in clips])
    n_splits = max(2, round(1.0 / val_frac))
    skf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    train_idx, val_idx = next(iter(skf.split(np.zeros(len(y)), y, groups)))
    return [clips[i] for i in train_idx], [clips[i] for i in val_idx]
