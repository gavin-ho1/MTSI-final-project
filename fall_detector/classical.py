"""Classical ML fall detector: hand-engineered features -> RandomForest (or
another sklearn-style classifier), as an alternative to the neural backbones
in model.py. Unlike those, tree models can't combine raw axes into
magnitudes/derivatives on their own, so the engineered features here are a
hard requirement, not an optional add-on.

Train + save a deployable checkpoint on ALL data:
    python -m fall_detector.classical --out fall_detector/fall_model_rf.joblib

Replay a recorded CSV through it:
    python -m fall_detector.classical --checkpoint fall_detector/fall_model_rf.joblib --csv data/fall/back/some_clip.csv

Live on the Pi: fall_detector.live_alarm picks the right loader by file
extension (.joblib -> ClassicalFallDetector, .pt -> RealTimeFallDetector).

Checkpoints are saved with joblib, not torch.save -- confirmed by direct
testing that unpickling an XGBoost Booster through torch's pickler segfaults
(SIGSEGV) on this machine, even though sklearn's pure-Python/numpy
RandomForestClassifier survives it fine. joblib is the serialization
sklearn/XGBoost themselves recommend, so it's used for both, not just XGBoost.
"""

from __future__ import annotations

import argparse
from collections import deque
from typing import Dict, List, Optional

import joblib
import numpy as np

from .config import ACCEL_COLUMNS, Config, GYRO_COLUMNS
from .data import Clip, load_all_clips
from .evaluate import AlarmFilter, _f1
from .kinematics import compute_engineered_offline

FEATURE_NAMES = ["ax", "ay", "az", "gx", "gy", "gz",
                 "accel_mag", "gyro_mag", "jerk", "energy",
                 "accel_mag_std", "accel_mag_max", "gyro_mag_std", "gyro_mag_max"]

# Duplicated from infer.py rather than imported: infer.py pulls in torch, and
# torch + xgboost loaded in the same process segfaults (see live_alarm.py's
# lazy-import comment) -- classical.py must not import anything from infer.py.
QUICK_FIRE_WINDOW = 3
QUICK_FIRE_COUNT = 2


def _causal_rolling(x: np.ndarray, window: int, fn) -> np.ndarray:
    out = np.empty_like(x, dtype=np.float64)
    for t in range(len(x)):
        lo = max(0, t - window + 1)
        out[t] = fn(x[lo:t + 1])
    return out.astype(np.float32)


def extract_features_offline(c: Clip, cfg: Config, window_sec: float = 0.4) -> np.ndarray:
    """(T, 14) causal feature matrix for one clip -- offline/batch form, used
    at training time. See ClassicalFeatureStreamer for the online counterpart
    (verified numerically identical)."""
    cols = {name: c.features[:, i] for i, name in enumerate(cfg.data.feature_columns)}
    raw = c.features
    eng = compute_engineered_offline(cols, c.accel_mag, c.fs, window_sec)  # accel_mag,gyro_mag,jerk,energy
    accel_mag, gyro_mag = eng[:, 0], eng[:, 1]
    w = max(1, int(round(window_sec * c.fs)))
    accel_std = _causal_rolling(accel_mag, w, np.std)
    accel_max = _causal_rolling(accel_mag, w, np.max)
    gyro_std = _causal_rolling(gyro_mag, w, np.std)
    gyro_max = _causal_rolling(gyro_mag, w, np.max)
    return np.concatenate([raw, eng, accel_std[:, None], accel_max[:, None],
                           gyro_std[:, None], gyro_max[:, None]], axis=1)


class ClassicalFeatureStreamer:
    """Online counterpart to extract_features_offline: consumes one raw
    sample at a time, carrying just enough state (previous |a|, rolling
    accel/gyro magnitude buffers) to produce values identical to the offline
    batch path."""

    def __init__(self, fs: float, window_sec: float = 0.4):
        self.fs = fs
        self.window = max(1, int(round(window_sec * fs)))
        self.reset()

    def reset(self) -> None:
        self._prev_accel_mag: Optional[float] = None
        self._accel_buf: deque = deque(maxlen=self.window)
        self._gyro_buf: deque = deque(maxlen=self.window)

    def step(self, ax: float, ay: float, az: float,
             gx: float, gy: float, gz: float) -> np.ndarray:
        accel_mag = float(np.sqrt(ax * ax + ay * ay + az * az))
        gyro_mag = float(np.sqrt(gx * gx + gy * gy + gz * gz))
        jerk = 0.0 if self._prev_accel_mag is None else (accel_mag - self._prev_accel_mag) * self.fs
        self._prev_accel_mag = accel_mag

        self._accel_buf.append(accel_mag)
        self._gyro_buf.append(gyro_mag)
        energy = float(np.sqrt(np.mean(np.square(self._accel_buf))))
        accel_std = float(np.std(self._accel_buf))
        accel_max = float(np.max(self._accel_buf))
        gyro_std = float(np.std(self._gyro_buf))
        gyro_max = float(np.max(self._gyro_buf))

        return np.array([ax, ay, az, gx, gy, gz, accel_mag, gyro_mag, jerk, energy,
                         accel_std, accel_max, gyro_std, gyro_max], dtype=np.float32)


def build_table(clips: List[Clip], cfg: Config):
    Xs, ys = [], []
    for c in clips:
        Xs.append(extract_features_offline(c, cfg))
        ys.append(c.token_labels())
    return np.concatenate(Xs), np.concatenate(ys)


def risk_stream_for_clip(clf, c: Clip, cfg: Config) -> np.ndarray:
    return clf.predict_proba(extract_features_offline(c, cfg))[:, 1]


def evaluate_classical(clf, clips: List[Clip], alarm: AlarmFilter, cfg: Config) -> dict:
    """Same metrics as evaluate.evaluate_clips, computed directly rather than
    through the torch-specific stream_risk path."""
    n_det = n_pre = n_fa = n_fall = n_adl = 0
    leads: List[float] = []
    for c in clips:
        r = risk_stream_for_clip(clf, c, cfg)
        fired, idx = alarm.decide(r)
        if c.is_fall:
            n_fall += 1
            if fired:
                n_det += 1
                leads.append(float(c.times[c.impact_idx] - c.times[idx]))
        else:
            n_adl += 1
            if fired:
                n_fa += 1
    det_rate = n_det / max(n_fall, 1)
    fa_rate = n_fa / max(n_adl, 1)
    return dict(det_rate=det_rate, adl_fa_rate=fa_rate, f1=_f1(det_rate, 1 - fa_rate),
               median_lead=float(np.median(leads)) if leads else 0.0)


def package_checkpoint(clf, cfg: Config, clips: List[Clip], alarm: AlarmFilter) -> dict:
    return {
        "format_version": 1,
        "kind": "classical",
        "classifier": clf,
        "feature_columns": list(cfg.data.feature_columns),
        "feature_names": FEATURE_NAMES,
        "default_fs": cfg.data.default_fs,
        "energy_window_sec": 0.4,
        "alarm": {
            "mode": alarm.mode, "threshold": alarm.threshold, "persistence": alarm.persistence,
            "mu": alarm.mu, "sigma": alarm.sigma, "trans": alarm.trans, "h": alarm.h,
            "kalman_q": alarm.kalman_q, "kalman_r": alarm.kalman_r,
            "cusum_mu0": alarm.cusum_mu0, "cusum_k": alarm.cusum_k,
        },
    }


def train_classical(cfg: Config, model: str = "random_forest", verbose: bool = True) -> dict:
    clips = load_all_clips(cfg.data)
    n_fall = sum(c.is_fall for c in clips)
    if verbose:
        print(f"Training {model} on ALL {len(clips)} clips ({n_fall} fall, {len(clips)-n_fall} ADL)")

    X, y = build_table(clips, cfg)
    if model == "random_forest":
        from sklearn.ensemble import RandomForestClassifier
        clf = RandomForestClassifier(n_estimators=300, max_depth=12,
                                     class_weight="balanced", n_jobs=-1, random_state=0)
    elif model == "xgboost":
        import xgboost as xgb
        # n_jobs=1, not -1: XGBoost's OpenMP threading segfaults on this
        # machine when allowed to spawn multiple threads (confirmed directly --
        # n_jobs=-1 crashes with SIGSEGV, n_jobs=1 doesn't). Single-threaded is
        # slower but training here is small enough (~40k rows) not to matter.
        clf = xgb.XGBClassifier(n_estimators=300, max_depth=6, scale_pos_weight=5,
                                eval_metric="logloss", n_jobs=1, random_state=0)
    else:
        raise ValueError(f"unknown classical model: {model}")
    clf.fit(X, y)

    streams = [risk_stream_for_clip(clf, c, cfg) for c in clips]
    alarm = AlarmFilter(cfg=cfg, mode=cfg.alarm.mode, persistence=cfg.alarm.persistence)
    alarm.fit(streams, clips)

    if verbose:
        res = evaluate_classical(clf, clips, alarm, cfg)
        print(f"[train-set sanity, not held-out] det={res['det_rate']:.3f} "
              f"ADLfa={res['adl_fa_rate']:.3f} lead={res['median_lead']:+.2f}s")

    return package_checkpoint(clf, cfg, clips, alarm)


class ClassicalFallDetector:
    """Same .update()/.reset() interface as infer.RealTimeFallDetector, for
    a classical (RandomForest/XGBoost) checkpoint instead of a neural one."""

    def __init__(self, checkpoint_path: str, alarm_mode: Optional[str] = None,
                 threshold: Optional[float] = None, persistence: Optional[int] = None):
        ckpt = joblib.load(checkpoint_path)
        self.clf = ckpt["classifier"]
        self.feature_columns = ckpt["feature_columns"]
        default_fs = float(ckpt.get("default_fs") or 10.0)
        self.streamer = ClassicalFeatureStreamer(default_fs, ckpt.get("energy_window_sec", 0.4))

        a = ckpt["alarm"]
        self.alarm_mode = alarm_mode if alarm_mode is not None else a["mode"]
        self.threshold = float(threshold) if threshold is not None else float(a["threshold"])
        self.persistence = int(persistence) if persistence is not None else int(a["persistence"])
        self.mu = None if a["mu"] is None else np.asarray(a["mu"], dtype=np.float64)
        self.sigma = None if a["sigma"] is None else np.asarray(a["sigma"], dtype=np.float64)
        self.trans = None if a["trans"] is None else np.asarray(a["trans"], dtype=np.float64)
        self.h = float(a["h"])
        self.kalman_q = float(a.get("kalman_q", 0.0) or 0.0)
        self.kalman_r = float(a.get("kalman_r", 0.0) or 0.0)
        self.cusum_mu0 = float(a.get("cusum_mu0", 0.0) or 0.0)
        self.cusum_k = float(a.get("cusum_k", 0.0) or 0.0)
        print(f"[ClassicalFallDetector] {type(self.clf).__name__}")
        self.reset()

    def reset(self) -> None:
        self.streamer.reset()
        self._run = 0
        self._recent_above: deque = deque(maxlen=QUICK_FIRE_WINDOW)  # threshold quick-fire window
        self._cusum_s = 0.0
        self._kalman_x: Optional[float] = None
        self._kalman_p = 1.0
        if self.mu is not None:
            self._alpha = np.zeros(len(self.mu))
            self._alpha[0] = 1.0
        self.fired = False

    def update(self, sample: Dict[str, float]) -> Dict[str, object]:
        ax, ay, az = (float(sample[c]) for c in ACCEL_COLUMNS)
        gx, gy, gz = (float(sample[c]) for c in GYRO_COLUMNS)
        feats = self.streamer.step(ax, ay, az, gx, gy, gz)[None]
        risk = float(self.clf.predict_proba(feats)[0, 1])

        fired_now = self._alarm_step(risk)
        if fired_now:
            self.fired = True
        return {"risk": risk, "fired_now": fired_now, "fired": self.fired, "idle_reset": False}

    def _alarm_step(self, risk: float) -> bool:
        # same decision logic as infer.RealTimeFallDetector._alarm_step
        if self.alarm_mode == "threshold":
            above = risk >= self.threshold
            self._run = self._run + 1 if above else 0
            self._recent_above.append(above)
            quick_fire = sum(self._recent_above) >= QUICK_FIRE_COUNT
            return self._run >= self.persistence or quick_fire
        if self.alarm_mode == "kalman":
            if self._kalman_x is None:
                self._kalman_x = risk
            else:
                p_pred = self._kalman_p + self.kalman_q
                denom = p_pred + self.kalman_r
                k = p_pred / denom if denom > 0 else 0.0
                self._kalman_x = self._kalman_x + k * (risk - self._kalman_x)
                self._kalman_p = (1 - k) * p_pred
            self._run = self._run + 1 if self._kalman_x >= self.threshold else 0
            return self._run >= self.persistence
        if self.alarm_mode == "cusum":
            self._cusum_s = max(0.0, self._cusum_s + (risk - self.cusum_mu0 - self.cusum_k))
            return bool(self._cusum_s > self.h)
        n = len(self.mu)
        emis = np.exp(-0.5 * ((risk - self.mu) / self.sigma) ** 2) / self.sigma
        alpha = (self._alpha @ self.trans) * emis
        s = alpha.sum()
        self._alpha = alpha / s if s > 0 else np.eye(1, n, 0)[0]
        if self.alarm_mode == "hmm2":
            fire_prob = self._alpha[1]
        elif self.alarm_mode == "hmm4_early":
            fire_prob = self._alpha[2] + self._alpha[3]
        else:
            fire_prob = self._alpha[3]
        return bool(fire_prob > self.h)


def main():
    ap = argparse.ArgumentParser(description="Train/replay a classical (RandomForest/XGBoost) fall detector")
    ap.add_argument("--out", default="fall_detector/fall_model_rf.joblib")
    ap.add_argument("--model", default="random_forest", choices=["random_forest", "xgboost"])
    ap.add_argument("--alarm-mode", default="threshold",
                    choices=["threshold", "hmm2", "hmm4_early", "hmm4", "kalman", "cusum"])
    ap.add_argument("--csv", default=None, help="replay a CSV through --checkpoint instead of training")
    ap.add_argument("--checkpoint", default=None)
    args = ap.parse_args()

    if args.csv:
        det = ClassicalFallDetector(args.checkpoint)
        import csv as _csv
        with open(args.csv, newline="") as fh:
            rows = list(_csv.DictReader(fh))
        fired_idx = None
        for i, row in enumerate(rows):
            out = det.update(row)
            if out["fired_now"] and fired_idx is None:
                fired_idx = i
        print(f"clip: {args.csv} ({len(rows)} samples)")
        print(f"  ALARM {'fired at sample ' + str(fired_idx) if fired_idx is not None else 'did not fire'}")
        return

    cfg = Config()
    cfg.alarm.mode = args.alarm_mode
    ckpt = train_classical(cfg, model=args.model)
    joblib.dump(ckpt, args.out)
    print(f"\nSaved deployable checkpoint -> {args.out}")


if __name__ == "__main__":
    main()
