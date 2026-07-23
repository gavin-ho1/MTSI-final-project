"""Real-time streaming fall inference from a checkpoint made by train_final.py.

Deployment model: feed the detector one IMU sample at a time (as they arrive off
the serial port). For backbones with an incremental form (lru/gru/lstm/tcn/
cnn_lstm -- everything except transformer), it carries the backbone's hidden
state forward and does a true O(1)-per-step incremental update: no window
buffer, no recompute over past samples. This is mathematically identical to a
full forward() pass over the whole history (see model.py's LRUCell.step /
_RNNWrap.step / _CausalTCN.step) but avoids the O(T^2) (LRU) / O(T) (others)
cost of re-scanning a growing buffer on every sample, which was the actual
cause of inference falling behind real time on slower hardware (looks like
"risk stops printing," not a memory issue -- CPU time per sample exceeding the
~100ms budget at 10Hz once the old fixed window filled up).

Only transformer has no cheap incremental form (full self-attention over the
whole history each step), so it falls back to the old windowed-recompute path
(bounded by `window_tokens` from the checkpoint) -- and given its training
cost was already prohibitive in practice, it's not a backbone that gets
deployed anyway.

    from fall_detector.infer import RealTimeFallDetector
    det = RealTimeFallDetector("fall_detector/fall_model.pt")
    for row in imu_stream:                       # row: dict with ax, ay, az, ...
        out = det.update(row)
        if out["fired"]:
            trigger_protector()                  # fires BEFORE impact
            det.reset()                          # ready for the next event

CLI demo — replay a recorded CSV through the detector:
    python -m fall_detector.infer fall_detector/fall_model.pt data/fall/back/imu_log_...csv
"""

from __future__ import annotations

from collections import deque
from typing import Dict, Optional

import numpy as np
import torch

from .config import ACCEL_COLUMNS, GYRO_COLUMNS, ModelConfig
from .kinematics import EngineeredFeatureStreamer
from .model import build_model

# "threshold" alarm mode also fires early if at least QUICK_FIRE_COUNT of the
# last QUICK_FIRE_WINDOW raw-risk samples were above threshold, on top of the
# usual `persistence` consecutive-sample requirement -- catches a fall whose
# risk spikes then briefly dips (e.g. one noisy low sample) that would
# otherwise reset the consecutive-run counter to 0 and never reach
# `persistence`.
QUICK_FIRE_WINDOW = 3
QUICK_FIRE_COUNT = 2


class RealTimeFallDetector:
    def __init__(self, checkpoint_path: str, device: str = "cpu",
                 calm_risk_threshold: float = 0.3, idle_reset_sec: float = 8.0,
                 alarm_mode: Optional[str] = None, threshold: Optional[float] = None,
                 persistence: Optional[int] = None):
        """calm_risk_threshold / idle_reset_sec: offline evaluation always scores
        each ~20-40s clip with FRESH alarm state (CUSUM accumulator at 0, Kalman
        estimate reset, HMM belief at baseline). Live, the alarm state otherwise
        persists for the entire wear session unless an alarm fires, which lets
        state (especially CUSUM's accumulator) drift upward across unrelated
        activities over a long session and eventually false-fire from session
        length alone. When raw risk stays below `calm_risk_threshold` for
        `idle_reset_sec` seconds, the alarm DECISION state is reset back to
        baseline (mirroring "start of a new clip") -- the model's own hidden
        state is untouched (the LRU/GRU/LSTM recurrence is stable and decays
        old information on its own; nothing to reset). Set idle_reset_sec<=0
        to disable (old behaviour).
        Tune calm_risk_threshold by watching the live risk= values this prints
        during ordinary activity and setting it comfortably below that range.

        alarm_mode / threshold / persistence: override the alarm filter baked
        into the checkpoint at training time. Leave any of them None to keep
        the checkpoint's calibrated value for that field. Pass
        alarm_mode="threshold" with your own `threshold` (fire when raw risk
        >= threshold) and `persistence` (consecutive samples required) to get
        a simple, directly-tunable firing rule instead of the checkpoint's
        calibrated HMM/kalman/cusum filter.
        """
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        self.device = torch.device(device)

        mcfg = ModelConfig(**ckpt["model_config"])
        self.model = build_model(ckpt["in_dim"], mcfg).to(self.device)
        self.model.load_state_dict(ckpt["model_state"])
        self.model.eval()

        self.feature_columns = ckpt["feature_columns"]
        self.mean = np.asarray(ckpt["normalizer"]["mean"], dtype=np.float32)
        self.std = np.asarray(ckpt["normalizer"]["std"], dtype=np.float32)
        default_fs = float(ckpt.get("default_fs") or 10.0)

        # Engineered channels (accel_mag/gyro_mag/jerk/energy, see kinematics.py)
        # appended after feature_columns, if this checkpoint was trained with
        # them. Absent/False on older checkpoints -- raw channels only, as
        # actually trained.
        self.use_engineered = bool(ckpt.get("engineered_features", False))
        if self.use_engineered:
            energy_window_sec = float(ckpt.get("energy_window_sec") or 0.4)
            self._kin = EngineeredFeatureStreamer(default_fs, energy_window_sec)

        # Prefer true O(1) incremental stepping (lru/gru/lstm). Only backbones
        # without a cheap incremental form (tcn/transformer) fall back to
        # recomputing over a bounded rolling window every step.
        self.incremental = self.model.supports_incremental()
        if not self.incremental:
            # Rolling window length: fall back to a sane default if the cap was off.
            self.window = int(ckpt.get("window_tokens") or 150) or 150
        print(f"[RealTimeFallDetector] backbone={mcfg.backbone} "
              f"mode={'incremental O(1)/step' if self.incremental else f'windowed (last {self.window} samples)'}")

        a = ckpt["alarm"]
        self.alarm_mode = alarm_mode if alarm_mode is not None else a["mode"]
        self.threshold = float(threshold) if threshold is not None else float(a["threshold"])
        self.persistence = int(persistence) if persistence is not None else int(a["persistence"])
        self.mu = None if a["mu"] is None else np.asarray(a["mu"], dtype=np.float64)
        self.sigma = None if a["sigma"] is None else np.asarray(a["sigma"], dtype=np.float64)
        self.trans = None if a["trans"] is None else np.asarray(a["trans"], dtype=np.float64)
        self.h = float(a["h"])
        # kalman mode:
        self.kalman_q = float(a.get("kalman_q", 0.0) or 0.0)
        self.kalman_r = float(a.get("kalman_r", 0.0) or 0.0)
        # cusum mode:
        self.cusum_mu0 = float(a.get("cusum_mu0", 0.0) or 0.0)
        self.cusum_k = float(a.get("cusum_k", 0.0) or 0.0)

        # Idle-based alarm-state reset (see __init__ docstring). The calm check
        # uses a short moving average of risk, not the raw per-sample value --
        # a single noisy sample ticking above threshold would otherwise reset
        # the consecutive-calm counter and could prevent it from ever reaching
        # idle_reset_tokens at all.
        self.calm_risk_threshold = calm_risk_threshold
        self.idle_reset_tokens = (max(1, int(round(idle_reset_sec * default_fs)))
                                  if idle_reset_sec > 0 else 0)
        self._smooth_window = max(1, int(round(0.5 * default_fs)))  # ~0.5s smoothing

        self.reset()

    def reset(self) -> None:
        """Clear model/buffer state and alarm state. Call after a fired event
        before reuse (or to start a fresh episode)."""
        if self.incremental:
            self._state = self.model.init_state(1, self.device)
        else:
            self._buf: deque = deque(maxlen=self.window)
        if self.use_engineered:
            self._kin.reset()
        self._risk_smooth_buf: deque = deque(maxlen=self._smooth_window)
        self._calm_run = 0                              # consecutive calm samples
        self._reset_alarm_state()
        self.fired = False                              # latched once an alarm fires

    def _reset_alarm_state(self) -> None:
        """Reset only the alarm DECISION state (CUSUM/Kalman/HMM), not the
        feature buffer or the `fired` latch. Used both by reset() and by the
        idle-based periodic reset during a long live session."""
        self._run = 0                                  # threshold/kalman persistence counter
        self._recent_above: deque = deque(maxlen=QUICK_FIRE_WINDOW)  # threshold quick-fire window
        self._cusum_s = 0.0                             # CUSUM accumulator
        self._kalman_x: Optional[float] = None          # Kalman filtered estimate
        self._kalman_p = 1.0                            # Kalman estimate variance
        if self.mu is not None:
            n = len(self.mu)
            self._alpha = np.zeros(n)
            self._alpha[0] = 1.0                        # HMM forward state

    # ------------------------------------------------------------------
    @torch.no_grad()
    def _risk_step(self, x_norm: np.ndarray) -> float:
        if self.incremental:
            xt = torch.from_numpy(x_norm[None]).to(self.device)   # (1, C)
            logit, self._state = self.model.step(xt, self._state)
            return float(torch.sigmoid(logit)[0])

        # Fallback (tcn/transformer): no O(1) step form, recompute over a
        # bounded rolling window every sample.
        self._buf.append(x_norm)
        arr = np.stack(self._buf, axis=0)[None]        # (1, L, C)
        xt = torch.from_numpy(arr).to(self.device)
        risk = torch.sigmoid(self.model(xt))[0, -1]    # latest token only
        return float(risk)

    def _alarm_step(self, risk: float) -> bool:
        if self.alarm_mode == "threshold":
            above = risk >= self.threshold
            self._run = self._run + 1 if above else 0
            self._recent_above.append(above)
            quick_fire = sum(self._recent_above) >= QUICK_FIRE_COUNT
            return self._run >= self.persistence or quick_fire

        if self.alarm_mode == "kalman":
            if self._kalman_x is None:
                self._kalman_x = risk               # initialise on first sample
            else:
                p_pred = self._kalman_p + self.kalman_q
                denom = p_pred + self.kalman_r
                k_gain = p_pred / denom if denom > 0 else 0.0
                self._kalman_x = self._kalman_x + k_gain * (risk - self._kalman_x)
                self._kalman_p = (1 - k_gain) * p_pred
            self._run = self._run + 1 if self._kalman_x >= self.threshold else 0
            return self._run >= self.persistence

        if self.alarm_mode == "cusum":
            self._cusum_s = max(0.0, self._cusum_s + (risk - self.cusum_mu0 - self.cusum_k))
            return bool(self._cusum_s > self.h)

        # HMM family (hmm2 / hmm4_early / hmm4): incremental forward filter,
        # uses full history via the retained alpha vector.
        n = len(self.mu)
        emis = np.exp(-0.5 * ((risk - self.mu) / self.sigma) ** 2) / self.sigma
        alpha = (self._alpha @ self.trans) * emis
        s = alpha.sum()
        if s > 0:
            self._alpha = alpha / s
        else:
            self._alpha = np.zeros(n)
            self._alpha[0] = 1.0
        if self.alarm_mode == "hmm2":
            fire_prob = self._alpha[1]
        elif self.alarm_mode == "hmm4_early":
            fire_prob = self._alpha[2] + self._alpha[3]
        else:  # hmm4
            fire_prob = self._alpha[3]
        return bool(fire_prob > self.h)

    def update(self, sample: Dict[str, float]) -> Dict[str, object]:
        """Process one IMU sample. Returns risk, whether it fired this step,
        whether an alarm has fired since the last reset (latched), and whether
        this step triggered an idle-based alarm-state reset (see __init__)."""
        x = np.array([float(sample[c]) for c in self.feature_columns], np.float32)
        if self.use_engineered:
            ax, ay, az = (float(sample[c]) for c in ACCEL_COLUMNS)
            gx, gy, gz = (float(sample[c]) for c in GYRO_COLUMNS)
            eng = self._kin.step(ax, ay, az, gx, gy, gz)
            x = np.concatenate([x, eng])
        x_norm = (x - self.mean) / self.std
        risk = self._risk_step(x_norm)

        idle_reset = False
        if self.idle_reset_tokens:
            self._risk_smooth_buf.append(risk)
            smoothed = sum(self._risk_smooth_buf) / len(self._risk_smooth_buf)
            if smoothed < self.calm_risk_threshold:
                self._calm_run += 1
                if self._calm_run >= self.idle_reset_tokens:
                    self._reset_alarm_state()
                    self._calm_run = 0
                    idle_reset = True
            else:
                self._calm_run = 0

        fired_now = self._alarm_step(risk)
        if fired_now:
            self.fired = True
        return {"risk": risk, "fired_now": fired_now, "fired": self.fired,
                "idle_reset": idle_reset}


# ----------------------------------------------------------------------------
# CLI demo: replay a recorded CSV and report the first alarm vs the impact.
# ----------------------------------------------------------------------------

def _demo(checkpoint: str, csv_path: str, alarm_mode: Optional[str] = None,
         threshold: Optional[float] = None, persistence: Optional[int] = None) -> None:
    import csv as _csv

    from .config import ACCEL_COLUMNS

    det = RealTimeFallDetector(checkpoint, alarm_mode=alarm_mode, threshold=threshold,
                               persistence=persistence)
    if alarm_mode or threshold is not None or persistence is not None:
        print(f"  alarm override: mode={det.alarm_mode} threshold={det.threshold:.3f} "
              f"persistence={det.persistence}")
    with open(csv_path, newline="") as fh:
        rows = list(_csv.DictReader(fh))

    times, amag, fire_idx = [], [], None
    for i, row in enumerate(rows):
        out = det.update(row)
        times.append(float(row.get("time", i * 100)) / 1000.0)
        amag.append(float(np.linalg.norm([float(row[c]) for c in ACCEL_COLUMNS])))
        if out["fired_now"] and fire_idx is None:
            fire_idx = i

    impact_idx = int(np.argmax(amag))
    print(f"clip: {csv_path}  ({len(rows)} samples)")
    if fire_idx is None:
        print("  ALARM: did not fire")
    else:
        lead = times[impact_idx] - times[fire_idx]
        print(f"  ALARM fired at sample {fire_idx} (t={times[fire_idx]:.2f}s)")
        print(f"  impact (peak |a|) at sample {impact_idx} (t={times[impact_idx]:.2f}s)")
        print(f"  lead before impact: {lead:+.2f}s "
              f"({'BEFORE impact ✓' if lead >= 0 else 'after impact'})")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Replay a recorded CSV through a checkpoint")
    ap.add_argument("checkpoint")
    ap.add_argument("csv_path")
    ap.add_argument("--alarm-mode", default=None,
                    choices=["threshold", "hmm2", "hmm4_early", "hmm4", "kalman", "cusum"],
                    help="override the checkpoint's calibrated alarm filter")
    ap.add_argument("--threshold", type=float, default=None,
                    help="raw risk cutoff to fire on (used by --alarm-mode threshold/kalman)")
    ap.add_argument("--persistence", type=int, default=None,
                    help="consecutive above-threshold samples required to fire")
    args = ap.parse_args()
    _demo(args.checkpoint, args.csv_path, alarm_mode=args.alarm_mode,
         threshold=args.threshold, persistence=args.persistence)
