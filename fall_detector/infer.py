"""Real-time streaming fall inference from a checkpoint made by train_final.py.

Deployment model: feed the detector one IMU sample at a time (as they arrive off
the serial port). It maintains a rolling window of recent samples for the causal
backbone and an incremental alarm state, and returns a risk + fire decision each
step in O(window) time — fast enough for the ~10 Hz Pi loop.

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

from .config import ModelConfig
from .model import build_model


class RealTimeFallDetector:
    def __init__(self, checkpoint_path: str, device: str = "cpu"):
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        self.device = torch.device(device)

        mcfg = ModelConfig(**ckpt["model_config"])
        self.model = build_model(ckpt["in_dim"], mcfg).to(self.device)
        self.model.load_state_dict(ckpt["model_state"])
        self.model.eval()

        self.feature_columns = ckpt["feature_columns"]
        self.mean = np.asarray(ckpt["normalizer"]["mean"], dtype=np.float32)
        self.std = np.asarray(ckpt["normalizer"]["std"], dtype=np.float32)
        # Rolling window length: fall back to a sane default if the cap was off.
        self.window = int(ckpt.get("window_tokens") or 150) or 150

        a = ckpt["alarm"]
        self.alarm_mode = a["mode"]
        self.threshold = float(a["threshold"])
        self.persistence = int(a["persistence"])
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

        self.reset()

    def reset(self) -> None:
        """Clear buffers/alarm state. Call after a fired event before reuse."""
        self._buf: deque = deque(maxlen=self.window)
        self._run = 0                                  # threshold/kalman persistence counter
        self._cusum_s = 0.0                             # CUSUM accumulator
        self._kalman_x: Optional[float] = None          # Kalman filtered estimate
        self._kalman_p = 1.0                            # Kalman estimate variance
        if self.mu is not None:
            n = len(self.mu)
            self._alpha = np.zeros(n)
            self._alpha[0] = 1.0                        # HMM forward state
        self.fired = False                              # latched once an alarm fires

    # ------------------------------------------------------------------
    @torch.no_grad()
    def _risk_step(self, x_norm: np.ndarray) -> float:
        self._buf.append(x_norm)
        arr = np.stack(self._buf, axis=0)[None]        # (1, L, C)
        xt = torch.from_numpy(arr).to(self.device)
        risk = torch.sigmoid(self.model(xt))[0, -1]    # latest token only
        return float(risk)

    def _alarm_step(self, risk: float) -> bool:
        if self.alarm_mode == "threshold":
            self._run = self._run + 1 if risk >= self.threshold else 0
            return self._run >= self.persistence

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
        """Process one IMU sample. Returns risk, whether it fired this step, and
        whether an alarm has fired since the last reset (latched)."""
        x = np.array([float(sample[c]) for c in self.feature_columns], np.float32)
        x_norm = (x - self.mean) / self.std
        risk = self._risk_step(x_norm)
        fired_now = self._alarm_step(risk)
        if fired_now:
            self.fired = True
        return {"risk": risk, "fired_now": fired_now, "fired": self.fired}


# ----------------------------------------------------------------------------
# CLI demo: replay a recorded CSV and report the first alarm vs the impact.
# ----------------------------------------------------------------------------

def _demo(checkpoint: str, csv_path: str) -> None:
    import csv as _csv

    from .config import ACCEL_COLUMNS

    det = RealTimeFallDetector(checkpoint)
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
    import sys

    if len(sys.argv) != 3:
        print("usage: python -m fall_detector.infer <checkpoint.pt> <clip.csv>")
        sys.exit(1)
    _demo(sys.argv[1], sys.argv[2])
