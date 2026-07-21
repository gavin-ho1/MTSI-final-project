"""Causal kinematic feature engineering, shared between offline clip loading
(data.py) and live streaming inference (infer.py) so both paths compute
byte-identical channels from the same raw ax/ay/az/gx/gy/gz.

The LRU backbone's recurrence is linear (h_t = A*h_{t-1} + B*u_t, see
model.py) -- it cannot itself synthesise a magnitude, a derivative, or an
energy term from the raw axes. These four channels hand it directly:

    accel_mag     |a| = sqrt(ax^2+ay^2+az^2)      -- exactly what impact
                                                        labels are defined from
    gyro_mag      |g| = sqrt(gx^2+gy^2+gz^2)      -- rotational intensity
    accel_jerk    d|a|/dt (finite difference)     -- isolates sharp transients
    accel_energy  causal rolling RMS of |a|       -- separates a single sharp
                                                        spike (fall) from
                                                        rhythmic ones (jogging)

Every quantity here only looks at the current and earlier samples -- no
look-ahead -- so truncating a clip's front or replaying it sample-by-sample
gives the same values a live stream would produce.
"""

from __future__ import annotations

from collections import deque
from typing import Dict, List

import numpy as np

from .config import GYRO_COLUMNS

ENGINEERED_FEATURE_NAMES: List[str] = ["accel_mag", "gyro_mag", "accel_jerk", "accel_energy"]


def _causal_rolling_rms(x: np.ndarray, window: int) -> np.ndarray:
    """out[t] = RMS of x[max(0, t-window+1) : t+1] -- causal, partial window
    at the start (matches a deque(maxlen=window) filling up from empty)."""
    sq = x.astype(np.float64) ** 2
    csum = np.concatenate([[0.0], np.cumsum(sq)])
    out = np.empty_like(x, dtype=np.float64)
    for t in range(len(x)):
        lo = max(0, t - window + 1)
        out[t] = np.sqrt((csum[t + 1] - csum[lo]) / (t - lo + 1))
    return out.astype(np.float32)


def compute_engineered_offline(cols: Dict[str, np.ndarray], accel_mag: np.ndarray,
                               fs: float, energy_window_sec: float) -> np.ndarray:
    """cols: {raw CSV column name -> (T,) array} for one clip. accel_mag: the
    clip's already-computed |a| (data.py reuses this for impact detection too
    -- passed in rather than recomputed so the model's accel_mag channel is
    identical to the signal impact_idx/descent_idx are derived from).
    Returns (T, 4) float32 in ENGINEERED_FEATURE_NAMES order.
    """
    gyro = np.stack([cols[c] for c in GYRO_COLUMNS], axis=1)
    gyro_mag = np.linalg.norm(gyro, axis=1).astype(np.float32)

    jerk = np.zeros_like(accel_mag)
    jerk[1:] = (accel_mag[1:] - accel_mag[:-1]) * fs

    window = max(1, int(round(energy_window_sec * fs)))
    energy = _causal_rolling_rms(accel_mag, window)

    return np.stack([accel_mag, gyro_mag, jerk, energy], axis=1)


class EngineeredFeatureStreamer:
    """Online counterpart to compute_engineered_offline: consumes one raw
    sample at a time, carrying just enough state (previous |a|, a bounded
    rolling buffer) to produce values identical to the offline batch path."""

    def __init__(self, fs: float, energy_window_sec: float):
        self.fs = fs
        self.window = max(1, int(round(energy_window_sec * fs)))
        self.reset()

    def reset(self) -> None:
        self._prev_accel_mag: float = None
        self._energy_buf: deque = deque(maxlen=self.window)

    def step(self, ax: float, ay: float, az: float,
             gx: float, gy: float, gz: float) -> np.ndarray:
        accel_mag = float(np.sqrt(ax * ax + ay * ay + az * az))
        gyro_mag = float(np.sqrt(gx * gx + gy * gy + gz * gz))
        jerk = 0.0 if self._prev_accel_mag is None else (accel_mag - self._prev_accel_mag) * self.fs
        self._prev_accel_mag = accel_mag

        self._energy_buf.append(accel_mag)
        energy = float(np.sqrt(np.mean(np.square(self._energy_buf))))

        return np.array([accel_mag, gyro_mag, jerk, energy], dtype=np.float32)
