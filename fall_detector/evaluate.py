"""Streaming risk + alarm filters + alarm-level metrics.

The model emits a causal per-token risk stream r_1..r_T. An alarm filter turns
that stream into a single decision: did it fire, and at which token. Because the
clinical goal is to fire BEFORE impact, the key metrics are the pre-impact
detection rate and the median lead time before impact.

Alarm modes (see AlarmConfig in config.py for the full rationale):
    threshold   persistence-gated raw risk >= threshold
    hmm2        2-state HMM (not-falling / falling)
    hmm4_early  4-state HMM, fires on preonset+impact (most sensitive)
    hmm4        4-state HMM, fires on impact state only (conservative)
    kalman      scalar Kalman filter smooths the risk stream before thresholding
    cusum       cumulative-sum changepoint detector (needs sustained rise)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .config import Config
from .data import Clip, Normalizer

# torch is imported lazily, inside stream_risk, not at module level: this file
# is also imported by classical.py (RandomForest/XGBoost), and importing torch
# into the same process as xgboost crashes (SIGSEGV) on this machine -- a
# known class of OpenMP-runtime conflict between the two libraries. Nothing
# else in this module needs torch, so keeping the import local means a
# classical-only process never loads it at all.


# ----------------------------------------------------------------------------
# Risk streaming
# ----------------------------------------------------------------------------

def stream_risk(model: "torch.nn.Module", clip: Clip, norm: Normalizer,
                device: "torch.device") -> np.ndarray:
    import torch
    with torch.no_grad():
        x = norm.apply(clip.features)[None]              # (1, T, C)
        xt = torch.from_numpy(x).to(device)
        risk = torch.sigmoid(model(xt))[0].cpu().numpy()  # (T,)
    return risk


# ----------------------------------------------------------------------------
# Alarm filters
# ----------------------------------------------------------------------------

def _hmm_transition_4(stay: List[float], skip: bool) -> np.ndarray:
    """4-state transition matrix. State 3 (impact) is absorbing."""
    a0, a1, a2 = stay
    if skip:
        T = np.array([
            [a0, (1 - a0) / 3, (1 - a0) / 3, (1 - a0) / 3],
            [0.,  a1,          (1 - a1) / 2, (1 - a1) / 2],
            [0.,  0.,           a2,          1 - a2],
            [0.,  0.,           0.,          1.],
        ])
    else:  # strict left-to-right
        T = np.array([
            [a0, 1 - a0, 0.,     0.],
            [0., a1,     1 - a1, 0.],
            [0., 0.,     a2,     1 - a2],
            [0., 0.,     0.,     1.],
        ])
    return T


def _hmm_transition_2(a0: float) -> np.ndarray:
    """2-state transition matrix: not-falling <-> falling (absorbing)."""
    return np.array([
        [a0, 1 - a0],
        [0., 1.],
    ])


@dataclass
class AlarmFilter:
    cfg: Config
    mode: str
    # threshold / kalman modes:
    threshold: float = 0.5
    persistence: int = 2
    # HMM modes (hmm2 / hmm4_early / hmm4):
    mu: Optional[np.ndarray] = None      # (n_states,)
    sigma: Optional[np.ndarray] = None   # (n_states,)
    trans: Optional[np.ndarray] = None   # (n_states, n_states)
    h: float = 0.5                       # posterior threshold (HMM) / CUSUM threshold
    # Kalman mode:
    kalman_q: float = 0.0                # process noise variance
    kalman_r: float = 0.0                # observation noise variance
    # CUSUM mode:
    cusum_mu0: float = 0.0               # baseline (ADL) mean risk
    cusum_sigma0: float = 0.0            # baseline (ADL) std risk
    cusum_k: float = 0.0                 # slack (allowance) above baseline

    # --- calibration -------------------------------------------------------
    def fit(self, streams: List[np.ndarray], clips: List[Clip]) -> None:
        if self.mode == "threshold":
            self._fit_threshold(streams, clips)
        elif self.mode == "hmm2":
            self._fit_hmm(streams, clips, n_states=2)
        elif self.mode in ("hmm4_early", "hmm4"):
            self._fit_hmm(streams, clips, n_states=4)
        elif self.mode == "kalman":
            self._fit_kalman(streams, clips)
        elif self.mode == "cusum":
            self._fit_cusum(streams, clips)
        else:
            raise ValueError(f"unknown alarm mode: {self.mode}")

    def _fit_threshold(self, streams, clips):
        best_f1, best_thr = -1.0, 0.5
        for thr in np.linspace(0.05, 0.95, 91):
            det, fa = self._eval_rate(streams, clips, thr=thr)
            f1 = _f1(det, 1 - fa)
            if f1 > best_f1:
                best_f1, best_thr = f1, thr
        self.threshold = float(best_thr)
        self.persistence = self.cfg.alarm.persistence

    def _fit_hmm(self, streams, clips, n_states: int):
        # Supervised hard-window emission fit (robust at small n).
        buckets: List[List[float]] = [[] for _ in range(n_states)]
        for r, c in zip(streams, clips):
            if not c.is_fall:
                buckets[0].extend(r.tolist())            # ADL -> baseline / not-falling
                continue
            if n_states == 2:
                d = c.descent_idx
                buckets[0].extend(r[:d].tolist())               # not-falling
                buckets[1].extend(r[d:].tolist())                # falling (descent -> end)
            else:
                d, imp = c.descent_idx, c.impact_idx
                buckets[0].extend(r[:max(0, d - 1)].tolist())        # baseline
                if d > 0:
                    buckets[1].extend(r[max(0, d - 1):d].tolist())   # prodrome
                buckets[2].extend(r[d:imp + 1].tolist())             # preonset (pre-impact)
                buckets[3].extend(r[imp:].tolist())                  # impact

        mu, sigma = np.zeros(n_states), np.ones(n_states)
        for s in range(n_states):
            if buckets[s]:
                mu[s] = float(np.mean(buckets[s]))
                sigma[s] = float(np.std(buckets[s]))
        sigma = np.clip(sigma, 0.05, None)  # avoid degenerate emissions
        self.mu, self.sigma = mu, sigma
        if n_states == 2:
            self.trans = _hmm_transition_2(self.cfg.alarm.hmm_stay[0])
        else:
            self.trans = _hmm_transition_4(self.cfg.alarm.hmm_stay, self.cfg.alarm.hmm_skip)

        # Calibrate firing threshold h on the same calibration set.
        best_f1, best_h = -1.0, 0.5
        for h in np.linspace(0.1, 0.95, 86):
            det, fa = self._eval_rate(streams, clips, h=h)
            f1 = _f1(det, 1 - fa)
            if f1 > best_f1:
                best_f1, best_h = f1, h
        self.h = float(best_h)

    def _fit_kalman(self, streams, clips):
        adl_risk = np.concatenate([r for r, c in zip(streams, clips) if not c.is_fall])
        r_var = float(np.var(adl_risk)) if len(adl_risk) else 0.01
        r_var = max(r_var, 1e-4)
        q_var = max(self.cfg.alarm.kalman_q_over_r * r_var, 1e-6)
        self.kalman_q, self.kalman_r = q_var, r_var

        best_f1, best_thr = -1.0, 0.5
        for thr in np.linspace(0.05, 0.95, 91):
            det, fa = self._eval_rate(streams, clips, thr=thr)
            f1 = _f1(det, 1 - fa)
            if f1 > best_f1:
                best_f1, best_thr = f1, thr
        self.threshold = float(best_thr)
        self.persistence = self.cfg.alarm.persistence

    def _fit_cusum(self, streams, clips):
        adl_risk = np.concatenate([r for r, c in zip(streams, clips) if not c.is_fall])
        mu0 = float(np.mean(adl_risk)) if len(adl_risk) else 0.1
        sigma0 = max(float(np.std(adl_risk)) if len(adl_risk) else 0.05, 1e-3)
        k = self.cfg.alarm.cusum_k_std * sigma0
        self.cusum_mu0, self.cusum_sigma0, self.cusum_k = mu0, sigma0, k

        max_s = max((self._cusum_series(r).max() for r in streams), default=0.05)
        best_f1, best_h = -1.0, 0.5
        for h in np.linspace(0.02, max(max_s, 0.05) * 1.05, 150):
            det, fa = self._eval_rate(streams, clips, h=h)
            f1 = _f1(det, 1 - fa)
            if f1 > best_f1:
                best_f1, best_h = f1, h
        self.h = float(best_h)

    def _cusum_series(self, risk: np.ndarray) -> np.ndarray:
        s = 0.0
        out = np.empty(len(risk))
        for t, v in enumerate(risk):
            s = max(0.0, s + (v - self.cusum_mu0 - self.cusum_k))
            out[t] = s
        return out

    # --- decision ----------------------------------------------------------
    def decide(self, risk: np.ndarray, thr: Optional[float] = None,
               h: Optional[float] = None) -> Tuple[bool, Optional[int]]:
        if self.mode == "threshold":
            thr = self.threshold if thr is None else thr
            run = 0
            for t, r in enumerate(risk):
                run = run + 1 if r >= thr else 0
                if run >= self.persistence:
                    return True, t
            return False, None

        if self.mode == "kalman":
            thr = self.threshold if thr is None else thr
            run = 0
            x, P = float(risk[0]), 1.0
            if x >= thr:
                run = 1
                if run >= self.persistence:
                    return True, 0
            for t in range(1, len(risk)):
                P_pred = P + self.kalman_q
                denom = P_pred + self.kalman_r
                K = P_pred / denom if denom > 0 else 0.0
                x = x + K * (risk[t] - x)
                P = (1 - K) * P_pred
                run = run + 1 if x >= thr else 0
                if run >= self.persistence:
                    return True, t
            return False, None

        if self.mode == "cusum":
            hh = self.h if h is None else h
            s = 0.0
            for t, r in enumerate(risk):
                s = max(0.0, s + (r - self.cusum_mu0 - self.cusum_k))
                if s > hh:
                    return True, t
            return False, None

        # HMM family: hmm2 / hmm4_early / hmm4
        h = self.h if h is None else h
        post = self._forward(risk)                        # (T, n_states)
        if self.mode == "hmm2":
            fire = post[:, 1]
        elif self.mode == "hmm4_early":
            fire = post[:, 2] + post[:, 3]
        else:  # hmm4: impact state only
            fire = post[:, 3]
        idx = np.where(fire > h)[0]
        return (True, int(idx[0])) if len(idx) else (False, None)

    def _forward(self, risk: np.ndarray) -> np.ndarray:
        T = self.trans
        mu, sig = self.mu, self.sigma
        n = len(mu)
        alpha = np.zeros(n)
        alpha[0] = 1.0
        out = np.zeros((len(risk), n))
        for t, r in enumerate(risk):
            emis = np.exp(-0.5 * ((r - mu) / sig) ** 2) / sig
            alpha = (alpha @ T) * emis
            s = alpha.sum()
            if s > 0:
                alpha = alpha / s
            else:
                alpha = np.zeros(n)
                alpha[0] = 1.0
            out[t] = alpha
        return out

    def _eval_rate(self, streams, clips, thr=None, h=None):
        """Detection & false-alarm rate over a clip set (for calibration)."""
        det = fa = nf = nn_ = 0
        for r, c in zip(streams, clips):
            fired, _ = self.decide(r, thr=thr, h=h)
            if c.is_fall:
                nf += 1
                det += int(fired)
            else:
                nn_ += 1
                fa += int(fired)
        return (det / max(nf, 1), fa / max(nn_, 1))


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------

def _f1(det: float, spec: float) -> float:
    return 0.0 if det + spec == 0 else 2 * det * spec / (det + spec)


@dataclass
class FoldResult:
    det_rate: float = 0.0            # fired anywhere in fall clip
    preimpact_rate: float = 0.0      # fired at or before impact
    adl_fa_rate: float = 0.0         # fired in ADL clip
    fa_per_hour: float = 0.0
    median_lead: float = 0.0         # seconds before impact (positive = good)
    roc_auc: float = 0.0
    pr_auc: float = 0.0
    bacc: float = 0.0
    f1: float = 0.0
    n_fall: int = 0
    n_adl: int = 0
    leads: List[float] = field(default_factory=list)
    peak_scores: List[float] = field(default_factory=list)
    peak_labels: List[int] = field(default_factory=list)


def evaluate_clips(model, clips: List[Clip], norm, alarm: AlarmFilter,
                   device) -> FoldResult:
    from sklearn.metrics import roc_auc_score, average_precision_score

    res = FoldResult()
    n_det = n_pre = n_fa = 0
    leads = []
    adl_hours = 0.0
    for c in clips:
        r = stream_risk(model, c, norm, device)
        res.peak_scores.append(float(r.max()))
        res.peak_labels.append(1 if c.is_fall else 0)
        fired, idx = alarm.decide(r)
        if c.is_fall:
            res.n_fall += 1
            if fired:
                n_det += 1
                lead = float(c.times[c.impact_idx] - c.times[idx])
                leads.append(lead)
                if idx <= c.impact_idx:
                    n_pre += 1
        else:
            res.n_adl += 1
            dur = float(c.times[-1] - c.times[0])
            adl_hours += dur / 3600.0
            if fired:
                n_fa += 1

    res.det_rate = n_det / max(res.n_fall, 1)
    res.preimpact_rate = n_pre / max(res.n_fall, 1)
    res.adl_fa_rate = n_fa / max(res.n_adl, 1)
    res.fa_per_hour = n_fa / adl_hours if adl_hours > 0 else 0.0
    res.median_lead = float(np.median(leads)) if leads else 0.0
    res.leads = leads
    res.bacc = 0.5 * (res.det_rate + (1 - res.adl_fa_rate))
    res.f1 = _f1(res.det_rate, 1 - res.adl_fa_rate)
    if len(set(res.peak_labels)) == 2:
        res.roc_auc = float(roc_auc_score(res.peak_labels, res.peak_scores))
        res.pr_auc = float(average_precision_score(res.peak_labels, res.peak_scores))
    return res


def summarise(fold_results: List[FoldResult]) -> Dict[str, float]:
    """Pool across folds: rates re-computed on pooled counts; AUC on pooled scores."""
    from sklearn.metrics import roc_auc_score, average_precision_score

    scores = [s for f in fold_results for s in f.peak_scores]
    labels = [l for f in fold_results for l in f.peak_labels]
    leads = [x for f in fold_results for x in f.leads]
    n_fall = sum(f.n_fall for f in fold_results)
    n_adl = sum(f.n_adl for f in fold_results)
    det = sum(f.det_rate * f.n_fall for f in fold_results) / max(n_fall, 1)
    pre = sum(f.preimpact_rate * f.n_fall for f in fold_results) / max(n_fall, 1)
    fa = sum(f.adl_fa_rate * f.n_adl for f in fold_results) / max(n_adl, 1)
    out = {
        "roc_auc": float(roc_auc_score(labels, scores)) if len(set(labels)) == 2 else 0.0,
        "pr_auc": float(average_precision_score(labels, scores)) if len(set(labels)) == 2 else 0.0,
        "det_rate": det,
        "preimpact_rate": pre,
        "adl_fa_rate": fa,
        "bacc": 0.5 * (det + (1 - fa)),
        "f1": _f1(det, 1 - fa),
        "median_lead": float(np.median(leads)) if leads else 0.0,
        "fa_per_hour": float(np.mean([f.fa_per_hour for f in fold_results])),
        "n_fall": n_fall,
        "n_adl": n_adl,
    }
    return out
