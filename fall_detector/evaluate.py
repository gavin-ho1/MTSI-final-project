"""Streaming risk + alarm filters + alarm-level metrics.

The model emits a causal per-token risk stream r_1..r_T. An alarm filter turns
that stream into a single decision: did it fire, and at which token. Because the
clinical goal is to fire BEFORE impact, the key metrics are the pre-impact
detection rate and the median lead time before impact.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from .config import Config
from .data import Clip, Normalizer


# ----------------------------------------------------------------------------
# Risk streaming
# ----------------------------------------------------------------------------

@torch.no_grad()
def stream_risk(model: torch.nn.Module, clip: Clip, norm: Normalizer,
                device: torch.device) -> np.ndarray:
    x = norm.apply(clip.features)[None]                  # (1, T, C)
    xt = torch.from_numpy(x).to(device)
    risk = torch.sigmoid(model(xt))[0].cpu().numpy()     # (T,)
    return risk


# ----------------------------------------------------------------------------
# Alarm filters
# ----------------------------------------------------------------------------

def _hmm_transition(stay: List[float], skip: bool) -> np.ndarray:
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


@dataclass
class AlarmFilter:
    cfg: Config
    mode: str
    # threshold mode:
    threshold: float = 0.5
    persistence: int = 2
    # HMM modes:
    mu: Optional[np.ndarray] = None      # (4,)
    sigma: Optional[np.ndarray] = None   # (4,)
    trans: Optional[np.ndarray] = None   # (4,4)
    h: float = 0.5

    # --- calibration -------------------------------------------------------
    def fit(self, streams: List[np.ndarray], clips: List[Clip]) -> None:
        if self.mode == "threshold":
            self._fit_threshold(streams, clips)
        else:
            self._fit_hmm(streams, clips)

    def _fit_threshold(self, streams, clips):
        best_f1, best_thr = -1.0, 0.5
        for thr in np.linspace(0.05, 0.95, 91):
            det, fa = self._eval_rate(streams, clips, thr=thr)
            f1 = _f1(det, 1 - fa)
            if f1 > best_f1:
                best_f1, best_thr = f1, thr
        self.threshold = float(best_thr)
        self.persistence = self.cfg.alarm.persistence

    def _fit_hmm(self, streams, clips):
        # Supervised hard-window emission fit (robust at small n).
        buckets: List[List[float]] = [[], [], [], []]
        for r, c in zip(streams, clips):
            if not c.is_fall:
                buckets[0].extend(r.tolist())            # ADL -> baseline
                continue
            d, imp = c.descent_idx, c.impact_idx
            buckets[0].extend(r[:max(0, d - 1)].tolist())      # baseline
            if d > 0:
                buckets[1].extend(r[max(0, d - 1):d].tolist())  # prodrome
            buckets[2].extend(r[d:imp + 1].tolist())            # preonset (pre-impact)
            buckets[3].extend(r[imp:].tolist())                 # impact
        mu, sigma = np.zeros(4), np.ones(4)
        for s in range(4):
            if buckets[s]:
                mu[s] = float(np.mean(buckets[s]))
                sigma[s] = float(np.std(buckets[s]))
        # Ensure monotone-ish, non-degenerate emissions.
        sigma = np.clip(sigma, 0.05, None)
        self.mu, self.sigma = mu, sigma
        self.trans = _hmm_transition(self.cfg.alarm.hmm_stay, self.cfg.alarm.hmm_skip)
        # Calibrate firing threshold h on the same calibration set.
        best_f1, best_h = -1.0, 0.5
        for h in np.linspace(0.1, 0.95, 86):
            det, fa = self._eval_rate(streams, clips, h=h)
            f1 = _f1(det, 1 - fa)
            if f1 > best_f1:
                best_f1, best_h = f1, h
        self.h = float(best_h)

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
        # HMM forward filter
        h = self.h if h is None else h
        post = self._forward(risk)                        # (T, 4)
        if self.mode == "hmm4_early":
            fire = post[:, 2] + post[:, 3]
        else:  # hmm4: impact state only
            fire = post[:, 3]
        idx = np.where(fire > h)[0]
        return (True, int(idx[0])) if len(idx) else (False, None)

    def _forward(self, risk: np.ndarray) -> np.ndarray:
        T = self.trans
        mu, sig = self.mu, self.sigma
        alpha = np.array([1.0, 0.0, 0.0, 0.0])
        out = np.zeros((len(risk), 4))
        for t, r in enumerate(risk):
            emis = np.exp(-0.5 * ((r - mu) / sig) ** 2) / sig
            alpha = (alpha @ T) * emis
            s = alpha.sum()
            alpha = alpha / s if s > 0 else np.array([1.0, 0, 0, 0])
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
