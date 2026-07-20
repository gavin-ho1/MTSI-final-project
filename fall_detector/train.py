"""Training: focal-BCE + GroupDRO aggregation + HazardLoss + AlarmMarginLoss,
with feature-channel dropout. Full-batch gradient over all train clips (the
dataset is small, ~150 clips), padded to a common length with a mask.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from .config import Config
from .data import Clip, Normalizer
from .model import build_model


@dataclass
class Batch:
    x: torch.Tensor          # (B, T, C) normalised features (padded)
    y: torch.Tensor          # (B, T) token labels
    hazard: torch.Tensor     # (B, T) hazard targets
    mask: torch.Tensor       # (B, T) 1 where valid
    is_fall: torch.Tensor    # (B,) bool
    descent: torch.Tensor    # (B,) pre-impact region start
    impact: torch.Tensor     # (B,) impact idx (fall) else T-1
    groups: List[str]        # activity per clip
    lengths: torch.Tensor    # (B,)


def make_batch(clips: List[Clip], norm: Normalizer, cfg: Config,
               device: torch.device) -> Batch:
    B = len(clips)
    T = max(c.n_tokens for c in clips)
    C = clips[0].features.shape[1]
    x = np.zeros((B, T, C), np.float32)
    y = np.zeros((B, T), np.float32)
    hz = np.zeros((B, T), np.float32)
    mask = np.zeros((B, T), np.float32)
    is_fall = np.zeros(B, bool)
    descent = np.zeros(B, np.int64)
    impact = np.zeros(B, np.int64)
    lengths = np.zeros(B, np.int64)
    groups: List[str] = []
    for i, c in enumerate(clips):
        n = c.n_tokens
        x[i, :n] = norm.apply(c.features)
        y[i, :n] = c.token_labels()
        hz[i, :n] = c.hazard_target(cfg.train.hazard_tau, cfg.train.hazard_k)
        mask[i, :n] = 1.0
        is_fall[i] = c.is_fall
        descent[i] = c.descent_idx if c.is_fall else 0
        impact[i] = c.impact_idx if c.is_fall else (n - 1)
        lengths[i] = n
        groups.append(c.activity)
    t = lambda a: torch.from_numpy(a).to(device)
    return Batch(t(x), t(y), t(hz), t(mask), torch.from_numpy(is_fall).to(device),
                 t(descent), t(impact), groups, t(lengths))


def _focal_bce_per_token(logits, y, gamma, use_focal):
    bce = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    if not use_focal:
        return bce
    p = torch.sigmoid(logits)
    p_t = p * y + (1 - p) * (1 - y)          # prob of the correct class
    return bce * (1 - p_t).clamp_min(1e-6).pow(gamma)


def _alarm_margin_loss(logits, batch: Batch, margin: float,
                       max_pairs: int = 4096) -> torch.Tensor:
    """Peak pre-impact fall logit should exceed peak ADL logit by `margin`."""
    fall_idx = torch.where(batch.is_fall)[0]
    adl_idx = torch.where(~batch.is_fall)[0]
    if len(fall_idx) == 0 or len(adl_idx) == 0:
        return logits.new_zeros(())

    neg_inf = torch.finfo(logits.dtype).min
    masked = logits.masked_fill(batch.mask == 0, neg_inf)

    # Fall score: max over the pre-impact "fire here" window [descent, impact].
    fall_scores = []
    for i in fall_idx:
        a, b = int(batch.descent[i]), int(batch.impact[i]) + 1
        b = max(b, a + 1)
        fall_scores.append(masked[i, a:b].max())
    fall_scores = torch.stack(fall_scores)               # (F,)
    adl_scores = masked[adl_idx].max(dim=1).values        # (A,)

    diff = fall_scores[:, None] - adl_scores[None, :]     # (F, A)
    loss = F.relu(margin - diff)
    if loss.numel() > max_pairs:                          # subsample large grids
        flat = loss.reshape(-1)
        sel = torch.randperm(flat.numel(), device=flat.device)[:max_pairs]
        return flat[sel].mean()
    return loss.mean()


@dataclass
class TrainInfo:
    best_epoch: int          # epoch (0-indexed) the returned weights came from
    best_val_loss: float     # val loss at best_epoch (nan if no val set was used)
    stopped_early: bool      # True if patience triggered before cfg.train.epochs


@torch.no_grad()
def _val_loss(model: torch.nn.Module, val_clips: List[Clip], norm: Normalizer,
             cfg: Config, device: torch.device) -> float:
    """Held-out per-token loss (main + hazard; no GroupDRO/alarm-margin terms,
    which need class balance a small val split can't guarantee)."""
    model.eval()
    batch = make_batch(val_clips, norm, cfg, device)
    logits = model(batch.x)
    m = batch.mask
    tok = _focal_bce_per_token(logits, batch.y, cfg.train.focal_gamma, cfg.train.use_focal)
    loss = (tok * m).sum() / m.sum().clamp_min(1)
    if cfg.train.hazard_loss_weight > 0:
        risk = torch.sigmoid(logits)
        hz = ((risk - batch.hazard) ** 2 * m).sum() / m.sum().clamp_min(1)
        loss = loss + cfg.train.hazard_loss_weight * hz
    model.train()
    return float(loss.item())


class GroupDRO:
    def __init__(self, groups: List[str], eta: float):
        self.names = sorted(set(groups))
        self.index = {g: i for i, g in enumerate(self.names)}
        self.q = torch.ones(len(self.names)) / len(self.names)
        self.eta = eta

    def aggregate(self, per_group_loss: torch.Tensor) -> torch.Tensor:
        # per_group_loss: (G,) mean loss per group (in name order)
        with torch.no_grad():
            self.q = self.q.to(per_group_loss.device)
            self.q = self.q * torch.exp(self.eta * per_group_loss.detach())
            self.q = self.q / self.q.sum()
        return (self.q * per_group_loss).sum()


def train_fold(train_clips: List[Clip], norm: Normalizer, cfg: Config,
               device: torch.device, verbose: bool = False,
               val_clips: Optional[List[Clip]] = None,
               ) -> Tuple[torch.nn.Module, TrainInfo]:
    torch.manual_seed(cfg.eval.seed)
    in_dim = train_clips[0].features.shape[1]
    model = build_model(in_dim, cfg.model).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.train.lr,
                           weight_decay=cfg.train.weight_decay)
    batch = make_batch(train_clips, norm, cfg, device)
    dro = GroupDRO(batch.groups, cfg.train.group_dro_eta)
    group_ids = torch.tensor([dro.index[g] for g in batch.groups], device=device)

    tc = cfg.train
    monitor = bool(val_clips) and tc.patience > 0
    best_val = float("inf")
    best_state: Optional[Dict[str, torch.Tensor]] = None
    best_epoch = -1
    epochs_since_best = 0
    stopped_early = False

    model.train()
    epoch_iter = tqdm(range(tc.epochs), desc="training", unit="epoch") if verbose \
        else range(tc.epochs)
    for ep in epoch_iter:
        opt.zero_grad()
        x = batch.x
        # Feature-channel dropout (training only): zero whole channels.
        p = cfg.model.feat_channel_drop_p
        if p > 0:
            keep = (torch.rand(x.shape[0], 1, x.shape[2], device=device) > p).float()
            x = x * keep

        logits = model(x)                                 # (B, T)
        m = batch.mask

        tok = _focal_bce_per_token(logits, batch.y, cfg.train.focal_gamma,
                                   cfg.train.use_focal)
        tok = (tok * m).sum(dim=1) / m.sum(dim=1).clamp_min(1)   # per-clip mean

        if cfg.train.use_group_dro:
            G = len(dro.names)
            per_group = torch.zeros(G, device=device)
            for g in range(G):
                sel = group_ids == g
                per_group[g] = tok[sel].mean()
            main = dro.aggregate(per_group)
        else:
            main = tok.mean()

        loss = main
        if cfg.train.hazard_loss_weight > 0:
            risk = torch.sigmoid(logits)
            hz = ((risk - batch.hazard) ** 2 * m).sum() / m.sum()
            loss = loss + cfg.train.hazard_loss_weight * hz
        if cfg.train.alarm_loss_weight > 0:
            loss = loss + cfg.train.alarm_loss_weight * _alarm_margin_loss(
                logits, batch, cfg.train.alarm_margin)

        loss.backward()
        if cfg.train.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
        opt.step()

        if monitor:
            vloss = _val_loss(model, val_clips, norm, cfg, device)
            if vloss < best_val - 1e-5:
                best_val, best_epoch, epochs_since_best = vloss, ep, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                epochs_since_best += 1
            if verbose:
                epoch_iter.set_postfix(loss=f"{loss.item():.4f}", val=f"{vloss:.4f}",
                                       best_ep=best_epoch)
            if ep >= tc.min_epochs and epochs_since_best >= tc.patience:
                stopped_early = True
                break
        elif verbose:
            epoch_iter.set_postfix(loss=f"{loss.item():.4f}")

    if monitor and best_state is not None:
        model.load_state_dict(best_state)
        tqdm.write(f"  [train_fold] best val loss {best_val:.4f} @ epoch {best_epoch} "
                  f"({'early-stopped at epoch ' + str(ep) if stopped_early else f'ran all {tc.epochs} epochs'})")
    else:
        best_epoch = tc.epochs - 1

    model.eval()
    info = TrainInfo(best_epoch=best_epoch, best_val_loss=best_val if monitor else float("nan"),
                     stopped_early=stopped_early)
    return model, info
