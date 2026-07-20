"""Train ONE model on the full dataset and save a deployable checkpoint.

Unlike run.py (which does cross-validation — 5 throwaway models to *estimate*
performance), this trains a single model on every clip and writes a self-contained
`.pt` bundle that infer.py can load for real-time inference on the Pi.

The checkpoint bundles the three things inference needs:
  1. model weights + architecture config
  2. the per-channel z-score normaliser (mean/std) fit on all clips
  3. the calibrated alarm filter (threshold+persistence, or HMM emissions + h)

    python -m fall_detector.train_final                     # -> fall_detector/fall_model.pt
    python -m fall_detector.train_final --out my_model.pt --epochs 150
"""

from __future__ import annotations

import argparse
from dataclasses import asdict

import numpy as np
import torch

from .config import Config
from .data import fit_normalizer, load_all_clips
from .evaluate import AlarmFilter, evaluate_clips, stream_risk
from .train import train_fold


def build_checkpoint(cfg: Config, verbose: bool = True) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clips = load_all_clips(cfg.data)
    n_fall = sum(c.is_fall for c in clips)
    if verbose:
        print(f"Training final model on ALL {len(clips)} clips "
              f"({n_fall} fall, {len(clips) - n_fall} ADL) "
              f"| backbone={cfg.model.backbone} alarm={cfg.alarm.mode}")

    norm = fit_normalizer(clips, cfg.data.normalize)
    model = train_fold(clips, norm, cfg, device, verbose=verbose)

    # Calibrate the alarm filter on the full set (this IS the deployment filter).
    alarm = AlarmFilter(cfg=cfg, mode=cfg.alarm.mode,
                        persistence=cfg.alarm.persistence)
    streams = [stream_risk(model, c, norm, device) for c in clips]
    alarm.fit(streams, clips)

    # Sanity check on the training set (NOT held-out — optimistic by design).
    if verbose:
        res = evaluate_clips(model, clips, norm, alarm, device)
        print(f"[train-set sanity, not held-out] det={res.det_rate:.3f} "
              f"pre-impact={res.preimpact_rate:.3f} ADLfa={res.adl_fa_rate:.3f} "
              f"lead={res.median_lead:+.2f}s AUC={res.roc_auc:.3f}")

    ckpt = {
        "format_version": 1,
        "model_state": model.state_dict(),
        "model_config": asdict(cfg.model),
        "in_dim": clips[0].features.shape[1],
        "feature_columns": list(cfg.data.feature_columns),
        "normalizer": {"mean": norm.mean, "std": norm.std},
        "window_tokens": cfg.data.max_tokens,
        "default_fs": cfg.data.default_fs,
        "alarm": {
            "mode": alarm.mode,
            "threshold": alarm.threshold,
            "persistence": alarm.persistence,
            "mu": alarm.mu,
            "sigma": alarm.sigma,
            "trans": alarm.trans,
            "h": alarm.h,
        },
    }
    return ckpt


def main():
    ap = argparse.ArgumentParser(description="Train final fall model on all data")
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--out", default="fall_detector/fall_model.pt")
    ap.add_argument("--backbone", default="lru",
                    choices=["lru", "gru", "lstm", "tcn", "transformer"])
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--alarm-mode", default="hmm4_early",
                    choices=["threshold", "hmm4_early", "hmm4"])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = Config()
    cfg.data.data_root = args.data_root
    cfg.model.backbone = args.backbone
    cfg.train.epochs = args.epochs
    cfg.alarm.mode = args.alarm_mode
    cfg.eval.seed = args.seed

    ckpt = build_checkpoint(cfg)
    torch.save(ckpt, args.out)
    print(f"\nSaved deployable checkpoint -> {args.out}")
    print("Load it for real-time inference with fall_detector.infer.RealTimeFallDetector")


if __name__ == "__main__":
    main()
