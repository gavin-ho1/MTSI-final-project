"""Train ONE model on the full dataset and save a deployable checkpoint.

Unlike run.py (which does cross-validation — 5 throwaway models to *estimate*
performance), this trains a single model on every clip and writes a self-contained
`.pt` bundle that infer.py can load for real-time inference on the Pi.

The checkpoint bundles the three things inference needs:
  1. model weights + architecture config
  2. the per-channel z-score normaliser (mean/std) fit on all clips
  3. the calibrated alarm filter (threshold/HMM/kalman/cusum parameters)

    python -m fall_detector.train_final                     # -> fall_detector/fall_model.pt
    python -m fall_detector.train_final --out my_model.pt --epochs 150
    python -m fall_detector.train_final --alarm-mode hmm2   # try a different alarm filter

See train_all_alarms.py to train once and produce one checkpoint per alarm mode
for side-by-side A/B testing.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from typing import List, Tuple

import numpy as np
import torch

from .config import Config, ModelConfig
from .data import Clip, Normalizer, fit_normalizer, load_all_clips, split_train_val
from .evaluate import AlarmFilter, evaluate_clips, stream_risk
from .model import build_model
from .train import train_fold


def train_backbone_and_streams(
    cfg: Config, verbose: bool = True
) -> Tuple[torch.nn.Module, Normalizer, List[Clip], List[np.ndarray], torch.device]:
    """Train the backbone once on ALL clips and stream every clip's risk curve.

    Returns (model, normalizer, clips, risk_streams, device). The streams are
    reused to calibrate as many alarm filters as you like without retraining.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clips = load_all_clips(cfg.data)
    n_fall = sum(c.is_fall for c in clips)
    if verbose:
        print(f"Training final model on ALL {len(clips)} clips "
              f"({n_fall} fall, {len(clips) - n_fall} ADL) "
              f"| backbone={cfg.model.backbone}")

    norm = fit_normalizer(clips, cfg.data.normalize)

    # Deploy uses every clip (no held-out set of its own), so we can't early-stop
    # against the real model directly. Instead: (1) probe with an internal
    # train/val split to find a non-overfit epoch count, (2) retrain fresh on
    # ALL clips for exactly that many epochs, no early stopping (no legitimate
    # val set left to monitor at that point).
    if cfg.train.patience > 0 and cfg.train.val_frac > 0:
        probe_train, probe_val = split_train_val(clips, cfg.train.val_frac, cfg.eval.seed)
        if verbose:
            print(f"Probe pass: {len(probe_train)} train / {len(probe_val)} val clips "
                  f"(val_frac={cfg.train.val_frac}) to pick a non-overfit epoch count...")
        _, info = train_fold(probe_train, norm, cfg, device, verbose=verbose,
                             val_clips=probe_val)
        cfg.train.epochs = info.best_epoch + 1
        cfg.train.patience = 0
        if verbose:
            print(f"Retraining on ALL {len(clips)} clips for {cfg.train.epochs} epochs "
                  f"(epoch count picked by the probe pass above, patience disabled)")

    model, _ = train_fold(clips, norm, cfg, device, verbose=verbose)
    streams = [stream_risk(model, c, norm, device) for c in clips]
    return model, norm, clips, streams, device


def load_backbone_and_streams(
    checkpoint_path: str, cfg: Config, verbose: bool = True
) -> Tuple[torch.nn.Module, Normalizer, List[Clip], List[np.ndarray], torch.device]:
    """Load an ALREADY-TRAINED checkpoint (e.g. from an older version of this
    code) instead of retraining, and stream every clip's risk curve from it.

    Use this to try new alarm modes (kalman/cusum/hmm2/...) on a model you
    already trained -- no backprop needed, just a forward pass per clip. Only
    needs the checkpoint's base fields (model_state/model_config/in_dim/
    feature_columns/normalizer/window_tokens/default_fs); any "alarm" section
    already in the file is ignored and will be replaced by whatever you fit.

    Mutates cfg.model/cfg.data in place to match what's actually in the
    checkpoint, so a later package_checkpoint() call records consistent
    metadata alongside the reused weights.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

    cfg.model = ModelConfig(**ckpt["model_config"])
    cfg.data.feature_columns = list(ckpt["feature_columns"])
    if ckpt.get("window_tokens"):
        cfg.data.max_tokens = ckpt["window_tokens"]
    if ckpt.get("default_fs"):
        cfg.data.default_fs = ckpt["default_fs"]
    # Checkpoints from before engineered_features existed don't have the key --
    # they were trained on raw channels only, so default to False, not the
    # DataConfig default (True), or clip loading would add 4 extra columns
    # the reused model's in_proj/normalizer were never trained on.
    cfg.data.use_engineered_features = bool(ckpt.get("engineered_features", False))
    if ckpt.get("energy_window_sec"):
        cfg.data.energy_window_sec = ckpt["energy_window_sec"]

    model = build_model(ckpt["in_dim"], cfg.model).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    norm = Normalizer(mean=np.asarray(ckpt["normalizer"]["mean"], dtype=np.float32),
                      std=np.asarray(ckpt["normalizer"]["std"], dtype=np.float32))

    clips = load_all_clips(cfg.data)
    if verbose:
        print(f"Loaded existing model from {checkpoint_path} ({len(clips)} clips) "
              f"-- refitting alarm filter only, no retraining")
    streams = [stream_risk(model, c, norm, device) for c in clips]
    return model, norm, clips, streams, device


def package_checkpoint(model: torch.nn.Module, norm: Normalizer, clips: List[Clip],
                       cfg: Config, alarm: AlarmFilter) -> dict:
    """Bundle model + normalizer + a fitted AlarmFilter into a deployable dict."""
    return {
        "format_version": 2,
        "model_state": model.state_dict(),
        "model_config": asdict(cfg.model),
        "in_dim": clips[0].features.shape[1],
        "feature_columns": list(cfg.data.feature_columns),
        "normalizer": {"mean": norm.mean, "std": norm.std},
        "window_tokens": cfg.data.max_tokens,
        "default_fs": cfg.data.default_fs,
        # engineered_features/energy_window_sec: absent (or False) on
        # checkpoints made before this was added -- infer.py treats that as
        # "raw channels only", matching how that checkpoint was trained.
        "engineered_features": bool(cfg.data.use_engineered_features),
        "energy_window_sec": cfg.data.energy_window_sec,
        "alarm": {
            "mode": alarm.mode,
            "threshold": alarm.threshold,
            "persistence": alarm.persistence,
            "mu": alarm.mu,
            "sigma": alarm.sigma,
            "trans": alarm.trans,
            "h": alarm.h,
            "kalman_q": alarm.kalman_q,
            "kalman_r": alarm.kalman_r,
            "cusum_mu0": alarm.cusum_mu0,
            "cusum_k": alarm.cusum_k,
        },
    }


def build_checkpoint(cfg: Config, verbose: bool = True) -> dict:
    model, norm, clips, streams, device = train_backbone_and_streams(cfg, verbose)

    # Calibrate the alarm filter on the full set (this IS the deployment filter).
    alarm = AlarmFilter(cfg=cfg, mode=cfg.alarm.mode, persistence=cfg.alarm.persistence)
    alarm.fit(streams, clips)

    # Sanity check on the training set (NOT held-out — optimistic by design).
    if verbose:
        res = evaluate_clips(model, clips, norm, alarm, device)
        print(f"[train-set sanity, not held-out] mode={alarm.mode} det={res.det_rate:.3f} "
              f"pre-impact={res.preimpact_rate:.3f} ADLfa={res.adl_fa_rate:.3f} "
              f"lead={res.median_lead:+.2f}s AUC={res.roc_auc:.3f}")

    return package_checkpoint(model, norm, clips, cfg, alarm)


def main():
    ap = argparse.ArgumentParser(description="Train final fall model on all data")
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--out", default="fall_detector/fall_model.pt")
    ap.add_argument("--backbone", default="lru",
                    choices=["lru", "gru", "lstm", "tcn", "cnn_lstm", "transformer"])
    ap.add_argument("--d-model", type=int, default=Config().model.d_model)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--alarm-mode", default="hmm4_early",
                    choices=["threshold", "hmm2", "hmm4_early", "hmm4", "kalman", "cusum"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--engineered-features", action="store_true",
                    help="enable accel_mag/gyro_mag/jerk/energy channels "
                         "(off by default -- see README)")
    ap.add_argument("--chunk-window-tokens", type=int, default=0,
                    help="split long ADL clips into overlapping windows of this "
                         "many tokens instead of one tail crop (0 disables)")
    ap.add_argument("--chunk-stride-tokens", type=int, default=0,
                    help="stride between chunked windows (only used if "
                         "--chunk-window-tokens > 0)")
    args = ap.parse_args()

    cfg = Config()
    cfg.data.data_root = args.data_root
    cfg.model.backbone = args.backbone
    cfg.model.d_model = args.d_model
    cfg.model.d_state = args.d_model
    cfg.train.epochs = args.epochs
    cfg.alarm.mode = args.alarm_mode
    cfg.eval.seed = args.seed
    if args.engineered_features:
        cfg.data.use_engineered_features = True
    cfg.data.chunk_window_tokens = args.chunk_window_tokens
    cfg.data.chunk_stride_tokens = args.chunk_stride_tokens

    ckpt = build_checkpoint(cfg)
    torch.save(ckpt, args.out)
    print(f"\nSaved deployable checkpoint -> {args.out}")
    print("Load it for real-time inference with fall_detector.infer.RealTimeFallDetector")


if __name__ == "__main__":
    main()
