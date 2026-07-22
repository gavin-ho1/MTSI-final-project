"""k-fold cross-validation runner + CLI for the streaming fall detector.

    python -m fall_detector.run                 # full CV, default config
    python -m fall_detector.run --smoke         # 1 fold, few epochs
    python -m fall_detector.run --backbone gru --alarm-mode threshold
"""

from __future__ import annotations

import argparse
import json
import os
from typing import List

import numpy as np
import torch
from tqdm import tqdm

from .config import Config
from .data import (Clip, fit_normalizer, load_all_clips, split_train_val,
                   stratified_folds)
from .evaluate import AlarmFilter, evaluate_clips, stream_risk, summarise
from .train import train_fold


def build_config(args) -> Config:
    cfg = Config()
    cfg.data.data_root = args.data_root
    cfg.model.backbone = args.backbone
    cfg.model.d_model = args.d_model
    cfg.model.d_state = args.d_model
    cfg.train.epochs = args.epochs
    cfg.train.alarm_loss_weight = args.alarm_loss_weight
    cfg.train.hazard_loss_weight = args.hazard_loss_weight
    cfg.alarm.mode = args.alarm_mode
    cfg.eval.n_folds = args.folds
    cfg.eval.seed = args.seed
    if args.engineered_features:
        cfg.data.use_engineered_features = True
    cfg.data.chunk_window_tokens = args.chunk_window_tokens
    cfg.data.chunk_stride_tokens = args.chunk_stride_tokens
    if args.smoke:
        cfg.train.epochs = min(cfg.train.epochs, 15)
        cfg.eval.n_folds = 2
    return cfg


def run_cv(cfg: Config, verbose: bool = True):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clips = load_all_clips(cfg.data)
    n_fall = sum(c.is_fall for c in clips)
    if verbose:
        print(f"Loaded {len(clips)} clips ({n_fall} fall, {len(clips)-n_fall} ADL) "
              f"| backbone={cfg.model.backbone} alarm={cfg.alarm.mode} "
              f"folds={cfg.eval.n_folds} seed={cfg.eval.seed}")

    folds = stratified_folds(clips, cfg.eval.n_folds, cfg.eval.seed)
    all_idx = np.arange(len(clips))
    fold_results = []
    fold_iter = tqdm(list(enumerate(folds)), desc="CV folds", unit="fold") if verbose \
        else enumerate(folds)
    for k, test_idx in fold_iter:
        train_idx = np.setdiff1d(all_idx, test_idx)
        train_clips = [clips[i] for i in train_idx]
        test_clips = [clips[i] for i in test_idx]

        norm = fit_normalizer(train_clips, cfg.data.normalize)
        inner_train, inner_val = split_train_val(train_clips, cfg.train.val_frac, cfg.eval.seed)
        model, _ = train_fold(inner_train, norm, cfg, device, verbose=False,
                              val_clips=inner_val)

        # Calibrate the alarm filter on the train fold (clip-disjoint from test).
        alarm = AlarmFilter(cfg=cfg, mode=cfg.alarm.mode,
                            persistence=cfg.alarm.persistence)
        cal_streams = [stream_risk(model, c, norm, device) for c in train_clips]
        alarm.fit(cal_streams, train_clips)

        res = evaluate_clips(model, test_clips, norm, alarm, device)
        fold_results.append(res)
        if verbose:
            tqdm.write(f"  fold {k}: det={res.det_rate:.3f} pre-impact={res.preimpact_rate:.3f} "
                      f"ADLfa={res.adl_fa_rate:.3f} lead={res.median_lead:+.2f}s "
                      f"AUC={res.roc_auc:.3f}")

    summary = summarise(fold_results)
    if verbose:
        print("\n=== Pooled 5-fold result ===")
        print(f"  ROC-AUC            {summary['roc_auc']:.3f}")
        print(f"  PR-AUC             {summary['pr_auc']:.3f}")
        print(f"  BACC               {summary['bacc']*100:.1f}%")
        print(f"  F1                 {summary['f1']:.3f}")
        print(f"  Fall detection     {summary['det_rate']*100:.1f}%")
        print(f"  Pre-impact rate    {summary['preimpact_rate']*100:.1f}%")
        print(f"  ADL false-alarm    {summary['adl_fa_rate']*100:.1f}%")
        print(f"  FA / hour          {summary['fa_per_hour']:.1f}")
        print(f"  Median lead        {summary['median_lead']:+.2f} s  (before impact)")
    return summary, fold_results


def main():
    ap = argparse.ArgumentParser(description="Streaming fall detector (SOTERIA port)")
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--backbone", default="lru",
                    choices=["lru", "gru", "lstm", "tcn", "cnn_lstm", "transformer"])
    ap.add_argument("--d-model", type=int, default=Config().model.d_model)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--alarm-mode", default="hmm4_early",
                    choices=["threshold", "hmm2", "hmm4_early", "hmm4", "kalman", "cusum"])
    ap.add_argument("--alarm-loss-weight", type=float, default=0.5)
    ap.add_argument("--hazard-loss-weight", type=float, default=0.3)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--engineered-features", action="store_true",
                    help="enable accel_mag/gyro_mag/jerk/energy channels "
                         "(off by default -- CV showed no ROC-AUC gain and "
                         "worse alarm-level metrics on this dataset, see README)")
    ap.add_argument("--chunk-window-tokens", type=int, default=0,
                    help="split long ADL clips into overlapping windows of this "
                         "many tokens instead of one tail crop (0 disables). "
                         "Consistently improved every backbone/dim tested -- see README")
    ap.add_argument("--chunk-stride-tokens", type=int, default=0,
                    help="stride between chunked windows (only used if "
                         "--chunk-window-tokens > 0)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--output", default=None, help="write summary JSON here")
    args = ap.parse_args()

    cfg = build_config(args)
    summary, _ = run_cv(cfg)
    if args.output:
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        with open(args.output, "w") as fh:
            json.dump(summary, fh, indent=2)
        print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
