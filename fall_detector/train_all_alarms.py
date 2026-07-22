"""Train the backbone ONCE, then fit every alarm filter mode on the same risk
streams and save one checkpoint per mode. This lets you A/B test alarm filters
(the likely source of false alarms) without retraining the network 6 times --
all checkpoints share identical weights, only the alarm decision logic differs.

    python -m fall_detector.train_all_alarms
        -> fall_detector/checkpoints/{threshold,hmm2,hmm4_early,hmm4,kalman,cusum}.pt

Already have a trained model (even from an older version of this code)? Reuse
its weights instead of retraining -- only the alarm filter gets refit, which is
just a forward pass per clip (seconds, no backprop):

    python -m fall_detector.train_all_alarms --from-checkpoint fall_detector/fall_model.pt
    python -m fall_detector.train_all_alarms --from-checkpoint fall_detector/fall_model.pt --modes kalman cusum

Then point live_alarm.py / infer.py at whichever one has the fewest false
alarms in your testing:

    python -m fall_detector.infer fall_detector/checkpoints/hmm2.pt data/walk/....csv
    python -m fall_detector.live_alarm --checkpoint fall_detector/checkpoints/cusum.pt
"""

from __future__ import annotations

import argparse
import os

import torch
from tqdm import tqdm

from .config import Config
from .evaluate import AlarmFilter, evaluate_clips
from .train_final import (package_checkpoint, load_backbone_and_streams,
                          train_backbone_and_streams)

ALL_MODES = ["threshold", "hmm2", "hmm4_early", "hmm4", "kalman", "cusum"]


def main():
    ap = argparse.ArgumentParser(
        description="Train one model, save a checkpoint per alarm filter mode")
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--out-dir", default="fall_detector/checkpoints")
    ap.add_argument("--backbone", default="lru",
                    choices=["lru", "gru", "lstm", "tcn", "cnn_lstm", "transformer"])
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--modes", nargs="+", default=ALL_MODES, choices=ALL_MODES,
                    help="subset of alarm modes to fit (default: all)")
    ap.add_argument("--from-checkpoint", default=None,
                    help="reuse an already-trained checkpoint's weights instead "
                         "of retraining -- only refits the alarm filter(s)")
    args = ap.parse_args()

    cfg = Config()
    cfg.data.data_root = args.data_root
    cfg.model.backbone = args.backbone
    cfg.train.epochs = args.epochs
    cfg.eval.seed = args.seed

    if args.from_checkpoint:
        model, norm, clips, streams, device = load_backbone_and_streams(
            args.from_checkpoint, cfg, verbose=True)
    else:
        model, norm, clips, streams, device = train_backbone_and_streams(cfg, verbose=True)

    os.makedirs(args.out_dir, exist_ok=True)
    print(f"\n{'mode':<12}{'det':>7}{'pre-impact':>12}{'ADLfa':>8}{'FA/hr':>8}{'lead':>8}")
    for mode in tqdm(args.modes, desc="alarm modes", unit="mode"):
        cfg.alarm.mode = mode
        alarm = AlarmFilter(cfg=cfg, mode=mode, persistence=cfg.alarm.persistence)
        alarm.fit(streams, clips)

        res = evaluate_clips(model, clips, norm, alarm, device)
        tqdm.write(f"{mode:<12}{res.det_rate:>7.2f}{res.preimpact_rate:>12.2f}"
                  f"{res.adl_fa_rate:>8.2f}{res.fa_per_hour:>8.1f}{res.median_lead:>+7.2f}s")

        ckpt = package_checkpoint(model, norm, clips, cfg, alarm)
        out_path = os.path.join(args.out_dir, f"{mode}.pt")
        torch.save(ckpt, out_path)

    print(f"\nSaved {len(args.modes)} checkpoints -> {args.out_dir}/")
    print("(train-set numbers above are optimistic, not held-out -- use them to "
          "narrow down candidates, then A/B test live for the real false-alarm rate)")


if __name__ == "__main__":
    main()
