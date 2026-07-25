# inFallible

## How to run

To run Raspberry Pi data collection:

 1. Load/compile `run_new_imu.ino` onto the Arduino with IMU sensor
 2. ssh into the RPI, or use RPI Connect and cd into project root:

```sh

cd MTSI-final-project

```

Run the logging script:
```sh
python merged_log_IMU.py
```

To save logs to a subdirectory under `data/`:
```sh
python merged_log_IMU.py -d <subdirectory>
```

The `-d` / `--data-dir` flag sets the subdirectory under `data/` where CSV logs are saved. Defaults to `data/`.

Red Button toggles start/stop recording.

Black Button toggles Fall/no Fall label when recording. When not recording, it deletes the last recording session.

**NOTE:** THe toggle does not happen until the button is released. If you care about timing during data collection, keep this in mind.

## How to train and live-test the fall detector

### 1. Train a checkpoint

```sh
python -m fall_detector.train_final --alarm-mode threshold --out fall_detector/fall_model.pt
```

Useful flags:
- `--engineered-features` — include accel_mag/gyro_mag/jerk/energy channels (off by default — CV showed no benefit on this dataset, see `fall_detector/README.md`)
- `--backbone {lru,gru,lstm,tcn,transformer}` — default `lru`
- `--seed N` — different random init/fold assignment
- `--out path/to/other.pt` — save elsewhere instead of overwriting `fall_model.pt`, so you can A/B two checkpoints

It prints a `[train-set sanity, not held-out]` line and the alarm filter's self-calibrated threshold at the end — both optimistic (same data it trained on), just a smoke check, not real validation.

### 2. Sanity-check offline before going live

No hardware needed — replay a recorded clip through the checkpoint:

```sh
python -m fall_detector.infer fall_detector/fall_model.pt data/fall/back/imu_log_....csv
python -m fall_detector.infer fall_detector/fall_model.pt data/walk/imu_log_....csv
```

Add `--alarm-mode threshold --threshold 0.X --persistence N` to test a specific cutoff before committing to it live.

For a broader signal than one or two clips ("did this change plausibly help or hurt"), run 5-fold CV with the same flags as step 1:

```sh
python -m fall_detector.run --alarm-mode threshold
```

### 3. Live test on the Raspberry Pi

Get the checkpoint onto the Pi (`scp`, `git pull`, however you sync the repo), then:

```sh
python3 -m fall_detector.live_alarm --checkpoint fall_detector/fall_model.pt
```

It prints `risk=` every sample — watch that during normal activity to see where it sits, then tune the firing rule directly:

```sh
python3 -m fall_detector.live_alarm --checkpoint fall_detector/fall_model.pt \
    --alarm-mode threshold --threshold 0.X --persistence 2
```

Omit `--threshold`/`--alarm-mode`/`--persistence` to use whatever the checkpoint self-calibrated (printed at the end of step 1) — but treat that as a starting point, not the final answer: it's fit on a small offline dataset, and a threshold tuned by watching *live* risk values has consistently worked better in practice than the offline-calibrated one. **A new checkpoint's calibrated threshold will not match an old one's** — retuning after every retrain is expected, not a sign something broke.

Best Model So Far:

```sh
python -m fall_detector.live_alarm --checkpoint fall_detector/experiments/xgb_noise.joblib --alarm-mode threshold --threshold 0.4 --persistence 2 --plot
```
