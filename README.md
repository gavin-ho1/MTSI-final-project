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
