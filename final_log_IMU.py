#!/usr/bin/env python3
"""
Reads the LSM6DSO sketch's dictionary-style serial output on the Raspberry Pi
and logs it to a timestamped CSV file, while also printing it live.

Expects lines like:
time : 12345,dt : 0.0201,ax : 0.012,ay : -0.987,az : 0.045,...

Adds a "toggle" field to every logged row, starting False, which flips
each time the toggle button (wired to TOGGLE_BUTTON_PIN) is pressed.

Also adds a separate record button (wired to RECORD_BUTTON_PIN) that
starts/stops writing rows to the CSV. Data is only logged to file while
recording is active; live printing to the console always happens.

Setup on the Pi (one-time):
    pip3 install pyserial RPi.GPIO
    sudo usermod -a -G dialout $USER     # then log out/in (or reboot) for this to take effect

Find the Arduino's port first with:
    ls /dev/tty* | grep -E "ACM|USB"
(usually /dev/ttyACM0 for boards with native USB, like the Uno R4 - update
SERIAL_PORT below to match what you see)

Run with:
    python3 merged_log_IMU.py [-d DATA_DIR]
Stop with Ctrl+C.
"""

import argparse
import serial
import csv
import time
import sys
import os
from datetime import datetime
import RPi.GPIO as GPIO

SERIAL_PORT = "/dev/ttyACM0"   # change if `ls /dev/tty*` shows a different name
BAUD_RATE = 115200
TOGGLE_BUTTON_PIN = 27   # flips the True/False "toggle" field
RECORD_BUTTON_PIN = 22   # starts/stops logging to CSV
BUZZER_PIN = 23          # buzzes on button actions
BUZZ_DURATION = 0.3      # seconds
START_FREQ = 784   # G5 - recording started
STOP_FREQ = 392    # G4 - recording stopped
TOGGLE_FREQ = 1319 # E6 - toggle button set to True / delete action

# --- Button states ---
toggle_state = False
recording = False
start_new_file = False  # set True when record button flips recording on
last_csv_path = None    # path of the most recently closed recording, for deletion
_buzzer_pwm = None


def _beep(freq):
    """Buzzes once at the given frequency."""
    _buzzer_pwm.ChangeFrequency(freq)
    _buzzer_pwm.start(50)
    time.sleep(BUZZ_DURATION)
    _buzzer_pwm.stop()
    print(f"[buzzer] beep at {freq} Hz")


def _on_toggle_press(channel):
    """Called on falling edge (button pressed, pin pulled to GND).

    Always beeps once at TOGGLE_FREQ.
    While recording is running: sets the toggle field to True. Once True,
    it stays True for the rest of the recording session (resets to False
    only when a new CSV file starts).
    While recording is stopped: deletes the last recorded CSV file instead.
    """
    global toggle_state
    _beep(TOGGLE_FREQ)
    if recording:
        if not toggle_state:
            toggle_state = True
            print(f"[toggle button] toggle -> {toggle_state}")
    else:
        _delete_last_recording()


def _delete_last_recording():
    global last_csv_path
    if last_csv_path is None:
        print("[toggle button] no previous recording to delete")
        return
    try:
        if os.path.exists(last_csv_path):
            os.remove(last_csv_path)
            print(f"[toggle button] deleted {last_csv_path}")
        else:
            print(f"[toggle button] {last_csv_path} already gone")
    except OSError as e:
        print(f"[toggle button] could not delete {last_csv_path}: {e}")
    finally:
        last_csv_path = None


def _on_record_press(channel):
    """Called on falling edge. Starts/stops recording to CSV. Starting recording
    always begins a brand new CSV file. Stopping makes that file eligible for
    deletion via the toggle button."""
    global recording, start_new_file
    recording = not recording
    if recording:
        start_new_file = True
        _beep(START_FREQ)
    else:
        _beep(STOP_FREQ)
    print(f"[record button] recording -> {recording}")


def setup_buttons():
    global _buzzer_pwm
    GPIO.setmode(GPIO.BCM)
    GPIO.setup(TOGGLE_BUTTON_PIN, GPIO.IN, pull_up_down=GPIO.PUD_UP)
    GPIO.setup(RECORD_BUTTON_PIN, GPIO.IN, pull_up_down=GPIO.PUD_UP)
    GPIO.setup(BUZZER_PIN, GPIO.OUT)
    _buzzer_pwm = GPIO.PWM(BUZZER_PIN, START_FREQ)
    GPIO.add_event_detect(
        TOGGLE_BUTTON_PIN, GPIO.FALLING, callback=_on_toggle_press, bouncetime=200
    )
    GPIO.add_event_detect(
        RECORD_BUTTON_PIN, GPIO.FALLING, callback=_on_record_press, bouncetime=200
    )


def parse_line(line):
    """Turns 'key : value,key2 : value2' into a dict of key -> value (float when possible)."""
    result = {}
    for field in line.split(","):
        if ":" not in field:
            continue
        key, value = field.split(":", 1)
        key = key.strip()
        value = value.strip()
        try:
            value = float(value)
        except ValueError:
            pass  # leave as string if it's not a number
        result[key] = value
    return result


def main(data_dir=None):
    save_dir = os.path.join("data", data_dir) if data_dir else "data"

    setup_buttons()

    try:
        ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=2)
    except serial.SerialException as e:
        print(f"Could not open {SERIAL_PORT}: {e}")
        print("Check the port name with: ls /dev/tty* | grep -E 'ACM|USB'")
        GPIO.cleanup()
        sys.exit(1)

    os.makedirs(save_dir, exist_ok=True)

    print(f"Connected to {SERIAL_PORT} at {BAUD_RATE} baud. Waiting for recording to start (press GPIO{RECORD_BUTTON_PIN})...")
    time.sleep(2)  # let the Arduino finish its reset/boot after the port opens

    csv_file = None
    csv_writer = None
    output_csv = None
    prev_recording = False

    try:
        while True:
            raw_line = ser.readline().decode("utf-8", errors="ignore").strip()
            if not raw_line:
                continue

            data = parse_line(raw_line)
            if not data:
                # Not a data line (e.g. "LSM6DSO found." or a calibration message) - just show it
                print(raw_line)
                continue

            global last_csv_path, toggle_state, start_new_file

            data["toggle"] = toggle_state

            # Recording just stopped: close the file and make it available for deletion
            if prev_recording and not recording:
                if csv_file is not None:
                    csv_file.close()
                    csv_file = None
                    csv_writer = None
                last_csv_path = output_csv

            if recording:
                if start_new_file:
                    if csv_file is not None:
                        csv_file.close()
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    output_csv = os.path.join(save_dir, f"imu_log_{timestamp}.csv")
                    csv_file = open(output_csv, "w", newline="")
                    csv_writer = None
                    start_new_file = False
                    toggle_state = False
                    data["toggle"] = toggle_state
                    print(f"[record button] new file -> {output_csv}")

                if csv_writer is None:
                    csv_writer = csv.DictWriter(csv_file, fieldnames=list(data.keys()))
                    csv_writer.writeheader()

                csv_writer.writerow(data)
                csv_file.flush()
                print(data)

            prev_recording = recording

    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        if csv_file is not None:
            csv_file.close()
        ser.close()
        GPIO.cleanup()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Log Arduino IMU data to CSV")
    parser.add_argument(
        "-d", "--data-dir",
        default=None,
        help="Subdirectory under data/ to save CSV logs (default: data/)",
    )
    args = parser.parse_args()
    main(data_dir=args.data_dir)
