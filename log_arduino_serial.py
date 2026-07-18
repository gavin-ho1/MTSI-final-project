#!/usr/bin/env python3
"""
Reads the LSM6DSO sketch's dictionary-style serial output on the Raspberry Pi
and logs it to a timestamped CSV file, while also printing it live.

Expects lines like:
time : 12345,dt : 0.0201,ax : 0.012,ay : -0.987,az : 0.045,...

Setup on the Pi (one-time):
    pip3 install pyserial
    sudo usermod -a -G dialout $USER     # then log out/in (or reboot) for this to take effect

Find the Arduino's port first with:
    ls /dev/tty* | grep -E "ACM|USB"
(usually /dev/ttyACM0 for boards with native USB, like the Uno R4 - update
SERIAL_PORT below to match what you see)

Run with:
    python3 log_arduino_serial.py
Stop with Ctrl+C.
"""

import serial
import csv
import time
import sys
import os
from datetime import datetime

SERIAL_PORT = "/dev/ttyACM0"   # change if `ls /dev/tty*` shows a different name
BAUD_RATE = 115200
DATA_DIR = "data"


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


def main():
    try:
        ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=2)
    except serial.SerialException as e:
        print(f"Could not open {SERIAL_PORT}: {e}")
        print("Check the port name with: ls /dev/tty* | grep -E 'ACM|USB'")
        sys.exit(1)

    os.makedirs(DATA_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_csv = os.path.join(DATA_DIR, f"imu_log_{timestamp}.csv")

    print(f"Connected to {SERIAL_PORT} at {BAUD_RATE} baud. Logging to {output_csv}...")
    time.sleep(2)  # let the Arduino finish its reset/boot after the port opens

    csv_file = open(output_csv, "w", newline="")
    csv_writer = None  # created once we know the field names from the first good line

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

            if csv_writer is None:
                csv_writer = csv.DictWriter(csv_file, fieldnames=list(data.keys()))
                csv_writer.writeheader()

            csv_writer.writerow(data)
            csv_file.flush()
            print(data)

    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        csv_file.close()
        ser.close()


if __name__ == "__main__":
    main()
