#!/usr/bin/env python3
"""Real-time fall alarm: reads the Arduino IMU serial stream on the Raspberry Pi,
runs it through a trained fall_detector checkpoint, and buzzes the buzzer the
moment the alarm fires (before impact).

Buzzer wiring/behavior is copied from merged_log_IMU.py so it matches the rest
of the project's hardware setup (same pin, same PWM pattern).

Expects serial lines like:
time : 12345,dt : 0.0201,ax : 0.012,ay : -0.987,az : 0.045,...

Setup on the Pi (one-time):
    pip3 install pyserial RPi.GPIO torch numpy scikit-learn
    sudo usermod -a -G dialout $USER     # then log out/in (or reboot) for this to take effect

Find the Arduino's port first with:
    ls /dev/tty* | grep -E "ACM|USB"

Run with:
    python3 -m fall_detector.live_alarm --checkpoint fall_detector/fall_model.pt
Stop with Ctrl+C.
"""

import argparse
import json
import sys
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import RPi.GPIO as GPIO
import serial
from rpi_hardware_pwm import HardwarePWM

# .classical and .infer are imported lazily, only once we know which one this
# checkpoint actually needs (see _is_classical_checkpoint below) -- .infer
# pulls in torch, and torch + xgboost loaded in the same process crashes
# (SIGSEGV), a known class of OpenMP-runtime conflict between the two
# libraries on this machine. Importing unconditionally at the top would load
# torch even for a pure classical (RandomForest/XGBoost) run.


def _is_classical_checkpoint(path: str) -> bool:
    # By file extension, not by attempting to load-and-inspect: classical
    # (RandomForest/XGBoost) checkpoints are saved with joblib, neural ones
    # with torch.save -- loading a checkpoint with the wrong library's
    # unpickler isn't just "will raise an exception", confirmed directly that
    # torch's pickler segfaults (SIGSEGV) on an XGBoost Booster, so this has
    # to be decided before either loader ever touches the file.
    return path.endswith(".joblib")

SERIAL_PORT = "/dev/ttyACM0"   # change if `ls /dev/tty*` shows a different name
BAUD_RATE = 115200
BUZZER_PIN = 23          # same pin as merged_log_IMU.py

# Alarm tone: low-high siren warble, distinct from the button beeps in
# merged_log_IMU.py (which use single beeps at START/STOP/TOGGLE_FREQ).
ALARM_LOW_FREQ = 600
ALARM_HIGH_FREQ = 1200
ALARM_BEEP_DURATION = 0.15   # seconds per tone
ALARM_REPEATS = 8            # number of low/high cycles per fired event

# Servo actuation on alarm (wiring/behavior copied from run_servo.py):
# GPIO12 hardware-PWM channel driving a hobby servo at 50 Hz. When the alarm
# fires we sweep it out to SERVO_ALARM_ANGLE and leave it there (e.g. to
# release a latch / raise a flag) -- it stays open until the servo is next
# zeroed (program restart), it does not snap back to rest on its own.
SERVO_PWM_CHANNEL = 0        # channel 0 = GPIO12
SERVO_PWM_CHIP = 0
SERVO_PWM_HZ = 50
SERVO_REST_ANGLE = 0
SERVO_ALARM_ANGLE = 90
SERVO_STEP_DELAY = 0.001     # seconds between 1-degree steps (sweep speed)
SERVO_ZERO_SETTLE_SEC = 1.0  # time to let the servo physically reach rest on startup

_buzzer_pwm = None
_servo_pwm = None
_servo_angle = SERVO_REST_ANGLE   # tracks physical position since the servo now stays open across alarms


def _beep(freq, duration=0.3):
    """Buzzes once at the given frequency (same pattern as merged_log_IMU.py)."""
    _buzzer_pwm.ChangeFrequency(freq)
    _buzzer_pwm.start(50)
    time.sleep(duration)
    _buzzer_pwm.stop()


def sound_alarm():
    """Sustained siren warble so a fall alarm is unmistakable from a normal beep."""
    print("[ALARM] fall detected -- buzzing")
    for _ in range(ALARM_REPEATS):
        _beep(ALARM_LOW_FREQ, ALARM_BEEP_DURATION)
        _beep(ALARM_HIGH_FREQ, ALARM_BEEP_DURATION)


def setup_buzzer():
    global _buzzer_pwm
    GPIO.setmode(GPIO.BCM)
    GPIO.setup(BUZZER_PIN, GPIO.OUT)
    _buzzer_pwm = GPIO.PWM(BUZZER_PIN, ALARM_LOW_FREQ)


def _angle_to_duty(angle):
    """Servo angle (deg) -> PWM duty-cycle %, matching run_servo.py's mapping."""
    pulse_us = 544 + (angle / 180.0) * (2400 - 544)
    return (pulse_us / 20000.0) * 100


def setup_servo():
    """Starts the servo PWM and zeros it to SERVO_REST_ANGLE.

    The servo may be sitting anywhere when the process starts (last position
    from a prior run, or wherever it powered up), so we hold the rest-angle
    duty cycle for a moment to let it physically travel there before anything
    else touches the pin.
    """
    global _servo_pwm, _servo_angle
    _servo_pwm = HardwarePWM(pwm_channel=SERVO_PWM_CHANNEL, hz=SERVO_PWM_HZ,
                             chip=SERVO_PWM_CHIP)
    _servo_pwm.start(_angle_to_duty(SERVO_REST_ANGLE))
    _servo_angle = SERVO_REST_ANGLE
    time.sleep(SERVO_ZERO_SETTLE_SEC)


def actuate_servo():
    """Sweep to the alarm angle and stay there (fired on each alarm).

    Deliberately does not sweep back to rest -- the open position is meant to
    stay visible/latched until the servo is re-zeroed (e.g. next run's
    setup_servo(), or a future explicit reset), not snap shut right after the
    alarm. Tracks _servo_angle so a second alarm while already open doesn't
    jerk back to rest before re-sweeping -- it just no-ops.
    """
    global _servo_angle
    if _servo_pwm is None:
        return
    if _servo_angle == SERVO_ALARM_ANGLE:
        return
    step = 1 if SERVO_ALARM_ANGLE >= _servo_angle else -1
    for a in range(_servo_angle, SERVO_ALARM_ANGLE + step, step):
        _servo_pwm.change_duty_cycle(_angle_to_duty(a))
        time.sleep(SERVO_STEP_DELAY)
    _servo_angle = SERVO_ALARM_ANGLE


# ---------------------------------------------------------------------------
# Live risk plot, served over HTTP so the graph renders in a browser on
# whatever machine you view it from -- the Pi never runs a plotting library or
# opens a display of its own. Per-sample cost on the Pi side is just an
# O(1) append to a bounded deque; the deque is only serialized to JSON when a
# browser happens to poll it, off the main detection loop's thread, so it
# doesn't compete with the 10 Hz inference loop for CPU.
_plot_lock = threading.Lock()
_plot_history: deque = deque()  # each item: (elapsed_sec, risk, fired)
_plot_start_time = None
_plot_threshold = None
_plot_window_sec = 30.0


def _plot_record(risk, fired):
    if _plot_start_time is None:
        return
    now = time.monotonic() - _plot_start_time
    with _plot_lock:
        _plot_history.append((now, risk, fired))
        cutoff = now - _plot_window_sec
        while _plot_history and _plot_history[0][0] < cutoff:
            _plot_history.popleft()


_PLOT_HTML = """<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>Fall detector -- live risk</title>
<style>
  :root {
    color-scheme: light dark;
    --surface: #fcfcfb; --ink: #0b0b0b; --ink-secondary: #52514e;
    --muted: #898781; --grid: #e1e0d9; --baseline: #c3c2b7;
    --series: #2a78d6; --critical: #d03b3b; --threshold: #898781;
  }
  @media (prefers-color-scheme: dark) {
    :root {
      --surface: #1a1a19; --ink: #ffffff; --ink-secondary: #c3c2b7;
      --muted: #898781; --grid: #2c2c2a; --baseline: #383835;
      --series: #3987e5; --critical: #e66767; --threshold: #898787;
    }
  }
  html, body { margin: 0; height: 100%; background: var(--surface);
               font-family: system-ui, -apple-system, "Segoe UI", sans-serif; }
  #wrap { padding: 16px 20px; box-sizing: border-box; height: 100%; }
  h1 { font-size: 15px; font-weight: 600; color: var(--ink); margin: 0 0 2px; }
  #status { font-size: 12px; color: var(--ink-secondary); margin-bottom: 12px; }
  #status.fired { color: var(--critical); font-weight: 600; }
  canvas { width: 100%; height: calc(100% - 60px); display: block; }
</style>
</head>
<body>
<div id="wrap">
  <h1>Fall detector -- live risk</h1>
  <div id="status">connecting...</div>
  <canvas id="chart"></canvas>
</div>
<script>
const canvas = document.getElementById('chart');
const ctx = canvas.getContext('2d');
const statusEl = document.getElementById('status');
const style = getComputedStyle(document.documentElement);
const col = name => style.getPropertyValue(name).trim();

function resize() {
  const dpr = window.devicePixelRatio || 1;
  canvas.width = canvas.clientWidth * dpr;
  canvas.height = canvas.clientHeight * dpr;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
}
window.addEventListener('resize', resize);

function draw(points, threshold, windowSec) {
  resize();
  const w = canvas.clientWidth, h = canvas.clientHeight;
  const padL = 34, padB = 20, padT = 8, padR = 8;
  const plotW = w - padL - padR, plotH = h - padT - padB;
  ctx.clearRect(0, 0, w, h);
  if (!points.length) return;

  const tMax = points[points.length - 1][0];
  const tMin = Math.max(0, tMax - windowSec);
  const x = t => padL + ((t - tMin) / windowSec) * plotW;
  const y = r => padT + (1 - r) * plotH;

  // gridlines + risk axis labels (0, 0.5, 1)
  ctx.strokeStyle = col('--grid');
  ctx.fillStyle = col('--muted');
  ctx.font = '10px system-ui, sans-serif';
  ctx.lineWidth = 1;
  [0, 0.5, 1].forEach(r => {
    const yy = y(r);
    ctx.beginPath();
    ctx.moveTo(padL, yy);
    ctx.lineTo(padL + plotW, yy);
    ctx.stroke();
    ctx.fillText(r.toFixed(1), 4, yy + 3);
  });

  // threshold reference line
  if (threshold !== null && threshold !== undefined) {
    ctx.strokeStyle = col('--threshold');
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(padL, y(threshold));
    ctx.lineTo(padL + plotW, y(threshold));
    ctx.stroke();
    ctx.setLineDash([]);
  }

  // baseline
  ctx.strokeStyle = col('--baseline');
  ctx.beginPath();
  ctx.moveTo(padL, padT + plotH);
  ctx.lineTo(padL + plotW, padT + plotH);
  ctx.stroke();

  // risk line
  ctx.strokeStyle = col('--series');
  ctx.lineWidth = 2;
  ctx.beginPath();
  points.forEach(([t, r], i) => {
    if (t < tMin) return;
    const px = x(t), py = y(r);
    if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
  });
  ctx.stroke();

  // fired-event markers
  ctx.fillStyle = col('--critical');
  points.forEach(([t, r, fired]) => {
    if (fired && t >= tMin) {
      ctx.beginPath();
      ctx.arc(x(t), y(r), 4, 0, 2 * Math.PI);
      ctx.fill();
    }
  });
}

async function tick() {
  try {
    const res = await fetch('/data.json', { cache: 'no-store' });
    const data = await res.json();
    draw(data.points, data.threshold, data.window_sec);
    const last = data.points[data.points.length - 1];
    if (last && last[2]) {
      statusEl.textContent = 'risk = ' + last[1].toFixed(3) + '  -- FIRED';
      statusEl.className = 'fired';
    } else if (last) {
      statusEl.textContent = 'risk = ' + last[1].toFixed(3);
      statusEl.className = '';
    } else {
      statusEl.textContent = 'waiting for samples...';
      statusEl.className = '';
    }
  } catch (e) {
    statusEl.textContent = 'disconnected -- retrying...';
  }
  setTimeout(tick, 200);
}
tick();
</script>
</body>
</html>
"""


class _PlotRequestHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass  # silence per-request logging so it doesn't clutter the risk= console output

    def do_GET(self):
        if self.path.startswith("/data.json"):
            with _plot_lock:
                points = list(_plot_history)
            body = json.dumps({
                "points": points,
                "threshold": _plot_threshold,
                "window_sec": _plot_window_sec,
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
        else:
            body = _PLOT_HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)


def start_plot_server(port, threshold, window_sec):
    """Starts the live-plot HTTP server on a daemon thread and returns its URL."""
    global _plot_start_time, _plot_threshold, _plot_window_sec
    _plot_start_time = time.monotonic()
    _plot_threshold = threshold
    _plot_window_sec = window_sec
    server = ThreadingHTTPServer(("0.0.0.0", port), _PlotRequestHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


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
            pass
        result[key] = value
    return result


def main():
    parser = argparse.ArgumentParser(description="Live streaming fall alarm")
    parser.add_argument("--checkpoint", default="fall_detector/fall_model.pt",
                        help="path to a checkpoint produced by train_final.py")
    parser.add_argument("--port", default=SERIAL_PORT)
    parser.add_argument("--baud", type=int, default=BAUD_RATE)
    parser.add_argument("--calm-risk-threshold", type=float, default=0.3,
                        help="raw risk below this counts as 'calm' for the idle "
                             "alarm-state reset (watch the printed risk= values "
                             "during normal activity to tune this)")
    parser.add_argument("--idle-reset-sec", type=float, default=8.0,
                        help="seconds of sustained calm risk before the alarm "
                             "filter's internal state resets, preventing "
                             "long-session drift (0 disables)")
    parser.add_argument("--alarm-mode", default=None,
                        choices=["threshold", "hmm2", "hmm4_early", "hmm4", "kalman", "cusum"],
                        help="override the checkpoint's calibrated alarm filter "
                             "(default: use whatever train_final.py calibrated). "
                             "Use 'threshold' with --threshold/--persistence for a "
                             "simple, directly-tunable raw-risk cutoff")
    parser.add_argument("--threshold", type=float, default=None,
                        help="raw risk cutoff to fire on -- overrides the "
                             "checkpoint's calibrated threshold (used by "
                             "--alarm-mode threshold or kalman)")
    parser.add_argument("--persistence", type=int, default=None,
                        help="consecutive above-threshold samples required to "
                             "fire -- overrides the checkpoint's calibrated value")
    parser.add_argument("--plot", action="store_true",
                        help="serve a live risk-over-time plot over HTTP -- view it "
                             "by pointing a browser on another machine at "
                             "http://<pi-ip>:<plot-port>/")
    parser.add_argument("--plot-port", type=int, default=8765,
                        help="port for the live-plot HTTP server (default: 8765)")
    parser.add_argument("--plot-window-sec", type=float, default=30.0,
                        help="seconds of risk history shown in the live plot")
    args = parser.parse_args()

    print(f"Loading fall detector from {args.checkpoint}...")
    if _is_classical_checkpoint(args.checkpoint):
        from .classical import ClassicalFallDetector
        detector = ClassicalFallDetector(args.checkpoint,
                                         alarm_mode=args.alarm_mode,
                                         threshold=args.threshold,
                                         persistence=args.persistence)
        # ClassicalFallDetector doesn't have the idle-reset mechanism (that's a
        # neural-checkpoint-only feature so far) -- flag it once if requested.
        if args.idle_reset_sec != parser.get_default("idle_reset_sec"):
            print("  note: --idle-reset-sec has no effect on classical checkpoints")
    else:
        from .infer import RealTimeFallDetector
        detector = RealTimeFallDetector(args.checkpoint,
                                        calm_risk_threshold=args.calm_risk_threshold,
                                        idle_reset_sec=args.idle_reset_sec,
                                        alarm_mode=args.alarm_mode,
                                        threshold=args.threshold,
                                        persistence=args.persistence)
    if args.alarm_mode or args.threshold is not None or args.persistence is not None:
        print(f"  alarm override: mode={detector.alarm_mode} "
              f"threshold={detector.threshold:.3f} persistence={detector.persistence}")

    setup_buzzer()
    setup_servo()
    print(f"Servo zeroed to {SERVO_REST_ANGLE} degrees.")

    if args.plot:
        start_plot_server(args.plot_port, detector.threshold, args.plot_window_sec)
        print(f"Live plot: http://<pi-ip>:{args.plot_port}/  "
              f"(find <pi-ip> with `hostname -I` on the Pi)")

    input("Press Enter to start monitoring...")

    try:
        ser = serial.Serial(args.port, args.baud, timeout=2)
    except serial.SerialException as e:
        print(f"Could not open {args.port}: {e}")
        print("Check the port name with: ls /dev/tty* | grep -E 'ACM|USB'")
        _servo_pwm.stop()
        GPIO.cleanup()
        sys.exit(1)

    print(f"Connected to {args.port} at {args.baud} baud. Watching for falls...")
    time.sleep(2)  # let the Arduino finish its reset/boot after the port opens

    try:
        while True:
            raw_line = ser.readline().decode("utf-8", errors="ignore").strip()
            if not raw_line:
                continue

            data = parse_line(raw_line)
            if not data or not all(c in data for c in detector.feature_columns):
                print(raw_line)
                continue

            try:
                out = detector.update(data)
            except (KeyError, ValueError) as e:
                # A single garbled serial line (dropped bytes, USB noise) should
                # never kill an unattended safety loop -- skip it and keep going.
                print(f"[warn] skipping malformed sample: {e}")
                continue

            if args.plot:
                _plot_record(out["risk"], out["fired_now"])

            msg = f"risk={out['risk']:.3f}"
            if out.get("idle_reset"):
                msg += "  [idle reset]"
            if out["fired_now"]:
                msg += "  <-- FIRED"
            print(msg)

            if out["fired_now"]:
                # Buzz and move the servo simultaneously -- the servo must not
                # wait for the buzzer to finish. Run the buzzer on a side thread
                # and the servo here, then join so both complete before we
                # re-arm the detector for the next event.
                buzzer_thread = threading.Thread(target=sound_alarm, daemon=True)
                buzzer_thread.start()
                actuate_servo()
                buzzer_thread.join()
                detector.reset()   # re-arm for the next event

    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        ser.close()
        _servo_pwm.stop()
        GPIO.cleanup()


if __name__ == "__main__":
    main()
