#!/usr/bin/env python3
"""
Locks the servo at 0 degrees and holds it there until Ctrl+C.
"""

from rpi_hardware_pwm import HardwarePWM
import time

SERVO_PWM_CHANNEL = 0  # GPIO12
SERVO_HZ = 50

def angle_to_duty(angle):
    pulse_us = 544 + (angle / 180.0) * (2400 - 544)
    return (pulse_us / 20000.0) * 100

pwm = HardwarePWM(pwm_channel=SERVO_PWM_CHANNEL, hz=SERVO_HZ, chip=0)
pwm.start(angle_to_duty(0))

print("Servo locked at 0 degrees. Ctrl+C to release.")

try:
    while True:
        time.sleep(1)
except KeyboardInterrupt:
    pwm.stop()
    print("\nStopped.")
