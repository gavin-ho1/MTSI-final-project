from rpi_hardware_pwm import HardwarePWM
import time

pwm = HardwarePWM(pwm_channel=0, hz=50, chip=0)  # channel 0 = GPIO12
pwm.start(7.5)  # duty cycle %, ~center

def angle_to_duty(angle):
    pulse_us = 544 + (angle / 180.0) * (2400 - 544)
    return (pulse_us / 20000.0) * 100

try:
    while True:
        for a in range(0, 91):
            pwm.change_duty_cycle(angle_to_duty(a))
            time.sleep(0.001)
        time.sleep(2)
        for a in range(90, -1, -1):
            pwm.change_duty_cycle(angle_to_duty(a))
            time.sleep(0.001)
        time.sleep(2)
except KeyboardInterrupt:
    pwm.stop()
