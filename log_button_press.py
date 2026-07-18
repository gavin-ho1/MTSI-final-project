import RPi.GPIO as GPIO
import time

BUTTON_PIN = 27

GPIO.setmode(GPIO.BCM)
GPIO.setup(BUTTON_PIN, GPIO.IN, pull_up_down=GPIO.PUD_UP)

try:
    while True:
        if GPIO.input(BUTTON_PIN) == GPIO.LOW:
            print("Button pressed")
            time.sleep(0.2)  # simple debounce
except KeyboardInterrupt:
    GPIO.cleanup()

