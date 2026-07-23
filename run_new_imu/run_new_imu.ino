#include <Servo.h>

Servo servo;

const int SERVO_PIN = 3;
bool isOpen = false;

void setup() {
  Serial.begin(115200);

  servo.attach(SERVO_PIN);
  servo.write(0);  // Start at 0 degrees

  Serial.println("Press Enter to toggle the servo.");
}

void loop() {
  if (Serial.available()) {
    char c = Serial.read();

    // Toggle when Enter is pressed
    if (c == '\n' || c == '\r') {
      isOpen = !isOpen;

      if (isOpen) {
        servo.write(90);
        Serial.println("Servo -> 90°");
      } else {
        servo.write(0);
        Serial.println("Servo -> 0°");
      }

      // Flush any remaining newline characters
      while (Serial.available()) {
        char d = Serial.peek();
        if (d == '\n' || d == '\r') {
          Serial.read();
        } else {
          break;
        }
      }
    }
  }
}