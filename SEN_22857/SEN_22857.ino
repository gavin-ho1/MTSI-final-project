/*
  Two SparkFun BNO086 IMUs (SEN-22857) sharing ONE I2C bus.

  Requires: SparkFun_BNO08x_Arduino_Library (install via Arduino Library Manager,
  search "SparkFun BNO08X").

  WIRING:
  - Easiest: a Qwiic cable from each board straight into the Uno R4's Qwiic
    connector chain (GND, 3V3, SDA, SCL - 4 wires, no soldering). Qwiic boards
    daisy-chain, so both units can connect in series off the same bus.
  - Manual/breadboard equivalent: 3V3, GND, SDA -> A4, SCL -> A5 (both units
    share the same SDA/SCL lines - that's fine, they're on different addresses).
  - INT and RST are optional but recommended by SparkFun's own examples for more
    reliable communication - wired here to two spare digital pins per unit.
  - IMPORTANT: solder the address jumper closed on ONE of the two boards so it
    moves from the default 0x4B to the alternate 0x4A. Without this, both units
    would answer to the same address and neither would work reliably. This is
    the one thing that lets two of these share a single bus, unlike the old
    MPU6500s (fixed address, which is why that setup needed a whole separate
    bit-banged I2C bus).

  Output: enableGyro() gives calibrated angular velocity in RADIANS/second -
  converted to degrees/second below to match the same threshold style used in
  the earlier MPU6500 version of this project.
*/

#include <Wire.h>
#include <Servo.h>
#include "SparkFun_BNO08x_Arduino_Library.h"

#define BNO1_ADDR 0x4A   // address jumper soldered closed on this unit
#define BNO2_ADDR 0x4B   // default address, jumper left open

#define BNO1_INT 2
#define BNO1_RST 3
#define BNO2_INT 7
#define BNO2_RST 8

BNO08x imu1;
BNO08x imu2;

const int LED_pin = 6;
const int SERVO_pin = 5;         // servo signal wire connects directly here
const int MOSFET_GATE_pin = 10;  // mirrors the servo's triggered/rest state

const float GYRO_THRESHOLD_DPS = 30.0;  // degrees per second

const int SERVO_REST_ANGLE = 0;
const int SERVO_TRIGGERED_ANGLE = 90;

Servo triggerServo;
bool servoTriggered = false;

void setReports() {
  if (imu1.enableGyro() == false) Serial.println("Could not enable IMU1 gyro");
  if (imu2.enableGyro() == false) Serial.println("Could not enable IMU2 gyro");
}

void setup() {
  Serial.begin(115200);
  while (!Serial) delay(10);  // wait for Serial on boards with native USB

  pinMode(LED_pin, OUTPUT);
  pinMode(MOSFET_GATE_pin, OUTPUT);
  digitalWrite(MOSFET_GATE_pin, LOW);

  triggerServo.attach(SERVO_pin);
  triggerServo.write(SERVO_REST_ANGLE);

  Wire.begin();

  if (imu1.begin(BNO1_ADDR, Wire, BNO1_INT, BNO1_RST) == false) {
    Serial.println("IMU1 (BNO086) not detected at 0x4A. Check wiring and address jumper.");
    while (1);
  }
  Serial.println("IMU1 found at 0x4A.");

  if (imu2.begin(BNO2_ADDR, Wire, BNO2_INT, BNO2_RST) == false) {
    Serial.println("IMU2 (BNO086) not detected at 0x4B. Check wiring.");
    while (1);
  }
  Serial.println("IMU2 found at 0x4B.");

  setReports();

  Serial.println("Reading events...");
  delay(100);
}

void loop() {
  delay(10);

  if (imu1.wasReset() || imu2.wasReset()) {
    Serial.println("A sensor was reset, re-enabling reports...");
    setReports();
  }

  // These persist between loop iterations because SHTP reports arrive as
  // asynchronous events, not a fixed value you re-read every loop like plain
  // I2C registers - a given sensor might not have a fresh event on every pass.
  static float gx1 = 0, gy1 = 0, gz1 = 0;
  static float gx2 = 0, gy2 = 0, gz2 = 0;

  if (imu1.getSensorEvent() == true) {
    if (imu1.getSensorEventID() == SENSOR_REPORTID_GYROSCOPE_CALIBRATED) {
      gx1 = imu1.getGyroX() * RAD_TO_DEG;
      gy1 = imu1.getGyroY() * RAD_TO_DEG;
      gz1 = imu1.getGyroZ() * RAD_TO_DEG;
    }
  }

  if (imu2.getSensorEvent() == true) {
    if (imu2.getSensorEventID() == SENSOR_REPORTID_GYROSCOPE_CALIBRATED) {
      gx2 = imu2.getGyroX() * RAD_TO_DEG;
      gy2 = imu2.getGyroY() * RAD_TO_DEG;
      gz2 = imu2.getGyroZ() * RAD_TO_DEG;
    }
  }

  Serial.print("IMU1 - Gyro X: "); Serial.print(gx1, 2); Serial.print(" deg/s, Y: ");
  Serial.print(gy1, 2); Serial.print(" deg/s, Z: "); Serial.print(gz1, 2); Serial.println(" deg/s");

  Serial.print("IMU2 - Gyro X: "); Serial.print(gx2, 2); Serial.print(" deg/s, Y: ");
  Serial.print(gy2, 2); Serial.print(" deg/s, Z: "); Serial.print(gz2, 2); Serial.println(" deg/s");

  bool overThreshold = abs(gx1) > GYRO_THRESHOLD_DPS || abs(gy1) > GYRO_THRESHOLD_DPS || abs(gz1) > GYRO_THRESHOLD_DPS ||
                        abs(gx2) > GYRO_THRESHOLD_DPS || abs(gy2) > GYRO_THRESHOLD_DPS || abs(gz2) > GYRO_THRESHOLD_DPS;

  digitalWrite(LED_pin, overThreshold ? HIGH : LOW);

  if (overThreshold && !servoTriggered) {
    triggerServo.write(SERVO_TRIGGERED_ANGLE);
    servoTriggered = true;
    digitalWrite(MOSFET_GATE_pin, HIGH);
  } else if (!overThreshold && servoTriggered) {
    triggerServo.write(SERVO_REST_ANGLE);
    servoTriggered = false;
    digitalWrite(MOSFET_GATE_pin, LOW);
  }
}