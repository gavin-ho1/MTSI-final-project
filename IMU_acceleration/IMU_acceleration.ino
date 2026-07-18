#include <Wire.h>
#include <Servo.h>

// --- IMU #1: hardware I2C (A4 = SDA, A5 = SCL) ---
const int MPU_addr = 0x68;

// --- IMU #2: bit-banged software I2C on A2 (SDA) / A3 (SCL) ---
// NOTE: we don't use the SoftwareWire library here because it pokes AVR-specific
// 8-bit port registers directly, which don't exist in that form on the Uno R4's
// Renesas chip (that's what caused the "cannot convert volatile uint16_t*..."
// compile errors). The functions below use only portable Arduino calls
// (pinMode/digitalWrite/digitalRead), so they compile and run on any board.
const int MPU2_addr = 0x68;
const int SDA2_pin = A2;
const int SCL2_pin = A3;

const int LED_pin = 6;
const int SERVO_pin = 5;    // servo signal wire connects directly here (no MOSFET in signal path)
const int MOSFET_GATE_pin = 10;  // gate of a separate MOSFET, follows the servo's triggered/rest state
const float GYRO_THRESHOLD = 30.0;  // degrees per second

const int SERVO_REST_ANGLE = 0;       // position when below threshold
const int SERVO_TRIGGERED_ANGLE = 90; // position when threshold exceeded

Servo triggerServo;
bool servoTriggered = false;  // tracks current commanded state to avoid re-writing every loop

// Running angle estimate per axis, per IMU - just raw dead-reckoning integration
// of gyro rate over time (angle += rate * dt). This is NOT a filtered/fused angle -
// it will drift over time since it never corrects against the accelerometer's
// gravity reference. Good enough to "see" relative rotation during a short event,
// not good for long-term absolute orientation.
float angleX1 = 0, angleY1 = 0, angleZ1 = 0;
float angleX2 = 0, angleY2 = 0, angleZ2 = 0;
unsigned long prevMillis = 0;

// Calibrated "standing/reference" gravity direction per IMU, captured once in
// setup(). Tilt angle is the angle between the current accelerometer vector and
// this reference - unlike the gyro-integrated angle above, this comes straight
// from gravity, so it doesn't drift over time (it does get noisy/meaningless
// during fast motion, since the accelerometer is then measuring real acceleration
// on top of gravity, not just gravity).
float refAx1, refAy1, refAz1;
float refAx2, refAy2, refAz2;

// ---------- minimal bit-banged I2C master for IMU #2 ----------

void i2c2_delay() {
  delayMicroseconds(5);  // ~100 kHz bus speed
}

void i2c2_setSDA(bool high) {
  if (high) {
    pinMode(SDA2_pin, INPUT_PULLUP);  // release line, external pull-up brings it high
  } else {
    pinMode(SDA2_pin, OUTPUT);
    digitalWrite(SDA2_pin, LOW);
  }
}

void i2c2_setSCL(bool high) {
  if (high) {
    pinMode(SCL2_pin, INPUT_PULLUP);
  } else {
    pinMode(SCL2_pin, OUTPUT);
    digitalWrite(SCL2_pin, LOW);
  }
}

bool i2c2_readSDA() {
  pinMode(SDA2_pin, INPUT_PULLUP);
  return digitalRead(SDA2_pin);
}

void i2c2_start() {
  i2c2_setSDA(true);
  i2c2_setSCL(true);
  i2c2_delay();
  i2c2_setSDA(false);   // SDA falls while SCL is high = START
  i2c2_delay();
  i2c2_setSCL(false);
  i2c2_delay();
}

void i2c2_stop() {
  i2c2_setSDA(false);
  i2c2_delay();
  i2c2_setSCL(true);
  i2c2_delay();
  i2c2_setSDA(true);    // SDA rises while SCL is high = STOP
  i2c2_delay();
}

// returns true if the slave ACKed
bool i2c2_writeByte(uint8_t data) {
  for (int i = 0; i < 8; i++) {
    i2c2_setSDA(data & 0x80);
    data <<= 1;
    i2c2_delay();
    i2c2_setSCL(true);
    i2c2_delay();
    i2c2_setSCL(false);
    i2c2_delay();
  }
  i2c2_setSDA(true);  // release SDA so the slave can pull it low for ACK
  i2c2_delay();
  i2c2_setSCL(true);
  i2c2_delay();
  bool ack = !i2c2_readSDA();
  i2c2_setSCL(false);
  i2c2_delay();
  return ack;
}

uint8_t i2c2_readByte(bool ack) {
  uint8_t data = 0;
  i2c2_setSDA(true);  // release for reading
  for (int i = 0; i < 8; i++) {
    i2c2_delay();
    i2c2_setSCL(true);
    i2c2_delay();
    data <<= 1;
    if (i2c2_readSDA()) data |= 1;
    i2c2_setSCL(false);
  }
  i2c2_setSDA(!ack);  // ACK = pull low, NACK = release high
  i2c2_delay();
  i2c2_setSCL(true);
  i2c2_delay();
  i2c2_setSCL(false);
  i2c2_setSDA(true);
  return data;
}

void i2c2_writeRegister(uint8_t addr, uint8_t reg, uint8_t value) {
  i2c2_start();
  i2c2_writeByte(addr << 1);
  i2c2_writeByte(reg);
  i2c2_writeByte(value);
  i2c2_stop();
}

void i2c2_readRegisters(uint8_t addr, uint8_t startReg, uint8_t *buffer, uint8_t length) {
  i2c2_start();
  i2c2_writeByte(addr << 1);        // write mode
  i2c2_writeByte(startReg);
  i2c2_start();                     // repeated start
  i2c2_writeByte((addr << 1) | 1);  // read mode
  for (uint8_t i = 0; i < length; i++) {
    buffer[i] = i2c2_readByte(i < length - 1);  // ACK all but the last byte
  }
  i2c2_stop();
}

// angle (deg) between a current accel vector and a calibrated reference vector
float tiltFromReference(float ax, float ay, float az, float refAx, float refAy, float refAz) {
  float mag = sqrt(ax * ax + ay * ay + az * az);
  if (mag < 0.01) return 0;
  float dot = (ax * refAx + ay * refAy + az * refAz) / mag;
  dot = constrain(dot, -1.0, 1.0);
  return acos(dot) * 180.0 / PI;
}

// ---------------------------------------------------------------

void setup() {
  Wire.begin();
  Serial.begin(115200);
  pinMode(LED_pin, OUTPUT);
  pinMode(MOSFET_GATE_pin, OUTPUT);
  digitalWrite(MOSFET_GATE_pin, LOW);
  pinMode(SDA2_pin, INPUT_PULLUP);
  pinMode(SCL2_pin, INPUT_PULLUP);

  triggerServo.attach(SERVO_pin);
  triggerServo.write(SERVO_REST_ANGLE);

  // Wake up IMU #1 by writing 0 to the power management register (0x6B)
  Wire.beginTransmission(MPU_addr);
  Wire.write(0x6B);
  Wire.write(0);
  Wire.endTransmission(true);

  // Wake up IMU #2 the same way, over the bit-banged bus
  i2c2_writeRegister(MPU2_addr, 0x6B, 0);

  prevMillis = millis();

  Serial.println("MPU6500 x2 Initialized.");

  delay(200);  // let both sensors settle after waking
  Serial.println("Calibrating tilt reference - hold still...");
  delay(500);

  // Capture the current accelerometer direction as the tilt reference (0 deg).
  // Whatever orientation the sensor is in right now becomes "0 tilt" - all later
  // tilt readings are the angle away from this, regardless of how it's mounted.
  Wire.beginTransmission(MPU_addr);
  Wire.write(0x3B);
  Wire.endTransmission(false);
  Wire.requestFrom(MPU_addr, 6, true);
  int16_t cal_ax = Wire.read() << 8 | Wire.read();
  int16_t cal_ay = Wire.read() << 8 | Wire.read();
  int16_t cal_az = Wire.read() << 8 | Wire.read();
  float calAx1 = cal_ax / 16384.0, calAy1 = cal_ay / 16384.0, calAz1 = cal_az / 16384.0;
  float calMag1 = sqrt(calAx1 * calAx1 + calAy1 * calAy1 + calAz1 * calAz1);
  refAx1 = calAx1 / calMag1; refAy1 = calAy1 / calMag1; refAz1 = calAz1 / calMag1;

  uint8_t calBuf[6];
  i2c2_readRegisters(MPU2_addr, 0x3B, calBuf, 6);
  int16_t cal_ax2 = (int16_t)(calBuf[0] << 8 | calBuf[1]);
  int16_t cal_ay2 = (int16_t)(calBuf[2] << 8 | calBuf[3]);
  int16_t cal_az2 = (int16_t)(calBuf[4] << 8 | calBuf[5]);
  float calAx2 = cal_ax2 / 16384.0, calAy2 = cal_ay2 / 16384.0, calAz2 = cal_az2 / 16384.0;
  float calMag2 = sqrt(calAx2 * calAx2 + calAy2 * calAy2 + calAz2 * calAz2);
  refAx2 = calAx2 / calMag2; refAy2 = calAy2 / calMag2; refAz2 = calAz2 / calMag2;

  Serial.println("Calibration done.");
}

void loop() {
  // --- IMU #1: request 14 bytes starting at register 0x3B ---
  // 0x3B-0x40 accel X/Y/Z, 0x41-0x42 temperature, 0x43-0x48 gyro X/Y/Z - one burst
  // read gets everything the chip has instead of just the gyro.
  Wire.beginTransmission(MPU_addr);
  Wire.write(0x3B);
  Wire.endTransmission(false);
  Wire.requestFrom(MPU_addr, 14, true);

  int16_t accel_x = Wire.read() << 8 | Wire.read();
  int16_t accel_y = Wire.read() << 8 | Wire.read();
  int16_t accel_z = Wire.read() << 8 | Wire.read();
  int16_t temp_raw = Wire.read() << 8 | Wire.read();
  int16_t gyro_x = Wire.read() << 8 | Wire.read();
  int16_t gyro_y = Wire.read() << 8 | Wire.read();
  int16_t gyro_z = Wire.read() << 8 | Wire.read();

  // --- IMU #2: same 14 bytes, over the bit-banged bus ---
  uint8_t buf[14];
  i2c2_readRegisters(MPU2_addr, 0x3B, buf, 14);
  int16_t accel_x2 = (int16_t)(buf[0] << 8 | buf[1]);
  int16_t accel_y2 = (int16_t)(buf[2] << 8 | buf[3]);
  int16_t accel_z2 = (int16_t)(buf[4] << 8 | buf[5]);
  int16_t temp_raw2 = (int16_t)(buf[6] << 8 | buf[7]);
  int16_t gyro_x2 = (int16_t)(buf[8] << 8 | buf[9]);
  int16_t gyro_y2 = (int16_t)(buf[10] << 8 | buf[11]);
  int16_t gyro_z2 = (int16_t)(buf[12] << 8 | buf[13]);

  // Convert raw gyro to degrees per second (±250 dps range, 131 LSB/°/s)
  float gx = gyro_x / 131.0;
  float gy = gyro_y / 131.0;
  float gz = gyro_z / 131.0;

  float gx2 = gyro_x2 / 131.0;
  float gy2 = gyro_y2 / 131.0;
  float gz2 = gyro_z2 / 131.0;

  // Convert raw accel to g (±2g range, 16384 LSB/g)
  float ax = accel_x / 16384.0;
  float ay = accel_y / 16384.0;
  float az = accel_z / 16384.0;

  float ax2 = accel_x2 / 16384.0;
  float ay2 = accel_y2 / 16384.0;
  float az2 = accel_z2 / 16384.0;

  // Convert raw temperature to °C (per MPU-6500 datasheet formula)
  float tempC = (temp_raw / 340.0) + 36.53;
  float tempC2 = (temp_raw2 / 340.0) + 36.53;

  // Integrate gyro rate over elapsed time to get a running "raw angle" per axis.
  // This is plain dead-reckoning (no accelerometer correction), so it will drift -
  // useful to see how far something rotated during a short event, not for
  // long-term absolute orientation.
  unsigned long now = millis();
  float dt = (now - prevMillis) / 1000.0;  // seconds
  prevMillis = now;

  angleX1 += gx * dt;
  angleY1 += gy * dt;
  angleZ1 += gz * dt;

  angleX2 += gx2 * dt;
  angleY2 += gy2 * dt;
  angleZ2 += gz2 * dt;

  // Accelerometer-derived tilt: angle away from the calibrated reference orientation.
  // Doesn't drift like the integrated angle above, but gets noisy during fast motion
  // since it's then reading real acceleration on top of gravity, not gravity alone.
  float tilt1 = tiltFromReference(ax, ay, az, refAx1, refAy1, refAz1);
  float tilt2 = tiltFromReference(ax2, ay2, az2, refAx2, refAy2, refAz2);

  Serial.println("---------------------------------------------");
  Serial.println("IMU1:");
  Serial.print("  Gyro   X: "); Serial.print(gx); Serial.print(" deg/s, Y: ");
  Serial.print(gy); Serial.print(" deg/s, Z: "); Serial.print(gz); Serial.println(" deg/s");
  Serial.print("  Accel  X: "); Serial.print(ax, 3); Serial.print(" g, Y: ");
  Serial.print(ay, 3); Serial.print(" g, Z: "); Serial.print(az, 3); Serial.println(" g");
  Serial.print("  Angle  X: "); Serial.print(angleX1, 1); Serial.print(" deg, Y: ");
  Serial.print(angleY1, 1); Serial.print(" deg, Z: "); Serial.print(angleZ1, 1); Serial.println(" deg");
  Serial.print("  Tilt (from calibrated reference): "); Serial.print(tilt1, 1); Serial.println(" deg");
  Serial.print("  Temp: "); Serial.print(tempC, 1); Serial.println(" C");

  Serial.println("IMU2:");
  Serial.print("  Gyro   X: "); Serial.print(gx2); Serial.print(" deg/s, Y: ");
  Serial.print(gy2); Serial.print(" deg/s, Z: "); Serial.print(gz2); Serial.println(" deg/s");
  Serial.print("  Accel  X: "); Serial.print(ax2, 3); Serial.print(" g, Y: ");
  Serial.print(ay2, 3); Serial.print(" g, Z: "); Serial.print(az2, 3); Serial.println(" g");
  Serial.print("  Angle  X: "); Serial.print(angleX2, 1); Serial.print(" deg, Y: ");
  Serial.print(angleY2, 1); Serial.print(" deg, Z: "); Serial.print(angleZ2, 1); Serial.println(" deg");
  Serial.print("  Tilt (from calibrated reference): "); Serial.print(tilt2, 1); Serial.println(" deg");
  Serial.print("  Temp: "); Serial.print(tempC2, 1); Serial.println(" C");

  bool overThreshold = abs(gx) > GYRO_THRESHOLD || abs(gy) > GYRO_THRESHOLD || abs(gz) > GYRO_THRESHOLD ||
                        abs(gx2) > GYRO_THRESHOLD || abs(gy2) > GYRO_THRESHOLD || abs(gz2) > GYRO_THRESHOLD;

  // Turn LED on pin 6 on if any axis exceeds the gyro threshold, off otherwise
  digitalWrite(LED_pin, overThreshold ? HIGH : LOW);

  // Move servo to triggered position if any axis exceeds threshold, back to rest otherwise.
  // Pin 10 (MOSFET gate) mirrors the servo's state: HIGH whenever the servo is triggered,
  // LOW whenever it's at rest.
  if (overThreshold && !servoTriggered) {
    triggerServo.write(SERVO_TRIGGERED_ANGLE);
    servoTriggered = true;
    digitalWrite(MOSFET_GATE_pin, HIGH);
  } else if (!overThreshold && servoTriggered) {
    triggerServo.write(SERVO_REST_ANGLE);
    servoTriggered = false;
    digitalWrite(MOSFET_GATE_pin, LOW);
  }

  delay(500);
}