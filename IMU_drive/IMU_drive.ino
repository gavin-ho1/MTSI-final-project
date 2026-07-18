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
const float GYRO_THRESHOLD = 115.0;  // degrees per second

const int SERVO_REST_ANGLE = 0;       // position when below threshold
const int SERVO_TRIGGERED_ANGLE = 90; // position when threshold exceeded

Servo triggerServo;
bool servoTriggered = false;  // tracks current commanded state to avoid re-writing every loop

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

// ---------------------------------------------------------------

void setup() {
  Wire.begin();
  Serial.begin(115200);
  pinMode(LED_pin, OUTPUT);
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

  Serial.println("MPU6500 x2 Initialized.");
}

void loop() {
  int16_t gyro_x, gyro_y, gyro_z;
  int16_t gyro_x2, gyro_y2, gyro_z2;

  // --- IMU #1: request 6 bytes starting at register 0x43 (Gyro X high byte) ---
  Wire.beginTransmission(MPU_addr);
  Wire.write(0x43);
  Wire.endTransmission(false);
  Wire.requestFrom(MPU_addr, 6, true);

  gyro_x = Wire.read() << 8 | Wire.read();
  gyro_y = Wire.read() << 8 | Wire.read();
  gyro_z = Wire.read() << 8 | Wire.read();

  // --- IMU #2: same register, over the bit-banged bus ---
  uint8_t buf[6];
  i2c2_readRegisters(MPU2_addr, 0x43, buf, 6);
  gyro_x2 = (int16_t)(buf[0] << 8 | buf[1]);
  gyro_y2 = (int16_t)(buf[2] << 8 | buf[3]);
  gyro_z2 = (int16_t)(buf[4] << 8 | buf[5]);

  // Convert raw values to degrees per second (±250 dps range, 131 LSB/°/s)
  float gx = gyro_x / 131.0;
  float gy = gyro_y / 131.0;
  float gz = gyro_z / 131.0;

  float gx2 = gyro_x2 / 131.0;
  float gy2 = gyro_y2 / 131.0;
  float gz2 = gyro_z2 / 131.0;

  Serial.print("IMU1 - Gyro X: ");
  Serial.print(gx);
  Serial.print(" °/s, Y: ");
  Serial.print(gy);
  Serial.print(" °/s, Z: ");
  Serial.print(gz);
  Serial.println(" °/s");

  Serial.print("IMU2 - Gyro X: ");
  Serial.print(gx2);
  Serial.print(" °/s, Y: ");
  Serial.print(gy2);
  Serial.print(" °/s, Z: ");
  Serial.print(gz2);
  Serial.println(" °/s");

  bool overThreshold = abs(gx) > GYRO_THRESHOLD || abs(gy) > GYRO_THRESHOLD || abs(gz) > GYRO_THRESHOLD ||
                        abs(gx2) > GYRO_THRESHOLD || abs(gy2) > GYRO_THRESHOLD || abs(gz2) > GYRO_THRESHOLD;

  // Turn LED on pin 6 on if any axis exceeds 30 °/s, off otherwise
  digitalWrite(LED_pin, overThreshold ? HIGH : LOW);

  // Move servo to triggered position if any axis exceeds threshold, back to rest otherwise
  if (overThreshold && !servoTriggered) {
    triggerServo.write(SERVO_TRIGGERED_ANGLE);
    servoTriggered = true;
  } else if (!overThreshold && servoTriggered) {
    triggerServo.write(SERVO_REST_ANGLE);
    servoTriggered = false;
  }

  delay(500);
}