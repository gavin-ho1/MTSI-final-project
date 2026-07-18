/*
  Read the LSM6DSO over I2C, print accel/gyro to Serial, and track angular
  position two different ways.

  Requires: "SparkFun Qwiic 6Dof - LSM6DSO" library (Library Manager - search
  "LSM6DSO").

  The LSM6DSO only gives you raw accel + gyro - it has no onboard fusion
  processor (unlike the BNO086 we looked at earlier), so "angular position"
  has to be computed here, two different ways, each with a tradeoff:

  1. Gyro-integrated orientation: tracked as a QUATERNION (qw, qx, qy, qz),
     updated every loop from the current angular velocity and elapsed time.
     Responds instantly to any rotation, and unlike separately integrating
     three Euler angles (the old angleX/Y/Z approach), a quaternion has no
     singular orientation - it can't gimbal lock. It still drifts over time
     since small bias errors keep adding up - fine for watching a short
     event, not reliable for long-term absolute position. Roll/pitch/yaw are
     only derived from it at print time, for a human-readable display - that
     conversion step does have a singularity at pitch = +/-90 deg (the usual
     gimbal lock symptom), but that only affects the printed numbers, not the
     underlying qw/qx/qy/qz state, which stays valid at any orientation.

  2. Accelerometer-derived tilt: the angle between the current gravity
     direction and a "reference" direction captured once at startup (assumes
     the sensor is held still in whatever pose should count as "0 degrees"
     during that calibration window). Doesn't drift over time, but only
     means something when the sensor isn't accelerating hard - during fast
     motion the accelerometer is reading real movement on top of gravity, not
     gravity alone, so this value gets noisy/meaningless in that case.
*/

#include <Wire.h>
#include "SparkFunLSM6DSO.h"

LSM6DSO imu;  // default I2C address 0x6B (alternate 0x6A via the board's address jumper)

// Orientation quaternion (w, x, y, z), initialized to identity (no rotation).
// See note above on why this replaces separately-integrated X/Y/Z angles.
float qw = 1, qx = 0, qy = 0, qz = 0;
unsigned long prevMillis = 0;

// Calibrated "reference" gravity direction, captured once in setup().
// Tilt is measured as the angle away from this.
float refAx, refAy, refAz;

// angle (deg) between a current accel vector and the calibrated reference vector
float tiltFromReference(float ax, float ay, float az) {
  float mag = sqrt(ax * ax + ay * ay + az * az);
  if (mag < 0.01) return 0;
  float dot = (ax * refAx + ay * refAy + az * refAz) / mag;
  dot = constrain(dot, -1.0, 1.0);
  return acos(dot) * 180.0 / PI;
}

// Rotate the orientation quaternion by the angular velocity measured this loop.
void updateOrientation(float gxDps, float gyDps, float gzDps, float dt) {
  float wx = gxDps * DEG_TO_RAD;
  float wy = gyDps * DEG_TO_RAD;
  float wz = gzDps * DEG_TO_RAD;

  float omegaMag = sqrt(wx * wx + wy * wy + wz * wz);
  if (omegaMag < 1e-6) return;  // no meaningful rotation this step

  float theta = omegaMag * dt;  // rotation angle during this dt
  float axisX = wx / omegaMag;
  float axisY = wy / omegaMag;
  float axisZ = wz / omegaMag;

  // Incremental rotation for this loop, as a quaternion
  float halfTheta = theta / 2.0;
  float sinHalf = sin(halfTheta);
  float dqw = cos(halfTheta);
  float dqx = axisX * sinHalf;
  float dqy = axisY * sinHalf;
  float dqz = axisZ * sinHalf;

  // Compose: q = q * dq (apply the incremental rotation in the body frame)
  float newQw = qw * dqw - qx * dqx - qy * dqy - qz * dqz;
  float newQx = qw * dqx + qx * dqw + qy * dqz - qz * dqy;
  float newQy = qw * dqy - qx * dqz + qy * dqw + qz * dqx;
  float newQz = qw * dqz + qx * dqy - qy * dqx + qz * dqw;

  qw = newQw; qx = newQx; qy = newQy; qz = newQz;

  // Re-normalize - quaternions must stay unit length, and floating point
  // rounding drifts them away from that a tiny bit every update.
  float norm = sqrt(qw * qw + qx * qx + qy * qy + qz * qz);
  qw /= norm; qx /= norm; qy /= norm; qz /= norm;
}

// Convert the orientation quaternion to roll/pitch/yaw, for display only.
void quaternionToEuler(float &roll, float &pitch, float &yaw) {
  float sinr_cosp = 2 * (qw * qx + qy * qz);
  float cosr_cosp = 1 - 2 * (qx * qx + qy * qy);
  roll = atan2(sinr_cosp, cosr_cosp) * RAD_TO_DEG;

  float sinp = 2 * (qw * qy - qz * qx);
  float pitchRad;
  if (abs(sinp) >= 1)
    pitchRad = copysign(PI / 2, sinp);  // clamp at the singularity instead of NaN
  else
    pitchRad = asin(sinp);
  pitch = pitchRad * RAD_TO_DEG;

  float siny_cosp = 2 * (qw * qz + qx * qy);
  float cosy_cosp = 1 - 2 * (qy * qy + qz * qz);
  yaw = atan2(siny_cosp, cosy_cosp) * RAD_TO_DEG;
}

void setup() {
  Serial.begin(115200);
  delay(500);

  Wire.begin();
  delay(10);

  if (imu.begin(0x6B, Wire) == false) {
    Serial.println("LSM6DSO not detected. Check wiring.");
    while (1)
      ;
  }
  Serial.println("LSM6DSO found.");

  if (imu.initialize(BASIC_SETTINGS) == false) {
    Serial.println("Could not load settings.");
  }

  Serial.println("Calibrating tilt reference - hold still...");
  delay(500);

  float calAx = imu.readFloatAccelX();
  float calAy = imu.readFloatAccelY();
  float calAz = imu.readFloatAccelZ();
  float calMag = sqrt(calAx * calAx + calAy * calAy + calAz * calAz);
  refAx = calAx / calMag;
  refAy = calAy / calMag;
  refAz = calAz / calMag;

  Serial.println("Calibration done.");

  prevMillis = millis();
}

unsigned long lastPrintTime = millis();
int loopCount = 0;
int printFrequency = 10;

void loop() {
  float ax = imu.readFloatAccelX();
  float ay = imu.readFloatAccelY();
  float az = imu.readFloatAccelZ();

  float gx = imu.readFloatGyroX();
  float gy = imu.readFloatGyroY();
  float gz = imu.readFloatGyroZ();

  // Update the orientation quaternion over actual elapsed time.
  unsigned long now = millis();
  float dt = (now - prevMillis) / 1000.0;  // seconds
  prevMillis = now;

  updateOrientation(gx, gy, gz, dt);

  float roll, pitch, yaw;
  quaternionToEuler(roll, pitch, yaw);

  float tilt = tiltFromReference(ax, ay, az);

  unsigned long curTime = millis();
  if (curTime - lastPrintTime > 1000 / printFrequency) {
    // Single-line, dictionary-style output - handy for logging/plotting tools
    // that expect one record per line. time/dt are included so you can check
    // actual sample timing/rate rather than assuming it matches printFrequency.
    Serial.print("time : "); Serial.print(curTime); Serial.print(",");
    Serial.print("dt : "); Serial.print(dt, 4); Serial.print(",");
    Serial.print("ax : "); Serial.print(ax, 3); Serial.print(",");
    Serial.print("ay : "); Serial.print(ay, 3); Serial.print(",");
    Serial.print("az : "); Serial.print(az, 3); Serial.print(",");
    Serial.print("gx : "); Serial.print(gx, 2); Serial.print(",");
    Serial.print("gy : "); Serial.print(gy, 2); Serial.print(",");
    Serial.print("gz : "); Serial.print(gz, 2); Serial.print(",");
    Serial.print("roll : "); Serial.print(roll, 1); Serial.print(",");
    Serial.print("pitch : "); Serial.print(pitch, 1); Serial.print(",");
    Serial.print("yaw : "); Serial.print(yaw, 1); Serial.print(",");
    Serial.print("tilt : "); Serial.print(tilt, 1); Serial.print(",");
    Serial.print("loopFreq : "); Serial.println(printFrequency * loopCount);

    lastPrintTime = curTime;
    loopCount = 0;
  }

  loopCount++;

  // delay(200);
}