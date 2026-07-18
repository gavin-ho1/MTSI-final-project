/*
  Read the LSM6DSO over I2C, print accel/gyro to Serial, and track angular
  position.

  Requires: "SparkFun Qwiic 6Dof - LSM6DSO" library (Library Manager - search
  "LSM6DSO").

  The LSM6DSO only gives you raw accel + gyro - it has no onboard fusion
  processor (unlike the BNO086 we looked at earlier), so "angular position"
  has to be computed here:

  - roll, pitch, tilt: computed fresh every loop from the current
    accelerometer reading, corrected for the board's mounting angle (see
    below). Since gravity always points the same way regardless of when/
    where the sensor is powered on, these are ABSOLUTE, provided the one
    assumption below holds. Tradeoff: these only mean something when the
    sensor isn't accelerating hard - during fast motion the accelerometer is
    reading real movement on top of gravity, not gravity alone, so these get
    noisy/meaningless in that case. They also can't give you yaw - gravity
    carries zero information about heading, so that still needs a
    magnetometer.

    MOUNTING CORRECTION: the board can be screwed in at any angle relative to
    the car (in this build, mounted on its side), so raw ax/ay/az don't read
    (0, 0, g) when the car is level - some other fixed combination does,
    depending on the mounting. Since that mounting angle is a fixed physical
    property that never changes between power cycles, it only needs to be
    captured ONCE, at startup - assuming the car is sitting flat/level and
    stationary during that boot window (same assumption as before, just used
    differently: this is "capture what level looks like," not "capture
    whatever pose we happened to start in"). That captured vector is used to
    build a correction rotation (mountingCorrection, a quaternion) which maps
    it to true "up" - applied to every subsequent accel reading before the
    roll/pitch/tilt math, so the output is correct for THIS mounting angle on
    every future boot, as long as the car is level at power-on.

  - yaw: tracked as part of a gyro-integrated orientation QUATERNION
    (qw, qx, qy, qz), updated every loop from the current angular velocity
    and elapsed time. Responds instantly to any rotation, and unlike
    separately integrating Euler angles, a quaternion has no singular
    orientation - it can't gimbal lock. It still drifts over time since
    small bias errors keep adding up - fine for watching a short event, not
    reliable for long-term absolute heading (that would need a
    magnetometer). Yaw is only derived from the quaternion at print time,
    for a human-readable display - that conversion step has a singularity at
    pitch = +/-90 deg, but that only affects the printed yaw number, not the
    underlying qw/qx/qy/qz state. Like any gyro-only yaw, this is relative
    to whatever heading the car was pointed at boot, not true north.
*/

#include <Wire.h>
#include "SparkFunLSM6DSO.h"

LSM6DSO imu;  // default I2C address 0x6B (alternate 0x6A via the board's address jumper)

// Orientation quaternion (w, x, y, z), initialized to identity (no rotation).
// Only used to derive yaw at print time - see note above.
float qw = 1, qx = 0, qy = 0, qz = 0;
unsigned long prevMillis = 0;

// Mounting-correction quaternion (w, x, y, z), computed once in setup() from
// the startup gravity reading. Rotates a raw accel vector into "level" frame.
float mcw = 1, mcx = 0, mcy = 0, mcz = 0;

// Builds the shortest-arc quaternion that rotates vector `from` onto vector `to`
// (both assumed already normalized). Used once, in setup().
void quaternionBetweenVectors(float fx, float fy, float fz,
                               float tx, float ty, float tz,
                               float &qwOut, float &qxOut, float &qyOut, float &qzOut) {
  float dot = fx * tx + fy * ty + fz * tz;

  if (dot > 0.999999) {
    // Vectors already (nearly) aligned - identity rotation
    qwOut = 1; qxOut = 0; qyOut = 0; qzOut = 0;
    return;
  }

  if (dot < -0.999999) {
    // Vectors point opposite directions - rotate 180 deg about any axis
    // perpendicular to `from`
    float ax_ = (abs(fx) < 0.9) ? 1 : 0;
    float ay_ = (abs(fx) < 0.9) ? 0 : 1;
    float px = fy * 0 - fz * ay_;
    float py = fz * ax_ - fx * 0;
    float pz = fx * ay_ - fy * ax_;
    float pmag = sqrt(px * px + py * py + pz * pz);
    qwOut = 0; qxOut = px / pmag; qyOut = py / pmag; qzOut = pz / pmag;
    return;
  }

  // Standard shortest-arc formula: axis = from x to, w = 1 + dot, then normalize
  float cx = fy * tz - fz * ty;
  float cy = fz * tx - fx * tz;
  float cz = fx * ty - fy * tx;

  qwOut = 1 + dot;
  qxOut = cx;
  qyOut = cy;
  qzOut = cz;

  float norm = sqrt(qwOut * qwOut + qxOut * qxOut + qyOut * qyOut + qzOut * qzOut);
  qwOut /= norm; qxOut /= norm; qyOut /= norm; qzOut /= norm;
}

// Rotates vector (vx, vy, vz) by quaternion (qw, qx, qy, qz).
void rotateVectorByQuaternion(float vx, float vy, float vz,
                               float qwR, float qxR, float qyR, float qzR,
                               float &outX, float &outY, float &outZ) {
  // t = 2 * cross(q.xyz, v)
  float tx = 2 * (qyR * vz - qzR * vy);
  float ty = 2 * (qzR * vx - qxR * vz);
  float tz = 2 * (qxR * vy - qyR * vx);

  // v' = v + qw * t + cross(q.xyz, t)
  outX = vx + qwR * tx + (qyR * tz - qzR * ty);
  outY = vy + qwR * ty + (qzR * tx - qxR * tz);
  outZ = vz + qwR * tz + (qxR * ty - qyR * tx);
}

// Absolute roll/pitch/tilt from a mounting-corrected ("leveled") accel vector.
// Standard convention: roll = tilt about the X axis, pitch = tilt about Y.
void leveledAccelToTilt(float ax, float ay, float az, float &rollOut, float &pitchOut, float &tiltOut) {
  float leveledX, leveledY, leveledZ;
  rotateVectorByQuaternion(ax, ay, az, mcw, mcx, mcy, mcz, leveledX, leveledY, leveledZ);

  rollOut  = atan2(leveledY, leveledZ) * RAD_TO_DEG;
  pitchOut = atan2(-leveledX, sqrt(leveledY * leveledY + leveledZ * leveledZ)) * RAD_TO_DEG;

  float mag = sqrt(leveledX * leveledX + leveledY * leveledY + leveledZ * leveledZ);
  if (mag < 0.01) {
    tiltOut = 0;
    return;
  }
  float dot = constrain(leveledZ / mag, -1.0, 1.0);
  tiltOut = acos(dot) * RAD_TO_DEG;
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

// Extract yaw from the orientation quaternion, for display only.
float quaternionToYaw() {
  float siny_cosp = 2 * (qw * qz + qx * qy);
  float cosy_cosp = 1 - 2 * (qy * qy + qz * qz);
  return atan2(siny_cosp, cosy_cosp) * RAD_TO_DEG;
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

  Serial.println("Calibrating mounting angle - hold level and still...");
  delay(500);

  float calAx = imu.readFloatAccelX();
  float calAy = imu.readFloatAccelY();
  float calAz = imu.readFloatAccelZ();
  float calMag = sqrt(calAx * calAx + calAy * calAy + calAz * calAz);
  float refAx = calAx / calMag;
  float refAy = calAy / calMag;
  float refAz = calAz / calMag;

  // Build the correction that rotates this startup vector onto true "up" (0,0,1)
  quaternionBetweenVectors(refAx, refAy, refAz, 0, 0, 1, mcw, mcx, mcy, mcz);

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

  // Update the orientation quaternion over actual elapsed time (used for yaw only).
  unsigned long now = millis();
  float dt = (now - prevMillis) / 1000.0;  // seconds
  prevMillis = now;

  updateOrientation(gx, gy, gz, dt);
  float yaw = quaternionToYaw();

  // Absolute, mounting-corrected roll/pitch/tilt, computed fresh every loop.
  float roll, pitch, tilt;
  leveledAccelToTilt(ax, ay, az, roll, pitch, tilt);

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