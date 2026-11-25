/*
 * FedGesture Step 0 — 6-Axis IMU Signal & Gesture Trigger Check
 * Target: Arduino Nano 33 BLE Sense (LSM9DS1)
 *
 * Streams live accel + gyro magnitude to verify motion trigger threshold
 * before full data collection and on-device training.
 */

#include <Arduino_LSM9DS1.h>
#include <math.h>

constexpr unsigned long SERIAL_BAUD = 115200;

void setup() {
  pinMode(LED_BUILTIN, OUTPUT);
  Serial.begin(SERIAL_BAUD);
  while (!Serial) delay(10);

  if (!IMU.begin()) {
    Serial.println(F("ERROR: LSM9DS1 init failed!"));
    while (true) delay(500);
  }

  Serial.print(F("Accel ODR (Hz): ")); Serial.println(IMU.accelerationSampleRate());
  Serial.print(F("Gyro  ODR (Hz): ")); Serial.println(IMU.gyroscopeSampleRate());
  Serial.println(F("ax,ay,az,gx,gy,gz"));
}

void loop() {
  if (IMU.accelerationAvailable() && IMU.gyroscopeAvailable()) {
    float ax, ay, az, gx, gy, gz;
    IMU.readAcceleration(ax, ay, az);
    IMU.readGyroscope(gx, gy, gz);

    float gyroMag = sqrtf(gx * gx + gy * gy + gz * gz);
    digitalWrite(LED_BUILTIN, (gyroMag > 120.0f) ? HIGH : LOW);

    Serial.print(ax, 3); Serial.print(',');
    Serial.print(ay, 3); Serial.print(',');
    Serial.print(az, 3); Serial.print(',');
    Serial.print(gx, 1); Serial.print(',');
    Serial.print(gy, 1); Serial.print(',');
    Serial.println(gz, 1);
  }
}
