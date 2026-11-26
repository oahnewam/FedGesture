/*
 * FedGesture Stage 0 — 6-Axis IMU Signal, Trigger & Duration Diagnostic
 * Board: Arduino Nano 33 BLE Sense (Rev1: Arduino_LSM9DS1)
 *
 * Purpose (Stage 0):
 *   1. Verify real Accel + Gyro sampling rate (Measured ODR).
 *   2. Measure actual gesture duration (ms & frames), peak accel change (g),
 *      and peak angular velocity (deg/s) for all 5 target gestures.
 *   3. Visually inspect clean waveforms in Serial Plotter (separated by scale).
 *
 * Serial Monitor / Plotter Baud Rate: 115200
 * Commands:
 *   's' -> Summary mode (prints Duration, Frames, Peak_dA, Peak_Gyro per gesture) [Default]
 *   'a' -> Plotter mode: Accelerometer only (ax, ay, az in g)
 *   'g' -> Plotter mode: Gyroscope only (gx, gy, gz in deg/s)
 *   'm' -> Plotter mode: Motion trigger score (dA*200, gyroMag, gyroThresh)
 *   'r' -> Print measured ODR & static gyro offset
 */

#include <Arduino_LSM9DS1.h>
#include <math.h>

// ---- Configuration ----
constexpr unsigned long SERIAL_BAUD = 115200;
constexpr float ACC_TRIG_G = 0.45f;        // | |a| - 1g | trigger threshold
constexpr float GYRO_TRIG_DPS = 110.0f;    // |gyro| trigger threshold (deg/s)
constexpr float ACC_KEEP_G = 0.20f;        // Keep-alive threshold while gesture continues
constexpr float GYRO_KEEP_DPS = 45.0f;
constexpr unsigned long END_SILENCE_MS = 150;
constexpr unsigned long MAX_GESTURE_MS = 1500;
constexpr unsigned long COOLDOWN_MS = 300;

enum Mode { MODE_SUMMARY = 0, MODE_PLOT_ACC, MODE_PLOT_GYRO, MODE_PLOT_MOTION };
Mode mode = MODE_SUMMARY;

// Static gyro bias (calibrated while still)
float gBiasX = 0.0f, gBiasY = 0.0f, gBiasZ = 0.0f;

// Measured ODR
unsigned long odrStartUs = 0;
unsigned long odrCount = 0;
float measuredHz = 0.0f;

// Gesture tracking
bool inGesture = false;
int gestureId = 0;
unsigned long gStartMs = 0;
unsigned long lastActiveMs = 0;
unsigned long cooldownUntilMs = 0;
int gFrames = 0;
float peakDa = 0.0f;
float peakGyro = 0.0f;
float maxAbsAx = 0.0f, maxAbsAy = 0.0f, maxAbsAz = 0.0f;
float maxAbsGx = 0.0f, maxAbsGy = 0.0f, maxAbsGz = 0.0f;
bool clipped = false;

void printStats() {
  Serial.println(F("------------------------------------------------------------"));
  Serial.print(F("Reported ODR : Acc="));
  Serial.print(IMU.accelerationSampleRate(), 1);
  Serial.print(F(" Hz, Gyro="));
  Serial.print(IMU.gyroscopeSampleRate(), 1);
  Serial.println(F(" Hz"));
  Serial.print(F("Measured ODR : "));
  Serial.print(measuredHz, 1);
  Serial.println(F(" Hz (paired 6-axis frames)"));
  Serial.print(F("Gyro Bias    : X="));
  Serial.print(gBiasX, 2); Serial.print(F(" Y="));
  Serial.print(gBiasY, 2); Serial.print(F(" Z="));
  Serial.print(gBiasZ, 2); Serial.println(F(" deg/s"));
  Serial.print(F("Triggers     : dA > "));
  Serial.print(ACC_TRIG_G, 2);
  Serial.print(F(" g  OR  gyroMag > "));
  Serial.print(GYRO_TRIG_DPS, 0);
  Serial.println(F(" deg/s"));
  Serial.println(F("Commands: [s]=Summary [a]=PlotAcc [g]=PlotGyro [m]=PlotTrig [r]=Stats"));
  Serial.println(F("------------------------------------------------------------"));
}

void calibrateGyroBias() {
  Serial.println(F("\n[Calibrating] Hold or place the board completely still (~2 s)..."));
  float sx = 0.0f, sy = 0.0f, sz = 0.0f;
  int cnt = 0;
  unsigned long t0 = micros();
  while (cnt < 200) {
    if (IMU.accelerationAvailable() && IMU.gyroscopeAvailable()) {
      float ax, ay, az, gx, gy, gz;
      IMU.readAcceleration(ax, ay, az);
      IMU.readGyroscope(gx, gy, gz);
      sx += gx; sy += gy; sz += gz;
      cnt++;
    }
  }
  unsigned long dtUs = micros() - t0;
  if (dtUs > 0) measuredHz = (cnt * 1000000.0f) / (float)dtUs;
  gBiasX = sx / cnt;
  gBiasY = sy / cnt;
  gBiasZ = sz / cnt;

  printStats();
  Serial.println(F("Ready! Perform gestures now (LED turns ON while motion is captured)."));
  Serial.println(F("ID\tDur_ms\tFrames\tPeak_dA\tPeak_G\tDomAcc\tDomGyr\tClip"));
}

void handleCommands() {
  while (Serial.available() > 0) {
    char c = Serial.read();
    if (c == 's' || c == 'S') {
      mode = MODE_SUMMARY;
      inGesture = false;
      digitalWrite(LED_BUILTIN, LOW);
      Serial.println(F("\n[Mode: Summary]"));
      Serial.println(F("ID\tDur_ms\tFrames\tPeak_dA\tPeak_G\tDomAcc\tDomGyr\tClip"));
    } else if (c == 'a' || c == 'A') {
      mode = MODE_PLOT_ACC;
      inGesture = false;
    } else if (c == 'g' || c == 'G') {
      mode = MODE_PLOT_GYRO;
      inGesture = false;
    } else if (c == 'm' || c == 'M') {
      mode = MODE_PLOT_MOTION;
      inGesture = false;
    } else if (c == 'r' || c == 'R') {
      if (mode == MODE_SUMMARY) printStats();
    } else if (c == 'c' || c == 'C') {
      mode = MODE_SUMMARY;
      calibrateGyroBias();
    }
  }
}

char dominantAxis(float x, float y, float z) {
  if (x >= y && x >= z) return 'X';
  if (y >= x && y >= z) return 'Y';
  return 'Z';
}

void setup() {
  pinMode(LED_BUILTIN, OUTPUT);
  digitalWrite(LED_BUILTIN, LOW);

  Serial.begin(SERIAL_BAUD);
  while (!Serial) delay(10);
  delay(400);

  Serial.println(F("============================================================"));
  Serial.println(F("  FedGesture Stage 0 — 6-Axis IMU Signal & Trigger Check"));
  Serial.println(F("============================================================"));

  if (!IMU.begin()) {
    Serial.println(F("ERROR: LSM9DS1 init failed!"));
    while (true) {
      digitalWrite(LED_BUILTIN, HIGH); delay(200);
      digitalWrite(LED_BUILTIN, LOW);  delay(200);
    }
  }

  calibrateGyroBias();
  odrStartUs = micros();
  odrCount = 0;
}

void loop() {
  handleCommands();

  if (!IMU.accelerationAvailable() || !IMU.gyroscopeAvailable()) {
    return;
  }

  float ax, ay, az, gx, gy, gz;
  IMU.readAcceleration(ax, ay, az);
  IMU.readGyroscope(gx, gy, gz);

  // Remove static gyro bias
  gx -= gBiasX;
  gy -= gBiasY;
  gz -= gBiasZ;

  // Live ODR measurement every 2 seconds
  odrCount++;
  unsigned long nowUs = micros();
  if (nowUs - odrStartUs >= 2000000UL) {
    measuredHz = (odrCount * 1000000.0f) / (float)(nowUs - odrStartUs);
    odrCount = 0;
    odrStartUs = nowUs;
  }

  // Orientation-independent motion magnitudes
  float accMag = sqrtf(ax * ax + ay * ay + az * az);
  float dA = fabsf(accMag - 1.0f);
  float gyroMag = sqrtf(gx * gx + gy * gy + gz * gz);

  // ---- Plotter Modes ----
  if (mode == MODE_PLOT_ACC) {
    Serial.print(F("ax:")); Serial.print(ax, 3);
    Serial.print(F(",ay:")); Serial.print(ay, 3);
    Serial.print(F(",az:")); Serial.println(az, 3);
    return;
  }
  if (mode == MODE_PLOT_GYRO) {
    Serial.print(F("gx:")); Serial.print(gx, 1);
    Serial.print(F(",gy:")); Serial.print(gy, 1);
    Serial.print(F(",gz:")); Serial.println(gz, 1);
    return;
  }
  if (mode == MODE_PLOT_MOTION) {
    Serial.print(F("dA_x200:")); Serial.print(dA * 200.0f, 1);
    Serial.print(F(",gyroMag:")); Serial.print(gyroMag, 1);
    Serial.print(F(",gThresh:")); Serial.println(GYRO_TRIG_DPS, 1);
    return;
  }

  // ---- Summary Mode ----
  unsigned long nowMs = millis();
  bool triggered = (dA > ACC_TRIG_G) || (gyroMag > GYRO_TRIG_DPS);
  bool stillActive = (dA > ACC_KEEP_G) || (gyroMag > GYRO_KEEP_DPS);

  if (!inGesture) {
    if (nowMs >= cooldownUntilMs && triggered) {
      inGesture = true;
      gestureId++;
      gStartMs = nowMs;
      lastActiveMs = nowMs;
      gFrames = 1;
      peakDa = dA;
      peakGyro = gyroMag;
      maxAbsAx = fabsf(ax); maxAbsAy = fabsf(ay); maxAbsAz = fabsf(az);
      maxAbsGx = fabsf(gx); maxAbsGy = fabsf(gy); maxAbsGz = fabsf(gz);
      clipped = (fabsf(ax) > 3.85f || fabsf(ay) > 3.85f || fabsf(az) > 3.85f ||
                 fabsf(gx) > 1900.0f || fabsf(gy) > 1900.0f || fabsf(gz) > 1900.0f);
      digitalWrite(LED_BUILTIN, HIGH);
    }
  } else {
    gFrames++;
    if (dA > peakDa) peakDa = dA;
    if (gyroMag > peakGyro) peakGyro = gyroMag;
    if (fabsf(ax) > maxAbsAx) maxAbsAx = fabsf(ax);
    if (fabsf(ay) > maxAbsAy) maxAbsAy = fabsf(ay);
    if (fabsf(az) > maxAbsAz) maxAbsAz = fabsf(az);
    if (fabsf(gx) > maxAbsGx) maxAbsGx = fabsf(gx);
    if (fabsf(gy) > maxAbsGy) maxAbsGy = fabsf(gy);
    if (fabsf(gz) > maxAbsGz) maxAbsGz = fabsf(gz);
    if (fabsf(ax) > 3.85f || fabsf(ay) > 3.85f || fabsf(az) > 3.85f ||
        fabsf(gx) > 1900.0f || fabsf(gy) > 1900.0f || fabsf(gz) > 1900.0f) {
      clipped = true;
    }

    if (stillActive) {
      lastActiveMs = nowMs;
    }

    bool endedBySilence = (nowMs - lastActiveMs >= END_SILENCE_MS);
    bool endedByMax = (nowMs - gStartMs >= MAX_GESTURE_MS);

    if (endedBySilence || endedByMax) {
      unsigned long activeDur = (lastActiveMs >= gStartMs) ? (lastActiveMs - gStartMs) : 0;
      Serial.print(gestureId); Serial.print('\t');
      Serial.print(activeDur); Serial.print('\t');
      Serial.print(gFrames); Serial.print('\t');
      Serial.print(peakDa, 2); Serial.print('\t');
      Serial.print(peakGyro, 0); Serial.print('\t');
      Serial.print(dominantAxis(maxAbsAx, maxAbsAy, maxAbsAz)); Serial.print('\t');
      Serial.print(dominantAxis(maxAbsGx, maxAbsGy, maxAbsGz)); Serial.print('\t');
      Serial.println(clipped ? F("YES") : F("no"));

      inGesture = false;
      digitalWrite(LED_BUILTIN, LOW);
      cooldownUntilMs = nowMs + COOLDOWN_MS;
    }
  }
}
