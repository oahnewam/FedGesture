/*
 * FedGesture Node Firmware (Main Entry)
 * Target: Arduino Nano 33 BLE Sense (LSM9DS1 6-axis IMU)
 *
 * Modules:
 *   - config.h      : Dimensions, classes, hyperparameters
 *   - features.h    : 6-axis IMU temporal resampling -> 36-D feature vector
 *   - mlp_trainer.h : Pure C++ on-device MLP training & inference
 *   - protocol.h    : Serial/BLE command & FedAvg weight synchronization
 */

#include <Arduino_LSM9DS1.h>
#include "config.h"
#include "features.h"
#include "mlp_trainer.h"
#include "protocol.h"

GestureMLP model;

void setup() {
  pinMode(LED_BUILTIN, OUTPUT);
  Serial.begin(SERIAL_BAUD);
  while (!Serial) delay(10);

  if (!IMU.begin()) {
    Serial.println(F("ERROR: Failed to initialize LSM9DS1 IMU."));
    while (true) delay(500);
  }

  Serial.print(F("OK READY FedGesture PARAMS="));
  Serial.println(TOTAL_PARAMS);
}

void loop() {
  // TODO: Implement command parser (docs/protocol.md) and gesture capture state machine
}
