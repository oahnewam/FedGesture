#pragma once
#include <Arduino.h>
#include <stdlib.h>
#include "config.h"
#include "mlp_trainer.h"

// Serial weight synchronization helpers matching docs/protocol.md.
// Uses static float buffer to keep Mbed OS stack usage minimal.

constexpr int WEIGHTS_PER_LINE = 16;

inline float computeWeightChecksum(const float buf[TOTAL_PARAMS]) {
  double s = 0.0;
  for (int i = 0; i < TOTAL_PARAMS; i++) {
    s += (double)buf[i];
  }
  return (float)s;
}

inline void sendWeightsSerial(const GestureMLP &model, int nTrainSamples) {
  static float flat[TOTAL_PARAMS];
  model.exportWeights(flat);
  float csum = computeWeightChecksum(flat);

  Serial.print(F("WEIGHTS_BEGIN n="));
  Serial.print(nTrainSamples);
  Serial.print(F(" len="));
  Serial.println(TOTAL_PARAMS);

  for (int i = 0; i < TOTAL_PARAMS; i++) {
    Serial.print(flat[i], 6);
    if ((i + 1) % WEIGHTS_PER_LINE == 0 || i == TOTAL_PARAMS - 1) {
      Serial.println();
    } else {
      Serial.print(',');
    }
  }

  Serial.print(F("WEIGHTS_END sum="));
  Serial.println(csum, 4);
}

// Reads TOTAL_PARAMS comma/whitespace-separated floats from Serial with timeout.
// Returns true on success and imports weights into model (clearing momentum).
inline bool recvWeightsSerial(GestureMLP &model, float &outChecksum, unsigned long timeoutMs = 15000UL) {
  static float flat[TOTAL_PARAMS];
  char token[32];
  int tokLen = 0;
  int count = 0;
  unsigned long lastRx = millis();

  Serial.println(F("READY_WEIGHTS"));

  while (count < TOTAL_PARAMS) {
    if (millis() - lastRx > timeoutMs) {
      return false;
    }
    if (Serial.available() > 0) {
      char c = (char)Serial.read();
      lastRx = millis();
      if (c == ',' || c == '\n' || c == '\r' || c == ' ' || c == '\t') {
        if (tokLen > 0) {
          token[tokLen] = '\0';
          flat[count++] = (float)atof(token);
          tokLen = 0;
        }
      } else if (tokLen < (int)sizeof(token) - 1) {
        token[tokLen++] = c;
      }
    }
  }

  // Drain trailing newline/whitespace quickly
  unsigned long drainEnd = millis() + 20;
  while (millis() < drainEnd) {
    while (Serial.available() > 0) Serial.read();
  }

  model.importWeights(flat);
  outChecksum = computeWeightChecksum(flat);
  return true;
}

// Reads NUM_FEATS (36) comma/whitespace-separated floats from Serial into featOut.
// Uses handshake ("READY_SAMPLE") to prevent USB RX buffer overflow during batch loading.
inline bool recvSampleSerial(float featOut[NUM_FEATS], unsigned long timeoutMs = 5000UL) {
  char token[32];
  int tokLen = 0;
  int count = 0;
  unsigned long lastRx = millis();

  Serial.println(F("READY_SAMPLE"));

  while (count < NUM_FEATS) {
    if (millis() - lastRx > timeoutMs) {
      return false;
    }
    if (Serial.available() > 0) {
      char c = (char)Serial.read();
      lastRx = millis();
      if (c == ',' || c == '\n' || c == '\r' || c == ' ' || c == '\t') {
        if (tokLen > 0) {
          token[tokLen] = '\0';
          featOut[count++] = (float)atof(token);
          tokLen = 0;
        }
      } else if (tokLen < (int)sizeof(token) - 1) {
        token[tokLen++] = c;
      }
    }
  }

  unsigned long drainEnd = millis() + 5;
  while (millis() < drainEnd) {
    while (Serial.available() > 0) Serial.read();
  }
  return true;
}
