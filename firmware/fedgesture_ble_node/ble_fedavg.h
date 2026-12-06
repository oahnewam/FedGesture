#pragma once
#include <ArduinoBLE.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#include "config.h"
#include "mlp_trainer.h"

// Pure board-to-board BLE Federated Averaging (FedAvg) engine.
// Transfers 677 float32 model weights (2,708 bytes) in 170 x 20-byte safe binary chunks.
// Zero raw sensor data ever leaves either board.

constexpr int BLE_FLOATS_PER_CHUNK = 4;
constexpr int BLE_NUM_CHUNKS = (TOTAL_PARAMS + BLE_FLOATS_PER_CHUNK - 1) / BLE_FLOATS_PER_CHUNK; // 170

static const char* const FED_BLE_NAME      = "FedGesture-N2";
static const char* const FED_SERVICE_UUID  = "19b10010-e8f2-537e-4f6c-d104768a1214";
static const char* const FED_CTRL_UUID     = "19b10011-e8f2-537e-4f6c-d104768a1214";
static const char* const FED_UP_UUID       = "19b10012-e8f2-537e-4f6c-d104768a1214";
static const char* const FED_DOWN_UUID     = "19b10013-e8f2-537e-4f6c-d104768a1214";

constexpr uint8_t FED_CMD_META       = 0x01;
constexpr uint8_t FED_CMD_REQ_CHUNK  = 0x02;
constexpr uint8_t FED_CMD_BEGIN_DOWN = 0x03;
constexpr uint8_t FED_CMD_END_DOWN   = 0x04;
constexpr uint8_t FED_RSP_META       = 0x81;
constexpr uint8_t FED_RSP_DOWN_OK    = 0x84;
constexpr uint8_t FED_RSP_DOWN_ERR   = 0x85;

inline float bleWeightChecksum(const float w[TOTAL_PARAMS]) {
  double acc = 0.0;
  for (int i = 0; i < TOTAL_PARAMS; i++) {
    acc += (double)w[i] * (double)(1 + (i % 7));
  }
  return (float)acc;
}

inline void blePackChunk(uint8_t pkt[20], uint16_t seq, const float w[TOTAL_PARAMS]) {
  memset(pkt, 0, 20);
  int base = (int)seq * BLE_FLOATS_PER_CHUNK;
  int cnt = TOTAL_PARAMS - base;
  if (cnt > BLE_FLOATS_PER_CHUNK) cnt = BLE_FLOATS_PER_CHUNK;
  if (cnt < 0) cnt = 0;
  pkt[0] = (uint8_t)(seq & 0xFF);
  pkt[1] = (uint8_t)((seq >> 8) & 0xFF);
  pkt[2] = (uint8_t)cnt;
  pkt[3] = 0x5A;
  if (cnt > 0) memcpy(&pkt[4], &w[base], (size_t)cnt * sizeof(float));
}

inline bool bleUnpackChunk(const uint8_t pkt[20], uint16_t &seqOut, float w[TOTAL_PARAMS]) {
  if (pkt[3] != 0x5A) return false;
  uint16_t seq = (uint16_t)pkt[0] | ((uint16_t)pkt[1] << 8);
  uint8_t cnt = pkt[2];
  if (seq >= BLE_NUM_CHUNKS || cnt == 0 || cnt > BLE_FLOATS_PER_CHUNK) return false;
  int base = (int)seq * BLE_FLOATS_PER_CHUNK;
  if (base + cnt > TOTAL_PARAMS) return false;
  memcpy(&w[base], &pkt[4], (size_t)cnt * sizeof(float));
  seqOut = seq;
  return true;
}

// Shared static transfer buffers (only 5.4 KiB total, never on stack)
static float bleLocalFlat[TOTAL_PARAMS];
static float blePeerFlat[TOTAL_PARAMS];

#if NODE_ROLE_CENTRAL == 0
// ---- Peripheral (Board 2) GATT Objects ----
static BLEService fedBleService(FED_SERVICE_UUID);
static BLECharacteristic fedCtrlChar(FED_CTRL_UUID, BLERead | BLEWrite | BLENotify, 20);
static BLECharacteristic fedUpChar(FED_UP_UUID, BLERead | BLENotify, 20);
static BLECharacteristic fedDownChar(FED_DOWN_UUID, BLEWrite, 20);
static bool bleInitialized = false;

inline bool initBleSubsystem() {
  if (bleInitialized) return true;
  if (!BLE.begin()) return false;
  BLE.setLocalName(FED_BLE_NAME);
  BLE.setDeviceName(FED_BLE_NAME);
  BLE.setAdvertisedService(fedBleService);
  fedBleService.addCharacteristic(fedCtrlChar);
  fedBleService.addCharacteristic(fedUpChar);
  fedBleService.addCharacteristic(fedDownChar);
  BLE.addService(fedBleService);
  uint8_t zero[20] = {0};
  fedCtrlChar.writeValue(zero, 20);
  fedUpChar.writeValue(zero, 20);
  bleInitialized = true;
  return true;
}

// Advertises Board 2's trained weights until Board 1 completes one FedAvg exchange
// (or user sends 'STOP' over Serial / timeout expires).
inline bool runBleServeOnce(GestureMLP &model, int nTrainSamples, unsigned long waitTimeoutMs = 60000UL) {
  if (!initBleSubsystem()) {
    Serial.println(F("ERR BLE_INIT_FAILED"));
    return false;
  }

  model.exportWeights(bleLocalFlat);
  float mySum = bleWeightChecksum(bleLocalFlat);
  uint16_t myN = (nTrainSamples > 0) ? (uint16_t)nTrainSamples : 1;

  static bool rxSeen[BLE_NUM_CHUNKS];
  int rxCount = 0;
  bool completed = false;

  BLE.advertise();
  Serial.print(F("BLE_SERVE_WAIT name=")); Serial.print(FED_BLE_NAME);
  Serial.print(F(" n=")); Serial.print(myN);
  Serial.print(F(" sum=")); Serial.println(mySum, 4);

  unsigned long startMs = millis();
  while (!completed && (millis() - startMs < waitTimeoutMs)) {
    BLE.poll();

    // Allow manual abort from Serial Monitor
    if (Serial.available() > 0) {
      String s = Serial.readStringUntil('\n');
      s.trim();
      if (s.equalsIgnoreCase("STOP")) {
        Serial.println(F("OK BLE_SERVE_ABORTED"));
        break;
      }
    }

    BLEDevice central = BLE.central();
    if (!central) continue;

    Serial.print(F("BLE_CONNECTED peer=")); Serial.println(central.address());
    digitalWrite(LED_BUILTIN, HIGH);
    unsigned long xferStart = millis();

    while (central.connected()) {
      BLE.poll();
      bool finishDown = false;
      float expectedDownSum = 0.0f;

      if (fedCtrlChar.written()) {
        uint8_t cmd[20] = {0};
        int len = fedCtrlChar.readValue(cmd, 20);
        if (len >= 1) {
          if (cmd[0] == FED_CMD_META) {
            uint8_t rsp[20] = {0};
            rsp[0] = FED_RSP_META;
            rsp[1] = (uint8_t)(myN & 0xFF);
            rsp[2] = (uint8_t)((myN >> 8) & 0xFF);
            rsp[3] = (uint8_t)(BLE_NUM_CHUNKS & 0xFF);
            rsp[4] = (uint8_t)((BLE_NUM_CHUNKS >> 8) & 0xFF);
            memcpy(&rsp[8], &mySum, sizeof(float));
            fedCtrlChar.writeValue(rsp, 20);
          } else if (cmd[0] == FED_CMD_REQ_CHUNK && len >= 3) {
            uint16_t seq = (uint16_t)cmd[1] | ((uint16_t)cmd[2] << 8);
            if (seq < BLE_NUM_CHUNKS) {
              uint8_t pkt[20];
              blePackChunk(pkt, seq, bleLocalFlat);
              fedUpChar.writeValue(pkt, 20);
            }
          } else if (cmd[0] == FED_CMD_BEGIN_DOWN) {
            memset(rxSeen, 0, sizeof(rxSeen));
            rxCount = 0;
          } else if (cmd[0] == FED_CMD_END_DOWN && len >= 12) {
            memcpy(&expectedDownSum, &cmd[8], sizeof(float));
            finishDown = true;
          }
        }
      }

      if (fedDownChar.written()) {
        uint8_t pkt[20] = {0};
        int len = fedDownChar.readValue(pkt, 20);
        uint16_t seq = 0;
        if (len == 20 && bleUnpackChunk(pkt, seq, blePeerFlat)) {
          if (!rxSeen[seq]) {
            rxSeen[seq] = true;
            rxCount++;
          }
        }
      }

      // The final chunk and END_DOWN can both be pending in the same poll.
      if (finishDown) {
        float gotSum = bleWeightChecksum(blePeerFlat);
        bool ok = (rxCount == BLE_NUM_CHUNKS) && (fabsf(gotSum - expectedDownSum) < 1e-2f);
        if (ok) {
          model.importWeights(blePeerFlat);
          completed = true;
        }

        uint8_t rsp[20] = {0};
        rsp[0] = ok ? FED_RSP_DOWN_OK : FED_RSP_DOWN_ERR;
        memcpy(&rsp[8], &gotSum, sizeof(float));
        fedCtrlChar.writeValue(rsp, 20);

        if (ok) {
          unsigned long ms = millis() - xferStart;
          Serial.print(F("OK BLE_SERVE updated=1 ms=")); Serial.print(ms);
          Serial.print(F(" bytes_tx=")); Serial.print(TOTAL_PARAMS * 4);
          Serial.print(F(" bytes_rx=")); Serial.print(TOTAL_PARAMS * 4);
          Serial.print(F(" new_sum=")); Serial.println(gotSum, 4);
        } else {
          Serial.print(F("ERR BLE_SERVE checksum_or_chunks rx="));
          Serial.print(rxCount); Serial.print('/'); Serial.print(BLE_NUM_CHUNKS);
          Serial.print(F(" got=")); Serial.print(gotSum, 4);
          Serial.print(F(" exp=")); Serial.println(expectedDownSum, 4);
        }
      }
    }

    digitalWrite(LED_BUILTIN, LOW);
    if (completed) break;
  }

  BLE.stopAdvertise();
  if (!completed) {
    Serial.println(F("ERR BLE_SERVE timeout_or_aborted"));
  }
  return completed;
}

#else
// ---- Central (Board 1 — On-MCU FedAvg Aggregator) ----
static bool bleInitialized = false;

inline bool writeBleControl(BLEDevice &peripheral, BLECharacteristic &ctrlChar, const uint8_t cmd[20]) {
  if (ctrlChar.writeValue(cmd, 20)) return true;
  Serial.print(F("ERR BLE_FEDAVG control_write_failed cmd=0x")); Serial.println(cmd[0], HEX);
  peripheral.disconnect();
  digitalWrite(LED_BUILTIN, LOW);
  return false;
}

inline uint8_t readBleControlReply(BLEDevice &peripheral, BLECharacteristic &ctrlChar,
                                   uint8_t rsp[20], uint8_t expected, uint8_t rejected = 0) {
  // Read the stored response so it can still be recovered if a notification is missed.
  unsigned long start = millis();
  while (millis() - start < 3000UL && peripheral.connected()) {
    if (ctrlChar.readValue(rsp, 20) == 20 &&
        (rsp[0] == expected || (rejected && rsp[0] == rejected))) {
      return rsp[0];
    }
    delay(30);
  }
  return 0;
}

inline bool initBleSubsystem() {
  if (bleInitialized) return true;
  if (!BLE.begin()) return false;
  bleInitialized = true;
  return true;
}

// Scans for Board 2, pulls Board 2's weights + n2, runs sample-weighted FedAvg
// directly on Board 1, updates Board 1's model, and pushes global weights to Board 2.
inline bool runBleFedAvgRound(GestureMLP &model, int nLocalSamples) {
  if (!initBleSubsystem()) {
    Serial.println(F("ERR BLE_INIT_FAILED"));
    return false;
  }

  model.exportWeights(bleLocalFlat);
  uint16_t n1 = (nLocalSamples > 0) ? (uint16_t)nLocalSamples : 1;

  Serial.println(F("BLE_SCANNING service=FedGesture-N2 ..."));
  BLE.scanForUuid(FED_SERVICE_UUID);

  BLEDevice peripheral;
  unsigned long scanStart = millis();
  while (millis() - scanStart < 12000UL) {
    BLE.poll();
    peripheral = BLE.available();
    if (peripheral) break;
  }
  BLE.stopScan();

  if (!peripheral) {
    Serial.println(F("ERR BLE_FEDAVG peer_not_found (run BLE_SERVE on Board 2 first)"));
    return false;
  }

  unsigned long tStart = millis();
  if (!peripheral.connect() || !peripheral.discoverAttributes()) {
    Serial.println(F("ERR BLE_FEDAVG connect_or_discover_failed"));
    peripheral.disconnect();
    return false;
  }

  BLECharacteristic ctrlChar = peripheral.characteristic(FED_CTRL_UUID);
  BLECharacteristic upChar   = peripheral.characteristic(FED_UP_UUID);
  BLECharacteristic downChar = peripheral.characteristic(FED_DOWN_UUID);
  if (!ctrlChar || !upChar || !downChar) {
    Serial.println(F("ERR BLE_FEDAVG missing_characteristics"));
    peripheral.disconnect();
    return false;
  }

  upChar.subscribe();
  delay(80);
  BLE.poll();
  digitalWrite(LED_BUILTIN, HIGH);

  // 1. Fetch peer metadata
  uint8_t cmd[20] = {0};
  cmd[0] = FED_CMD_META;
  if (!writeBleControl(peripheral, ctrlChar, cmd)) return false;

  uint8_t rsp[20] = {0};
  if (!readBleControlReply(peripheral, ctrlChar, rsp, FED_RSP_META)) {
    Serial.println(F("ERR BLE_FEDAVG meta_timeout"));
    peripheral.disconnect();
    digitalWrite(LED_BUILTIN, LOW);
    return false;
  }
  uint16_t n2 = (uint16_t)rsp[1] | ((uint16_t)rsp[2] << 8);
  float expPeerSum = 0.0f;
  memcpy(&expPeerSum, &rsp[8], sizeof(float));

  // 2. Pull 170 chunks from Board 2
  unsigned long tUp0 = millis();
  int retries = 0;
  for (uint16_t seq = 0; seq < BLE_NUM_CHUNKS; seq++) {
    bool ok = false;
    for (int attempt = 0; attempt < 5 && !ok; attempt++) {
      if (attempt > 0) retries++;
      uint8_t req[20] = {0};
      req[0] = FED_CMD_REQ_CHUNK;
      req[1] = (uint8_t)(seq & 0xFF);
      req[2] = (uint8_t)((seq >> 8) & 0xFF);
      ctrlChar.writeValue(req, 20);

      unsigned long w0 = millis();
      while (millis() - w0 < 250UL) {
        BLE.poll();
        if (upChar.valueUpdated()) {
          uint8_t pkt[20] = {0};
          upChar.readValue(pkt, 20);
          uint16_t rxSeq = 0xFFFF;
          if (bleUnpackChunk(pkt, rxSeq, blePeerFlat) && rxSeq == seq) {
            ok = true;
            break;
          }
        }
      }
      if (!ok) {
        uint8_t pkt[20] = {0};
        if (upChar.readValue(pkt, 20) == 20) {
          uint16_t rxSeq = 0xFFFF;
          if (bleUnpackChunk(pkt, rxSeq, blePeerFlat) && rxSeq == seq) {
            ok = true;
          }
        }
      }
    }
    if (!ok) {
      Serial.print(F("ERR BLE_FEDAVG uplink_failed seq=")); Serial.println(seq);
      peripheral.disconnect();
      digitalWrite(LED_BUILTIN, LOW);
      return false;
    }
  }
  unsigned long upMs = millis() - tUp0;
  float gotPeerSum = bleWeightChecksum(blePeerFlat);
  if (fabsf(gotPeerSum - expPeerSum) > 1e-2f) {
    Serial.print(F("ERR BLE_FEDAVG peer_checksum_mismatch got=")); Serial.print(gotPeerSum, 4);
    Serial.print(F(" exp=")); Serial.println(expPeerSum, 4);
    peripheral.disconnect();
    digitalWrite(LED_BUILTIN, LOW);
    return false;
  }

  // 3. Sample-weighted FedAvg directly on Board 1 MCU
  float alpha1 = (float)n1 / (float)(n1 + n2);
  float alpha2 = (float)n2 / (float)(n1 + n2);
  for (int i = 0; i < TOTAL_PARAMS; i++) {
    bleLocalFlat[i] = alpha1 * bleLocalFlat[i] + alpha2 * blePeerFlat[i];
  }
  float aggSum = bleWeightChecksum(bleLocalFlat);

  // 4. Push global weights back to Board 2
  unsigned long tDown0 = millis();
  memset(cmd, 0, 20);
  cmd[0] = FED_CMD_BEGIN_DOWN;
  if (!writeBleControl(peripheral, ctrlChar, cmd)) return false;

  for (uint16_t seq = 0; seq < BLE_NUM_CHUNKS; seq++) {
    uint8_t pkt[20];
    blePackChunk(pkt, seq, bleLocalFlat);
    if (!downChar.writeValue(pkt, 20)) {
      Serial.print(F("ERR BLE_FEDAVG downlink_failed seq=")); Serial.println(seq);
      peripheral.disconnect();
      digitalWrite(LED_BUILTIN, LOW);
      return false;
    }
    BLE.poll();
  }

  memset(cmd, 0, 20);
  cmd[0] = FED_CMD_END_DOWN;
  memcpy(&cmd[8], &aggSum, sizeof(float));
  if (!writeBleControl(peripheral, ctrlChar, cmd)) return false;

  uint8_t downReply = readBleControlReply(peripheral, ctrlChar, rsp, FED_RSP_DOWN_OK, FED_RSP_DOWN_ERR);
  unsigned long downMs = millis() - tDown0;
  unsigned long totalMs = millis() - tStart;

  delay(60);
  BLE.poll();
  peripheral.disconnect();
  digitalWrite(LED_BUILTIN, LOW);

  if (downReply == FED_RSP_DOWN_ERR) {
    float peerSum = 0.0f;
    memcpy(&peerSum, &rsp[8], sizeof(float));
    Serial.print(F("ERR BLE_FEDAVG peer_downlink_rejected got=")); Serial.print(peerSum, 4);
    Serial.print(F(" exp=")); Serial.println(aggSum, 4);
    return false;
  }
  if (downReply != FED_RSP_DOWN_OK) {
    Serial.println(F("ERR BLE_FEDAVG peer_downlink_ack_timeout"));
    return false;
  }
  model.importWeights(bleLocalFlat);

  Serial.print(F("OK BLE_FEDAVG n1=")); Serial.print(n1);
  Serial.print(F(" n2=")); Serial.print(n2);
  Serial.print(F(" up_ms=")); Serial.print(upMs);
  Serial.print(F(" down_ms=")); Serial.print(downMs);
  Serial.print(F(" total_ms=")); Serial.print(totalMs);
  Serial.print(F(" retries=")); Serial.print(retries);
  Serial.print(F(" bytes=")); Serial.print(TOTAL_PARAMS * 4 * 2);
  Serial.print(F(" global_sum=")); Serial.println(aggSum, 4);
  return true;
}
#endif
