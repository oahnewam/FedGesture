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

// Fixed 20-byte wire format. Offsets describe the binary protocol, not C++ struct layout.
constexpr int BLE_PACKET_SIZE = 20;
constexpr int BLE_CHUNK_SEQUENCE_OFFSET = 0;
constexpr int BLE_CHUNK_COUNT_OFFSET = 2;
constexpr int BLE_CHUNK_MARKER_OFFSET = 3;
constexpr int BLE_CHUNK_HEADER_SIZE = 4;
constexpr uint8_t BLE_CHUNK_MARKER = 0x5A;

constexpr int BLE_CONTROL_OPCODE_OFFSET = 0;
constexpr int BLE_REQUEST_SEQUENCE_OFFSET = 1;
constexpr int BLE_META_SAMPLE_COUNT_OFFSET = 1;
constexpr int BLE_META_CHUNK_COUNT_OFFSET = 3;
constexpr int BLE_CONTROL_CHECKSUM_OFFSET = 8;
constexpr int BLE_SEQUENCE_BYTES = 2;
constexpr int BLE_CHECKSUM_BYTES = 4;
constexpr int BLE_WEIGHT_BYTES = 4;
constexpr uint16_t BLE_INVALID_SEQUENCE = 0xFFFF;
constexpr int BLE_CHECKSUM_PERIOD = 7;
constexpr float BLE_CHECKSUM_TOLERANCE = 1e-2f;

constexpr unsigned long BLE_SERVE_TIMEOUT_MS = 60000UL;
constexpr unsigned long BLE_SCAN_TIMEOUT_MS = 12000UL;
constexpr unsigned long BLE_CONTROL_TIMEOUT_MS = 3000UL;
constexpr unsigned long BLE_CHUNK_TIMEOUT_MS = 250UL;
constexpr unsigned long BLE_CONTROL_POLL_MS = 30;
constexpr unsigned long BLE_SUBSCRIPTION_SETTLE_MS = 80;
constexpr unsigned long BLE_DISCONNECT_SETTLE_MS = 60;
constexpr int BLE_CHUNK_MAX_ATTEMPTS = 5;

static_assert(sizeof(float) == BLE_WEIGHT_BYTES, "BLE weights require float32");
constexpr int BLE_MODEL_BYTES = TOTAL_PARAMS * BLE_WEIGHT_BYTES;

constexpr int BLE_FLOATS_PER_CHUNK = (BLE_PACKET_SIZE - BLE_CHUNK_HEADER_SIZE) / BLE_WEIGHT_BYTES;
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

inline void writeBleUint16(uint8_t *bytes, uint16_t value) {
  bytes[0] = (uint8_t)(value & 0xFF);
  bytes[1] = (uint8_t)((value >> 8) & 0xFF);
}

inline uint16_t readBleUint16(const uint8_t *bytes) {
  return (uint16_t)bytes[0] | ((uint16_t)bytes[1] << 8);
}

inline float bleWeightChecksum(const float w[TOTAL_PARAMS]) {
  double acc = 0.0;
  for (int i = 0; i < TOTAL_PARAMS; i++) {
    acc += (double)w[i] * (double)(1 + (i % BLE_CHECKSUM_PERIOD));
  }
  return (float)acc;
}

inline void blePackChunk(uint8_t pkt[BLE_PACKET_SIZE], uint16_t seq, const float w[TOTAL_PARAMS]) {
  memset(pkt, 0, BLE_PACKET_SIZE);
  int base = (int)seq * BLE_FLOATS_PER_CHUNK;
  int cnt = TOTAL_PARAMS - base;
  if (cnt > BLE_FLOATS_PER_CHUNK) cnt = BLE_FLOATS_PER_CHUNK;
  if (cnt < 0) cnt = 0;
  writeBleUint16(&pkt[BLE_CHUNK_SEQUENCE_OFFSET], seq);
  pkt[BLE_CHUNK_COUNT_OFFSET] = (uint8_t)cnt;
  pkt[BLE_CHUNK_MARKER_OFFSET] = BLE_CHUNK_MARKER;
  if (cnt > 0) memcpy(&pkt[BLE_CHUNK_HEADER_SIZE], &w[base], (size_t)cnt * sizeof(float));
}

inline bool bleUnpackChunk(const uint8_t pkt[BLE_PACKET_SIZE], uint16_t &seqOut, float w[TOTAL_PARAMS]) {
  if (pkt[BLE_CHUNK_MARKER_OFFSET] != BLE_CHUNK_MARKER) return false;
  uint16_t seq = readBleUint16(&pkt[BLE_CHUNK_SEQUENCE_OFFSET]);
  uint8_t cnt = pkt[BLE_CHUNK_COUNT_OFFSET];
  if (seq >= BLE_NUM_CHUNKS || cnt == 0 || cnt > BLE_FLOATS_PER_CHUNK) return false;
  int base = (int)seq * BLE_FLOATS_PER_CHUNK;
  if (base + cnt > TOTAL_PARAMS) return false;
  memcpy(&w[base], &pkt[BLE_CHUNK_HEADER_SIZE], (size_t)cnt * sizeof(float));
  seqOut = seq;
  return true;
}

// Shared static transfer buffers (only 5.4 KiB total, never on stack)
static float bleLocalFlat[TOTAL_PARAMS];
static float blePeerFlat[TOTAL_PARAMS];

#if NODE_ROLE_CENTRAL == 0
// ---- Peripheral (Board 2) GATT Objects ----
static BLEService fedBleService(FED_SERVICE_UUID);
static BLECharacteristic fedCtrlChar(FED_CTRL_UUID, BLERead | BLEWrite | BLENotify, BLE_PACKET_SIZE);
static BLECharacteristic fedUpChar(FED_UP_UUID, BLERead | BLENotify, BLE_PACKET_SIZE);
static BLECharacteristic fedDownChar(FED_DOWN_UUID, BLEWrite, BLE_PACKET_SIZE);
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
  uint8_t zero[BLE_PACKET_SIZE] = {0};
  fedCtrlChar.writeValue(zero, BLE_PACKET_SIZE);
  fedUpChar.writeValue(zero, BLE_PACKET_SIZE);
  bleInitialized = true;
  return true;
}

// Respond to one control command. Return whether the peer asked to finish the downlink.
inline bool handlePeripheralControl(uint16_t localSampleCount, float localChecksum,
                                    bool (&receivedChunks)[BLE_NUM_CHUNKS],
                                    int &receivedChunkCount, float &expectedGlobalChecksum) {
  bool finishDownlink = false;
  if (fedCtrlChar.written()) {
    uint8_t cmd[BLE_PACKET_SIZE] = {0};
    int len = fedCtrlChar.readValue(cmd, BLE_PACKET_SIZE);
    if (len > BLE_CONTROL_OPCODE_OFFSET) {
      if (cmd[BLE_CONTROL_OPCODE_OFFSET] == FED_CMD_META) {
        uint8_t rsp[BLE_PACKET_SIZE] = {0};
        rsp[BLE_CONTROL_OPCODE_OFFSET] = FED_RSP_META;
        writeBleUint16(&rsp[BLE_META_SAMPLE_COUNT_OFFSET], localSampleCount);
        writeBleUint16(&rsp[BLE_META_CHUNK_COUNT_OFFSET], BLE_NUM_CHUNKS);
        memcpy(&rsp[BLE_CONTROL_CHECKSUM_OFFSET], &localChecksum, sizeof(float));
        fedCtrlChar.writeValue(rsp, BLE_PACKET_SIZE);
      } else if (cmd[BLE_CONTROL_OPCODE_OFFSET] == FED_CMD_REQ_CHUNK && len >= BLE_REQUEST_SEQUENCE_OFFSET + BLE_SEQUENCE_BYTES) {
        uint16_t seq = readBleUint16(&cmd[BLE_REQUEST_SEQUENCE_OFFSET]);
        if (seq < BLE_NUM_CHUNKS) {
          uint8_t pkt[BLE_PACKET_SIZE];
          blePackChunk(pkt, seq, bleLocalFlat);
          fedUpChar.writeValue(pkt, BLE_PACKET_SIZE);
        }
      } else if (cmd[BLE_CONTROL_OPCODE_OFFSET] == FED_CMD_BEGIN_DOWN) {
        memset(receivedChunks, 0, sizeof(receivedChunks));
        receivedChunkCount = 0;
      } else if (cmd[BLE_CONTROL_OPCODE_OFFSET] == FED_CMD_END_DOWN && len >= BLE_CONTROL_CHECKSUM_OFFSET + BLE_CHECKSUM_BYTES) {
        memcpy(&expectedGlobalChecksum, &cmd[BLE_CONTROL_CHECKSUM_OFFSET], sizeof(float));
        finishDownlink = true;
      }
    }
  }
  return finishDownlink;
}

inline void receiveDownlinkChunk(bool (&receivedChunks)[BLE_NUM_CHUNKS], int &receivedChunkCount) {
  if (fedDownChar.written()) {
    uint8_t pkt[BLE_PACKET_SIZE] = {0};
    int len = fedDownChar.readValue(pkt, BLE_PACKET_SIZE);
    uint16_t seq = 0;
    if (len == BLE_PACKET_SIZE && bleUnpackChunk(pkt, seq, blePeerFlat)) {
      if (!receivedChunks[seq]) {
        receivedChunks[seq] = true;
        receivedChunkCount++;
      }
    }
  }
}

// Validate the full downlink, apply the model and acknowledge the result.
inline bool finishPeripheralDownlink(GestureMLP &model, int receivedChunkCount,
                                     float expectedGlobalChecksum, unsigned long transferStart) {
  float receivedChecksum = bleWeightChecksum(blePeerFlat);
  bool ok = (receivedChunkCount == BLE_NUM_CHUNKS) && (fabsf(receivedChecksum - expectedGlobalChecksum) < BLE_CHECKSUM_TOLERANCE);
  if (ok) {
    model.importWeights(blePeerFlat);
  }

  uint8_t rsp[BLE_PACKET_SIZE] = {0};
  rsp[BLE_CONTROL_OPCODE_OFFSET] = ok ? FED_RSP_DOWN_OK : FED_RSP_DOWN_ERR;
  memcpy(&rsp[BLE_CONTROL_CHECKSUM_OFFSET], &receivedChecksum, sizeof(float));
  fedCtrlChar.writeValue(rsp, BLE_PACKET_SIZE);

  if (ok) {
    unsigned long ms = millis() - transferStart;
    Serial.print(F("OK BLE_SERVE updated=1 ms=")); Serial.print(ms);
    Serial.print(F(" bytes_tx=")); Serial.print(BLE_MODEL_BYTES);
    Serial.print(F(" bytes_rx=")); Serial.print(BLE_MODEL_BYTES);
    Serial.print(F(" new_sum=")); Serial.println(receivedChecksum, 4);
  } else {
    Serial.print(F("ERR BLE_SERVE checksum_or_chunks rx="));
    Serial.print(receivedChunkCount); Serial.print('/'); Serial.print(BLE_NUM_CHUNKS);
    Serial.print(F(" got=")); Serial.print(receivedChecksum, 4);
    Serial.print(F(" exp=")); Serial.println(expectedGlobalChecksum, 4);
  }
  return ok;
}

// Handle one BLE connection while preserving the serve window's receive state.
inline bool serveBleConnection(BLEDevice &central, GestureMLP &model, uint16_t localSampleCount,
                               float localChecksum, bool (&receivedChunks)[BLE_NUM_CHUNKS],
                               int &receivedChunkCount, unsigned long transferStart) {
  bool completed = false;
  while (central.connected()) {
    BLE.poll();
    float expectedGlobalChecksum = 0.0f;
    bool finishDownlink = handlePeripheralControl(localSampleCount, localChecksum,
                                            receivedChunks, receivedChunkCount, expectedGlobalChecksum);
    receiveDownlinkChunk(receivedChunks, receivedChunkCount);

    // The final chunk and END_DOWN can both be pending in the same poll.
    if (finishDownlink && finishPeripheralDownlink(model, receivedChunkCount,
                                                   expectedGlobalChecksum, transferStart)) {
      completed = true;
    }
  }
  return completed;
}

// Advertises Board 2's trained weights until Board 1 completes one FedAvg exchange
// (or user sends 'STOP' over Serial / timeout expires).
inline bool runBleServeOnce(GestureMLP &model, int nTrainSamples, unsigned long waitTimeoutMs = BLE_SERVE_TIMEOUT_MS) {
  if (!initBleSubsystem()) {
    Serial.println(F("ERR BLE_INIT_FAILED"));
    return false;
  }

  model.exportWeights(bleLocalFlat);
  float localChecksum = bleWeightChecksum(bleLocalFlat);
  uint16_t localSampleCount = (nTrainSamples > 0) ? (uint16_t)nTrainSamples : 1;

  static bool receivedChunks[BLE_NUM_CHUNKS];
  int receivedChunkCount = 0;
  bool completed = false;

  BLE.advertise();
  Serial.print(F("BLE_SERVE_WAIT name=")); Serial.print(FED_BLE_NAME);
  Serial.print(F(" n=")); Serial.print(localSampleCount);
  Serial.print(F(" sum=")); Serial.println(localChecksum, 4);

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
    unsigned long transferStart = millis();

    completed = serveBleConnection(central, model, localSampleCount, localChecksum, receivedChunks, receivedChunkCount, transferStart);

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

inline bool writeBleControl(BLEDevice &peripheral, BLECharacteristic &ctrlChar, const uint8_t cmd[BLE_PACKET_SIZE]) {
  if (ctrlChar.writeValue(cmd, BLE_PACKET_SIZE)) return true;
  Serial.print(F("ERR BLE_FEDAVG control_write_failed cmd=0x")); Serial.println(cmd[BLE_CONTROL_OPCODE_OFFSET], HEX);
  peripheral.disconnect();
  digitalWrite(LED_BUILTIN, LOW);
  return false;
}

inline uint8_t readBleControlReply(BLEDevice &peripheral, BLECharacteristic &ctrlChar,
                                   uint8_t rsp[BLE_PACKET_SIZE], uint8_t expected, uint8_t rejected = 0) {
  // Read the stored response so it can still be recovered if a notification is missed.
  unsigned long start = millis();
  while (millis() - start < BLE_CONTROL_TIMEOUT_MS && peripheral.connected()) {
    if (ctrlChar.readValue(rsp, BLE_PACKET_SIZE) == BLE_PACKET_SIZE &&
        (rsp[BLE_CONTROL_OPCODE_OFFSET] == expected || (rejected && rsp[BLE_CONTROL_OPCODE_OFFSET] == rejected))) {
      return rsp[BLE_CONTROL_OPCODE_OFFSET];
    }
    delay(BLE_CONTROL_POLL_MS);
  }
  return 0;
}

inline bool initBleSubsystem() {
  if (bleInitialized) return true;
  if (!BLE.begin()) return false;
  bleInitialized = true;
  return true;
}

// Locate Board 2's advertised FedGesture service.
inline bool scanForFedGesturePeer(BLEDevice &peripheral) {
  Serial.println(F("BLE_SCANNING service=FedGesture-N2 ..."));
  BLE.scanForUuid(FED_SERVICE_UUID);

  unsigned long scanStart = millis();
  while (millis() - scanStart < BLE_SCAN_TIMEOUT_MS) {
    BLE.poll();
    peripheral = BLE.available();
    if (peripheral) break;
  }
  BLE.stopScan();

  if (!peripheral) {
    Serial.println(F("ERR BLE_FEDAVG peer_not_found (run BLE_SERVE on Board 2 first)"));
    return false;
  }

  return true;
}

// Establish the BLE link and discover the peer's GATT characteristics.
inline bool connectToPeripheral(BLEDevice &peripheral) {
  if (!peripheral.connect() || !peripheral.discoverAttributes()) {
    Serial.println(F("ERR BLE_FEDAVG connect_or_discover_failed"));
    peripheral.disconnect();
    return false;
  }

  return true;
}

inline bool receivePeerMetadata(BLEDevice &peripheral, BLECharacteristic &ctrlChar,
                                uint16_t &peerSampleCount, float &expectedPeerChecksum) {
  uint8_t cmd[BLE_PACKET_SIZE] = {0};
  cmd[BLE_CONTROL_OPCODE_OFFSET] = FED_CMD_META;
  if (!writeBleControl(peripheral, ctrlChar, cmd)) return false;

  uint8_t rsp[BLE_PACKET_SIZE] = {0};
  if (!readBleControlReply(peripheral, ctrlChar, rsp, FED_RSP_META)) {
    Serial.println(F("ERR BLE_FEDAVG meta_timeout"));
    peripheral.disconnect();
    digitalWrite(LED_BUILTIN, LOW);
    return false;
  }
  peerSampleCount = readBleUint16(&rsp[BLE_META_SAMPLE_COUNT_OFFSET]);
  memcpy(&expectedPeerChecksum, &rsp[BLE_CONTROL_CHECKSUM_OFFSET], sizeof(float));

  return true;
}

// Fetch all weight chunks and verify the checksum of the assembled peer model.
inline bool receivePeerWeights(BLEDevice &peripheral, BLECharacteristic &ctrlChar,
                               BLECharacteristic &upChar, float expectedPeerChecksum,
                               int &retries, unsigned long &uplinkMs) {
  unsigned long uplinkStart = millis();
  for (uint16_t seq = 0; seq < BLE_NUM_CHUNKS; seq++) {
    bool ok = false;
    for (int attempt = 0; attempt < BLE_CHUNK_MAX_ATTEMPTS && !ok; attempt++) {
      if (attempt > 0) retries++;
      uint8_t req[BLE_PACKET_SIZE] = {0};
      req[BLE_CONTROL_OPCODE_OFFSET] = FED_CMD_REQ_CHUNK;
      writeBleUint16(&req[BLE_REQUEST_SEQUENCE_OFFSET], seq);
      ctrlChar.writeValue(req, BLE_PACKET_SIZE);

      unsigned long chunkWaitStart = millis();
      while (millis() - chunkWaitStart < BLE_CHUNK_TIMEOUT_MS) {
        BLE.poll();
        if (upChar.valueUpdated()) {
          uint8_t pkt[BLE_PACKET_SIZE] = {0};
          upChar.readValue(pkt, BLE_PACKET_SIZE);
          uint16_t receivedSequence = BLE_INVALID_SEQUENCE;
          if (bleUnpackChunk(pkt, receivedSequence, blePeerFlat) && receivedSequence == seq) {
            ok = true;
            break;
          }
        }
      }
      if (!ok) {
        uint8_t pkt[BLE_PACKET_SIZE] = {0};
        if (upChar.readValue(pkt, BLE_PACKET_SIZE) == BLE_PACKET_SIZE) {
          uint16_t receivedSequence = BLE_INVALID_SEQUENCE;
          if (bleUnpackChunk(pkt, receivedSequence, blePeerFlat) && receivedSequence == seq) {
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
  uplinkMs = millis() - uplinkStart;
  float receivedPeerChecksum = bleWeightChecksum(blePeerFlat);
  if (fabsf(receivedPeerChecksum - expectedPeerChecksum) > BLE_CHECKSUM_TOLERANCE) {
    Serial.print(F("ERR BLE_FEDAVG peer_checksum_mismatch got=")); Serial.print(receivedPeerChecksum, 4);
    Serial.print(F(" exp=")); Serial.println(expectedPeerChecksum, 4);
    peripheral.disconnect();
    digitalWrite(LED_BUILTIN, LOW);
    return false;
  }

  return true;
}

inline float aggregateWeights(uint16_t localSampleCount, uint16_t peerSampleCount) {
  // Sample-weighted FedAvg directly on Board 1 MCU
  float alpha1 = (float)localSampleCount / (float)(localSampleCount + peerSampleCount);
  float alpha2 = (float)peerSampleCount / (float)(localSampleCount + peerSampleCount);
  for (int i = 0; i < TOTAL_PARAMS; i++) {
    bleLocalFlat[i] = alpha1 * bleLocalFlat[i] + alpha2 * blePeerFlat[i];
  }
  return bleWeightChecksum(bleLocalFlat);
}

// Send the global model, wait for the peer's acknowledgement, then disconnect.
inline bool sendGlobalWeights(BLEDevice &peripheral, BLECharacteristic &ctrlChar,
                              BLECharacteristic &downChar, float globalChecksum,
                              unsigned long roundStart, unsigned long &downlinkMs,
                              unsigned long &totalMs) {
  unsigned long downlinkStart = millis();
  uint8_t cmd[BLE_PACKET_SIZE] = {0};
  cmd[BLE_CONTROL_OPCODE_OFFSET] = FED_CMD_BEGIN_DOWN;
  if (!writeBleControl(peripheral, ctrlChar, cmd)) return false;

  for (uint16_t seq = 0; seq < BLE_NUM_CHUNKS; seq++) {
    uint8_t pkt[BLE_PACKET_SIZE];
    blePackChunk(pkt, seq, bleLocalFlat);
    if (!downChar.writeValue(pkt, BLE_PACKET_SIZE)) {
      Serial.print(F("ERR BLE_FEDAVG downlink_failed seq=")); Serial.println(seq);
      peripheral.disconnect();
      digitalWrite(LED_BUILTIN, LOW);
      return false;
    }
    BLE.poll();
  }

  memset(cmd, 0, BLE_PACKET_SIZE);
  cmd[BLE_CONTROL_OPCODE_OFFSET] = FED_CMD_END_DOWN;
  memcpy(&cmd[BLE_CONTROL_CHECKSUM_OFFSET], &globalChecksum, sizeof(float));
  if (!writeBleControl(peripheral, ctrlChar, cmd)) return false;

  uint8_t rsp[BLE_PACKET_SIZE] = {0};
  uint8_t downReply = readBleControlReply(peripheral, ctrlChar, rsp, FED_RSP_DOWN_OK, FED_RSP_DOWN_ERR);
  downlinkMs = millis() - downlinkStart;
  totalMs = millis() - roundStart;

  delay(BLE_DISCONNECT_SETTLE_MS);
  BLE.poll();
  peripheral.disconnect();
  digitalWrite(LED_BUILTIN, LOW);

  if (downReply == FED_RSP_DOWN_ERR) {
    float peerChecksum = 0.0f;
    memcpy(&peerChecksum, &rsp[BLE_CONTROL_CHECKSUM_OFFSET], sizeof(float));
    Serial.print(F("ERR BLE_FEDAVG peer_downlink_rejected got=")); Serial.print(peerChecksum, 4);
    Serial.print(F(" exp=")); Serial.println(globalChecksum, 4);
    return false;
  }
  if (downReply != FED_RSP_DOWN_OK) {
    Serial.println(F("ERR BLE_FEDAVG peer_downlink_ack_timeout"));
    return false;
  }
  return true;
}

// Run one board-to-board FedAvg round and apply the acknowledged global model.
inline bool runBleFedAvgRound(GestureMLP &model, int nLocalSamples) {
  if (!initBleSubsystem()) {
    Serial.println(F("ERR BLE_INIT_FAILED"));
    return false;
  }

  model.exportWeights(bleLocalFlat);
  uint16_t localSampleCount = (nLocalSamples > 0) ? (uint16_t)nLocalSamples : 1;

  BLEDevice peripheral;
  if (!scanForFedGesturePeer(peripheral)) return false;

  unsigned long roundStart = millis();
  if (!connectToPeripheral(peripheral)) return false;

  BLECharacteristic ctrlChar = peripheral.characteristic(FED_CTRL_UUID);
  BLECharacteristic upChar   = peripheral.characteristic(FED_UP_UUID);
  BLECharacteristic downChar = peripheral.characteristic(FED_DOWN_UUID);
  if (!ctrlChar || !upChar || !downChar) {
    Serial.println(F("ERR BLE_FEDAVG missing_characteristics"));
    peripheral.disconnect();
    return false;
  }

  upChar.subscribe();
  delay(BLE_SUBSCRIPTION_SETTLE_MS);
  BLE.poll();
  digitalWrite(LED_BUILTIN, HIGH);

  uint16_t peerSampleCount = 0;
  float expectedPeerChecksum = 0.0f;
  if (!receivePeerMetadata(peripheral, ctrlChar, peerSampleCount, expectedPeerChecksum)) return false;

  int retries = 0;
  unsigned long uplinkMs = 0;
  if (!receivePeerWeights(peripheral, ctrlChar, upChar, expectedPeerChecksum, retries, uplinkMs)) return false;

  float globalChecksum = aggregateWeights(localSampleCount, peerSampleCount);

  unsigned long downlinkMs = 0;
  unsigned long totalMs = 0;
  if (!sendGlobalWeights(peripheral, ctrlChar, downChar, globalChecksum, roundStart, downlinkMs, totalMs)) return false;

  model.importWeights(bleLocalFlat);

  Serial.print(F("OK BLE_FEDAVG n1=")); Serial.print(localSampleCount);
  Serial.print(F(" n2=")); Serial.print(peerSampleCount);
  Serial.print(F(" up_ms=")); Serial.print(uplinkMs);
  Serial.print(F(" down_ms=")); Serial.print(downlinkMs);
  Serial.print(F(" total_ms=")); Serial.print(totalMs);
  Serial.print(F(" retries=")); Serial.print(retries);
  Serial.print(F(" bytes=")); Serial.print(BLE_MODEL_BYTES * 2);
  Serial.print(F(" global_sum=")); Serial.println(globalChecksum, 4);
  return true;
}
#endif
