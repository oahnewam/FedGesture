/*
 * FedGesture — Standalone BLE Parameter Transfer Benchmark (677 float32 = 2,708 bytes)
 * Hardware: 2x Arduino Nano 33 BLE Sense (on 2 separate PCs via USB Serial Monitor)
 *
 * How to flash:
 *   - Board 1 (PC 1, Central / Aggregator): keep  #define ROLE_CENTRAL 1
 *   - Board 2 (PC 2, Peripheral / Worker) : set   #define ROLE_CENTRAL 0
 *
 * Serial Monitor: 115200 baud, Newline
 * Usage:
 *   1. Power/open Serial Monitor on Board 2 first -> it starts advertising "FedGesture-BLETest".
 *   2. On Board 1 Serial Monitor, send:  TEST
 *   3. Board 1 connects via BLE, pulls 677 test float32 params + n2 from Board 2,
 *      verifies exact bit/value match, computes weighted FedAvg on-MCU, pushes the
 *      677 aggregated floats back to Board 2, and prints latency & throughput metrics.
 */

#include <ArduinoBLE.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

// =========================================================================
// CHANGE THIS FOR EACH BOARD:  1 = Board 1 (Central), 0 = Board 2 (Peripheral)
// =========================================================================
#define ROLE_CENTRAL 1

constexpr unsigned long SERIAL_BAUD = 115200;
constexpr int TOTAL_PARAMS = 677;
constexpr int FLOATS_PER_CHUNK = 4;  // 4 B header + 16 B payload = 20 B (safe for min BLE MTU)
constexpr int NUM_CHUNKS = (TOTAL_PARAMS + FLOATS_PER_CHUNK - 1) / FLOATS_PER_CHUNK; // 170

static const char* const BLE_DEV_NAME     = "FedGesture-BLETest";
static const char* const SERVICE_UUID     = "19b10000-e8f2-537e-4f6c-d104768a1214";
static const char* const CTRL_CHAR_UUID   = "19b10001-e8f2-537e-4f6c-d104768a1214";
static const char* const UP_CHAR_UUID     = "19b10002-e8f2-537e-4f6c-d104768a1214";
static const char* const DOWN_CHAR_UUID   = "19b10003-e8f2-537e-4f6c-d104768a1214";

// Control command codes
constexpr uint8_t CMD_GET_META   = 0x01;
constexpr uint8_t CMD_REQ_CHUNK  = 0x02;
constexpr uint8_t CMD_BEGIN_DOWN = 0x03;
constexpr uint8_t CMD_END_DOWN   = 0x04;
constexpr uint8_t RSP_META       = 0x81;
constexpr uint8_t RSP_DOWN_OK    = 0x84;
constexpr uint8_t RSP_DOWN_ERR   = 0x85;

// Static buffers (never put large arrays on Mbed OS stack)
static float localWeights[TOTAL_PARAMS];
static float peerWeights[TOTAL_PARAMS];
static float expectedAgg[TOTAL_PARAMS];

static float computeChecksum(const float w[TOTAL_PARAMS]) {
  double acc = 0.0;
  for (int i = 0; i < TOTAL_PARAMS; i++) {
    acc += (double)w[i] * (double)(1 + (i % 7));
  }
  return (float)acc;
}

static void fillPatternWeights(float w[TOTAL_PARAMS], float offset) {
  for (int i = 0; i < TOTAL_PARAMS; i++) {
    w[i] = offset + 0.001f * (float)(i - 338);
  }
}

static void packChunk(uint8_t pkt[20], uint16_t seq, const float w[TOTAL_PARAMS]) {
  memset(pkt, 0, 20);
  int base = (int)seq * FLOATS_PER_CHUNK;
  int cnt = TOTAL_PARAMS - base;
  if (cnt > FLOATS_PER_CHUNK) cnt = FLOATS_PER_CHUNK;
  if (cnt < 0) cnt = 0;

  pkt[0] = (uint8_t)(seq & 0xFF);
  pkt[1] = (uint8_t)((seq >> 8) & 0xFF);
  pkt[2] = (uint8_t)cnt;
  pkt[3] = 0xA5; // magic marker
  if (cnt > 0) {
    memcpy(&pkt[4], &w[base], (size_t)cnt * sizeof(float));
  }
}

static bool unpackChunk(const uint8_t pkt[20], uint16_t &seqOut, float w[TOTAL_PARAMS]) {
  if (pkt[3] != 0xA5) return false;
  uint16_t seq = (uint16_t)pkt[0] | ((uint16_t)pkt[1] << 8);
  uint8_t cnt = pkt[2];
  if (seq >= NUM_CHUNKS || cnt == 0 || cnt > FLOATS_PER_CHUNK) return false;
  int base = (int)seq * FLOATS_PER_CHUNK;
  if (base + cnt > TOTAL_PARAMS) return false;
  memcpy(&w[base], &pkt[4], (size_t)cnt * sizeof(float));
  seqOut = seq;
  return true;
}

#if ROLE_CENTRAL == 0
// =========================================================================
// PERIPHERAL (Board 2)
// =========================================================================
BLEService fedService(SERVICE_UUID);
BLECharacteristic ctrlChar(CTRL_CHAR_UUID, BLERead | BLEWrite | BLENotify, 20);
BLECharacteristic upChar(UP_CHAR_UUID, BLERead | BLENotify, 20);
BLECharacteristic downChar(DOWN_CHAR_UUID, BLEWrite, 20);

static const uint16_t MY_SAMPLES = 100;
static bool rxSeen[NUM_CHUNKS];
static int rxCount = 0;

void setup() {
  pinMode(LED_BUILTIN, OUTPUT);
  digitalWrite(LED_BUILTIN, LOW);

  Serial.begin(SERIAL_BAUD);
  while (!Serial) delay(10);
  delay(300);

  fillPatternWeights(localWeights, 2.0f);
  float mySum = computeChecksum(localWeights);

  if (!BLE.begin()) {
    Serial.println(F("ERR BLE_BEGIN_FAILED"));
    while (true) delay(500);
  }

  BLE.setLocalName(BLE_DEV_NAME);
  BLE.setDeviceName(BLE_DEV_NAME);
  BLE.setAdvertisedService(fedService);
  fedService.addCharacteristic(ctrlChar);
  fedService.addCharacteristic(upChar);
  fedService.addCharacteristic(downChar);
  BLE.addService(fedService);

  uint8_t zero[20] = {0};
  ctrlChar.writeValue(zero, 20);
  upChar.writeValue(zero, 20);

  BLE.advertise();

  Serial.println(F("============================================================"));
  Serial.println(F("  FedGesture BLE Transfer Test — BOARD 2 (PERIPHERAL)"));
  Serial.println(F("============================================================"));
  Serial.print(F("Advertising as: ")); Serial.println(BLE_DEV_NAME);
  Serial.print(F("Local test checksum (offset=2.0, n=100): ")); Serial.println(mySum, 4);
  Serial.println(F("Waiting for Board 1 (Central) to run 'TEST'..."));
}

void loop() {
  BLEDevice central = BLE.central();
  if (!central) return;

  Serial.print(F("\n[BLE] Connected to Central: ")); Serial.println(central.address());
  digitalWrite(LED_BUILTIN, HIGH);

  while (central.connected()) {
    BLE.poll();

    if (ctrlChar.written()) {
      uint8_t cmd[20] = {0};
      int len = ctrlChar.readValue(cmd, 20);
      if (len >= 1) {
        if (cmd[0] == CMD_GET_META) {
          uint8_t rsp[20] = {0};
          float mySum = computeChecksum(localWeights);
          rsp[0] = RSP_META;
          rsp[1] = (uint8_t)(MY_SAMPLES & 0xFF);
          rsp[2] = (uint8_t)((MY_SAMPLES >> 8) & 0xFF);
          rsp[3] = (uint8_t)(NUM_CHUNKS & 0xFF);
          rsp[4] = (uint8_t)((NUM_CHUNKS >> 8) & 0xFF);
          memcpy(&rsp[8], &mySum, sizeof(float));
          ctrlChar.writeValue(rsp, 20);
          Serial.print(F("  -> Sent META (n=")); Serial.print(MY_SAMPLES);
          Serial.print(F(", sum=")); Serial.print(mySum, 4); Serial.println(')');
        } else if (cmd[0] == CMD_REQ_CHUNK && len >= 3) {
          uint16_t seq = (uint16_t)cmd[1] | ((uint16_t)cmd[2] << 8);
          if (seq < NUM_CHUNKS) {
            uint8_t pkt[20];
            packChunk(pkt, seq, localWeights);
            upChar.writeValue(pkt, 20);
          }
        } else if (cmd[0] == CMD_BEGIN_DOWN) {
          memset(rxSeen, 0, sizeof(rxSeen));
          rxCount = 0;
          Serial.println(F("  <- Receiving aggregated weights from Board 1..."));
        } else if (cmd[0] == CMD_END_DOWN && len >= 12) {
          float expectedSum = 0.0f;
          memcpy(&expectedSum, &cmd[8], sizeof(float));
          float gotSum = computeChecksum(peerWeights);

          // Also verify against known FedAvg(offset=1.0 n=100, offset=2.0 n=100) -> offset=1.5
          fillPatternWeights(expectedAgg, 1.5f);
          float maxErr = 0.0f;
          for (int i = 0; i < TOTAL_PARAMS; i++) {
            float e = fabsf(peerWeights[i] - expectedAgg[i]);
            if (e > maxErr) maxErr = e;
          }

          bool ok = (rxCount == NUM_CHUNKS) && (fabsf(gotSum - expectedSum) < 1e-2f);
          uint8_t rsp[20] = {0};
          rsp[0] = ok ? RSP_DOWN_OK : RSP_DOWN_ERR;
          memcpy(&rsp[8], &gotSum, sizeof(float));
          ctrlChar.writeValue(rsp, 20);

          Serial.print(F("  <- Downlink done: chunks=")); Serial.print(rxCount);
          Serial.print('/'); Serial.print(NUM_CHUNKS);
          Serial.print(F(" | sum=")); Serial.print(gotSum, 4);
          Serial.print(F(" (exp=")); Serial.print(expectedSum, 4);
          Serial.print(F(") | max_elem_err=")); Serial.print(maxErr, 6);
          Serial.println(ok ? F(" -> PASS!") : F(" -> FAIL!"));
        }
      }
    }

    if (downChar.written()) {
      uint8_t pkt[20] = {0};
      int len = downChar.readValue(pkt, 20);
      uint16_t seq = 0;
      if (len == 20 && unpackChunk(pkt, seq, peerWeights)) {
        if (!rxSeen[seq]) {
          rxSeen[seq] = true;
          rxCount++;
        }
      }
    }
  }

  digitalWrite(LED_BUILTIN, LOW);
  Serial.println(F("[BLE] Central disconnected. Re-advertising..."));
}

#else
// =========================================================================
// CENTRAL (Board 1)
// =========================================================================
static const uint16_t MY_SAMPLES = 100;

static void runBleTransferTest() {
  fillPatternWeights(localWeights, 1.0f);
  float mySum = computeChecksum(localWeights);

  Serial.println(F("\n[BLE] Scanning for Board 2 (FedGesture-BLETest)..."));
  BLE.scanForUuid(SERVICE_UUID);

  BLEDevice peripheral;
  unsigned long scanStart = millis();
  while (millis() - scanStart < 10000UL) {
    BLE.poll();
    peripheral = BLE.available();
    if (peripheral) break;
  }
  BLE.stopScan();

  if (!peripheral) {
    Serial.println(F("ERR: Board 2 not found within 10s. Make sure Board 2 is powered & advertising."));
    return;
  }

  Serial.print(F("[BLE] Found: ")); Serial.print(peripheral.localName());
  Serial.print(F(" (")); Serial.print(peripheral.address()); Serial.println(')');

  unsigned long tTotalStart = millis();
  if (!peripheral.connect()) {
    Serial.println(F("ERR: Connect failed."));
    return;
  }
  if (!peripheral.discoverAttributes()) {
    Serial.println(F("ERR: Attribute discovery failed."));
    delay(60);
  BLE.poll();
  peripheral.disconnect();
    return;
  }

  BLECharacteristic ctrlChar = peripheral.characteristic(CTRL_CHAR_UUID);
  BLECharacteristic upChar   = peripheral.characteristic(UP_CHAR_UUID);
  BLECharacteristic downChar = peripheral.characteristic(DOWN_CHAR_UUID);
  if (!ctrlChar || !upChar || !downChar) {
    Serial.println(F("ERR: Missing characteristics."));
    delay(60);
  BLE.poll();
  peripheral.disconnect();
    return;
  }

  ctrlChar.subscribe();
  upChar.subscribe();
  delay(80);
  BLE.poll();
  digitalWrite(LED_BUILTIN, HIGH);

  // 1. Request metadata (n2 & expected checksum)
  uint8_t cmd[20] = {0};
  cmd[0] = CMD_GET_META;
  ctrlChar.writeValue(cmd, 20);

  uint16_t n2 = 0;
  float expPeerSum = 0.0f;
  bool gotMeta = false;
  unsigned long metaStart = millis();
  while (millis() - metaStart < 3000UL) {
    BLE.poll();
    if (ctrlChar.valueUpdated()) {
      uint8_t rsp[20] = {0};
      ctrlChar.readValue(rsp, 20);
      if (rsp[0] == RSP_META) {
        n2 = (uint16_t)rsp[1] | ((uint16_t)rsp[2] << 8);
        memcpy(&expPeerSum, &rsp[8], sizeof(float));
        gotMeta = true;
        break;
      }
    }
  }
  if (!gotMeta) {
    Serial.println(F("ERR: META timeout."));
    delay(60);
  BLE.poll();
  peripheral.disconnect();
    digitalWrite(LED_BUILTIN, LOW);
    return;
  }
  Serial.print(F("[1/3] META received: n2=")); Serial.print(n2);
  Serial.print(F(", peer_sum=")); Serial.println(expPeerSum, 4);

  // 2. Pull 170 chunks from Board 2 (Stop-and-Wait with retry)
  unsigned long tUpStart = millis();
  int retries = 0;
  for (uint16_t seq = 0; seq < NUM_CHUNKS; seq++) {
    bool ok = false;
    for (int attempt = 0; attempt < 5 && !ok; attempt++) {
      if (attempt > 0) retries++;
      uint8_t req[20] = {0};
      req[0] = CMD_REQ_CHUNK;
      req[1] = (uint8_t)(seq & 0xFF);
      req[2] = (uint8_t)((seq >> 8) & 0xFF);
      ctrlChar.writeValue(req, 20);

      unsigned long waitStart = millis();
      while (millis() - waitStart < 250UL) {
        BLE.poll();
        if (upChar.valueUpdated()) {
          uint8_t pkt[20] = {0};
          upChar.readValue(pkt, 20);
          uint16_t rxSeq = 0xFFFF;
          if (unpackChunk(pkt, rxSeq, peerWeights) && rxSeq == seq) {
            ok = true;
            break;
          }
        }
      }
      // Fallback direct read if notification was missed
      if (!ok) {
        uint8_t pkt[20] = {0};
        if (upChar.readValue(pkt, 20) == 20) {
          uint16_t rxSeq = 0xFFFF;
          if (unpackChunk(pkt, rxSeq, peerWeights) && rxSeq == seq) {
            ok = true;
          }
        }
      }
    }
    if (!ok) {
      Serial.print(F("ERR: Uplink failed at chunk ")); Serial.println(seq);
      delay(60);
  BLE.poll();
  peripheral.disconnect();
      digitalWrite(LED_BUILTIN, LOW);
      return;
    }
  }
  unsigned long upMs = millis() - tUpStart;
  float gotPeerSum = computeChecksum(peerWeights);

  fillPatternWeights(expectedAgg, 2.0f);
  float maxUpErr = 0.0f;
  for (int i = 0; i < TOTAL_PARAMS; i++) {
    float e = fabsf(peerWeights[i] - expectedAgg[i]);
    if (e > maxUpErr) maxUpErr = e;
  }

  Serial.print(F("[2/3] Uplink 2708 B done in ")); Serial.print(upMs);
  Serial.print(F(" ms (")); Serial.print(2708.0f * 1000.0f / (float)upMs, 1);
  Serial.print(F(" B/s, retries=")); Serial.print(retries);
  Serial.print(F(") | sum=")); Serial.print(gotPeerSum, 4);
  Serial.print(F(" | max_err=")); Serial.println(maxUpErr, 6);

  // 3. On-MCU FedAvg + Push 170 chunks back to Board 2
  float w1 = (float)MY_SAMPLES / (float)(MY_SAMPLES + n2);
  float w2 = (float)n2 / (float)(MY_SAMPLES + n2);
  for (int i = 0; i < TOTAL_PARAMS; i++) {
    localWeights[i] = w1 * localWeights[i] + w2 * peerWeights[i];
  }
  float aggSum = computeChecksum(localWeights);

  unsigned long tDownStart = millis();
  memset(cmd, 0, 20);
  cmd[0] = CMD_BEGIN_DOWN;
  ctrlChar.writeValue(cmd, 20);

  for (uint16_t seq = 0; seq < NUM_CHUNKS; seq++) {
    uint8_t pkt[20];
    packChunk(pkt, seq, localWeights);
    if (!downChar.writeValue(pkt, 20)) {
      Serial.print(F("ERR: Downlink write failed at chunk ")); Serial.println(seq);
      delay(60);
  BLE.poll();
  peripheral.disconnect();
      digitalWrite(LED_BUILTIN, LOW);
      return;
    }
    BLE.poll();
  }

  memset(cmd, 0, 20);
  cmd[0] = CMD_END_DOWN;
  memcpy(&cmd[8], &aggSum, sizeof(float));
  ctrlChar.writeValue(cmd, 20);

  bool downAck = false;
  unsigned long ackStart = millis();
  while (millis() - ackStart < 3000UL) {
    BLE.poll();
    if (ctrlChar.valueUpdated()) {
      uint8_t rsp[20] = {0};
      ctrlChar.readValue(rsp, 20);
      if (rsp[0] == RSP_DOWN_OK) {
        downAck = true;
        break;
      } else if (rsp[0] == RSP_DOWN_ERR) {
        break;
      }
    }
  }
  unsigned long downMs = millis() - tDownStart;
  unsigned long totalMs = millis() - tTotalStart;

  delay(60);
  BLE.poll();
  peripheral.disconnect();
  digitalWrite(LED_BUILTIN, LOW);

  Serial.print(F("[3/3] Downlink 2708 B done in ")); Serial.print(downMs);
  Serial.print(F(" ms (")); Serial.print(2708.0f * 1000.0f / (float)downMs, 1);
  Serial.print(F(" B/s) | Board2 ACK=")); Serial.println(downAck ? F("OK") : F("FAIL"));
  Serial.print(F("==== BLE BENCHMARK RESULT: "));
  Serial.print((downAck && maxUpErr < 1e-5f) ? F("PASS") : F("CHECK"));
  Serial.print(F(" | Round-trip total=")); Serial.print(totalMs);
  Serial.print(F(" ms | Local init sum=")); Serial.print(mySum, 4);
  Serial.print(F(" -> Agg sum=")); Serial.print(aggSum, 4);
  Serial.println(F(" ===="));
}

void setup() {
  pinMode(LED_BUILTIN, OUTPUT);
  digitalWrite(LED_BUILTIN, LOW);

  Serial.begin(SERIAL_BAUD);
  while (!Serial) delay(10);
  delay(300);

  if (!BLE.begin()) {
    Serial.println(F("ERR BLE_BEGIN_FAILED"));
    while (true) delay(500);
  }

  Serial.println(F("============================================================"));
  Serial.println(F("  FedGesture BLE Transfer Test — BOARD 1 (CENTRAL)"));
  Serial.println(F("============================================================"));
  Serial.println(F("Make sure Board 2 is advertising, then send: TEST"));
}

void loop() {
  BLE.poll();
  if (Serial.available() > 0) {
    String line = Serial.readStringUntil('\n');
    line.trim();
    if (line.equalsIgnoreCase("TEST")) {
      runBleTransferTest();
    } else if (line.length() > 0) {
      Serial.println(F("Send 'TEST' to run 677-float BLE bidirectional benchmark."));
    }
  }
}
#endif
