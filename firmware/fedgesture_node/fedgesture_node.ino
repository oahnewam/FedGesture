/*
 * FedGesture Node Firmware — 100% On-Device From-Scratch Training & FedAvg Node
 * Target: Arduino Nano 33 BLE Sense (Rev1: Arduino_LSM9DS1)
 *
 * Strictly complies with EITP40 requirements:
 *   - Model initializes from deterministic random weights ON-DEVICE (no PC pretraining).
 *   - Feature extraction (36-D), forward pass, cross-entropy backprop, and mini-batch
 *     SGD+Momentum execute entirely in C++ on the Cortex-M4F microcontroller.
 *   - Supports Serial commands (docs/protocol.md) for both standalone Serial Monitor
 *     testing and multi-board Python FedAvg coordination.
 *
 * Serial Monitor Baud Rate: 115200 (Line ending: Newline)
 */

#include <Arduino_LSM9DS1.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "config.h"
#include "features.h"
#include "mlp_trainer.h"
#include "protocol.h"

// Change NODE_ID to 2 when flashing the second board
constexpr int NODE_ID = 1;
constexpr int PRE_FRAMES = 10; // ~84 ms pre-trigger ring buffer

// ---- Static / Global Storage (Total User SRAM < 40 KiB) ----
GestureMLP model;

static float preBuf[PRE_FRAMES][IMU_CHANNELS];
static int preHead = 0;
static bool preFilled = false;

static float rawBuf[MAX_RAW_FRAMES][IMU_CHANNELS];
static bool capturing = false;
static int capIdx = 0;
static int lastActiveIdx = 0;
static unsigned long capStartMs = 0;
static unsigned long lastActiveMs = 0;
static unsigned long cooldownUntilMs = 0;

static float trainX[MAX_TRAIN_SAMPLES][NUM_FEATS];
static uint8_t trainY[MAX_TRAIN_SAMPLES];
static int trainCount = 0;

static float testX[MAX_TEST_SAMPLES][NUM_FEATS];
static uint8_t testY[MAX_TEST_SAMPLES];
static int testCount = 0;

// Static gyro bias & adaptive 3D gravity tracker (handles arbitrary grip tilts)
static float gBiasX = 0.0f, gBiasY = 0.0f, gBiasZ = 0.0f;
static float gravX = 0.0f, gravY = 0.0f, gravZ = 1.0f;
static float measuredHz = 119.0f;

// Command & Run State
enum NodeState {
  STATE_IDLE = 0,
  STATE_COLLECT_ONE = 1,
  STATE_COLLECT_CONT = 2,
  STATE_LIVE = 3
};

static NodeState nodeState = STATE_IDLE;
static bool targetIsTest = false;
static int activeClass = 0;

// Line buffer for non-blocking Serial command parsing
static char cmdLine[96];
static int cmdLen = 0;

static unsigned long arduinoMillis() { return millis(); }

static void onEpochProgress(int ep, int total, float loss, float accPct) {
  Serial.print(F("EPOCH "));
  Serial.print(ep);
  Serial.print('/');
  Serial.print(total);
  Serial.print(F(" loss="));
  Serial.print(loss, 4);
  Serial.print(F(" acc="));
  Serial.println(accPct, 1);
}

static void printStatus() {
  int trC[NUM_CLASSES] = {0};
  int teC[NUM_CLASSES] = {0};
  for (int i = 0; i < trainCount; i++) trC[trainY[i]]++;
  for (int i = 0; i < testCount; i++) teC[testY[i]]++;

  Serial.print(F("STATUS NODE=")); Serial.print(NODE_ID);
  Serial.print(F(" PARAMS=")); Serial.print(TOTAL_PARAMS);
  Serial.print(F(" ODR=")); Serial.println(measuredHz, 1);

  Serial.print(F("  TRAIN (")); Serial.print(trainCount); Serial.print('/'); Serial.print(MAX_TRAIN_SAMPLES); Serial.print(F("): "));
  for (int c = 0; c < NUM_CLASSES; c++) {
    Serial.print(c); Serial.print(':'); Serial.print(trC[c]); Serial.print(' ');
  }
  Serial.println();

  Serial.print(F("  TEST  (")); Serial.print(testCount); Serial.print('/'); Serial.print(MAX_TEST_SAMPLES); Serial.print(F("): "));
  for (int c = 0; c < NUM_CLASSES; c++) {
    Serial.print(c); Serial.print(':'); Serial.print(teC[c]); Serial.print(' ');
  }
  Serial.println();
}

static void printHelp() {
  Serial.println(F("\n================ FedGesture Node Commands ================"));
  Serial.println(F("Classes: 0=Swipe_Left 1=Swipe_Right 2=Circle 3=Flip_Shake 4=Idle_Disturb"));
  Serial.println(F("  PING                        -> Node identity & param count"));
  Serial.println(F("  STATUS                      -> Show TRAIN/TEST counts"));
  Serial.println(F("  CAL                         -> Calibrate gyro bias (keep still 2s)"));
  Serial.println(F("  INIT [seed]                 -> Random-init weights from scratch (default 42)"));
  Serial.println(F("  COLLECT <0..4> <TRAIN|TEST> -> Capture 1 gesture into pool"));
  Serial.println(F("  STREAM <0..4> <TRAIN|TEST>  -> Continuous capture until STOP"));
  Serial.println(F("  STOP                        -> Stop STREAM or LIVE"));
  Serial.println(F("  UNDO <TRAIN|TEST>           -> Remove last sample from pool"));
  Serial.println(F("  CLEAR <TRAIN|TEST|ALL>      -> Clear sample pool(s)"));
  Serial.println(F("  CLEAR_CLASS <0..4> <TRAIN|TEST> -> Clear only one class in pool"));
  Serial.println(F("  LOAD_SAMPLE <0..4> <TRAIN|TEST> -> Load 36-D sample from host CSV into SRAM"));
  Serial.println(F("  TRAIN [epochs] [lr]         -> Train ON-DEVICE (default 40 0.05)"));
  Serial.println(F("  EVAL                        -> Evaluate on local TEST pool (Acc, F1, CM)"));
  Serial.println(F("  LIVE_ON / LIVE_OFF          -> Real-time gesture inference"));
  Serial.println(F("  GET_WEIGHTS / SET_WEIGHTS   -> Export/import 677 float32 weights (FedAvg)"));
  Serial.println(F("=========================================================="));
}

static void calibrateIMU() {
  capturing = false;
  preHead = 0;
  preFilled = false;
  digitalWrite(LED_BUILTIN, LOW);

  float sx = 0.0f, sy = 0.0f, sz = 0.0f;
  float axSum = 0.0f, aySum = 0.0f, azSum = 0.0f;
  int cnt = 0;
  unsigned long t0 = micros();
  while (cnt < 200) {
    if (IMU.accelerationAvailable() && IMU.gyroscopeAvailable()) {
      float ax, ay, az, gx, gy, gz;
      IMU.readAcceleration(ax, ay, az);
      IMU.readGyroscope(gx, gy, gz);
      axSum += ax; aySum += ay; azSum += az;
      sx += gx; sy += gy; sz += gz;
      cnt++;
    }
  }
  unsigned long dtUs = micros() - t0;
  if (dtUs > 0) measuredHz = (cnt * 1000000.0f) / (float)dtUs;
  gravX = axSum / cnt;
  gravY = aySum / cnt;
  gravZ = azSum / cnt;
  gBiasX = sx / cnt;
  gBiasY = sy / cnt;
  gBiasZ = sz / cnt;

  Serial.print(F("OK CAL odr=")); Serial.print(measuredHz, 1);
  Serial.print(F(" gbias="));
  Serial.print(gBiasX, 2); Serial.print(',');
  Serial.print(gBiasY, 2); Serial.print(',');
  Serial.println(gBiasZ, 2);
}

static void evaluateOnTestPool() {
  if (testCount == 0) {
    Serial.println(F("ERR EVAL test_pool_empty"));
    return;
  }

  int cm[NUM_CLASSES][NUM_CLASSES] = {{0}};
  int correct = 0;
  int disturbTotal = 0;
  int disturbFalseAct = 0;

  unsigned long t0 = micros();
  for (int i = 0; i < testCount; i++) {
    float probs[NUM_CLASSES];
    int pred = model.predict(testX[i], probs);
    int gt = (int)testY[i];
    cm[gt][pred]++;
    if (pred == gt) correct++;
    if (gt == 4) {
      disturbTotal++;
      if (pred != 4) disturbFalseAct++;
    }
  }
  unsigned long totalUs = micros() - t0;
  float avgInferUs = (float)totalUs / (float)testCount;

  // Macro-F1 across classes present in TEST pool
  float f1Sum = 0.0f;
  int activeClasses = 0;
  for (int c = 0; c < NUM_CLASSES; c++) {
    int tp = cm[c][c];
    int rowSum = 0, colSum = 0;
    for (int k = 0; k < NUM_CLASSES; k++) {
      rowSum += cm[c][k];
      colSum += cm[k][c];
    }
    if (rowSum > 0) {
      activeClasses++;
      float denom = (float)(rowSum + colSum);
      f1Sum += (denom > 0.0f) ? (2.0f * (float)tp / denom) : 0.0f;
    }
  }
  float macroF1 = (activeClasses > 0) ? (f1Sum / (float)activeClasses) : 0.0f;
  float accPct = 100.0f * (float)correct / (float)testCount;
  float farPct = (disturbTotal > 0) ? (100.0f * (float)disturbFalseAct / (float)disturbTotal) : 0.0f;

  // Machine-readable summary line (matches docs/protocol.md)
  Serial.print(F("OK EVAL acc=")); Serial.print(accPct, 2);
  Serial.print(F(" macro_f1=")); Serial.print(macroF1, 4);
  Serial.print(F(" far=")); Serial.print(farPct, 2);
  Serial.print(F(" infer_us=")); Serial.print(avgInferUs, 1);
  Serial.print(F(" n=")); Serial.print(testCount);
  Serial.print(F(" cm="));
  for (int r = 0; r < NUM_CLASSES; r++) {
    for (int c = 0; c < NUM_CLASSES; c++) {
      Serial.print(cm[r][c]);
      if (!(r == NUM_CLASSES - 1 && c == NUM_CLASSES - 1)) Serial.print(',');
    }
  }
  Serial.println();

  // Human-readable matrix for Serial Monitor inspection
  Serial.println(F("CM (rows=True 0..4, cols=Pred 0..4):"));
  for (int r = 0; r < NUM_CLASSES; r++) {
    Serial.print(F("  ")); Serial.print(r); Serial.print(':');
    for (int c = 0; c < NUM_CLASSES; c++) {
      Serial.print('\t'); Serial.print(cm[r][c]);
    }
    Serial.println();
  }
}

static bool parsePoolToken(const char* tok, bool &isTest) {
  if (!tok) return false;
  if (strcmp(tok, "TEST") == 0 || strcmp(tok, "test") == 0 || strcmp(tok, "T") == 0) {
    isTest = true;
    return true;
  }
  if (strcmp(tok, "TRAIN") == 0 || strcmp(tok, "train") == 0 || strcmp(tok, "R") == 0) {
    isTest = false;
    return true;
  }
  return false;
}

static void processCommand(char* line) {
  // Trim trailing whitespace
  int len = strlen(line);
  while (len > 0 && (line[len - 1] == '\r' || line[len - 1] == '\n' || line[len - 1] == ' ')) {
    line[--len] = '\0';
  }
  if (len == 0) return;

  char* cmd = strtok(line, " \t");
  if (!cmd) return;

  if (strcmp(cmd, "PING") == 0) {
    Serial.print(F("OK PONG NODE="));
    Serial.print(NODE_ID);
    Serial.print(F(" PARAMS="));
    Serial.println(TOTAL_PARAMS);
  } else if (strcmp(cmd, "STATUS") == 0) {
    printStatus();
  } else if (strcmp(cmd, "HELP") == 0 || strcmp(cmd, "h") == 0) {
    printHelp();
  } else if (strcmp(cmd, "CAL") == 0) {
    nodeState = STATE_IDLE;
    calibrateIMU();
  } else if (strcmp(cmd, "INIT") == 0) {
    char* seedTok = strtok(nullptr, " \t");
    uint32_t seed = seedTok ? (uint32_t)strtoul(seedTok, nullptr, 10) : 42UL;
    model.initRandom(seed);
    Serial.print(F("OK INIT seed="));
    Serial.println(seed);
  } else if (strcmp(cmd, "COLLECT") == 0 || strcmp(cmd, "STREAM") == 0) {
    bool isStream = (strcmp(cmd, "STREAM") == 0);
    char* clsTok = strtok(nullptr, " \t");
    char* poolTok = strtok(nullptr, " \t");
    int cls = clsTok ? atoi(clsTok) : -1;
    bool isTest = false;
    if (cls < 0 || cls >= NUM_CLASSES || !parsePoolToken(poolTok, isTest)) {
      Serial.println(F("ERR USAGE COLLECT <0..4> <TRAIN|TEST>"));
      return;
    }
    activeClass = cls;
    targetIsTest = isTest;
    capturing = false;
    nodeState = isStream ? STATE_COLLECT_CONT : STATE_COLLECT_ONE;
    Serial.print(F("READY_CAPTURE mode="));
    Serial.print(isStream ? F("STREAM") : F("ONE"));
    Serial.print(F(" pool="));
    Serial.print(targetIsTest ? F("TEST") : F("TRAIN"));
    Serial.print(F(" class="));
    Serial.print(activeClass);
    Serial.print(F(" name="));
    Serial.println(CLASS_NAMES[activeClass]);
  } else if (strcmp(cmd, "STOP") == 0 || strcmp(cmd, "LIVE_OFF") == 0) {
    nodeState = STATE_IDLE;
    capturing = false;
    digitalWrite(LED_BUILTIN, LOW);
    Serial.println(F("OK STOP"));
  } else if (strcmp(cmd, "UNDO") == 0) {
    char* poolTok = strtok(nullptr, " \t");
    bool isTest = false;
    if (!parsePoolToken(poolTok, isTest)) {
      Serial.println(F("ERR USAGE UNDO <TRAIN|TEST>"));
      return;
    }
    if (isTest) {
      if (testCount > 0) testCount--;
      Serial.print(F("OK UNDO pool=TEST count=")); Serial.println(testCount);
    } else {
      if (trainCount > 0) trainCount--;
      Serial.print(F("OK UNDO pool=TRAIN count=")); Serial.println(trainCount);
    }
  } else if (strcmp(cmd, "CLEAR") == 0) {
    char* poolTok = strtok(nullptr, " \t");
    if (!poolTok) {
      Serial.println(F("ERR USAGE CLEAR <TRAIN|TEST|ALL>"));
      return;
    }
    if (strcmp(poolTok, "ALL") == 0 || strcmp(poolTok, "all") == 0) {
      trainCount = 0; testCount = 0;
      Serial.println(F("OK CLEAR pool=ALL"));
    } else if (strcmp(poolTok, "TRAIN") == 0 || strcmp(poolTok, "train") == 0) {
      trainCount = 0;
      Serial.println(F("OK CLEAR pool=TRAIN"));
    } else if (strcmp(poolTok, "TEST") == 0 || strcmp(poolTok, "test") == 0) {
      testCount = 0;
      Serial.println(F("OK CLEAR pool=TEST"));
    } else {
      Serial.println(F("ERR USAGE CLEAR <TRAIN|TEST|ALL>"));
    }
  } else if (strcmp(cmd, "CLEAR_CLASS") == 0) {
    char* clsTok = strtok(nullptr, " \t");
    char* poolTok = strtok(nullptr, " \t");
    int cls = clsTok ? atoi(clsTok) : -1;
    bool isTest = false;
    if (cls < 0 || cls >= NUM_CLASSES || !parsePoolToken(poolTok, isTest)) {
      Serial.println(F("ERR USAGE CLEAR_CLASS <0..4> <TRAIN|TEST>"));
      return;
    }
    int removed = 0;
    if (!isTest) {
      int writeIdx = 0;
      for (int i = 0; i < trainCount; i++) {
        if ((int)trainY[i] == cls) {
          removed++;
        } else {
          if (writeIdx != i) {
            memcpy(trainX[writeIdx], trainX[i], sizeof(float) * NUM_FEATS);
            trainY[writeIdx] = trainY[i];
          }
          writeIdx++;
        }
      }
      trainCount = writeIdx;
      Serial.print(F("OK CLEAR_CLASS pool=TRAIN class=")); Serial.print(cls);
      Serial.print(F(" removed=")); Serial.print(removed);
      Serial.print(F(" remaining=")); Serial.println(trainCount);
    } else {
      int writeIdx = 0;
      for (int i = 0; i < testCount; i++) {
        if ((int)testY[i] == cls) {
          removed++;
        } else {
          if (writeIdx != i) {
            memcpy(testX[writeIdx], testX[i], sizeof(float) * NUM_FEATS);
            testY[writeIdx] = testY[i];
          }
          writeIdx++;
        }
      }
      testCount = writeIdx;
      Serial.print(F("OK CLEAR_CLASS pool=TEST class=")); Serial.print(cls);
      Serial.print(F(" removed=")); Serial.print(removed);
      Serial.print(F(" remaining=")); Serial.println(testCount);
    }
  } else if (strcmp(cmd, "LOAD_SAMPLE") == 0) {
    nodeState = STATE_IDLE;
    capturing = false;
    char* clsTok = strtok(nullptr, " \t");
    char* poolTok = strtok(nullptr, " \t");
    int cls = clsTok ? atoi(clsTok) : -1;
    bool isTest = false;
    if (cls < 0 || cls >= NUM_CLASSES || !parsePoolToken(poolTok, isTest)) {
      Serial.println(F("ERR USAGE LOAD_SAMPLE <0..4> <TRAIN|TEST>"));
      return;
    }
    if (!isTest && trainCount >= MAX_TRAIN_SAMPLES) {
      Serial.println(F("ERR TRAIN_POOL_FULL"));
      return;
    }
    if (isTest && testCount >= MAX_TEST_SAMPLES) {
      Serial.println(F("ERR TEST_POOL_FULL"));
      return;
    }
    float feat[NUM_FEATS];
    if (!recvSampleSerial(feat)) {
      Serial.println(F("ERR LOAD_SAMPLE timeout"));
      return;
    }
    if (!isTest) {
      memcpy(trainX[trainCount], feat, sizeof(feat));
      trainY[trainCount] = (uint8_t)cls;
      trainCount++;
      Serial.print(F("OK LOAD_SAMPLE pool=TRAIN class=")); Serial.print(cls);
      Serial.print(F(" count=")); Serial.println(trainCount);
    } else {
      memcpy(testX[testCount], feat, sizeof(feat));
      testY[testCount] = (uint8_t)cls;
      testCount++;
      Serial.print(F("OK LOAD_SAMPLE pool=TEST class=")); Serial.print(cls);
      Serial.print(F(" count=")); Serial.println(testCount);
    }
  } else if (strcmp(cmd, "TRAIN") == 0) {
    nodeState = STATE_IDLE;
    capturing = false;
    if (trainCount < NUM_CLASSES) {
      Serial.println(F("ERR TRAIN not_enough_samples"));
      return;
    }
    char* epTok = strtok(nullptr, " \t");
    char* lrTok = strtok(nullptr, " \t");
    int epochs = epTok ? atoi(epTok) : 40;
    float lr = lrTok ? (float)atof(lrTok) : DEFAULT_LR;
    if (epochs < 1) epochs = 1;
    if (lr <= 0.0f) lr = DEFAULT_LR;

    TrainResult r = model.trainEpochs(
        trainX, trainY, trainCount,
        epochs, lr, DEFAULT_MOMENTUM, DEFAULT_WEIGHT_DECAY, DEFAULT_BATCH_SIZE,
        arduinoMillis, onEpochProgress);

    Serial.print(F("OK TRAIN ms=")); Serial.print(r.elapsedMs);
    Serial.print(F(" dw=")); Serial.print(r.weightDeltaNorm, 4);
    Serial.print(F(" n=")); Serial.print(trainCount);
    Serial.print(F(" loss=")); Serial.print(r.finalLoss, 4);
    Serial.print(F(" acc=")); Serial.println(r.finalAcc, 1);
  } else if (strcmp(cmd, "EVAL") == 0) {
    nodeState = STATE_IDLE;
    evaluateOnTestPool();
  } else if (strcmp(cmd, "LIVE_ON") == 0) {
    capturing = false;
    nodeState = STATE_LIVE;
    Serial.println(F("OK LIVE_ON"));
  } else if (strcmp(cmd, "GET_WEIGHTS") == 0) {
    nodeState = STATE_IDLE;
    sendWeightsSerial(model, trainCount);
  } else if (strcmp(cmd, "SET_WEIGHTS") == 0) {
    nodeState = STATE_IDLE;
    float csum = 0.0f;
    if (recvWeightsSerial(model, csum)) {
      Serial.print(F("OK SET_WEIGHTS len="));
      Serial.print(TOTAL_PARAMS);
      Serial.print(F(" sum="));
      Serial.println(csum, 4);
    } else {
      Serial.println(F("ERR SET_WEIGHTS timeout"));
    }
  } else {
    Serial.print(F("ERR UNKNOWN_CMD "));
    Serial.println(cmd);
  }
}

static void pollSerial() {
  while (Serial.available() > 0) {
    char c = (char)Serial.read();
    if (c == '\n') {
      cmdLine[cmdLen] = '\0';
      processCommand(cmdLine);
      cmdLen = 0;
    } else if (c != '\r') {
      if (cmdLen < (int)sizeof(cmdLine) - 1) {
        cmdLine[cmdLen++] = c;
      }
    }
  }
}

static void handleCompletedGesture(int validFrames, unsigned long durMs) {
  float feat[NUM_FEATS];
  extractGestureFeatures(rawBuf, validFrames, feat);

  if (nodeState == STATE_COLLECT_ONE || nodeState == STATE_COLLECT_CONT) {
    int savedCount = 0;
    if (!targetIsTest) {
      if (trainCount < MAX_TRAIN_SAMPLES) {
        memcpy(trainX[trainCount], feat, sizeof(feat));
        trainY[trainCount] = (uint8_t)activeClass;
        trainCount++;
        savedCount = trainCount;
      } else {
        Serial.println(F("ERR TRAIN_POOL_FULL"));
        nodeState = STATE_IDLE;
        return;
      }
    } else {
      if (testCount < MAX_TEST_SAMPLES) {
        memcpy(testX[testCount], feat, sizeof(feat));
        testY[testCount] = (uint8_t)activeClass;
        testCount++;
        savedCount = testCount;
      } else {
        Serial.println(F("ERR TEST_POOL_FULL"));
        nodeState = STATE_IDLE;
        return;
      }
    }

    // Stream extracted 36-D feature vector so host collector can archive CSV if desired
    Serial.print(F("SAMPLE pool=")); Serial.print(targetIsTest ? F("TEST") : F("TRAIN"));
    Serial.print(F(" class=")); Serial.print(activeClass);
    Serial.print(F(" count=")); Serial.print(savedCount);
    Serial.print(F(" dur=")); Serial.print(durMs);
    Serial.print(F(" frames=")); Serial.print(validFrames);
    Serial.print(F(" feat="));
    for (int i = 0; i < NUM_FEATS; i++) {
      Serial.print(feat[i], 5);
      if (i < NUM_FEATS - 1) Serial.print(',');
    }
    Serial.println();

    Serial.print(F("OK SAMPLE class=")); Serial.print(activeClass);
    Serial.print(F(" count=")); Serial.println(savedCount);

    if (nodeState == STATE_COLLECT_ONE) {
      nodeState = STATE_IDLE;
    }
  } else if (nodeState == STATE_LIVE) {
    float probs[NUM_CLASSES];
    unsigned long t0 = micros();
    int pred = model.predict(feat, probs);
    unsigned long inferUs = micros() - t0;

    Serial.print(F("PRED class=")); Serial.print(pred);
    Serial.print(F(" name=")); Serial.print(CLASS_NAMES[pred]);
    Serial.print(F(" conf=")); Serial.print(probs[pred] * 100.0f, 1);
    Serial.print(F(" infer_us=")); Serial.print(inferUs);
    Serial.print(F(" probs="));
    for (int c = 0; c < NUM_CLASSES; c++) {
      Serial.print(probs[c], 3);
      if (c < NUM_CLASSES - 1) Serial.print(',');
    }
    Serial.println();
  }
}

void setup() {
  pinMode(LED_BUILTIN, OUTPUT);
  digitalWrite(LED_BUILTIN, LOW);

  Serial.begin(SERIAL_BAUD);
  while (!Serial) delay(10);
  delay(400);

  if (!IMU.begin()) {
    Serial.println(F("ERR IMU_INIT_FAILED"));
    while (true) {
      digitalWrite(LED_BUILTIN, HIGH); delay(200);
      digitalWrite(LED_BUILTIN, LOW);  delay(200);
    }
  }

  // Always start from deterministic random weights ON-DEVICE (zero PC pretraining)
  model.initRandom(42UL);
  calibrateIMU();

  Serial.print(F("OK READY NODE=")); Serial.print(NODE_ID);
  Serial.print(F(" PARAMS=")); Serial.println(TOTAL_PARAMS);
  printHelp();
}

void loop() {
  pollSerial();

  if (!IMU.accelerationAvailable() || !IMU.gyroscopeAvailable()) {
    return;
  }

  float ax, ay, az, gx, gy, gz;
  IMU.readAcceleration(ax, ay, az);
  IMU.readGyroscope(gx, gy, gz);
  gx -= gBiasX;
  gy -= gBiasY;
  gz -= gBiasZ;

  // Maintain pre-trigger ring buffer & track current grip gravity whenever not actively capturing
  if (nodeState == STATE_IDLE || !capturing) {
    preBuf[preHead][0] = ax; preBuf[preHead][1] = ay; preBuf[preHead][2] = az;
    preBuf[preHead][3] = gx; preBuf[preHead][4] = gy; preBuf[preHead][5] = gz;
    preHead = (preHead + 1) % PRE_FRAMES;
    if (preHead == 0) preFilled = true;

    // Smoothly adapt 3D gravity vector to any new grip tilt before a gesture starts
    gravX = (1.0f - GRAV_ALPHA) * gravX + GRAV_ALPHA * ax;
    gravY = (1.0f - GRAV_ALPHA) * gravY + GRAV_ALPHA * ay;
    gravZ = (1.0f - GRAV_ALPHA) * gravZ + GRAV_ALPHA * az;
  }

  if (nodeState == STATE_IDLE) return;

  // True 3D linear dynamic acceleration (eliminates horizontal swipe Pythagorean blind spot)
  float lx = ax - gravX;
  float ly = ay - gravY;
  float lz = az - gravZ;
  float linAcc = sqrtf(lx * lx + ly * ly + lz * lz);
  float gyroMag = sqrtf(gx * gx + gy * gy + gz * gz);
  unsigned long nowMs = millis();

  if (!capturing) {
    bool triggered = (linAcc > ACC_TRIG_G) || (gyroMag > GYRO_TRIG_DPS);
    if (nowMs >= cooldownUntilMs && triggered) {
      // Copy pre-trigger ring buffer in chronological order
      int start = preFilled ? preHead : 0;
      int avail = preFilled ? PRE_FRAMES : preHead;
      capIdx = 0;
      for (int i = 0; i < avail; i++) {
        int idx = (start + i) % PRE_FRAMES;
        memcpy(rawBuf[capIdx], preBuf[idx], sizeof(float) * IMU_CHANNELS);
        capIdx++;
      }
      capturing = true;
      capStartMs = nowMs;
      lastActiveMs = nowMs;
      lastActiveIdx = capIdx - 1;
      digitalWrite(LED_BUILTIN, HIGH);
    }
    return;
  }

  // Actively capturing gesture frames (gravity estimate frozen during motion)
  if (capIdx < MAX_RAW_FRAMES) {
    rawBuf[capIdx][0] = ax; rawBuf[capIdx][1] = ay; rawBuf[capIdx][2] = az;
    rawBuf[capIdx][3] = gx; rawBuf[capIdx][4] = gy; rawBuf[capIdx][5] = gz;
    if ((linAcc > ACC_KEEP_G) || (gyroMag > GYRO_KEEP_DPS)) {
      lastActiveMs = nowMs;
      lastActiveIdx = capIdx;
    }
    capIdx++;
  }

  bool endedBySilence = (nowMs - lastActiveMs >= END_SILENCE_MS);
  bool endedByMax = (capIdx >= MAX_RAW_FRAMES) || (nowMs - capStartMs >= MAX_GESTURE_MS);

  if (endedBySilence || endedByMax) {
    capturing = false;
    digitalWrite(LED_BUILTIN, LOW);
    cooldownUntilMs = nowMs + COOLDOWN_MS;

    // Trim trailing silence while keeping a few tail frames for smooth endpoints
    int validFrames = lastActiveIdx + 4;
    if (validFrames > capIdx) validFrames = capIdx;
    if (validFrames < 6) validFrames = capIdx;

    unsigned long activeDur = (lastActiveMs >= capStartMs) ? (lastActiveMs - capStartMs) : 0UL;
    handleCompletedGesture(validFrames, activeDur);
  }
}
