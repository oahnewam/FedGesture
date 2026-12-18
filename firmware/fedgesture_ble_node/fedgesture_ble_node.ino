/*
 * FedGesture BLE Node — On-Device From-Scratch Training + Board-to-Board BLE FedAvg
 * Target: 2x Arduino Nano 33 BLE Sense (on 2 separate PCs via USB Serial Monitor)
 *
 * How to flash:
 *   - Board 1 (PC 1, Central / FedAvg Aggregator): keep  #define NODE_ROLE_CENTRAL 1
 *   - Board 2 (PC 2, Peripheral / Worker)        : set   #define NODE_ROLE_CENTRAL 0
 *
 * Architecture:
 *   - PC 1 <-> Board 1 (USB Serial console / CSV data loader only; PC NEVER trains)
 *   - PC 2 <-> Board 2 (USB Serial console / CSV data loader only; PC NEVER trains)
 *   - Board 1 <=== Direct BLE (677 float32 = 2,708 B, 170x20B chunks) ===> Board 2
 *     * Board 1 pulls Board 2's weights + n2 over BLE, computes sample-weighted FedAvg
 *       directly on Board 1's Cortex-M4F, updates itself, and pushes global weights back!
 *     * Zero raw sensor data ever leaves either board.
 *
 * Fully compatible with data_collection/record_dataset.py and coordinator/load_dataset.py.
 * Serial Monitor: 115200 baud, Newline
 */

// =========================================================================
// CHANGE THIS FOR EACH BOARD:  1 = Board 1 (Central), 0 = Board 2 (Peripheral)
// =========================================================================
#define NODE_ROLE_CENTRAL 1

#include <Arduino_LSM9DS1.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "config.h"
#include "features.h"
#include "mlp_trainer.h"
#include "protocol.h"
#include "ble_fedavg.h"

constexpr int NODE_ID = (NODE_ROLE_CENTRAL ? 1 : 2);
constexpr int PRE_FRAMES = 10;

// ---- Static / Global Storage ----
// Current local model, replaced by the shared model after a successful FedAvg exchange.
GestureMLP model;

// Circular buffer of recent IMU frames. preHead points to the next write position.
// Including these frames at the start of a gesture preserves its initial motion.
static float preBuf[PRE_FRAMES][IMU_CHANNELS];
static int preHead = 0;
static bool preFilled = false;

// Active gesture window in chronological order [ax, ay, az, gx, gy, gz].
// Capture indices and timestamps track motion duration, inactivity and cooldown.
static float rawBuf[MAX_RAW_FRAMES][IMU_CHANNELS];
static bool capturing = false;
static int capIdx = 0;
static int lastActiveIdx = 0;
static unsigned long capStartMs = 0;
static unsigned long lastActiveMs = 0;
static unsigned long cooldownUntilMs = 0;

// Separate SRAM pools hold 36-dimensional features and their class labels.
// TRAIN supplies SGD samples. TEST supplies held-out evaluation samples.
// Static allocation keeps the large sample arrays outside the Mbed thread stack.
static float trainX[MAX_TRAIN_SAMPLES][NUM_FEATS];
static uint8_t trainY[MAX_TRAIN_SAMPLES];
static int trainCount = 0;

static float testX[MAX_TEST_SAMPLES][NUM_FEATS];
static uint8_t testY[MAX_TEST_SAMPLES];
static int testCount = 0;

// Stationary gyroscope bias (deg/s), gravity estimate (g) and measured sample rate (Hz).
static float gBiasX = 0.0f, gBiasY = 0.0f, gBiasZ = 0.0f;
static float gravX = 0.0f, gravY = 0.0f, gravZ = 1.0f;
static float measuredHz = 119.0f;

// State machine selects the action taken when a gesture is completed.
// IDLE maintains the IMU history, COLLECT saves labeled features, LIVE predicts the class.
enum NodeState {
  STATE_IDLE = 0,
  STATE_COLLECT_ONE = 1,
  STATE_COLLECT_CONT = 2,
  STATE_LIVE = 3
};

static NodeState nodeState = STATE_IDLE;
static bool targetIsTest = false;
static int activeClass = 0;

// Newline-terminated USB Serial command buffer shared by the console and Python tools.
static char cmdLine[96];
static int cmdLen = 0;

static unsigned long arduinoMillis() { return millis(); }

// Training callback forwards epoch metrics using the host's expected log format.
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

// Report the active node role and per-class counts in both sample pools.
static void printStatus() {
  int trC[NUM_CLASSES] = {0};
  int teC[NUM_CLASSES] = {0};
  for (int i = 0; i < trainCount; i++) trC[trainY[i]]++;
  for (int i = 0; i < testCount; i++) teC[testY[i]]++;

  Serial.print(F("STATUS NODE=")); Serial.print(NODE_ID);
  Serial.print(F(" ROLE=")); Serial.print(NODE_ROLE_CENTRAL ? F("CENTRAL") : F("PERIPHERAL"));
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
  Serial.println(F("\n============= FedGesture BLE Node Commands ============="));
  Serial.print(F("This board: NODE=")); Serial.print(NODE_ID);
  Serial.println(NODE_ROLE_CENTRAL ? F(" (Board 1: BLE CENTRAL / FedAvg Aggregator)")
                                   : F(" (Board 2: BLE PERIPHERAL / Worker)"));
  Serial.println(F("Classes: 0=Swipe_Left 1=Swipe_Right 2=Circle 3=Flip_Shake 4=Idle_Disturb"));
  Serial.println(F("  PING / STATUS / CAL / INIT [seed]"));
  Serial.println(F("  COLLECT <0..4> <TRAIN|TEST> | STREAM <0..4> <TRAIN|TEST> | STOP"));
  Serial.println(F("  UNDO <TRAIN|TEST> | CLEAR <TRAIN|TEST|ALL> | CLEAR_CLASS <0..4> <TRAIN|TEST>"));
  Serial.println(F("  LOAD_SAMPLE <0..4> <TRAIN|TEST> (used by load_dataset.py)"));
  Serial.println(F("  TRAIN [epochs] [lr]         -> Local on-device SGD (e.g. TRAIN 10 0.05)"));
  Serial.println(F("  EVAL                        -> Accuracy, Macro-F1, FAR, infer_us, 5x5 CM"));
  Serial.println(F("  LIVE_ON / LIVE_OFF          -> Real-time gesture inference"));
#if NODE_ROLE_CENTRAL == 1
  Serial.println(F("  BLE_FEDAVG                  -> Run 1 BLE FedAvg sync round with Board 2"));
  Serial.println(F("  BLE_MASTER [R] [E] [lr] [s] -> Auto multi-round BLE FL (default 5 10 0.05 42)"));
#else
  Serial.println(F("  BLE_SERVE                   -> Advertise & wait for 1 BLE FedAvg sync"));
  Serial.println(F("  BLE_WORKER [R] [E] [lr] [s] -> Auto multi-round BLE FL (default 5 10 0.05 42)"));
#endif
  Serial.println(F("  WEIGHT_SUM                  -> Print current model weight checksum"));
  Serial.println(F("========================================================"));
}

// Keep the board stationary while acquiring 200 paired IMU samples.
// Estimate the initial gravity vector and the gyroscope's zero-rate offsets.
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
  // Sample rate = N / elapsed_seconds.
  // Gravity estimate = mean(acceleration), gyro bias = mean(angular velocity).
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

// Evaluation results shared by manual EVAL and the autonomous federated loop.
struct EvalMetrics {
  bool valid;
  float accPct;
  float macroF1;
  float farPct;
  float avgInferUs;
};

// Evaluate the current model on the local TEST pool using forward inference.
static EvalMetrics evaluateOnTestPool(bool verboseMatrix = true) {
  EvalMetrics em = {false, 0.0f, 0.0f, 0.0f, 0.0f};
  if (testCount == 0) {
    if (verboseMatrix) Serial.println(F("ERR EVAL test_pool_empty"));
    return em;
  }

  // Confusion matrix layout: cm[true_class][predicted_class].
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
    // Class 4 is Idle_Disturb. Predicting an active gesture here is a false activation.
    if (gt == 4) {
      disturbTotal++;
      if (pred != 4) disturbFalseAct++;
    }
  }
  unsigned long totalUs = micros() - t0;
  // Average measured time per test sample in microseconds, including metric bookkeeping.
  float avgInferUs = (float)totalUs / (float)testCount;

  // F1_c = 2 * TP_c / (2 * TP_c + FP_c + FN_c)
  //      = 2 * cm[c][c] / (rowSum_c + colSum_c).
  // Macro-F1 averages the classes represented in this TEST pool.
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
  // Accuracy (%) = 100 * correct / N.
  // False activation rate (%) = 100 * false_activations / Idle_Disturb_count.
  float macroF1 = (activeClasses > 0) ? (f1Sum / (float)activeClasses) : 0.0f;
  float accPct = 100.0f * (float)correct / (float)testCount;
  float farPct = (disturbTotal > 0) ? (100.0f * (float)disturbFalseAct / (float)disturbTotal) : 0.0f;

  em.valid = true;
  em.accPct = accPct;
  em.macroF1 = macroF1;
  em.farPct = farPct;
  em.avgInferUs = avgInferUs;

  // Machine-readable metrics and row-major confusion matrix for CSV experiment logs.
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

  if (verboseMatrix) {
    Serial.println(F("CM (rows=True 0..4, cols=Pred 0..4):"));
    for (int r = 0; r < NUM_CLASSES; r++) {
      Serial.print(F("  ")); Serial.print(r); Serial.print(':');
      for (int c = 0; c < NUM_CLASSES; c++) {
        Serial.print('\t'); Serial.print(cm[r][c]);
      }
      Serial.println();
    }
  }
  return em;
}

// Export the current parameter vector and calculate the BLE protocol checksum.
static float currentWeightChecksum() {
  model.exportWeights(bleLocalFlat);
  return bleWeightChecksum(bleLocalFlat);
}

constexpr unsigned long BLE_ROUND_START_DELAY_MS = 400;
constexpr unsigned long BLE_ROUND_RETRY_DELAY_MS = 800;
constexpr int BLE_ROUND_MAX_ATTEMPTS = 3;
constexpr unsigned long BLE_MASTER_ROUND_PAUSE_MS = 500;
constexpr unsigned long BLE_WORKER_ROUND_PAUSE_MS = 200;

// Execute a complete federated experiment locally when BLE_MASTER/BLE_WORKER is used.
// Each round runs local SGD -> local evaluation -> BLE FedAvg -> global-model evaluation.
static void runAutoBleFederated(int rounds, int localEpochs, float lr, uint32_t seed) {
  if (trainCount < NUM_CLASSES) {
    Serial.println(F("ERR AUTO_BLE_FL not_enough_train_samples"));
    return;
  }

  // A shared seed initializes both nodes with the same model parameters.
  model.initRandom(seed);
  float initSum = currentWeightChecksum();
  Serial.print(F("FED_START role="));
  Serial.print(NODE_ROLE_CENTRAL ? F("MASTER") : F("WORKER"));
  Serial.print(F(" rounds=")); Serial.print(rounds);
  Serial.print(F(" epochs=")); Serial.print(localEpochs);
  Serial.print(F(" lr=")); Serial.print(lr, 4);
  Serial.print(F(" seed=")); Serial.print(seed);
  Serial.print(F(" n_train=")); Serial.print(trainCount);
  Serial.print(F(" n_test=")); Serial.print(testCount);
  Serial.print(F(" init_sum=")); Serial.println(initSum, 4);

  // Round zero measures the initial random model before any local training.
  EvalMetrics m0 = evaluateOnTestPool(false);
  Serial.print(F("FED_ROUND r=0 role="));
  Serial.print(NODE_ROLE_CENTRAL ? F("MASTER") : F("WORKER"));
  Serial.print(F(" pre_acc=")); Serial.print(m0.accPct, 2);
  Serial.print(F(" post_acc=")); Serial.print(m0.accPct, 2);
  Serial.print(F(" post_f1=")); Serial.print(m0.macroF1, 4);
  Serial.print(F(" post_far=")); Serial.print(m0.farPct, 2);
  Serial.print(F(" train_ms=0 dw=0.0000 loss=0.0000 sum="));
  Serial.println(initSum, 4);

  for (int r = 1; r <= rounds; r++) {
    Serial.print(F("\n--- [BLE FL Round ")); Serial.print(r);
    Serial.print('/'); Serial.print(rounds); Serial.println(F("] ---"));

    // 1. Local on-device training from current shared weights
    TrainResult tr = model.trainEpochs(
        trainX, trainY, trainCount,
        localEpochs, lr, DEFAULT_MOMENTUM, DEFAULT_WEIGHT_DECAY, DEFAULT_BATCH_SIZE,
        arduinoMillis, onEpochProgress);

    // Pre-sync evaluation measures the locally trained model on this node's TEST pool.
    EvalMetrics preEval = evaluateOnTestPool(false);

    // 2. Board-to-board BLE FedAvg synchronization (with retry on Central)
    bool synced = false;
#if NODE_ROLE_CENTRAL == 1
    delay(BLE_ROUND_START_DELAY_MS); // Give Peripheral a brief head start to begin advertising
    for (int attempt = 1; attempt <= BLE_ROUND_MAX_ATTEMPTS && !synced; attempt++) {
      if (attempt > 1) {
        Serial.print(F("BLE_RETRY attempt=")); Serial.println(attempt);
        delay(BLE_ROUND_RETRY_DELAY_MS);
      }
      synced = runBleFedAvgRound(model, trainCount);
    }
#else
    synced = runBleServeOnce(model, trainCount);
#endif

    // End the autonomous experiment on a failed exchange to avoid advancing the round.
    if (!synced) {
      Serial.print(F("ERR FED_ABORTED round=")); Serial.println(r);
      return;
    }

    // 3. Evaluate aggregated global model on local held-out TEST set
    EvalMetrics postEval = evaluateOnTestPool(r == rounds);
    float gSum = currentWeightChecksum();

    Serial.print(F("FED_ROUND r=")); Serial.print(r);
    Serial.print(F(" role=")); Serial.print(NODE_ROLE_CENTRAL ? F("MASTER") : F("WORKER"));
    Serial.print(F(" pre_acc=")); Serial.print(preEval.accPct, 2);
    Serial.print(F(" post_acc=")); Serial.print(postEval.accPct, 2);
    Serial.print(F(" post_f1=")); Serial.print(postEval.macroF1, 4);
    Serial.print(F(" post_far=")); Serial.print(postEval.farPct, 2);
    Serial.print(F(" train_ms=")); Serial.print(tr.elapsedMs);
    Serial.print(F(" dw=")); Serial.print(tr.weightDeltaNorm, 4);
    Serial.print(F(" loss=")); Serial.print(tr.finalLoss, 4);
    Serial.print(F(" sum=")); Serial.println(gSum, 4);

    // Brief pause between rounds so both boards finish disconnecting cleanly
    delay(NODE_ROLE_CENTRAL ? BLE_MASTER_ROUND_PAUSE_MS : BLE_WORKER_ROUND_PAUSE_MS);
  }

  Serial.print(F("OK FED_DONE role="));
  Serial.print(NODE_ROLE_CENTRAL ? F("MASTER") : F("WORKER"));
  Serial.print(F(" rounds=")); Serial.print(rounds);
  Serial.print(F(" final_sum=")); Serial.println(currentWeightChecksum(), 4);
}

// Translate accepted pool names and aliases to the TRAIN/TEST selection.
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

// Serial command handlers keep argument parsing and command-specific actions together.
static void handleInit() {
  char* seedTok = strtok(nullptr, " \t");
  uint32_t seed = seedTok ? (uint32_t)strtoul(seedTok, nullptr, 10) : 42UL;
  model.initRandom(seed);
  Serial.print(F("OK INIT seed=")); Serial.println(seed);
}

// Arm one-shot or continuous collection. The label is provided by the host or operator.
static void handleCollect(bool isStream) {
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
  Serial.print(F("READY_CAPTURE mode=")); Serial.print(isStream ? F("STREAM") : F("ONE"));
  Serial.print(F(" pool=")); Serial.print(targetIsTest ? F("TEST") : F("TRAIN"));
  Serial.print(F(" class=")); Serial.print(activeClass);
  Serial.print(F(" name=")); Serial.println(CLASS_NAMES[activeClass]);
}

// Remove the last logical sample by decrementing the selected pool's count.
static void handleUndo() {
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
}

// Reset sample counts so the corresponding SRAM pool can be filled again.
static void handleClear() {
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
}

// Compact the selected pool in place, keeping features and labels aligned.
// wIdx tracks the next retained sample position to preserve the original order.
static void handleClearClass() {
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
    int wIdx = 0;
    for (int i = 0; i < trainCount; i++) {
      if ((int)trainY[i] == cls) { removed++; }
      else {
        if (wIdx != i) {
          memcpy(trainX[wIdx], trainX[i], sizeof(float) * NUM_FEATS);
          trainY[wIdx] = trainY[i];
        }
        wIdx++;
      }
    }
    trainCount = wIdx;
    Serial.print(F("OK CLEAR_CLASS pool=TRAIN class=")); Serial.print(cls);
    Serial.print(F(" removed=")); Serial.print(removed);
    Serial.print(F(" remaining=")); Serial.println(trainCount);
  } else {
    int wIdx = 0;
    for (int i = 0; i < testCount; i++) {
      if ((int)testY[i] == cls) { removed++; }
      else {
        if (wIdx != i) {
          memcpy(testX[wIdx], testX[i], sizeof(float) * NUM_FEATS);
          testY[wIdx] = testY[i];
        }
        wIdx++;
      }
    }
    testCount = wIdx;
    Serial.print(F("OK CLEAR_CLASS pool=TEST class=")); Serial.print(cls);
    Serial.print(F(" removed=")); Serial.print(removed);
    Serial.print(F(" remaining=")); Serial.println(testCount);
  }
}

// Restore one labeled 36-dimensional feature vector from the host via Serial.
// The READY_SAMPLE handshake and capacity checks protect the sample-loading path.
static void handleLoadSample() {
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
  if (!isTest && trainCount >= MAX_TRAIN_SAMPLES) { Serial.println(F("ERR TRAIN_POOL_FULL")); return; }
  if (isTest && testCount >= MAX_TEST_SAMPLES) { Serial.println(F("ERR TEST_POOL_FULL")); return; }
  float feat[NUM_FEATS];
  if (!recvSampleSerial(feat)) { Serial.println(F("ERR LOAD_SAMPLE timeout")); return; }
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
}

// Run local on-device SGD with the requested epochs and learning rate.
// The model uses trainX/trainY and returns loss, accuracy, elapsed time and weight change.
static void handleTrain() {
  nodeState = STATE_IDLE;
  capturing = false;
  if (trainCount < NUM_CLASSES) {
    Serial.println(F("ERR TRAIN not_enough_samples"));
    return;
  }
  char* epTok = strtok(nullptr, " \t");
  char* lrTok = strtok(nullptr, " \t");
  int epochs = epTok ? atoi(epTok) : 10;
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
}

// Optional Serial path for importing a complete model using the documented parameter order.
static void handleSetWeights() {
  nodeState = STATE_IDLE;
  float csum = 0.0f;
  if (recvWeightsSerial(model, csum)) {
    Serial.print(F("OK SET_WEIGHTS len=")); Serial.print(TOTAL_PARAMS);
    Serial.print(F(" sum=")); Serial.println(csum, 4);
  } else {
    Serial.println(F("ERR SET_WEIGHTS timeout"));
  }
}

// Parse the shared arguments for BLE_MASTER and BLE_WORKER before entering the round loop.
static void handleAutoBleFederated() {
  nodeState = STATE_IDLE;
  capturing = false;
  char* rTok = strtok(nullptr, " \t");
  char* eTok = strtok(nullptr, " \t");
  char* lTok = strtok(nullptr, " \t");
  char* sTok = strtok(nullptr, " \t");
  int rounds = rTok ? atoi(rTok) : 5;
  int epochs = eTok ? atoi(eTok) : 10;
  float lr = lTok ? (float)atof(lTok) : DEFAULT_LR;
  uint32_t seed = sTok ? (uint32_t)strtoul(sTok, nullptr, 10) : 42UL;
  if (rounds < 1) rounds = 1;
  if (epochs < 1) epochs = 1;
  if (lr <= 0.0f) lr = DEFAULT_LR;
  runAutoBleFederated(rounds, epochs, lr, seed);
}

// Dispatch host commands. strtok also provides the remaining arguments to each handler.
static void processCommand(char* line) {
  int len = strlen(line);
  while (len > 0 && (line[len - 1] == '\r' || line[len - 1] == '\n' || line[len - 1] == ' ')) {
    line[--len] = '\0';
  }
  if (len == 0) return;

  char* cmd = strtok(line, " \t");
  if (!cmd) return;

  if (strcmp(cmd, "PING") == 0) {
    Serial.print(F("OK PONG NODE=")); Serial.print(NODE_ID);
    Serial.print(F(" PARAMS=")); Serial.println(TOTAL_PARAMS);
  } else if (strcmp(cmd, "STATUS") == 0) {
    printStatus();
  } else if (strcmp(cmd, "HELP") == 0 || strcmp(cmd, "h") == 0) {
    printHelp();
  } else if (strcmp(cmd, "CAL") == 0) {
    nodeState = STATE_IDLE;
    calibrateIMU();
  } else if (strcmp(cmd, "INIT") == 0) {
    handleInit();
  } else if (strcmp(cmd, "COLLECT") == 0 || strcmp(cmd, "STREAM") == 0) {
    handleCollect(strcmp(cmd, "STREAM") == 0);
  } else if (strcmp(cmd, "STOP") == 0 || strcmp(cmd, "LIVE_OFF") == 0) {
    nodeState = STATE_IDLE;
    capturing = false;
    digitalWrite(LED_BUILTIN, LOW);
    Serial.println(F("OK STOP"));
  } else if (strcmp(cmd, "UNDO") == 0) {
    handleUndo();
  } else if (strcmp(cmd, "CLEAR") == 0) {
    handleClear();
  } else if (strcmp(cmd, "CLEAR_CLASS") == 0) {
    handleClearClass();
  } else if (strcmp(cmd, "LOAD_SAMPLE") == 0) {
    handleLoadSample();
  } else if (strcmp(cmd, "TRAIN") == 0) {
    handleTrain();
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
    handleSetWeights();
  } else if (strcmp(cmd, "WEIGHT_SUM") == 0) {
    Serial.print(F("OK WEIGHT_SUM sum="));
    Serial.println(currentWeightChecksum(), 4);
  }
#if NODE_ROLE_CENTRAL == 1
  else if (strcmp(cmd, "BLE_FEDAVG") == 0) {
    nodeState = STATE_IDLE;
    capturing = false;
    runBleFedAvgRound(model, trainCount);
  } else if (strcmp(cmd, "BLE_MASTER") == 0) {
    handleAutoBleFederated();
  }
#else
  else if (strcmp(cmd, "BLE_SERVE") == 0) {
    nodeState = STATE_IDLE;
    capturing = false;
    runBleServeOnce(model, trainCount);
  } else if (strcmp(cmd, "BLE_WORKER") == 0) {
    handleAutoBleFederated();
  }
#endif
  else {
    Serial.print(F("ERR UNKNOWN_CMD ")); Serial.println(cmd);
  }
}

// Assemble a command byte by byte, discard carriage returns and dispatch on newline.
static void pollSerial() {
  while (Serial.available() > 0) {
    char c = (char)Serial.read();
    if (c == '\n') {
      cmdLine[cmdLen] = '\0';
      processCommand(cmdLine);
      cmdLen = 0;
    } else if (c != '\r') {
      if (cmdLen < (int)sizeof(cmdLine) - 1) cmdLine[cmdLen++] = c;
    }
  }
}

// Transform the completed IMU window into 6 time steps * 6 channels = 36 features.
// Collection stores the supplied label. Live mode predicts from the current model.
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

    // Publish the extracted features for the host's dataset recorder.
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

    // One-shot mode disarms after saving. Continuous mode remains armed.
    if (nodeState == STATE_COLLECT_ONE) nodeState = STATE_IDLE;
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

// Initialize USB Serial, the IMU and the role-specific BLE subsystem before accepting commands.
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

  if (!initBleSubsystem()) {
    Serial.println(F("ERR BLE_INIT_FAILED"));
    while (true) {
      digitalWrite(LED_BUILTIN, HIGH); delay(100);
      digitalWrite(LED_BUILTIN, LOW);  delay(100);
    }
  }

  // Deterministic random weights ON-DEVICE (zero PC pretraining)
  model.initRandom(42UL);
  calibrateIMU();

  Serial.print(F("OK READY NODE=")); Serial.print(NODE_ID);
  Serial.print(F(" ROLE=")); Serial.print(NODE_ROLE_CENTRAL ? F("CENTRAL") : F("PERIPHERAL"));
  Serial.print(F(" PARAMS=")); Serial.println(TOTAL_PARAMS);
  printHelp();
}

void loop() {
  // Service BLE events and host commands on each iteration before sampling the IMU.
  BLE.poll();
  pollSerial();

  if (!IMU.accelerationAvailable() || !IMU.gyroscopeAvailable()) return;

  // Read paired accelerometer and gyroscope measurements and remove gyro bias.
  float ax, ay, az, gx, gy, gz;
  IMU.readAcceleration(ax, ay, az);
  IMU.readGyroscope(gx, gy, gz);
  gx -= gBiasX;
  gy -= gBiasY;
  gz -= gBiasZ;

  // Outside an active gesture, retain recent frames and track the gravity vector.
  if (nodeState == STATE_IDLE || !capturing) {
    preBuf[preHead][0] = ax; preBuf[preHead][1] = ay; preBuf[preHead][2] = az;
    preBuf[preHead][3] = gx; preBuf[preHead][4] = gy; preBuf[preHead][5] = gz;
    preHead = (preHead + 1) % PRE_FRAMES;
    if (preHead == 0) preFilled = true;

    // Exponential low-pass filter: gravity_t = (1 - alpha) * gravity_(t-1) + alpha * a_t.
    // Hold this estimate during capture so movement has less influence on the trigger reference.
    gravX = (1.0f - GRAV_ALPHA) * gravX + GRAV_ALPHA * ax;
    gravY = (1.0f - GRAV_ALPHA) * gravY + GRAV_ALPHA * ay;
    gravZ = (1.0f - GRAV_ALPHA) * gravZ + GRAV_ALPHA * az;
  }

  if (nodeState == STATE_IDLE) return;

  // Trigger features: linear acceleration magnitude ||a - gravity||_2
  // and gyroscope magnitude ||omega_corrected||_2.
  // The stored IMU frames retain the acceleration vector and corrected angular velocity.
  float lx = ax - gravX;
  float ly = ay - gravY;
  float lz = az - gravZ;
  float linAcc = sqrtf(lx * lx + ly * ly + lz * lz);
  float gyroMag = sqrtf(gx * gx + gy * gy + gz * gz);
  unsigned long nowMs = millis();

  // Start a gesture when either magnitude exceeds its trigger threshold and cooldown has expired.
  if (!capturing) {
    bool triggered = (linAcc > ACC_TRIG_G) || (gyroMag > GYRO_TRIG_DPS);
    if (nowMs >= cooldownUntilMs && triggered) {
      // Copy the pre-trigger ring from its oldest frame to its newest frame.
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

  // Append frames while tracking the last sample above either lower activity threshold.
  if (capIdx < MAX_RAW_FRAMES) {
    rawBuf[capIdx][0] = ax; rawBuf[capIdx][1] = ay; rawBuf[capIdx][2] = az;
    rawBuf[capIdx][3] = gx; rawBuf[capIdx][4] = gy; rawBuf[capIdx][5] = gz;
    if ((linAcc > ACC_KEEP_G) || (gyroMag > GYRO_KEEP_DPS)) {
      lastActiveMs = nowMs;
      lastActiveIdx = capIdx;
    }
    capIdx++;
  }

  // End the window after sustained inactivity or when its frame/time budget is reached.
  bool endedBySilence = (nowMs - lastActiveMs >= END_SILENCE_MS);
  bool endedByMax = (capIdx >= MAX_RAW_FRAMES) || (nowMs - capStartMs >= MAX_GESTURE_MS);

  if (endedBySilence || endedByMax) {
    capturing = false;
    digitalWrite(LED_BUILTIN, LOW);
    cooldownUntilMs = nowMs + COOLDOWN_MS;

    // Trim excess trailing silence while retaining a short post-motion tail.
    int validFrames = lastActiveIdx + 4;
    if (validFrames > capIdx) validFrames = capIdx;
    if (validFrames < 6) validFrames = capIdx;

    unsigned long activeDur = (lastActiveMs >= capStartMs) ? (lastActiveMs - capStartMs) : 0UL;
    handleCompletedGesture(validFrames, activeDur);
  }
}
