#pragma once
#include "config.h"
#include <math.h>
#include <stdint.h>

// Summary metrics returned after an on-device training run
struct TrainResult {
  float finalLoss;
  float finalAcc;
  float weightDeltaNorm;
  unsigned long elapsedMs;
};

// Lightweight pure-C++ 2-layer MLP (36 -> 16 -> 5, 677 float32 params)
// Trains 100% from scratch on-device (no PC pretraining).
// Fixed flattened weight order (matches docs/protocol.md):
//   W1[16][36] (576) -> b1[16] (16) -> W2[5][16] (80) -> b2[5] (5)
struct GestureMLP {
  float W1[HIDDEN_DIM][NUM_FEATS];
  float b1[HIDDEN_DIM];
  float W2[NUM_CLASSES][HIDDEN_DIM];
  float b2[NUM_CLASSES];

  float vW1[HIDDEN_DIM][NUM_FEATS];
  float vb1[HIDDEN_DIM];
  float vW2[NUM_CLASSES][HIDDEN_DIM];
  float vb2[NUM_CLASSES];

  uint32_t rngState = 42UL;

  inline float randUniform() {
    rngState = 1664525UL * rngState + 1013904223UL;
    return (float)(rngState & 0x00FFFFFFUL) / 16777216.0f;
  }

  void clearMomentum() {
    for (int h = 0; h < HIDDEN_DIM; h++) {
      vb1[h] = 0.0f;
      for (int i = 0; i < NUM_FEATS; i++) vW1[h][i] = 0.0f;
    }
    for (int c = 0; c < NUM_CLASSES; c++) {
      vb2[c] = 0.0f;
      for (int h = 0; h < HIDDEN_DIM; h++) vW2[c][h] = 0.0f;
    }
  }

  // Deterministic He-uniform random initialization (from scratch, shared across nodes via same seed)
  void initRandom(uint32_t seed = 42UL) {
    rngState = (seed == 0UL) ? 42UL : seed;
    const float limit1 = sqrtf(6.0f / (float)NUM_FEATS);
    const float limit2 = sqrtf(6.0f / (float)HIDDEN_DIM);

    for (int h = 0; h < HIDDEN_DIM; h++) {
      b1[h] = 0.0f;
      for (int i = 0; i < NUM_FEATS; i++) {
        W1[h][i] = (randUniform() * 2.0f - 1.0f) * limit1;
      }
    }
    for (int c = 0; c < NUM_CLASSES; c++) {
      b2[c] = 0.0f;
      for (int h = 0; h < HIDDEN_DIM; h++) {
        W2[c][h] = (randUniform() * 2.0f - 1.0f) * limit2;
      }
    }
    clearMomentum();
  }

  void forward(const float x[NUM_FEATS], float hOut[HIDDEN_DIM], float probs[NUM_CLASSES]) const {
    for (int h = 0; h < HIDDEN_DIM; h++) {
      float sum = b1[h];
      for (int i = 0; i < NUM_FEATS; i++) {
        sum += W1[h][i] * x[i];
      }
      hOut[h] = (sum > 0.0f) ? sum : 0.0f; // ReLU
    }

    float logits[NUM_CLASSES];
    float maxLogit = -1e30f;
    for (int c = 0; c < NUM_CLASSES; c++) {
      float sum = b2[c];
      for (int h = 0; h < HIDDEN_DIM; h++) {
        sum += W2[c][h] * hOut[h];
      }
      logits[c] = sum;
      if (sum > maxLogit) maxLogit = sum;
    }

    float expSum = 0.0f;
    for (int c = 0; c < NUM_CLASSES; c++) {
      probs[c] = expf(logits[c] - maxLogit);
      expSum += probs[c];
    }
    const float invSum = 1.0f / expSum;
    for (int c = 0; c < NUM_CLASSES; c++) {
      probs[c] *= invSum;
    }
  }

  static int argmax(const float probs[NUM_CLASSES]) {
    int best = 0;
    for (int c = 1; c < NUM_CLASSES; c++) {
      if (probs[c] > probs[best]) best = c;
    }
    return best;
  }

  int predict(const float x[NUM_FEATS], float probs[NUM_CLASSES]) const {
    float hOut[HIDDEN_DIM];
    forward(x, hOut, probs);
    return argmax(probs);
  }

  void exportWeights(float flatOut[TOTAL_PARAMS]) const {
    int k = 0;
    for (int h = 0; h < HIDDEN_DIM; h++)
      for (int i = 0; i < NUM_FEATS; i++) flatOut[k++] = W1[h][i];
    for (int h = 0; h < HIDDEN_DIM; h++) flatOut[k++] = b1[h];
    for (int c = 0; c < NUM_CLASSES; c++)
      for (int h = 0; h < HIDDEN_DIM; h++) flatOut[k++] = W2[c][h];
    for (int c = 0; c < NUM_CLASSES; c++) flatOut[k++] = b2[c];
  }

  void importWeights(const float flatIn[TOTAL_PARAMS]) {
    int k = 0;
    for (int h = 0; h < HIDDEN_DIM; h++)
      for (int i = 0; i < NUM_FEATS; i++) W1[h][i] = flatIn[k++];
    for (int h = 0; h < HIDDEN_DIM; h++) b1[h] = flatIn[k++];
    for (int c = 0; c < NUM_CLASSES; c++)
      for (int h = 0; h < HIDDEN_DIM; h++) W2[c][h] = flatIn[k++];
    for (int c = 0; c < NUM_CLASSES; c++) b2[c] = flatIn[k++];
    clearMomentum();
  }

  // Runs mini-batch SGD + Momentum + L2 directly on-device.
  // Optional callback reports (epoch, totalEpochs, loss, accPercent).
  typedef void (*EpochCallback)(int epoch, int totalEpochs, float loss, float accPct);

  TrainResult trainEpochs(
      const float X[][NUM_FEATS],
      const uint8_t y[],
      int nSamples,
      int epochs,
      float lr,
      float momentum,
      float weightDecay,
      int batchSize,
      unsigned long (*millisFn)(),
      EpochCallback cb = nullptr) {
    // Static scratch buffers (avoid large stack allocations on Mbed OS)
    static float dW1[HIDDEN_DIM][NUM_FEATS];
    static float db1[HIDDEN_DIM];
    static float dW2[NUM_CLASSES][HIDDEN_DIM];
    static float db2[NUM_CLASSES];
    static float snap[TOTAL_PARAMS];
    static float after[TOTAL_PARAMS];
    static int order[MAX_TRAIN_SAMPLES];

    TrainResult res = {0.0f, 0.0f, 0.0f, 0UL};
    if (nSamples <= 0 || epochs <= 0) return res;
    if (nSamples > MAX_TRAIN_SAMPLES) nSamples = MAX_TRAIN_SAMPLES;
    if (batchSize < 1) batchSize = 1;

    exportWeights(snap);
    for (int i = 0; i < nSamples; i++) order[i] = i;

    const unsigned long t0 = millisFn ? millisFn() : 0UL;

    for (int ep = 1; ep <= epochs; ep++) {
      // Fisher-Yates shuffle
      for (int i = nSamples - 1; i > 0; i--) {
        int j = (int)(randUniform() * (float)(i + 1));
        if (j > i) j = i;
        int tmp = order[i];
        order[i] = order[j];
        order[j] = tmp;
      }

      float epochLoss = 0.0f;
      int correct = 0;

      for (int bStart = 0; bStart < nSamples; bStart += batchSize) {
        int bEnd = bStart + batchSize;
        if (bEnd > nSamples) bEnd = nSamples;
        int bLen = bEnd - bStart;

        for (int h = 0; h < HIDDEN_DIM; h++) {
          db1[h] = 0.0f;
          for (int i = 0; i < NUM_FEATS; i++) dW1[h][i] = 0.0f;
        }
        for (int c = 0; c < NUM_CLASSES; c++) {
          db2[c] = 0.0f;
          for (int h = 0; h < HIDDEN_DIM; h++) dW2[c][h] = 0.0f;
        }

        for (int idx = bStart; idx < bEnd; idx++) {
          const int sIdx = order[idx];
          const int label = (int)y[sIdx];

          float hOut[HIDDEN_DIM];
          float probs[NUM_CLASSES];
          forward(X[sIdx], hOut, probs);

          float py = probs[label];
          if (py < 1e-7f) py = 1e-7f;
          epochLoss -= logf(py);
          if (argmax(probs) == label) correct++;

          float dLogits[NUM_CLASSES];
          for (int c = 0; c < NUM_CLASSES; c++) {
            dLogits[c] = probs[c] - ((c == label) ? 1.0f : 0.0f);
            db2[c] += dLogits[c];
            for (int h = 0; h < HIDDEN_DIM; h++) {
              dW2[c][h] += dLogits[c] * hOut[h];
            }
          }

          for (int h = 0; h < HIDDEN_DIM; h++) {
            if (hOut[h] <= 0.0f) continue; // ReLU gradient
            float dh = 0.0f;
            for (int c = 0; c < NUM_CLASSES; c++) {
              dh += W2[c][h] * dLogits[c];
            }
            db1[h] += dh;
            for (int i = 0; i < NUM_FEATS; i++) {
              dW1[h][i] += dh * X[sIdx][i];
            }
          }
        }

        const float invB = 1.0f / (float)bLen;
        for (int c = 0; c < NUM_CLASSES; c++) {
          vb2[c] = momentum * vb2[c] + lr * (db2[c] * invB);
          b2[c] -= vb2[c];
          for (int h = 0; h < HIDDEN_DIM; h++) {
            float g = dW2[c][h] * invB + weightDecay * W2[c][h];
            vW2[c][h] = momentum * vW2[c][h] + lr * g;
            W2[c][h] -= vW2[c][h];
          }
        }
        for (int h = 0; h < HIDDEN_DIM; h++) {
          vb1[h] = momentum * vb1[h] + lr * (db1[h] * invB);
          b1[h] -= vb1[h];
          for (int i = 0; i < NUM_FEATS; i++) {
            float g = dW1[h][i] * invB + weightDecay * W1[h][i];
            vW1[h][i] = momentum * vW1[h][i] + lr * g;
            W1[h][i] -= vW1[h][i];
          }
        }
      }

      res.finalLoss = epochLoss / (float)nSamples;
      res.finalAcc = 100.0f * (float)correct / (float)nSamples;

      if (cb && (ep == 1 || ep % 5 == 0 || ep == epochs)) {
        cb(ep, epochs, res.finalLoss, res.finalAcc);
      }
    }

    res.elapsedMs = millisFn ? (millisFn() - t0) : 0UL;

    exportWeights(after);
    float dSq = 0.0f;
    for (int k = 0; k < TOTAL_PARAMS; k++) {
      float d = after[k] - snap[k];
      dSq += d * d;
    }
    res.weightDeltaNorm = sqrtf(dSq);
    return res;
  }
};
