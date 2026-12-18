#pragma once
#include "config.h"
#include <math.h>
#include <stdint.h>

// Summary metrics returned after an on-device training run
struct TrainResult {
  float finalLoss;       // Mean cross-entropy measured during the final epoch.
  float finalAcc;        // Percentage of correct predictions during the final epoch.
  float weightDeltaNorm; // L2 distance between the parameter vectors before and after training.
  unsigned long elapsedMs;
};

// 2-layer MLP (36 -> 16 -> 5, 677 float32 params)
// W1[16][36] (576) -> b1[16] (16) -> W2[5][16] (80) -> b2[5] (5)
struct GestureMLP {
  // x: 36 features, a: 16 hidden activations, p: 5 class probabilities.
  // Forward model: a = ReLU(W1 * x + b1), p = softmax(W2 * a + b2).
  float W1[HIDDEN_DIM][NUM_FEATS];
  float b1[HIDDEN_DIM];
  float W2[NUM_CLASSES][HIDDEN_DIM];
  float b2[NUM_CLASSES];

  // Momentum velocities have the same shapes as their corresponding parameters.
  float vW1[HIDDEN_DIM][NUM_FEATS];
  float vb1[HIDDEN_DIM];
  float vW2[NUM_CLASSES][HIDDEN_DIM];
  float vb2[NUM_CLASSES];

  uint32_t rngState = 42UL;

  // Linear congruential generator: s_next = (1664525 * s + 1013904223) mod 2^32.
  // The lower 24 bits are scaled to a uniform value in [0, 1).
  inline float randUniform() {
    rngState = 1664525UL * rngState + 1013904223UL;
    return (float)(rngState & 0x00FFFFFFUL) / 16777216.0f;
    // 2^24 = 16777216, return 0~1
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

  // Deterministic He-uniform random initialization
  // W ~ Uniform(-sqrt(6 / fan_in), +sqrt(6 / fan_in)), b = 0.
  // fan_in is 36 for W1 and 16 for W2. The weight variance is 2 / fan_in.
  void initRandom(uint32_t seed = 42UL) {
    rngState = (seed == 0UL) ? 42UL : seed;
    const float limit1 = sqrtf(6.0f / (float)NUM_FEATS);
    const float limit2 = sqrtf(6.0f / (float)HIDDEN_DIM);

    for (int h = 0; h < HIDDEN_DIM; h++) {
      b1[h] = 0.0f;
      for (int i = 0; i < NUM_FEATS; i++) {
        // [-1,1]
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
    // Hidden layer: z1[h] = b1[h] + sum_i W1[h][i] * x[i].
    // ReLU activation: a[h] = max(0, z1[h]), stored in hOut[h].
    for (int h = 0; h < HIDDEN_DIM; h++) {
      float sum = b1[h];
      for (int i = 0; i < NUM_FEATS; i++) {
        sum += W1[h][i] * x[i];
      }
      hOut[h] = (sum > 0.0f) ? sum : 0.0f; // ReLU
    }

    // Output layer: z2[c] = b2[c] + sum_h W2[c][h] * a[h].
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

    // Stable softmax: p[c] = exp(z2[c] - m) / sum_j exp(z2[j] - m),
    // where m = max_j z2[j]. Subtracting m prevents exponential overflow.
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
    // Predicted class: y_hat = argmax_c p[c].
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
    // Flatten in row-major order for Serial/BLE transfer and delta-norm measurement.
    int k = 0;
    // First layer weights
    for (int h = 0; h < HIDDEN_DIM; h++) {
        for (int i = 0; i < NUM_FEATS; i++) {
            flatOut[k] = W1[h][i];
            k++;
        }
    }
    // First layer biases
    for (int h = 0; h < HIDDEN_DIM; h++) {
        flatOut[k] = b1[h];
        k++;
    }
    // Second layer weights
    for (int c = 0; c < NUM_CLASSES; c++) {
        for (int h = 0; h < HIDDEN_DIM; h++) {
            flatOut[k] = W2[c][h];
            k++;
        }
    }
    // Second layer biases
    for (int c = 0; c < NUM_CLASSES; c++) {
        flatOut[k] = b2[c];
        k++;
    }
  }

  void importWeights(const float flatIn[TOTAL_PARAMS]) {
    // Restore the shared parameter vector using the same fixed layout.
    int k = 0;
    // Restore first layer weights
    for (int h = 0; h < HIDDEN_DIM; h++) {
        for (int i = 0; i < NUM_FEATS; i++) {
            W1[h][i] = flatIn[k];
            k++;
        }
    }
    // Restore first layer biases
    for (int h = 0; h < HIDDEN_DIM; h++) {
        b1[h] = flatIn[k];
        k++;
    }
    // Restore second layer weights
    for (int c = 0; c < NUM_CLASSES; c++) {
        for (int h = 0; h < HIDDEN_DIM; h++) {
            W2[c][h] = flatIn[k];
            k++;
        }
    }
    // Restore second layer biases
    for (int c = 0; c < NUM_CLASSES; c++) {
        b2[c] = flatIn[k];
        k++;
    }
    // Start the next local training round with v = 0 after importing global weights.
    clearMomentum();
  }

  // Runs mini-batch SGD + Momentum + L2 directly on-device.
  // For a batch B of size |B|, the regularized objective is
  // J_B = (1 / |B|) * sum_s[-log(p_s[y_s])] + (lambda / 2) * (||W1||_F^2 + ||W2||_F^2).
  // lr = learning rate (eta), momentum = mu, weightDecay = lambda.
  // L2 regularization applies to the weight matrices. The biases use the data gradients.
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
      // Fisher-Yates shuffle randomizes the training order before each epoch.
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

        // Reset gradient sums before processing the next mini-batch.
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

          // Cross-entropy for one sample: L = -sum_c y[c] * log(p[c]) = -log(p[label]),
          // where y[c] is the one-hot target. Clip the reported probability at 1e-7
          // before log(). Backpropagation below uses the original softmax probabilities.
          float py = probs[label];
          if (py < 1e-7f) py = 1e-7f;
          epochLoss -= logf(py);
          if (argmax(probs) == label) correct++;

          // Softmax + cross-entropy gradient (output error): delta2[c] = p[c] - y[c].
          // dL/db2[c] = delta2[c], dL/dW2[c][h] = delta2[c] * a[h].
          // Accumulate these per-sample gradients over the mini-batch.
          float dLogits[NUM_CLASSES];
          for (int c = 0; c < NUM_CLASSES; c++) {
            dLogits[c] = probs[c] - ((c == label) ? 1.0f : 0.0f);
            db2[c] += dLogits[c];
            for (int h = 0; h < HIDDEN_DIM; h++) {
              dW2[c][h] += dLogits[c] * hOut[h];
            }
          }

          // Backpropagate through W2 and ReLU to the hidden layer:
          // delta1[h] = (sum_c W2[c][h] * delta2[c]) * 1[z1[h] > 0].
          // dL/db1[h] = delta1[h], dL/dW1[h][i] = delta1[h] * x[i].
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

        // Average accumulated gradients over the actual batch size (including the last partial batch).
        // For each weight W: g = (sum_s dL_s/dW) / |B| + lambda * W.
        // For each bias b:  g = (sum_s dL_s/db) / |B|.
        // Momentum SGD step for any parameter theta:
        // v_t = mu * v_(t-1) + eta * g_t
        // theta_t = theta_(t-1) - v_t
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

      // Training metrics accumulate during the epoch as parameters are updated.
      // Mean data loss = sum_s L_s / N, accuracy = 100 * correct / N.
      res.finalLoss = epochLoss / (float)nSamples;
      res.finalAcc = 100.0f * (float)correct / (float)nSamples;

      if (cb && (ep == 1 || ep % 5 == 0 || ep == epochs)) {
        cb(ep, epochs, res.finalLoss, res.finalAcc);
      }
    }

    res.elapsedMs = millisFn ? (millisFn() - t0) : 0UL;

    // Measure the total parameter change over this training call:
    // ||delta_theta||_2 = sqrt(sum_k (theta_after[k] - theta_before[k])^2).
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
