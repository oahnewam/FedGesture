#pragma once
#include "config.h"
#include <math.h>
#include <stdint.h>

// Lightweight pure-C++ 2-layer MLP (36 -> 16 -> 5) supporting:
//   - On-device backpropagation (mini-batch SGD + Momentum + L2)
//   - Flat weight export/import for FedAvg synchronization
struct GestureMLP {
  float W1[HIDDEN_DIM][NUM_FEATS];
  float b1[HIDDEN_DIM];
  float W2[NUM_CLASSES][HIDDEN_DIM];
  float b2[NUM_CLASSES];

  float vW1[HIDDEN_DIM][NUM_FEATS];
  float vb1[HIDDEN_DIM];
  float vW2[NUM_CLASSES][HIDDEN_DIM];
  float vb2[NUM_CLASSES];

  // TODO: Implement initRandom(uint32_t seed)
  // TODO: Implement forward(const float x[NUM_FEATS], float h[HIDDEN_DIM], float probs[NUM_CLASSES])
  // TODO: Implement trainEpochs(const float X[][NUM_FEATS], const uint8_t y[], int nSamples,
  //                             int epochs, float lr, float momentum, float wd)
  // TODO: Implement exportWeights(float flatOut[TOTAL_PARAMS]) const
  // TODO: Implement importWeights(const float flatIn[TOTAL_PARAMS])
};
