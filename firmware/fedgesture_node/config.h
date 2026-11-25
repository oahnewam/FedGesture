#pragma once
#include <stdint.h>

// ---- Hardware & Sampling ----
constexpr unsigned long SERIAL_BAUD = 115200;
constexpr int IMU_CHANNELS = 6;       // ax, ay, az, gx, gy, gz
constexpr int MAX_RAW_FRAMES = 140;   // ~1.15 s buffer at 119 Hz
constexpr int RESAMPLE_STEPS = 6;     // Temporal resampling steps

// ---- Feature & Model Dimensions ----
constexpr int NUM_CLASSES = 5;
constexpr int NUM_FEATS = RESAMPLE_STEPS * IMU_CHANNELS; // 36 features
constexpr int HIDDEN_DIM = 16;
constexpr int TOTAL_PARAMS = (HIDDEN_DIM * NUM_FEATS) + HIDDEN_DIM
                           + (NUM_CLASSES * HIDDEN_DIM) + NUM_CLASSES; // 677

// ---- On-Device Replay Buffer Limits ----
constexpr int MAX_TRAIN_SAMPLES = 100; // ~14.5 KiB
constexpr int MAX_TEST_SAMPLES = 50;   // ~7.25 KiB

// ---- Default Hyperparameters ----
constexpr float DEFAULT_LR = 0.05f;
constexpr float DEFAULT_MOMENTUM = 0.85f;
constexpr float DEFAULT_WEIGHT_DECAY = 1e-3f;
constexpr int DEFAULT_BATCH_SIZE = 8;

static const char* const CLASS_NAMES[NUM_CLASSES] = {
  "Swipe_Left",
  "Swipe_Right",
  "Circle",
  "Flip_Shake",
  "Idle_Disturb"
};
