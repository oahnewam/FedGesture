#pragma once
#include <stdint.h>

// ---- Hardware & Sampling (verified ~119.3 Hz paired 6-axis ODR) ----
constexpr unsigned long SERIAL_BAUD = 115200;
constexpr int IMU_CHANNELS = 6;       // ax, ay, az, gx, gy, gz
constexpr int MAX_RAW_FRAMES = 220;   // ~1.85 s buffer at 119 Hz (covers full Circle gesture)
constexpr int RESAMPLE_STEPS = 6;     // Temporal resampling steps

// ---- Motion Trigger & Segmentation (3D gravity-removed linear accel) ----
constexpr float ACC_TRIG_G = 0.35f;
constexpr float GYRO_TRIG_DPS = 90.0f;
constexpr float ACC_KEEP_G = 0.15f;
constexpr float GYRO_KEEP_DPS = 35.0f;
constexpr float GRAV_ALPHA = 0.04f;
constexpr unsigned long END_SILENCE_MS = 150;
constexpr unsigned long MAX_GESTURE_MS = 1800;
constexpr unsigned long COOLDOWN_MS = 300;

// ---- Feature & Model Dimensions (strictly matches docs/protocol.md) ----
constexpr int NUM_CLASSES = 5;
constexpr int NUM_FEATS = RESAMPLE_STEPS * IMU_CHANNELS; // 36 features
constexpr int HIDDEN_DIM = 16;
constexpr int TOTAL_PARAMS = (HIDDEN_DIM * NUM_FEATS) + HIDDEN_DIM
                           + (NUM_CLASSES * HIDDEN_DIM) + NUM_CLASSES; // 677

// ---- BLE-Safe On-Device Replay Buffer Limits ----
// Sized for 20-25 train + 10 test per class while leaving >110 KiB SRAM headroom for ArduinoBLE
constexpr int MAX_TRAIN_SAMPLES = 150; // ~21.75 KiB (up to 30 samples/class)
constexpr int MAX_TEST_SAMPLES = 50;   // ~7.25 KiB  (10 samples/class)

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
