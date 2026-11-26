#pragma once
#include <stdint.h>

// ---- Hardware & Sampling (verified in Stage 0: ~119.3 Hz paired 6-axis ODR) ----
constexpr unsigned long SERIAL_BAUD = 115200;
constexpr int IMU_CHANNELS = 6;       // ax, ay, az, gx, gy, gz
constexpr int MAX_RAW_FRAMES = 220;   // ~1.85 s buffer at 119 Hz (covers full Circle gesture)
constexpr int RESAMPLE_STEPS = 6;     // Temporal resampling steps

// ---- Motion Trigger & Segmentation (v2: 3D gravity-removed linear accel fixes right-swipe blind spot) ----
constexpr float ACC_TRIG_G = 0.35f;        // |a - gravity| linear accel trigger threshold (g)
constexpr float GYRO_TRIG_DPS = 90.0f;     // |gyro| trigger threshold (deg/s)
constexpr float ACC_KEEP_G = 0.15f;        // Keep-alive threshold while gesture continues
constexpr float GYRO_KEEP_DPS = 35.0f;
constexpr float GRAV_ALPHA = 0.04f;        // Low-pass filter weight for tracking arbitrary grip orientation
constexpr unsigned long END_SILENCE_MS = 150;
constexpr unsigned long MAX_GESTURE_MS = 1800;
constexpr unsigned long COOLDOWN_MS = 300;

// ---- Feature & Model Dimensions ----
constexpr int NUM_CLASSES = 5;
constexpr int NUM_FEATS = RESAMPLE_STEPS * IMU_CHANNELS; // 36 features
constexpr int HIDDEN_DIM = 16;
constexpr int TOTAL_PARAMS = (HIDDEN_DIM * NUM_FEATS) + HIDDEN_DIM
                           + (NUM_CLASSES * HIDDEN_DIM) + NUM_CLASSES; // 677

// ---- On-Device Replay Buffer Limits (expanded for multi-grip training) ----
constexpr int MAX_TRAIN_SAMPLES = 180; // ~26.1 KiB (up to 36 samples/class across multiple grips)
constexpr int MAX_TEST_SAMPLES = 75;   // ~10.9 KiB (up to 15 samples/class)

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
