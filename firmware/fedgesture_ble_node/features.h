#pragma once
#include "config.h"

// Identical 36-D spatiotemporal feature extractor shared with fedgesture_node
inline void extractGestureFeatures( const float rawBuf[MAX_RAW_FRAMES][IMU_CHANNELS], int nFrames, float outFeat[NUM_FEATS]) {
  
  // scaling, acc/4 and gyro/500
  const float scale[IMU_CHANNELS] = {
    1.0f / 4.0f, 1.0f / 4.0f, 1.0f / 4.0f,
    1.0f / 500.0f, 1.0f / 500.0f, 1.0f / 500.0f
  };

  if (nFrames < 2) {
    for (int i = 0; i < NUM_FEATS; i++) outFeat[i] = 0.0f;
    return;
  }



  for (int s = 0; s < RESAMPLE_STEPS; s++) {
    float pos = (float)s * (float)(nFrames - 1) / (float)(RESAMPLE_STEPS - 1);
    int idx0 = (int)pos;
    int idx1 = (idx0 + 1 < nFrames) ? (idx0 + 1) : idx0;
    // linear interpolation  (1-a)*x0 + a*x1
    float alpha = pos - (float)idx0;

    for (int ch = 0; ch < IMU_CHANNELS; ch++) {
      float val = (1.0f - alpha) * rawBuf[idx0][ch] + alpha * rawBuf[idx1][ch];
      outFeat[s * IMU_CHANNELS + ch] = val * scale[ch];
    }
  }
}
