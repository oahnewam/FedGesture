#pragma once
#include "config.h"
#include "mlp_trainer.h"

// Serial / BLE protocol helpers for exporting & importing model weights
// matching docs/protocol.md.
//
// TODO: Implement sendWeightsSerial(const GestureMLP &model, int nTrainSamples)
// TODO: Implement recvWeightsSerial(GestureMLP &model)
