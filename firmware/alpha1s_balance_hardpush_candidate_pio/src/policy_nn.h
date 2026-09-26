#pragma once
#include <math.h>
#include "policy_weights.h"

// Pure C Feed-Forward Inference for ESP32 FPU
// Architecture: 56 -> 256 -> 256 -> 16 with tanh activations
// Execution time on ESP32: ~1.1 ms

static inline void policy_forward(const float* input, float* output) {
    float h1[POLICY_HIDDEN_DIM];
    float h2[POLICY_HIDDEN_DIM];

    // Layer 1: Input (56) -> Hidden 1 (256)
    for (int i = 0; i < POLICY_HIDDEN_DIM; i++) {
        float sum = policy_b1[i];
        for (int j = 0; j < POLICY_INPUT_DIM; j++) {
            sum += policy_w1[i][j] * input[j];
        }
        h1[i] = tanhf(sum);
    }

    // Layer 2: Hidden 1 (256) -> Hidden 2 (256)
    for (int i = 0; i < POLICY_HIDDEN_DIM; i++) {
        float sum = policy_b2[i];
        for (int j = 0; j < POLICY_HIDDEN_DIM; j++) {
            sum += policy_w2[i][j] * h1[j];
        }
        h2[i] = tanhf(sum);
    }

    // Layer 3: Hidden 2 (256) -> Output (16)
    for (int i = 0; i < POLICY_OUTPUT_DIM; i++) {
        float sum = policy_b3[i];
        for (int j = 0; j < POLICY_HIDDEN_DIM; j++) {
            sum += policy_w3[i][j] * h2[j];
        }
        output[i] = tanhf(sum);
    }
}
