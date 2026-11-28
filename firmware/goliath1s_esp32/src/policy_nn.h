#pragma once
// V5 Compact <1 ms Internal-DRAM Pure-RL Inference Engine (69 -> 128 -> 64 -> 16)
// Zero Flash-thrashing double passes, zero hardcoded gait/stand priors.

#include <math.h>
#include <stdint.h>
#include <string.h>
#include "policy_standing.h"
#include "policy_walking.h"

static_assert(STAND_INPUT_DIM == 69 && WALK_INPUT_DIM == 69, "V5 expects 69-dim actor obs");
static_assert(STAND_H1_DIM == 128 && WALK_H1_DIM == 128, "V5 expects H1=128");
static_assert(STAND_H2_DIM == 64 && WALK_H2_DIM == 64, "V5 expects H2=64");
static_assert(STAND_OUTPUT_DIM == 16 && WALK_OUTPUT_DIM == 16, "V5 expects 16-dim output");

namespace goliath_nn {

struct ActivePolicyDRAM {
    float w1[128][69];
    float b1[128];
    float w2[64][128];
    float b2[64];
    float w3[16][64];
    float b3[16];
};

static ActivePolicyDRAM active_policy;
static int8_t loaded_policy_id = -1; // 0 = STAND, 1 = WALK

static inline float clampObs(float x) {
    if (x > 10.0f) return 10.0f;
    if (x < -10.0f) return -10.0f;
    return x;
}

static inline void loadPolicyToDRAM(bool is_walk) {
    const int8_t target_id = is_walk ? 1 : 0;
    if (loaded_policy_id == target_id) return;

    if (is_walk) {
        memcpy(active_policy.w1, WALK_W1, sizeof(active_policy.w1));
        memcpy(active_policy.b1, WALK_B1, sizeof(active_policy.b1));
        memcpy(active_policy.w2, WALK_W2, sizeof(active_policy.w2));
        memcpy(active_policy.b2, WALK_B2, sizeof(active_policy.b2));
        memcpy(active_policy.w3, WALK_W3, sizeof(active_policy.w3));
        memcpy(active_policy.b3, WALK_B3, sizeof(active_policy.b3));
    } else {
        memcpy(active_policy.w1, STAND_W1, sizeof(active_policy.w1));
        memcpy(active_policy.b1, STAND_B1, sizeof(active_policy.b1));
        memcpy(active_policy.w2, STAND_W2, sizeof(active_policy.w2));
        memcpy(active_policy.b2, STAND_B2, sizeof(active_policy.b2));
        memcpy(active_policy.w3, STAND_W3, sizeof(active_policy.w3));
        memcpy(active_policy.b3, STAND_B3, sizeof(active_policy.b3));
    }
    loaded_policy_id = target_id;
}

static inline void inferDRAM69(const float obs[69], float act[16]) {
    float x_clip[69];
    float h1[128];
    float h2[64];

    for (int j = 0; j < 69; ++j) {
        x_clip[j] = clampObs(obs[j]);
    }
    for (int i = 0; i < 128; ++i) {
        float acc = active_policy.b1[i];
        const float* w = active_policy.w1[i];
        for (int j = 0; j < 69; ++j) {
            acc += w[j] * x_clip[j];
        }
        h1[i] = tanhf(acc);
    }
    for (int i = 0; i < 64; ++i) {
        float acc = active_policy.b2[i];
        const float* w = active_policy.w2[i];
        for (int j = 0; j < 128; ++j) {
            acc += w[j] * h1[j];
        }
        h2[i] = tanhf(acc);
    }
    for (int i = 0; i < 16; ++i) {
        float acc = active_policy.b3[i];
        const float* w = active_policy.w3[i];
        for (int j = 0; j < 64; ++j) {
            acc += w[j] * h2[j];
        }
        act[i] = tanhf(acc);
    }
}

} // namespace goliath_nn
