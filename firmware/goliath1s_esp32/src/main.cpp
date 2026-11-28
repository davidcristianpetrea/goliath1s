/*
 * Goliath1S V5.1 Real-Time ESP32-WROOM-32 Controller (Pure-RL Standing + Omnidirectional Walking)
 * Hardware: AZ-Delivery ESP32-WROOM-32, 16x UBTech UBT-12HC (Serial2 RX=16, TX=17), MPU-6050 (I2C 21/22)
 *
 * V5.1 Real-Hardware Fixes:
 * - Collision-free UBT-12HC half-duplex bus driver: 40 ms interp (dur_units=2 < 50 ms tick) -> ack=16/16 even while moving
 * - Single-pass 69->128->64->16 internal-DRAM MLP (<1.0 ms inference, zero SPI Flash cache thrashing)
 * - Matched V5.1 gear-freeplay stability filter (gyro LPF + IMU soft-deadzone + action LPF)
 * - 100% Pure-RL targets (target_qpos = V5_BASE_QPOS + smoothed_action * V5_ACTION_SCALE, zero hardcoded priors)
 * - Built-in 'm' 20 Hz smooth bus-sweep self-test + 'v' CSV telemetry (dt_ms, inf_ms, tx_ms, ack/16, max_delta)
 */

#include <Arduino.h>
#include <Wire.h>
#include <driver/uart.h>
#include <math.h>
#include <string.h>

#include "robot_contract.h"
#include "policy_nn.h"

// --- Hardware Pins ---
#define SERVO_RX_PIN        16
#define SERVO_TX_PIN        17
#define SERVO_BAUDRATE      115200

#define I2C_SDA_PIN         21
#define I2C_SCL_PIN         22
#define MPU_ADDR_PRIMARY    0x68
#define MPU_ADDR_ALT        0x69

// --- Compile-time FLU IMU Polarity Macros (+X=fwd, +Y=left, +Z=up; +roll=right down, +pitch=fwd down) ---
#define IMU_SWAP_XY         0
#define IMU_ROLL_SIGN       (+1.0f)
#define IMU_PITCH_SIGN      (+1.0f)
#define IMU_YAW_SIGN        (+1.0f)

// --- Timing & Watchdog ---
#define IMU_PERIOD_US       10000UL                                 // 100 Hz IMU filter (EMI-hardened)
#define CTRL_PERIOD_US      ((uint32_t)GOLIATH_CONTROL_PERIOD_MS * 1000UL) // 50,000 us = 20.0 Hz
#define RAMP_DURATION_MS    600UL
#define FALL_THRESH_RAD     0.65f                                   // ~37.2 deg
#define FALL_DEBOUNCE_TICKS 4                                       // 200 ms sustained before limp

// Paired leg-first TX order (indices into ACTION_TO_SERVO_ID 0..15)
static const uint8_t TX_ORDER[GOLIATH_NUM_JOINTS] = {
    0, 5, 1, 6, 2, 7, 3, 8, 4, 9,  // Legs paired R/L: hip_r, hip_p, knee, ank_p, ank_r
    10, 13, 11, 14, 12, 15          // Arms paired R/L: sh_p, sh_r, elbow
};

static const char* JOINT_LABELS[GOLIATH_NUM_JOINTS] = {
    "R Hip Roll (ID 7)",  "R Hip Pitch (ID 8)",  "R Knee (ID 9)",   "R Ank Pitch (ID 10)", "R Ank Roll (ID 11)",
    "L Hip Roll (ID 12)", "L Hip Pitch (ID 13)", "L Knee (ID 14)",  "L Ank Pitch (ID 15)", "L Ank Roll (ID 16)",
    "R Sh Pitch (ID 1)",  "R Sh Roll (ID 2)",    "R Elbow (ID 3)",
    "L Sh Pitch (ID 4)",  "L Sh Roll (ID 5)",    "L Elbow (ID 6)"
};

enum RobotMode {
    MODE_LIMP = 0,
    MODE_T_POSE,
    MODE_RAMP_STAND,
    MODE_ACTIVE_STAND,
    MODE_RAMP_WALK,
    MODE_ACTIVE_WALK,
    MODE_BUS_TEST,
    MODE_BUS_HOLD
};

static RobotMode current_mode = MODE_LIMP;
static bool mpu_ok = false;
static uint8_t mpu_addr = MPU_ADDR_PRIMARY;
static bool telemetry_enabled = false;

// --- IMU State ---
static float gyro_offset[3] = {0.0f, 0.0f, 0.0f};
static float gyro_rad_s[3] = {0.0f, 0.0f, 0.0f};
static float filt_roll = 0.0f;
static float filt_pitch = 0.0f;
static float roll_tare = 0.0f;
static float pitch_tare = 0.0f;
static float roll_rad = 0.0f;
static float pitch_rad = 0.0f;

// --- Walking Command & Phase Clock ---
static float cmd_vx = 0.0f;
static float cmd_vy = 0.0f;
static float cmd_wz = 0.0f;
static float target_vx = 0.0f;
static float target_vy = 0.0f;
static float target_wz = 0.0f;
static float walk_phase = 0.0f;
static float ankle_pitch_trim_rad = 0.0f;
static uint8_t i2c_err_streak = 0;

// --- Observation Ring Buffers (oldest [0] -> newest [2], 69-dim V5) ---
#define GOLIATH_HIST_LEN 3
static float imu_hist[GOLIATH_HIST_LEN][5];
static float act_hist[GOLIATH_HIST_LEN][GOLIATH_NUM_JOINTS];
static float obs_69[69];
static float raw_action[GOLIATH_NUM_JOINTS];
static float smoothed_action[GOLIATH_NUM_JOINTS];
static float filt_gyro[3] = {0.0f, 0.0f, 0.0f};
static float target_qpos[GOLIATH_NUM_JOINTS];
static uint8_t v5_base_deg[17];

// --- Servo & Ramp State ---
static float current_joint_deg[17];
static uint8_t last_sent_deg[17];
static uint32_t ramp_start_ms = 0;
static float ramp_start_deg[17];
static uint32_t bus_test_start_ms = 0;
static uint32_t bus_test_last_log_ms = 0;

// --- Timing & Telemetry ---
static uint32_t last_imu_us = 0;
static uint32_t last_ctrl_us = 0;
static uint32_t last_tpose_ms = 0;
static uint32_t last_telem_ms = 0;
static uint8_t fall_streak = 0;
static float last_loop_dt_ms = 50.0f;
static float last_inf_ms = 0.0f;
static float last_tx_ms = 0.0f;
static uint8_t last_ack_ok = 0;
static uint16_t last_ack_mask = 0;
static uint8_t last_unexpected_rx = 0;
static float last_max_delta_deg = 0.0f;

// --- UBT-12HC Serial Protocol ---
static inline void buildPacket(uint8_t* buf, uint8_t id, uint8_t cmd,
                               uint8_t d0 = 0, uint8_t d1 = 0, uint8_t d2 = 0, uint8_t d3 = 0) {
    buf[0] = 0xFA;
    buf[1] = 0xAF;
    buf[2] = id;
    buf[3] = cmd;
    buf[4] = d0;
    buf[5] = d1;
    buf[6] = d2;
    buf[7] = d3;
    buf[8] = (uint8_t)((buf[2] + buf[3] + buf[4] + buf[5] + buf[6] + buf[7]) & 0xFF);
    buf[9] = 0xED;
}

static bool sendMovePacketAck(uint8_t id, uint8_t target_deg, uint16_t duration_ms) {
    uint8_t dur_units = (uint8_t)constrain((int)((duration_ms + 10) / 20), 1, 255);
    uint8_t pkt[10];
    buildPacket(pkt, id, 0x01, target_deg, dur_units, 0x00, dur_units);
    while (Serial2.available()) Serial2.read();
    Serial2.write(pkt, 10);
    // Spin-wait UART hardware TX FIFO empty without yielding a FreeRTOS tick
    uart_wait_tx_idle_polling(UART_NUM_2);

    // Half-duplex single-wire bus: skip TX echo (up to 10 bytes) and wait for servo's (0xAA + id) ACK
    const uint8_t expected_ack = (uint8_t)(0xAA + id);
    bool got_ack = false;
    int echo_idx = 0;
    uint32_t t0 = micros();
    while ((uint32_t)(micros() - t0) < 1500UL) {
        if (Serial2.available()) {
            uint8_t b = (uint8_t)Serial2.read();
            if (echo_idx < 10 && b == pkt[echo_idx]) {
                echo_idx++;
                continue;
            }
            if (b == expected_ack) {
                got_ack = true;
                break;
            }
            if (last_unexpected_rx == 0) {
                last_unexpected_rx = b;
            }
        }
    }
    delayMicroseconds(80);
    last_sent_deg[id] = target_deg;
    return got_ack;
}

static void sendPoseTargets(const uint8_t target_deg_17[17], uint16_t duration_ms) {
    uint32_t tx0 = micros();
    while (Serial2.available()) Serial2.read();
    uint8_t ack_cnt = 0;
    uint16_t ack_mask = 0;
    last_unexpected_rx = 0;
    for (int k = 0; k < GOLIATH_NUM_JOINTS; ++k) {
        uint8_t idx = TX_ORDER[k];
        uint8_t sid = ACTION_TO_SERVO_ID[idx];
        uint8_t deg = (uint8_t)constrain((int)target_deg_17[sid], (int)SAFE_SERVO_MIN_DEG[sid], (int)SAFE_SERVO_MAX_DEG[sid]);
        if (sendMovePacketAck(sid, deg, duration_ms)) {
            ack_cnt++;
            if (sid >= 1 && sid <= 16) ack_mask |= (uint16_t)(1U << (sid - 1));
        }
        current_joint_deg[sid] = (float)deg;
    }
    last_ack_ok = ack_cnt;
    last_ack_mask = ack_mask;
    last_tx_ms = (float)(micros() - tx0) * 0.001f;
}

static void unlockAllServos() {
    while (Serial2.available()) Serial2.read();
    for (uint8_t id = 1; id <= 16; ++id) {
        uint8_t pkt[10];
        buildPacket(pkt, id, 0x02);
        Serial2.write(pkt, 10);
        uart_wait_tx_idle_polling(UART_NUM_2);
        delayMicroseconds(1000);
        while (Serial2.available()) Serial2.read();
    }
    last_ack_ok = 0;
}

// --- MPU-6050 Driver ---
static bool writeMPUReg(uint8_t reg, uint8_t val) {
    Wire.beginTransmission(mpu_addr);
    Wire.write(reg);
    Wire.write(val);
    return Wire.endTransmission(true) == 0;
}

static bool initMPU6050() {
    Wire.begin(I2C_SDA_PIN, I2C_SCL_PIN, 100000);
    Wire.setTimeOut(10);
    i2c_err_streak = 0;
    delay(40);
    mpu_ok = false;
    Wire.beginTransmission(MPU_ADDR_PRIMARY);
    if (Wire.endTransmission() == 0) {
        mpu_addr = MPU_ADDR_PRIMARY;
        mpu_ok = true;
    } else {
        Wire.beginTransmission(MPU_ADDR_ALT);
        if (Wire.endTransmission() == 0) {
            mpu_addr = MPU_ADDR_ALT;
            mpu_ok = true;
        }
    }
    if (!mpu_ok) return false;

    writeMPUReg(0x6B, 0x00); // Wake up
    delay(20);
    writeMPUReg(0x1A, 0x03); // 44 Hz DLPF (suppresses servo gear vibration)
    writeMPUReg(0x1B, 0x08); // Gyro +/- 500 dps (65.5 LSB/dps)
    writeMPUReg(0x1C, 0x08); // Accel +/- 4g (8192 LSB/g)
    delay(10);
    return true;
}

static bool readRawMPU(float& ax, float& ay, float& az, float& gx, float& gy, float& gz) {
    if (!mpu_ok) return false;
    Wire.beginTransmission(mpu_addr);
    Wire.write(0x3B);
    if (Wire.endTransmission(false) != 0) return false;
    Wire.requestFrom(mpu_addr, (uint8_t)14, (uint8_t)true);
    if (Wire.available() < 14) return false;

    int16_t raw_ax = (int16_t)((Wire.read() << 8) | Wire.read());
    int16_t raw_ay = (int16_t)((Wire.read() << 8) | Wire.read());
    int16_t raw_az = (int16_t)((Wire.read() << 8) | Wire.read());
    Wire.read(); Wire.read(); // Skip temperature
    int16_t raw_gx = (int16_t)((Wire.read() << 8) | Wire.read());
    int16_t raw_gy = (int16_t)((Wire.read() << 8) | Wire.read());
    int16_t raw_gz = (int16_t)((Wire.read() << 8) | Wire.read());

    float raw_ax_f = ((float)raw_ax / 8192.0f) * 9.80665f;
    float raw_ay_f = ((float)raw_ay / 8192.0f) * 9.80665f;
    float raw_az_f = ((float)raw_az / 8192.0f) * 9.80665f;
    float raw_gx_f = ((float)raw_gx / 65.5f) * (PI / 180.0f);
    float raw_gy_f = ((float)raw_gy / 65.5f) * (PI / 180.0f);
    float raw_gz_f = ((float)raw_gz / 65.5f) * (PI / 180.0f);

#if IMU_SWAP_XY
    ax = raw_ay_f; ay = raw_ax_f; az = raw_az_f;
    gx = raw_gy_f; gy = raw_gx_f; gz = raw_gz_f;
#else
    ax = raw_ax_f; ay = raw_ay_f; az = raw_az_f;
    gx = raw_gx_f; gy = raw_gy_f; gz = raw_gz_f;
#endif
    return true;
}

static void tareIMU() {
    if (!mpu_ok) {
        Serial.println("[ERR] MPU-6050 not detected; cannot tare.");
        return;
    }
    Serial.println("[CAL] Calibrating gyro bias + level tare (keep robot still ~0.5 s)...");
    float sx = 0.0f, sy = 0.0f, sz = 0.0f;
    float sr = 0.0f, sp = 0.0f;
    int valid = 0;
    for (int i = 0; i < 100; ++i) {
        float ax, ay, az, gx, gy, gz;
        if (readRawMPU(ax, ay, az, gx, gy, gz)) {
            sx += gx * IMU_ROLL_SIGN;
            sy += gy * IMU_PITCH_SIGN;
            sz += gz * IMU_YAW_SIGN;
            sr += atan2f(ay, az) * IMU_ROLL_SIGN;
            sp += atan2f(-ax, sqrtf(ay * ay + az * az)) * IMU_PITCH_SIGN;
            valid++;
        }
        delay(5);
    }
    if (valid > 0) {
        gyro_offset[0] = sx / valid;
        gyro_offset[1] = sy / valid;
        gyro_offset[2] = sz / valid;
        roll_tare = sr / valid;
        pitch_tare = sp / valid;
        filt_roll = roll_tare;
        filt_pitch = pitch_tare;
        roll_rad = 0.0f;
        pitch_rad = 0.0f;
        Serial.printf("[CAL] Done (%d samples). Tare offsets: roll=%+.2f deg, pitch=%+.2f deg\n",
                      valid, roll_tare * 180.0f / PI, pitch_tare * 180.0f / PI);
    }
}

static void updateIMU(float dt) {
    float ax, ay, az, gx, gy, gz;
    if (!readRawMPU(ax, ay, az, gx, gy, gz)) {
        i2c_err_streak++;
        if (i2c_err_streak >= 5) {
            Wire.end();
            Wire.begin(I2C_SDA_PIN, I2C_SCL_PIN, 100000);
            Wire.setTimeOut(10);
            i2c_err_streak = 0;
        }
        return;
    }
    i2c_err_streak = 0;

    gyro_rad_s[0] = (gx * IMU_ROLL_SIGN) - gyro_offset[0];
    gyro_rad_s[1] = (gy * IMU_PITCH_SIGN) - gyro_offset[1];
    gyro_rad_s[2] = (gz * IMU_YAW_SIGN) - gyro_offset[2];

    float acc_roll = atan2f(ay, az) * IMU_ROLL_SIGN;
    float acc_pitch = atan2f(-ax, sqrtf(ay * ay + az * az)) * IMU_PITCH_SIGN;

    const float alpha = 0.98f;
    filt_roll = alpha * (filt_roll + gyro_rad_s[0] * dt) + (1.0f - alpha) * acc_roll;
    filt_pitch = alpha * (filt_pitch + gyro_rad_s[1] * dt) + (1.0f - alpha) * acc_pitch;

    roll_rad = filt_roll - roll_tare;
    pitch_rad = filt_pitch - pitch_tare;
}

// --- History Buffers & V5.1 Stability Filter (FIFO shift: [0]=oldest -> [2]=newest) ---
static inline float softDeadzone(float x, float dz) {
    if (x > dz) return x - dz;
    if (x < -dz) return x + dz;
    return 0.0f;
}

static void resetHistories() {
    filt_gyro[0] = gyro_rad_s[0];
    filt_gyro[1] = gyro_rad_s[1];
    filt_gyro[2] = gyro_rad_s[2];
    float cur_imu[5] = {
        softDeadzone(roll_rad, GOLIATH_STAND_IMU_DZ_RAD) * 2.0f,
        softDeadzone(pitch_rad, GOLIATH_STAND_IMU_DZ_RAD) * 2.0f,
        filt_gyro[0] * 0.25f,
        filt_gyro[1] * 0.25f,
        filt_gyro[2] * 0.25f
    };
    for (int k = 0; k < GOLIATH_HIST_LEN; ++k) {
        memcpy(imu_hist[k], cur_imu, sizeof(cur_imu));
        memset(act_hist[k], 0, sizeof(act_hist[k]));
    }
    memset(raw_action, 0, sizeof(raw_action));
    memset(smoothed_action, 0, sizeof(smoothed_action));
    walk_phase = 0.0f;
}

static void pushImuFrame(float dz_rad, float gyro_lpf) {
    for (int k = 0; k < GOLIATH_HIST_LEN - 1; ++k) {
        memcpy(imu_hist[k], imu_hist[k + 1], sizeof(imu_hist[0]));
    }
    for (int k = 0; k < 3; ++k) {
        filt_gyro[k] = gyro_lpf * filt_gyro[k] + (1.0f - gyro_lpf) * gyro_rad_s[k];
    }
    imu_hist[GOLIATH_HIST_LEN - 1][0] = softDeadzone(roll_rad, dz_rad) * 2.0f;
    imu_hist[GOLIATH_HIST_LEN - 1][1] = softDeadzone(pitch_rad, dz_rad) * 2.0f;
    imu_hist[GOLIATH_HIST_LEN - 1][2] = filt_gyro[0] * 0.25f;
    imu_hist[GOLIATH_HIST_LEN - 1][3] = filt_gyro[1] * 0.25f;
    imu_hist[GOLIATH_HIST_LEN - 1][4] = filt_gyro[2] * 0.25f;
}

static void pushActionFrame(const float act[GOLIATH_NUM_JOINTS]) {
    for (int k = 0; k < GOLIATH_HIST_LEN - 1; ++k) {
        memcpy(act_hist[k], act_hist[k + 1], sizeof(act_hist[0]));
    }
    memcpy(act_hist[GOLIATH_HIST_LEN - 1], act, sizeof(act_hist[0]));
}

static void buildObs69(float vx, float vy, float wz, float phase, float gate, float out[69]) {
    out[0] = vx * 6.0f;
    out[1] = vy * 10.0f;
    out[2] = wz * 2.5f;
    out[3] = sinf(phase) * gate;
    out[4] = cosf(phase) * gate;
    out[5] = gate;

    int off = 6;
    for (int k = 0; k < GOLIATH_HIST_LEN; ++k) {
        memcpy(&out[off], imu_hist[k], 5 * sizeof(float));
        off += 5;
    }
    for (int k = 0; k < GOLIATH_HIST_LEN; ++k) {
        memcpy(&out[off], act_hist[k], GOLIATH_NUM_JOINTS * sizeof(float));
        off += GOLIATH_NUM_JOINTS;
    }
}

// --- Control Steps ---
static void qposToDeg17(const float q_rad[GOLIATH_NUM_JOINTS], uint8_t targets_17[17]) {
    memset(targets_17, 90, 17);
    for (int i = 0; i < GOLIATH_NUM_JOINTS; ++i) {
        uint8_t sid = ACTION_TO_SERVO_ID[i];
        float delta_deg = (q_rad[i] - NOMINAL_QPOS[i]) * (180.0f / PI) * SIM_TO_SERVO_SIGN[i];
        int raw_deg = (int)lroundf((float)FACTORY_STAND_DEG[sid] + delta_deg);
        targets_17[sid] = (uint8_t)constrain(raw_deg, (int)SAFE_SERVO_MIN_DEG[sid], (int)SAFE_SERVO_MAX_DEG[sid]);
    }
}

static void dispatchQposTargets(const float q_rad[GOLIATH_NUM_JOINTS]) {
    uint8_t targets_17[17];
    qposToDeg17(q_rad, targets_17);
    float max_d = 0.0f;
    for (int i = 0; i < GOLIATH_NUM_JOINTS; ++i) {
        uint8_t sid = ACTION_TO_SERVO_ID[i];
        float d = fabsf((float)targets_17[sid] - (float)v5_base_deg[sid]);
        if (d > max_d) max_d = d;
    }
    last_max_delta_deg = max_d;
    sendPoseTargets(targets_17, GOLIATH_SERVO_INTERP_MS);
}

static inline float slewToward(float cur, float tgt, float max_step) {
    float d = tgt - cur;
    if (d > max_step) return cur + max_step;
    if (d < -max_step) return cur - max_step;
    return tgt;
}

static void stepStandingPolicy() {
    pushImuFrame(GOLIATH_STAND_IMU_DZ_RAD, GOLIATH_STAND_GYRO_LPF);
    buildObs69(0.0f, 0.0f, 0.0f, 0.0f, 0.0f, obs_69);
    uint32_t inf0 = micros();
    goliath_nn::inferDRAM69(obs_69, raw_action);
    last_inf_ms = (float)(micros() - inf0) * 0.001f;
    for (int i = 0; i < GOLIATH_NUM_JOINTS; ++i) {
        smoothed_action[i] = GOLIATH_STAND_ACTION_LPF * smoothed_action[i] + (1.0f - GOLIATH_STAND_ACTION_LPF) * raw_action[i];
        target_qpos[i] = V5_BASE_QPOS[i] + smoothed_action[i] * V5_ACTION_SCALE[i];
    }
    target_qpos[3] -= ankle_pitch_trim_rad;
    target_qpos[8] -= ankle_pitch_trim_rad;
    pushActionFrame(smoothed_action);
    dispatchQposTargets(target_qpos);
}

static void stepWalkingPolicy() {
    cmd_vx = slewToward(cmd_vx, target_vx, 0.015f);
    cmd_vy = slewToward(cmd_vy, target_vy, 0.010f);
    cmd_wz = slewToward(cmd_wz, target_wz, 0.040f);
    float mag = hypotf(cmd_vx, cmd_vy) + 0.08f * fabsf(cmd_wz);
    float gate = (mag > 0.015f) ? 1.0f : 0.0f;
    float act_lpf = (gate > 0.5f) ? GOLIATH_WALK_ACTION_LPF : GOLIATH_STAND_ACTION_LPF;
    float dz_rad = (gate > 0.5f) ? GOLIATH_WALK_IMU_DZ_RAD : GOLIATH_STAND_IMU_DZ_RAD;
    float gyro_lpf = (gate > 0.5f) ? GOLIATH_WALK_GYRO_LPF : GOLIATH_STAND_GYRO_LPF;

    pushImuFrame(dz_rad, gyro_lpf);
    buildObs69(cmd_vx, cmd_vy, cmd_wz, walk_phase, gate, obs_69);
    uint32_t inf0 = micros();
    goliath_nn::inferDRAM69(obs_69, raw_action);
    last_inf_ms = (float)(micros() - inf0) * 0.001f;

    // Pure-RL target matching env_v5.py (advance phase after obs build for next tick)
    for (int i = 0; i < GOLIATH_NUM_JOINTS; ++i) {
        smoothed_action[i] = act_lpf * smoothed_action[i] + (1.0f - act_lpf) * raw_action[i];
        target_qpos[i] = V5_BASE_QPOS[i] + smoothed_action[i] * V5_ACTION_SCALE[i];
    }
    target_qpos[3] -= ankle_pitch_trim_rad;
    target_qpos[8] -= ankle_pitch_trim_rad;
    if (gate > 0.5f) {
        float speed = hypotf(cmd_vx, cmd_vy);
        float frac = fminf(1.0f, fmaxf(0.0f, speed / 0.16f));
        float step_freq = 0.90f + 0.25f * frac;
        walk_phase = fmodf(walk_phase + 2.0f * PI * step_freq * 0.05f, 2.0f * PI);
    } else {
        walk_phase = 0.0f;
    }
    pushActionFrame(smoothed_action);
    dispatchQposTargets(target_qpos);
}

static void startStandRamp(RobotMode next_ramp_mode) {
    if (!mpu_ok) {
        Serial.println("[ERR] MPU-6050 missing! Refusing active RL mode.");
        return;
    }
    goliath_nn::loadPolicyToDRAM(next_ramp_mode == MODE_RAMP_WALK);
    for (uint8_t id = 1; id <= 16; ++id) {
        ramp_start_deg[id] = current_joint_deg[id];
    }
    ramp_start_ms = millis();
    fall_streak = 0;
    cmd_vx = cmd_vy = cmd_wz = 0.0f;
    target_vx = target_vy = target_wz = 0.0f;
    current_mode = next_ramp_mode;
}

static void runGuidedSignCheck() {
    Serial.println("\n=== GUIDED 16-JOINT +10 DEG SIGN CHECK ===");
    Serial.println("Moving to factory stand first. Send any serial byte to abort safely.");
    sendPoseTargets(FACTORY_STAND_DEG, 400);
    delay(450);

    for (int i = 0; i < GOLIATH_NUM_JOINTS; ++i) {
        if (Serial.available()) {
            while (Serial.available()) Serial.read();
            Serial.println("[ABORT] Sign check aborted -> Limp.");
            unlockAllServos();
            current_mode = MODE_LIMP;
            return;
        }
        uint8_t sid = ACTION_TO_SERVO_ID[i];
        int nom = (int)FACTORY_STAND_DEG[sid];
        int test_deg = constrain(nom + (int)lroundf(10.0f * SIM_TO_SERVO_SIGN[i]),
                                 (int)SAFE_SERVO_MIN_DEG[sid], (int)SAFE_SERVO_MAX_DEG[sid]);
        Serial.printf("[CHECK %2d/16] %-20s | stand=%3d deg -> sim(+10)=%3d deg\n",
                      i + 1, JOINT_LABELS[i], nom, test_deg);
        sendMovePacketAck(sid, (uint8_t)test_deg, 300);
        delay(550);
        sendMovePacketAck(sid, (uint8_t)nom, 300);
        delay(350);
    }
    Serial.println("=== SIGN CHECK COMPLETE (holding factory stand; press 'l' to limp) ===\n");
}

static void printMenu() {
    Serial.println("\n======= GOLIATH 1S (V5.2 <1ms DRAM PURE-RL 20 Hz + 40ms + 100kHz I2C) =======");
    Serial.println("  'l' -> Limp / Unlock all 16 servos immediately");
    Serial.println("  't' -> Strike and hold Factory T-Pose");
    Serial.println("  'm' -> Smooth 20 Hz bus-sweep self-test (verifies 40ms interp & ack=16/16)");
    Serial.println("  'i' -> Print live FLU IMU roll/pitch/gyro + check guide");
    Serial.println("  'z' -> Zero/Tare MPU-6050 gyro & level attitude");
    Serial.println("  'c' -> Guided 16-joint +10 deg SIM_TO_SERVO_SIGN check");
    Serial.println("  's' -> Active Pure-RL Standing Balance + Push Recovery (69->128->64->16 DRAM)");
    Serial.println("  'g' -> Active Pure-RL Walking Mode at standstill (69->128->64->16 DRAM)");
    Serial.println("  'w'/'b'/'a'/'d'/'q'/'e'/'x' -> Walk cmds: Fwd/Back/Left/Right/TurnL/TurnR/Stop");
    Serial.println("  ',' / '.' -> Live ankle pitch COM trim (-1 deg back / +1 deg fwd, +/-5 deg)");
    Serial.println("  'v' or 'u' -> Toggle 5 Hz CSV telemetry (dt_ms,inf_ms,tx_ms,ack,mode,r,p,dmax,cmd)");
    Serial.println("==================================================================================\n");
}

static void handleSerial() {
    while (Serial.available()) {
        char ch = (char)Serial.read();
        if (ch == '\r' || ch == '\n' || ch == ' ') continue;

        switch (ch) {
            case 'l': case 'L':
                unlockAllServos();
                current_mode = MODE_LIMP;
                cmd_vx = cmd_vy = cmd_wz = 0.0f;
                target_vx = target_vy = target_wz = 0.0f;
                Serial.println("[MODE] LIMP (servos unlocked)");
                break;

            case 't': case 'T':
                current_mode = MODE_T_POSE;
                last_tpose_ms = 0;
                sendPoseTargets(FACTORY_TPOSE_DEG, 500);
                Serial.println("[MODE] FACTORY T-POSE");
                break;

            case 'm': case 'M':
                bus_test_start_ms = millis();
                bus_test_last_log_ms = 0;
                current_mode = MODE_BUS_TEST;
                Serial.println("[BUS-TEST] Running 4.0s smooth 20 Hz bus-sweep self-test...");
                break;

            case 's': case 'S':
                Serial.println("[MODE] Ramping -> ACTIVE PURE-RL STANDING (V5 69->128->64->16 DRAM)");
                startStandRamp(MODE_RAMP_STAND);
                break;

            case 'g': case 'G':
                Serial.println("[MODE] Ramping -> ACTIVE PURE-RL WALKING (V5 69->128->64->16 DRAM, cmd=0,0,0)");
                startStandRamp(MODE_RAMP_WALK);
                break;

            case 'w': case 'W':
                if (current_mode == MODE_ACTIVE_WALK) { target_vx = 0.12f; target_vy = 0.0f; target_wz = 0.0f; Serial.println("[CMD] Walk Forward (+0.12 m/s, ramped)"); }
                else Serial.println("[INFO] Press 'g' first to enter Active Walking mode.");
                break;

            case 'b': case 'B':
                if (current_mode == MODE_ACTIVE_WALK) { target_vx = -0.08f; target_vy = 0.0f; target_wz = 0.0f; Serial.println("[CMD] Walk Backward (-0.08 m/s, ramped)"); }
                else Serial.println("[INFO] Press 'g' first to enter Active Walking mode.");
                break;

            case 'a': case 'A':
                if (current_mode == MODE_ACTIVE_WALK) { target_vx = 0.0f; target_vy = 0.05f; target_wz = 0.0f; Serial.println("[CMD] Strafe Left (+0.05 m/s, ramped)"); }
                else Serial.println("[INFO] Press 'g' first to enter Active Walking mode.");
                break;

            case 'd': case 'D':
                if (current_mode == MODE_ACTIVE_WALK) { target_vx = 0.0f; target_vy = -0.05f; target_wz = 0.0f; Serial.println("[CMD] Strafe Right (-0.05 m/s, ramped)"); }
                else Serial.println("[INFO] Press 'g' first to enter Active Walking mode.");
                break;

            case 'q': case 'Q':
                if (current_mode == MODE_ACTIVE_WALK) { target_vx = 0.03f; target_vy = 0.0f; target_wz = 0.28f; Serial.println("[CMD] Turn Left (+0.28 rad/s, ramped)"); }
                else Serial.println("[INFO] Press 'g' first to enter Active Walking mode.");
                break;

            case 'e': case 'E':
                if (current_mode == MODE_ACTIVE_WALK) { target_vx = 0.03f; target_vy = 0.0f; target_wz = -0.28f; Serial.println("[CMD] Turn Right (-0.28 rad/s, ramped)"); }
                else Serial.println("[INFO] Press 'g' first to enter Active Walking mode.");
                break;

            case 'x': case 'X':
                target_vx = 0.0f; target_vy = 0.0f; target_wz = 0.0f;
                Serial.println("[CMD] Walk Standstill (0, 0, 0, ramped)");
                break;

            case ',':
                ankle_pitch_trim_rad = constrain(ankle_pitch_trim_rad - (PI / 180.0f), -0.0873f, 0.0873f);
                Serial.printf("[TRIM] Forward lean trim = %+.1f deg\n", ankle_pitch_trim_rad * 180.0f / PI);
                break;

            case '.':
                ankle_pitch_trim_rad = constrain(ankle_pitch_trim_rad + (PI / 180.0f), -0.0873f, 0.0873f);
                Serial.printf("[TRIM] Forward lean trim = %+.1f deg\n", ankle_pitch_trim_rad * 180.0f / PI);
                break;

            case 'z': case 'Z':
                tareIMU();
                break;

            case 'i': case 'I':
                Serial.printf("[IMU] roll=%+6.2f deg (Tilt RIGHT down -> +roll) | pitch=%+6.2f deg (Tilt CHEST fwd -> +pitch) | gyro=(%+.2f, %+.2f, %+.2f) rad/s\n",
                              roll_rad * 180.0f / PI, pitch_rad * 180.0f / PI,
                              gyro_rad_s[0], gyro_rad_s[1], gyro_rad_s[2]);
                break;

            case 'c': case 'C':
                runGuidedSignCheck();
                break;

            case 'v': case 'V': case 'u': case 'U':
                telemetry_enabled = !telemetry_enabled;
                Serial.printf("[TELEM] %s\n", telemetry_enabled ? "ON (dt_ms,inf_ms,tx_ms,ack,mode,roll,pitch,dmax,vx,vy,wz)" : "OFF");
                break;

            case 'h': case '?':
                printMenu();
                break;

            default:
                break;
        }
    }
}

void setup() {
    Serial.begin(115200);
    Serial2.begin(SERVO_BAUDRATE, SERIAL_8N1, SERVO_RX_PIN, SERVO_TX_PIN);
    delay(200);

    qposToDeg17(V5_BASE_QPOS, v5_base_deg);
    for (uint8_t id = 1; id <= 16; ++id) {
        current_joint_deg[id] = (float)FACTORY_STAND_DEG[id];
        last_sent_deg[id] = FACTORY_STAND_DEG[id];
    }

    unlockAllServos();

    if (initMPU6050()) {
        Serial.printf("[OK] MPU-6050 @ 0x%02X (44 Hz DLPF)\n", mpu_addr);
        tareIMU();
    } else {
        Serial.println("[ERR] MPU-6050 NOT FOUND on SDA=21, SCL=22!");
    }

    resetHistories();
    printMenu();
    last_imu_us = micros();
    last_ctrl_us = micros();
}

void loop() {
    handleSerial();

    uint32_t now_us = micros();
    uint32_t now_ms = millis();

    // 1. 200 Hz IMU Complementary Filter
    if ((uint32_t)(now_us - last_imu_us) >= IMU_PERIOD_US) {
        float dt_imu = (float)(now_us - last_imu_us) * 1e-6f;
        last_imu_us = now_us;
        if (dt_imu > 0.0f && dt_imu < 0.1f) {
            updateIMU(dt_imu);
        }
    }

    // 2. True 20.0 Hz Control Tick (50 ms)
    uint32_t ctrl_elapsed = (uint32_t)(now_us - last_ctrl_us);
    if (ctrl_elapsed >= CTRL_PERIOD_US) {
        last_loop_dt_ms = (float)ctrl_elapsed * 0.001f;
        // Maintain phase-locked 50 ms schedule unless overrun > 100 ms
        last_ctrl_us = (ctrl_elapsed < 2UL * CTRL_PERIOD_US) ? (last_ctrl_us + CTRL_PERIOD_US) : now_us;

        if (current_mode == MODE_T_POSE) {
            if (now_ms - last_tpose_ms >= 500UL) {
                last_tpose_ms = now_ms;
                sendPoseTargets(FACTORY_TPOSE_DEG, 120);
            }
        } else if (current_mode == MODE_BUS_TEST) {
            float elapsed_s = (float)(now_ms - bus_test_start_ms) * 0.001f;
            if (elapsed_s >= 4.0f) {
                dispatchQposTargets(V5_BASE_QPOS);
                current_mode = MODE_BUS_HOLD;
                Serial.println("[BUS-TEST] Done! Holding base stance (press 's' stand, 'g' walk, or 'l' limp).");
            } else {
                float q_test[GOLIATH_NUM_JOINTS];
                memcpy(q_test, V5_BASE_QPOS, sizeof(q_test));
                float s_arm = 0.42f * sinf(2.0f * PI * 0.75f * elapsed_s);
                float c_kn = 0.10f * (1.0f - cosf(2.0f * PI * 0.75f * elapsed_s));
                q_test[10] += s_arm; q_test[13] += s_arm;
                q_test[1] -= c_kn; q_test[6] -= c_kn;
                q_test[2] += 2.0f * c_kn; q_test[7] += 2.0f * c_kn;
                q_test[3] -= c_kn; q_test[8] -= c_kn;
                dispatchQposTargets(q_test);
                if (now_ms - bus_test_last_log_ms >= 200UL) {
                    bus_test_last_log_ms = now_ms;
                    if (last_ack_ok < 16) {
                        Serial.printf("[BUS-TEST] t=%.1fs dt=%.1fms tx=%.1fms ack=%u/16 miss=0x%04X rx=0x%02X\n",
                                      elapsed_s, last_loop_dt_ms, last_tx_ms, (unsigned)last_ack_ok,
                                      (unsigned)(0xFFFFU ^ last_ack_mask), (unsigned)last_unexpected_rx);
                    } else {
                        Serial.printf("[BUS-TEST] t=%.1fs dt=%.1fms tx=%.1fms ack=%u/16\n",
                                      elapsed_s, last_loop_dt_ms, last_tx_ms, (unsigned)last_ack_ok);
                    }
                }
            }
        } else if (current_mode == MODE_BUS_HOLD) {
            // Hold V5 base stance at low rate until user selects 's', 'g', or 'l'
            if (now_ms - bus_test_last_log_ms >= 500UL) {
                bus_test_last_log_ms = now_ms;
                dispatchQposTargets(V5_BASE_QPOS);
            }
        } else if (current_mode == MODE_RAMP_STAND || current_mode == MODE_RAMP_WALK) {
            float frac = fminf(1.0f, (float)(now_ms - ramp_start_ms) / (float)RAMP_DURATION_MS);
            uint8_t interp_17[17];
            memset(interp_17, 90, sizeof(interp_17));
            for (int i = 0; i < GOLIATH_NUM_JOINTS; ++i) {
                uint8_t sid = ACTION_TO_SERVO_ID[i];
                float d = ramp_start_deg[sid] + frac * ((float)v5_base_deg[sid] - ramp_start_deg[sid]);
                interp_17[sid] = (uint8_t)lroundf(d);
            }
            sendPoseTargets(interp_17, GOLIATH_SERVO_INTERP_MS);
            if (frac >= 1.0f) {
                resetHistories();
                if (current_mode == MODE_RAMP_STAND) {
                    current_mode = MODE_ACTIVE_STAND;
                    Serial.println("[OK] ACTIVE PURE-RL STANDING ENGAGED");
                } else {
                    current_mode = MODE_ACTIVE_WALK;
                    Serial.println("[OK] ACTIVE PURE-RL WALKING ENGAGED (press w/b/a/d/q/e or x)");
                }
            }
        } else if (current_mode == MODE_ACTIVE_STAND || current_mode == MODE_ACTIVE_WALK) {
            // Debounced fall watchdog
            if (fabsf(roll_rad) > FALL_THRESH_RAD || fabsf(pitch_rad) > FALL_THRESH_RAD) {
                fall_streak++;
                if (fall_streak >= FALL_DEBOUNCE_TICKS) {
                    unlockAllServos();
                    current_mode = MODE_LIMP;
                    cmd_vx = cmd_vy = cmd_wz = 0.0f;
                    target_vx = target_vy = target_wz = 0.0f;
                    Serial.printf("\n[WATCHDOG] Fall detected (roll=%.1f, pitch=%.1f deg) -> LIMP\n",
                                  roll_rad * 180.0f / PI, pitch_rad * 180.0f / PI);
                    return;
                }
            } else {
                fall_streak = 0;
            }

            if (current_mode == MODE_ACTIVE_STAND) {
                stepStandingPolicy();
            } else {
                stepWalkingPolicy();
            }
        }
    }

    // 3. Non-blocking 5 Hz Telemetry
    if (telemetry_enabled && (now_ms - last_telem_ms >= 200UL)) {
        last_telem_ms = now_ms;
        if (Serial.availableForWrite() >= 96) {
            Serial.printf("CSV,%.2f,%.2f,%.2f,%u,%d,%+.2f,%+.2f,%.1f,%.2f,%.2f,%.2f\n",
                          last_loop_dt_ms, last_inf_ms, last_tx_ms, (unsigned)last_ack_ok,
                          (int)current_mode, roll_rad * 180.0f / PI, pitch_rad * 180.0f / PI,
                          last_max_delta_deg, cmd_vx, cmd_vy, cmd_wz);
        }
    }
}
