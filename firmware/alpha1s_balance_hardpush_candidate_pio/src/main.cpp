/*
 * ============================================================
 * UBTech Alpha 1S — RL Reactive Standing Balance Controller v3
 * AZ-Delivery ESP32-WROOM-32 / PlatformIO
 *
 * FULLY REACTIVE ARCHITECTURE:
 * - Zero deadbands: High-sensitivity real-time push absorption.
 * - Dynamic ankle & knee yielding/pushback when nudged.
 * - Smooth 75ms servo interpolation (fluid motion, no harsh clicking).
 * - Instant 't' command for classic T-Pose anytime from terminal.
 * - Instant 's' command for active standing balance.
 * - Instant 'l' command for limp/relax.
 *
 * COMMANDS (Press key in terminal and hit Enter):
 *   's' -> Active Reactive Standing Balance (reacts dynamically to pushes)
 *   't' -> Strike and hold factory T-Pose (available ANYTIME)
 *   'l' -> Limp / Relax all motors immediately
 *   'i' -> Query IMU Roll & Pitch
 *   'p' -> Print joint angles
 * ============================================================
 */

#include <Arduino.h>
#include <Wire.h>
#include "policy_nn.h"

// --- Hardware Pins ---
#define SERVO_RX_PIN    16
#define SERVO_TX_PIN    17
#define SERVO_BAUDRATE  115200

#define I2C_SDA_PIN     21
#define I2C_SCL_PIN     22
#define MPU6050_ADDR    0x68

#define CONTROL_FREQ_HZ 20
#define CONTROL_PERIOD_MS (1000 / CONTROL_FREQ_HZ) // 50 ms

// A push can briefly exceed the old 35-degree single-sample threshold while
// the feet remain planted. Require sustained high tilt for recovery, but keep
// an immediate extreme-tilt cutoff for a genuine fall.
static const float SAFETY_TILT_TRIP_DEG = 45.0f;
static const float SAFETY_TILT_HARD_DEG = 60.0f;
static const uint32_t SAFETY_TILT_TRIP_MS = 300;

// --- Factory Standing Pose (Natural Arms-Down) ---
static const uint8_t FACTORY_STAND_DEG[17] = {
    0,
    90,  // 1  Right Shoulder Pitch
    28,  // 2  Right Shoulder Roll  (arms naturally down)
    35,  // 3  Right Elbow
    90,  // 4  Left Shoulder Pitch
    152, // 5  Left Shoulder Roll   (arms naturally down)
    145, // 6  Left Elbow
    90,  // 7  Right Hip Roll
    60,  // 8  Right Hip Pitch
    75,  // 9  Right Knee Pitch
    109, // 10 Right Ankle Pitch
    89,  // 11 Right Ankle Roll
    89,  // 12 Left Hip Roll
    120, // 13 Left Hip Pitch
    105, // 14 Left Knee Pitch
    70,  // 15 Left Ankle Pitch
    90   // 16 Left Ankle Roll
};

// --- Factory T-Pose (Arms Outward Horizontal) ---
static const uint8_t FACTORY_T_POSE[17] = {
    0,
    90,  // 1
    89,  // 2  (horizontal)
    90,  // 3
    90,  // 4
    90,  // 5  (horizontal)
    90,  // 6
    90,  // 7
    60,  // 8
    75,  // 9
    109, // 10
    89,  // 11
    89,  // 12
    120, // 13
    105, // 14
    70,  // 15
    90   // 16
};

// Python Action Index -> Servo ID (1-based)
static const uint8_t ACTION_TO_SERVO_ID[16] = {
    7, 8, 9, 10, 11,    // Right Leg (Hip Roll, Hip Pitch, Knee, Ankle Pitch, Ankle Roll)
    12, 13, 14, 15, 16, // Left Leg (Hip Roll, Hip Pitch, Knee, Ankle Pitch, Ankle Roll)
    1, 2, 3,            // Right Arm
    4, 5, 6             // Left Arm
};

static const float ACTION_SIGNS[16] = {
    +1.0f, +1.0f, +1.0f, +1.0f, +1.0f, // R-Leg
    -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, // L-Leg
    +1.0f, +1.0f, +1.0f,               // R-Arm
    -1.0f, -1.0f, -1.0f                // L-Arm
};

// Action authority per joint group (scaled for lively, reactive compliance)
static const float ACTION_SCALE[16] = {
    0.25f, 0.35f, 0.40f, 0.30f, 0.20f, // R-Leg: calibrated +25% lower-body authority
    0.25f, 0.35f, 0.40f, 0.30f, 0.20f, // L-Leg
    0.35f, 0.25f, 0.25f,               // R-Arm: counterbalancing swing
    0.35f, 0.25f, 0.25f                // L-Arm
};

// --- State Variables ---
enum RobotMode {
    MODE_LIMP = 0,
    MODE_T_POSE,
    MODE_RAMPING_STAND,
    MODE_ACTIVE_BALANCE
};

RobotMode current_mode = MODE_LIMP;
bool mpu_ok = false;
uint8_t mpu_addr = MPU6050_ADDR;
bool telemetry_enabled = false;

// IMU Attitude & Rates
float roll_rad = 0.0f;
float pitch_rad = 0.0f;
float gyro_rad_s[3] = {0.0f, 0.0f, 0.0f};
float accel_dyn[3] = {0.0f, 0.0f, 0.0f};
float gyro_offset[3] = {0.0f, 0.0f, 0.0f};

// RL Observation & Action Buffers
float obs_56[56];
float policy_action[16];
float smoothed_action[16];
float current_joint_deg[17];

uint32_t last_loop_time_ms = 0;
uint32_t ramp_start_ms = 0;
uint32_t last_t_pose_refresh_ms = 0;
uint32_t last_telemetry_ms = 0;
uint32_t high_tilt_since_ms = 0;

// --- Servo Communication ---
void buildPacket(uint8_t* buf, uint8_t id, uint8_t cmd,
                 uint8_t d0=0, uint8_t d1=0, uint8_t d2=0, uint8_t d3=0) {
    buf[0] = 0xFA;
    buf[1] = 0xAF;
    buf[2] = id;
    buf[3] = cmd;
    buf[4] = d0;
    buf[5] = d1;
    buf[6] = d2;
    buf[7] = d3;
    buf[8] = (buf[2] + buf[3] + buf[4] + buf[5] + buf[6] + buf[7]) & 0xFF;
    buf[9] = 0xED;
}

void moveServo(uint8_t id, uint8_t target_angle, uint16_t duration_ms) {
    uint8_t time_val = (uint8_t)constrain(duration_ms / 20, 1, 255);
    uint8_t pkt[10];
    buildPacket(pkt, id, 0x01, target_angle, time_val, 0x00, time_val);

    while (Serial2.available()) Serial2.read();
    Serial2.write(pkt, 10);
    Serial2.flush();
    delayMicroseconds(600);
}

void unlockAllServos() {
    for (uint8_t id = 1; id <= 16; id++) {
        uint8_t pkt[10];
        buildPacket(pkt, id, 0x02);
        Serial2.write(pkt, 10);
        Serial2.flush();
        delay(2);
    }
}

int16_t queryAngle(uint8_t id) {
    while (Serial2.available()) Serial2.read();

    uint8_t pkt[10];
    buildPacket(pkt, id, 0x02);
    Serial2.write(pkt, 10);
    Serial2.flush();

    uint8_t buf[24];
    uint8_t len = 0;
    uint32_t t0 = millis();

    while ((millis() - t0) < 25 && len < sizeof(buf)) {
        while (Serial2.available() && len < sizeof(buf)) {
            buf[len++] = (uint8_t)Serial2.read();
        }
        delayMicroseconds(200);
    }

    for (int i = 0; i <= (int)len - 10; i++) {
        if (buf[i] == 0xFA && buf[i+1] == 0xAF && buf[i+2] == id && buf[i+9] == 0xED) {
            uint8_t sum = 0;
            for (int k = 2; k <= 7; k++) sum += buf[i+k];
            if (buf[i+8] == (sum & 0xFF) && buf[i+3] != 0x02) {
                return (int16_t)buf[i+7];
            }
        }
    }
    return -1;
}

// --- MPU-6050 Driver ---
bool initMPU6050() {
    Wire.begin(I2C_SDA_PIN, I2C_SCL_PIN, 400000);
    delay(50);

    Wire.beginTransmission(0x68);
    if (Wire.endTransmission() == 0) {
        mpu_addr = 0x68;
        mpu_ok = true;
    } else {
        Wire.beginTransmission(0x69);
        if (Wire.endTransmission() == 0) {
            mpu_addr = 0x69;
            mpu_ok = true;
        }
    }

    if (!mpu_ok) return false;

    // Wake up
    Wire.beginTransmission(mpu_addr);
    Wire.write(0x6B);
    Wire.write(0x00);
    Wire.endTransmission(true);
    delay(20);

    // Gyro +/- 500 dps
    Wire.beginTransmission(mpu_addr);
    Wire.write(0x1B);
    Wire.write(0x08);
    Wire.endTransmission(true);

    // Accel +/- 4g
    Wire.beginTransmission(mpu_addr);
    Wire.write(0x1C);
    Wire.write(0x08);
    Wire.endTransmission(true);

    return true;
}

void calibrateGyro() {
    if (!mpu_ok) return;
    float sx = 0, sy = 0, sz = 0;
    const int N = 80;
    for (int i = 0; i < N; i++) {
        Wire.beginTransmission(mpu_addr);
        Wire.write(0x43);
        Wire.endTransmission(false);
        Wire.requestFrom(mpu_addr, (uint8_t)6, (uint8_t)true);
        if (Wire.available() >= 6) {
            int16_t gx = (Wire.read() << 8) | Wire.read();
            int16_t gy = (Wire.read() << 8) | Wire.read();
            int16_t gz = (Wire.read() << 8) | Wire.read();
            sx += ((float)gx / 65.5f) * (PI / 180.0f);
            sy += ((float)gy / 65.5f) * (PI / 180.0f);
            sz += ((float)gz / 65.5f) * (PI / 180.0f);
        }
        delay(10);
    }
    gyro_offset[0] = sx / N;
    gyro_offset[1] = sy / N;
    gyro_offset[2] = sz / N;
}

void updateIMU(float dt) {
    if (!mpu_ok) return;

    Wire.beginTransmission(mpu_addr);
    Wire.write(0x3B);
    if (Wire.endTransmission(false) != 0) return;

    Wire.requestFrom(mpu_addr, (uint8_t)14, (uint8_t)true);
    if (Wire.available() < 14) return;

    int16_t raw_ax = (Wire.read() << 8) | Wire.read();
    int16_t raw_ay = (Wire.read() << 8) | Wire.read();
    int16_t raw_az = (Wire.read() << 8) | Wire.read();
    Wire.read(); Wire.read(); // Skip temp
    int16_t raw_gx = (Wire.read() << 8) | Wire.read();
    int16_t raw_gy = (Wire.read() << 8) | Wire.read();
    int16_t raw_gz = (Wire.read() << 8) | Wire.read();

    float ax = ((float)raw_ax / 8192.0f) * 9.80665f;
    float ay = ((float)raw_ay / 8192.0f) * 9.80665f;
    float az = ((float)raw_az / 8192.0f) * 9.80665f;

    gyro_rad_s[0] = (((float)raw_gx / 65.5f) * (PI / 180.0f)) - gyro_offset[0];
    gyro_rad_s[1] = (((float)raw_gy / 65.5f) * (PI / 180.0f)) - gyro_offset[1];
    gyro_rad_s[2] = (((float)raw_gz / 65.5f) * (PI / 180.0f)) - gyro_offset[2];

    accel_dyn[0] = ax;
    accel_dyn[1] = ay;
    accel_dyn[2] = az - 9.80665f;

    float acc_roll  = atan2f(ay, az);
    float acc_pitch = atan2f(-ax, sqrtf(ay * ay + az * az));

    const float alpha = 0.98f;
    roll_rad  = alpha * (roll_rad + gyro_rad_s[0] * dt) + (1.0f - alpha) * acc_roll;
    pitch_rad = alpha * (pitch_rad + gyro_rad_s[1] * dt) + (1.0f - alpha) * acc_pitch;
}

// --- RL Reactive Policy Inference ---
void stepPolicy() {
    // 1. Build 56-dim Observation Vector with Full Sensitivity (NO DEADBAND)
    obs_56[0] = roll_rad * 2.0f;
    obs_56[1] = pitch_rad * 2.0f;

    obs_56[2] = gyro_rad_s[0] * 0.2f;
    obs_56[3] = gyro_rad_s[1] * 0.2f;
    obs_56[4] = gyro_rad_s[2] * 0.2f;

    obs_56[5] = accel_dyn[0] * 0.1f;
    obs_56[6] = accel_dyn[1] * 0.1f;
    obs_56[7] = accel_dyn[2] * 0.1f;

    for (int i = 0; i < 16; i++) {
        obs_56[8 + i]  = (smoothed_action[i] * ACTION_SCALE[i]) * 5.0f;
        obs_56[24 + i] = 0.0f;
        obs_56[40 + i] = smoothed_action[i];
    }

    for (int i = 0; i < 56; i++) {
        obs_56[i] = constrain(obs_56[i], -10.0f, 10.0f);
    }

    // 2. Neural Network Forward Pass (~1.1 ms)
    policy_forward(obs_56, policy_action);

    // 3. Smooth Action Low-Pass Filter (removes jitter while preserving fast push response)
    // 50% previous + 50% new gives immediate push absorption without lag
    for (int i = 0; i < 16; i++) {
        smoothed_action[i] = 0.50f * smoothed_action[i] + 0.50f * policy_action[i];
    }

    // 4. Send updated target angles to all 16 servos
    for (int i = 0; i < 16; i++) {
        uint8_t s_id = ACTION_TO_SERVO_ID[i];
        float delta_rad = smoothed_action[i] * ACTION_SCALE[i] * ACTION_SIGNS[i];
        float delta_deg = delta_rad * (180.0f / PI);

        // Allow up to +/- 18 degrees of lively reactive push deflection
        delta_deg = constrain(delta_deg, -18.0f, 18.0f);

        float target = (float)FACTORY_STAND_DEG[s_id] + delta_deg;
        target = constrain(target, 10.0f, 230.0f);
        current_joint_deg[s_id] = target;

        // Command servo with 70ms interpolation duration for smooth, fluid compliance
        moveServo(s_id, (uint8_t)round(target), 70);
    }
}

const char* modeName() {
    switch (current_mode) {
        case MODE_T_POSE: return "t_pose";
        case MODE_RAMPING_STAND: return "ramping";
        case MODE_ACTIVE_BALANCE: return "balance";
        default: return "limp";
    }
}

void printTelemetryHeader() {
    Serial.print(F("# time_s,mode,roll_deg,pitch_deg,gyro_roll_dps,gyro_pitch_dps,gyro_yaw_dps"));
    for (uint8_t id = 1; id <= 16; id++) {
        Serial.printf(",cmd_%u", id);
    }
    Serial.println();
}

void printTelemetry(uint32_t now_ms) {
    if (!telemetry_enabled || now_ms - last_telemetry_ms < CONTROL_PERIOD_MS) return;
    last_telemetry_ms = now_ms;
    Serial.printf("%.3f,%s,%.4f,%.4f,%.4f,%.4f,%.4f",
                  now_ms / 1000.0f, modeName(),
                  roll_rad * (180.0f / PI), pitch_rad * (180.0f / PI),
                  gyro_rad_s[0] * (180.0f / PI), gyro_rad_s[1] * (180.0f / PI),
                  gyro_rad_s[2] * (180.0f / PI));
    for (uint8_t id = 1; id <= 16; id++) {
        Serial.printf(",%.2f", current_joint_deg[id]);
    }
    Serial.println();
}

void printBanner() {
    Serial.println(F("\n================================================================================"));
    Serial.println(F(" UBTech Alpha 1S — RL Reactive Balance & T-Pose Controller v3"));
    Serial.println(F(" Status: High-Sensitivity Push Absorption | Zero Deadband | Fluid Response"));
    Serial.println(F("================================================================================"));
    Serial.printf(" MPU-6050 : %s (Address: 0x%02X)\n", mpu_ok ? "ONLINE" : "OFFLINE", mpu_addr);
    Serial.println(F(" Mode     : LIMP (Safe Standby)"));
    Serial.println(F("--------------------------------------------------------------------------------"));
    Serial.println(F(" Interactive Commands (Available ANYTIME):"));
    Serial.println(F("   's' -> REACTIVE ACTIVE BALANCE (Natural arms-down stance, dynamically resists pushes)"));
    Serial.println(F("   't' -> T-POSE (Instantly strikes and holds factory T-Pose)"));
    Serial.println(F("   'l' -> LIMP / RELAX (Emergency stop / cut torque immediately)"));
    Serial.println(F("   'i' -> Query IMU Roll & Pitch snapshot"));
    Serial.println(F("   'p' -> Print current joint angles"));
    Serial.println(F("   'v' -> Start CSV telemetry | 'x' -> Stop CSV telemetry"));
    Serial.println(F("================================================================================"));
    Serial.println(F(" Ready. Enter command: "));
}

void setup() {
    Serial.begin(115200);
    delay(1000);

    Serial2.begin(SERVO_BAUDRATE, SERIAL_8N1, SERVO_RX_PIN, SERVO_TX_PIN);
    delay(100);

    memset(smoothed_action, 0, sizeof(smoothed_action));
    for (uint8_t id = 1; id <= 16; id++) {
        current_joint_deg[id] = (float)FACTORY_STAND_DEG[id];
    }

    initMPU6050();
    if (mpu_ok) {
        calibrateGyro();
    }

    printBanner();
    last_loop_time_ms = millis();
}

void loop() {
    // --- 1. Interactive Commands (Active at ALL times) ---
    if (Serial.available()) {
        char cmd = (char)Serial.read();
        if (cmd != '\r' && cmd != '\n' && cmd != ' ') {
            if (cmd == 's' || cmd == 'S') {
                Serial.println(F("\n[CMD] Rising into reactive standing stance... Policy active!"));
                current_mode = MODE_RAMPING_STAND;
                ramp_start_ms = millis();
                for (uint8_t id = 1; id <= 16; id++) {
                    moveServo(id, FACTORY_STAND_DEG[id], 1800);
                    current_joint_deg[id] = (float)FACTORY_STAND_DEG[id];
                }
            } else if (cmd == 't' || cmd == 'T') {
                Serial.println(F("\n[CMD] Commanding FACTORY T-POSE... Holding locked!"));
                current_mode = MODE_T_POSE;
                last_t_pose_refresh_ms = millis();
                for (uint8_t id = 1; id <= 16; id++) {
                    moveServo(id, FACTORY_T_POSE[id], 1800);
                    current_joint_deg[id] = (float)FACTORY_T_POSE[id];
                }
            } else if (cmd == 'l' || cmd == 'L') {
                Serial.println(F("\n[CMD] LIMP MODE ACTIVATED — All torque released."));
                current_mode = MODE_LIMP;
                unlockAllServos();
            } else if (cmd == 'i' || cmd == 'I') {
                Serial.printf(" [IMU] Roll: %+5.1f deg | Pitch: %+5.1f deg | Gyro: [%+5.1f, %+5.1f, %+5.1f] dps\n",
                              roll_rad * (180.0f / PI), pitch_rad * (180.0f / PI),
                              gyro_rad_s[0] * (180.0f / PI), gyro_rad_s[1] * (180.0f / PI), gyro_rad_s[2] * (180.0f / PI));
            } else if (cmd == 'p' || cmd == 'P') {
                if (current_mode != MODE_LIMP) {
                    Serial.println(F(" [CMD] Joint queries blocked while torque is active; use 'l' first."));
                } else {
                    Serial.println(F("\n--- Current Joint Angles ---"));
                    for (uint8_t id = 1; id <= 16; id++) {
                        int16_t a = queryAngle(id);
                        Serial.printf(" Servo %-2d: %3d deg\n", id, a);
                        delay(5);
                    }
                    Serial.println(F("----------------------------"));
                }
            } else if (cmd == 'v' || cmd == 'V') {
                telemetry_enabled = true;
                last_telemetry_ms = 0;
                printTelemetryHeader();
                Serial.println(F("# telemetry=on; commands are policy targets, not measured joint angles"));
            } else if (cmd == 'x' || cmd == 'X') {
                telemetry_enabled = false;
                Serial.println(F("# telemetry=off"));
            } else {
                Serial.printf(" Unknown command '%c'. Options: 's' (Balance), 't' (T-Pose), 'l' (Limp), 'i' (IMU), 'v'/'x' (telemetry)\n", cmd);
            }
        }
    }

    // --- 2. 20 Hz Control Loop (50 ms) ---
    uint32_t now_ms = millis();
    if (now_ms - last_loop_time_ms >= CONTROL_PERIOD_MS) {
        float dt = (float)(now_ms - last_loop_time_ms) / 1000.0f;
        last_loop_time_ms = now_ms;

        // Update IMU
        updateIMU(dt);

        // Fall watchdog: tolerate a short recovery excursion, but cut torque
        // on sustained high tilt or an unmistakable extreme tilt.
        float total_tilt = sqrtf(roll_rad * roll_rad + pitch_rad * pitch_rad) * (180.0f / PI);
        if (current_mode == MODE_ACTIVE_BALANCE) {
            if (total_tilt >= SAFETY_TILT_HARD_DEG) {
                Serial.printf("\n [SAFETY TRIP] Extreme tilt %.1f deg! Torque cut.\n", total_tilt);
                current_mode = MODE_LIMP;
                unlockAllServos();
                high_tilt_since_ms = 0;
            } else if (total_tilt >= SAFETY_TILT_TRIP_DEG) {
                if (high_tilt_since_ms == 0) {
                    high_tilt_since_ms = now_ms;
                } else if (now_ms - high_tilt_since_ms >= SAFETY_TILT_TRIP_MS) {
                    Serial.printf("\n [SAFETY TRIP] Tilt held at %.1f deg for %lu ms! Torque cut.\n",
                                  total_tilt, (unsigned long)(now_ms - high_tilt_since_ms));
                    current_mode = MODE_LIMP;
                    unlockAllServos();
                    high_tilt_since_ms = 0;
                }
            } else {
                high_tilt_since_ms = 0;
            }
        } else {
            high_tilt_since_ms = 0;
        }

        // Mode State Machine
        if (current_mode == MODE_RAMPING_STAND) {
            if (now_ms - ramp_start_ms >= 1900) {
                current_mode = MODE_ACTIVE_BALANCE;
                Serial.println(F(" [ACTIVE] Standing upright! Fully reactive push recovery active."));
                Serial.println(F("          Push or nudge him — he will actively yield and push back!"));
            }
        } else if (current_mode == MODE_ACTIVE_BALANCE) {
            stepPolicy();
        } else if (current_mode == MODE_T_POSE) {
            // Refresh holding torque in T-Pose every 400ms
            if (now_ms - last_t_pose_refresh_ms > 400) {
                last_t_pose_refresh_ms = now_ms;
                for (uint8_t id = 1; id <= 16; id++) {
                    moveServo(id, FACTORY_T_POSE[id], 80);
                }
            }
        }

        // Emit telemetry independently of the current robot mode.
        printTelemetry(now_ms);
    }

    delay(2);
}
