#include <Arduino.h>
#include <Wire.h>
#include <cstdio>

// Standalone measurement firmware. CMD 0x02 is sent only after an explicit
// limp command; it is never used for telemetry or while holding torque.
// Reports commanded targets, not measured joint angles.

static constexpr int SERVO_RX_PIN = 16;
static constexpr int SERVO_TX_PIN = 17;
static constexpr uint32_t SERVO_BAUD = 115200;
static constexpr int SDA_PIN = 21;
static constexpr int SCL_PIN = 22;
static constexpr uint8_t MPU_PRIMARY = 0x68;
static constexpr uint8_t MPU_SECONDARY = 0x69;
static constexpr uint32_t SAMPLE_PERIOD_MS = 50;

static const uint8_t STAND[17] = {
    0, 90, 28, 35, 90, 152, 145, 90, 60, 75, 109, 89, 89, 120, 105, 70, 90
};

enum Mode : uint8_t { LIMP, STAND_HOLD, MANUAL_STEP, AUTO_STEP };
Mode mode = LIMP;
bool telemetry = false;
bool mpu_ok = false;
uint8_t mpu_addr = MPU_PRIMARY;
float roll_rad = 0.0f;
float pitch_rad = 0.0f;
float gyro_dps[3] = {0.0f, 0.0f, 0.0f};
float gyro_offset[3] = {0.0f, 0.0f, 0.0f};
uint8_t command_deg[17] = {};
uint32_t last_sample_ms = 0;
uint32_t last_csv_ms = 0;
String line;
static const uint8_t TEST_JOINTS[] = {8, 9, 10, 13, 14, 15};
static const int8_t TEST_OFFSETS[] = {-3, 3, 0};
uint8_t auto_joint_index = 0;
uint8_t auto_offset_index = 0;
uint8_t auto_phase = 0;
uint32_t auto_deadline_ms = 0;

void build_packet(uint8_t *packet, uint8_t id, uint8_t cmd, uint8_t d0,
                  uint8_t d1, uint8_t d2, uint8_t d3) {
  packet[0] = 0xFA;
  packet[1] = 0xAF;
  packet[2] = id;
  packet[3] = cmd;
  packet[4] = d0;
  packet[5] = d1;
  packet[6] = d2;
  packet[7] = d3;
  packet[8] = (id + cmd + d0 + d1 + d2 + d3) & 0xFF;
  packet[9] = 0xED;
}

void send_move(uint8_t id, uint8_t degrees, uint16_t duration_ms) {
  uint8_t packet[10];
  uint8_t ticks = static_cast<uint8_t>(constrain(duration_ms / 20, 1, 255));
  build_packet(packet, id, 0x01, degrees, ticks, 0, ticks);
  Serial2.write(packet, sizeof(packet));
  Serial2.flush();
  command_deg[id] = degrees;
  delayMicroseconds(600);
}

int16_t query_position(uint8_t id) {
  while (Serial2.available()) Serial2.read();
  uint8_t packet[10];
  build_packet(packet, id, 0x02, 0, 0, 0, 0);
  Serial2.write(packet, sizeof(packet));
  Serial2.flush();

  uint8_t buffer[24] = {};
  uint8_t length = 0;
  uint32_t start = millis();
  while (millis() - start < 10 && length < sizeof(buffer)) {
    while (Serial2.available() && length < sizeof(buffer)) {
      buffer[length++] = static_cast<uint8_t>(Serial2.read());
    }
    delayMicroseconds(100);
  }
  for (int index = 0; index + 9 < length; ++index) {
    if (buffer[index] != 0xFA || buffer[index + 1] != 0xAF ||
        buffer[index + 2] != id || buffer[index + 9] != 0xED ||
        buffer[index + 3] == 0x02) {
      continue;
    }
    uint8_t sum = 0;
    for (int offset = 2; offset <= 7; ++offset) sum += buffer[index + offset];
    if (buffer[index + 8] == sum) return buffer[index + 7];
  }
  return -1;
}

void query_and_relock(uint8_t id) {
  if (mode == STAND_HOLD) {
    Serial.println(F("# query denied during stand hold; use manual mode with support"));
    return;
  }
  int16_t position = query_position(id);
  if (position < 0) {
    Serial.printf("# query_failed id=%u\n", id);
    return;
  }
  send_move(id, static_cast<uint8_t>(position), 0);
  Serial.printf("# position id=%u actual_deg=%d relocked=1\n", id, position);
}

void stop_auto_test(const __FlashStringHelper *reason) {
  mode = LIMP;
  auto_phase = 0;
  Serial.print(F("# auto_test_stopped: "));
  Serial.println(reason);
}

void start_auto_test() {
  if (mode == STAND_HOLD) {
    Serial.println(F("# auto_test_denied; type l first and support the robot"));
    return;
  }
  mode = AUTO_STEP;
  auto_joint_index = 0;
  auto_offset_index = 0;
  auto_phase = 0;
  auto_deadline_ms = millis();
  Serial.println(F("# auto_test_started; six leg pitch joints, offsets -3,+3,0 deg"));
  Serial.println(F("# keep both legs and torso supported; type l to abort"));
}

void update_auto_test(uint32_t now_ms) {
  if (mode != AUTO_STEP || now_ms < auto_deadline_ms) return;
  if (auto_joint_index >= sizeof(TEST_JOINTS)) {
    mode = LIMP;
    Serial.println(F("# auto_test_complete; robot remains supported/limp"));
    return;
  }

  uint8_t id = TEST_JOINTS[auto_joint_index];
  int target = static_cast<int>(STAND[id]) + TEST_OFFSETS[auto_offset_index];
  if (auto_phase == 0) {
    send_move(id, static_cast<uint8_t>(target), 700);
    Serial.printf("# auto_step id=%u target_deg=%d offset_deg=%d\n",
                  id, target, TEST_OFFSETS[auto_offset_index]);
    auto_phase = 1;
    auto_deadline_ms = now_ms + 900;
    return;
  }

  int16_t actual = query_position(id);
  if (actual < 0) {
    Serial.printf("# auto_query_failed id=%u; aborting\n", id);
    stop_auto_test(F("servo query failed"));
    return;
  }
  send_move(id, static_cast<uint8_t>(actual), 0);
  Serial.printf("# auto_position id=%u target_deg=%d actual_deg=%d error_deg=%d relocked=1\n",
                id, target, actual, actual - target);
  auto_phase = 0;
  ++auto_offset_index;
  if (auto_offset_index >= sizeof(TEST_OFFSETS)) {
    auto_offset_index = 0;
    ++auto_joint_index;
  }
  auto_deadline_ms = now_ms + 500;
}

void move_all(const uint8_t pose[17], uint16_t duration_ms) {
  for (uint8_t id = 1; id <= 16; ++id) {
    send_move(id, pose[id], duration_ms);
  }
}

void release_all() {
  for (uint8_t id = 1; id <= 16; ++id) {
    uint8_t packet[10];
    build_packet(packet, id, 0x02, 0, 0, 0, 0);
    Serial2.write(packet, sizeof(packet));
    Serial2.flush();
    delay(2);
  }
  mode = LIMP;
  telemetry = false;
  Serial.println(F("# mode=limp; power off or mechanically support robot"));
}

bool write_register(uint8_t reg, uint8_t value) {
  Wire.beginTransmission(mpu_addr);
  Wire.write(reg);
  Wire.write(value);
  return Wire.endTransmission(true) == 0;
}

int16_t read_signed_word() {
  return static_cast<int16_t>((static_cast<uint16_t>(Wire.read()) << 8)
                              | static_cast<uint16_t>(Wire.read()));
}

bool read_mpu() {
  Wire.beginTransmission(mpu_addr);
  Wire.write(0x3B);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom(mpu_addr, static_cast<uint8_t>(14), true) != 14) return false;

  int16_t ax_raw = read_signed_word();
  int16_t ay_raw = read_signed_word();
  int16_t az_raw = read_signed_word();
  Wire.read();
  Wire.read();
  int16_t gx_raw = read_signed_word();
  int16_t gy_raw = read_signed_word();
  int16_t gz_raw = read_signed_word();

  float ax = static_cast<float>(ax_raw) / 8192.0f;
  float ay = static_cast<float>(ay_raw) / 8192.0f;
  float az = static_cast<float>(az_raw) / 8192.0f;
  gyro_dps[0] = static_cast<float>(gx_raw) / 65.5f - gyro_offset[0];
  gyro_dps[1] = static_cast<float>(gy_raw) / 65.5f - gyro_offset[1];
  gyro_dps[2] = static_cast<float>(gz_raw) / 65.5f - gyro_offset[2];

  float accel_roll = atan2f(ay, az);
  float accel_pitch = atan2f(-ax, sqrtf(ay * ay + az * az));
  const float dt = SAMPLE_PERIOD_MS / 1000.0f;
  const float alpha = 0.98f;
  roll_rad = alpha * (roll_rad + gyro_dps[0] * DEG_TO_RAD * dt)
           + (1.0f - alpha) * accel_roll;
  pitch_rad = alpha * (pitch_rad + gyro_dps[1] * DEG_TO_RAD * dt)
            + (1.0f - alpha) * accel_pitch;
  return true;
}

void calibrate_imu() {
  if (!mpu_ok) return;
  float sums[3] = {0.0f, 0.0f, 0.0f};
  constexpr int samples = 100;
  for (int i = 0; i < samples; ++i) {
    Wire.beginTransmission(mpu_addr);
    Wire.write(0x43);
    if (Wire.endTransmission(false) == 0 &&
        Wire.requestFrom(mpu_addr, static_cast<uint8_t>(6), true) == 6) {
      sums[0] += static_cast<float>(read_signed_word()) / 65.5f;
      sums[1] += static_cast<float>(read_signed_word()) / 65.5f;
      sums[2] += static_cast<float>(read_signed_word()) / 65.5f;
    }
    delay(10);
  }
  for (int axis = 0; axis < 3; ++axis) gyro_offset[axis] = sums[axis] / samples;
}

void init_imu() {
  Wire.begin(SDA_PIN, SCL_PIN, 400000);
  for (uint8_t address : {MPU_PRIMARY, MPU_SECONDARY}) {
    Wire.beginTransmission(address);
    if (Wire.endTransmission() == 0) {
      mpu_addr = address;
      mpu_ok = true;
      break;
    }
  }
  if (!mpu_ok) return;
  write_register(0x6B, 0x00);
  write_register(0x1B, 0x08);  // gyro +/- 500 dps
  write_register(0x1C, 0x08);  // accel +/- 4 g
  delay(20);
  calibrate_imu();
  read_mpu();
  Serial.printf("# imu=online,address=0x%02X,gyro_bias_dps=[%.3f,%.3f,%.3f]\n",
                mpu_addr, gyro_offset[0], gyro_offset[1], gyro_offset[2]);
}

void print_csv_header() {
  Serial.println(F("time_s,mode,roll_deg,pitch_deg,gyro_roll_dps,gyro_pitch_dps,"
                   "cmd_1,cmd_2,cmd_3,cmd_4,cmd_5,cmd_6,cmd_7,cmd_8,"
                   "cmd_9,cmd_10,cmd_11,cmd_12,cmd_13,cmd_14,cmd_15,cmd_16"));
}

const char *mode_name() {
  if (mode == STAND_HOLD) return "stand";
  if (mode == MANUAL_STEP) return "manual";
  return "limp";
}

void print_csv_row() {
  Serial.printf("%.3f,%s,%.3f,%.3f,%.3f,%.3f",
                millis() / 1000.0f, mode_name(),
                roll_rad * RAD_TO_DEG, pitch_rad * RAD_TO_DEG,
                gyro_dps[0], gyro_dps[1]);
  for (uint8_t id = 1; id <= 16; ++id) Serial.printf(",%u", command_deg[id]);
  Serial.println();
}

void print_snapshot() {
  Serial.printf("# imu roll=%.3f deg,pitch=%.3f deg,gyro=[%.3f,%.3f,%.3f] dps\n",
                roll_rad * RAD_TO_DEG, pitch_rad * RAD_TO_DEG,
                gyro_dps[0], gyro_dps[1], gyro_dps[2]);
}

void handle_line(String input) {
  input.trim();
  if (input.length() == 0) return;
  char command = input.charAt(0);
  if (command == 's' || command == 'S') {
    mode = STAND_HOLD;
    move_all(STAND, 1800);
    Serial.println(F("# mode=stand; commanded factory standing pose"));
  } else if (command == 'l' || command == 'L') {
    release_all();
  } else if (command == 'i' || command == 'I') {
    print_snapshot();
  } else if (command == 'q' || command == 'Q') {
    int id = 0;
    if (sscanf(input.c_str() + 1, "%d", &id) == 1 && id >= 1 && id <= 16) {
      query_and_relock(static_cast<uint8_t>(id));
    } else {
      Serial.println(F("# usage: q <servo_id 1..16> (limp or manual mode only)"));
    }
  } else if (command == 'a' || command == 'A') {
    start_auto_test();
  } else if (command == 'v' || command == 'V') {
    telemetry = true;
    print_csv_header();
  } else if (command == 'x' || command == 'X') {
    telemetry = false;
    Serial.println(F("# telemetry=off"));
  } else if (command == 'm' || command == 'M') {
    int id = 0;
    int degrees = 0;
    int duration = 0;
    if (sscanf(input.c_str() + 1, "%d %d %d", &id, &degrees, &duration) == 3 &&
        id >= 1 && id <= 16 && degrees >= 10 && degrees <= 230 &&
        duration >= 20 && duration <= 5000) {
      mode = MANUAL_STEP;
      send_move(static_cast<uint8_t>(id), static_cast<uint8_t>(degrees),
                static_cast<uint16_t>(duration));
      Serial.printf("# manual id=%d,target_deg=%d,duration_ms=%d\n",
                    id, degrees, duration);
    } else {
      Serial.println(F("# usage: m <servo_id 1..16> <degrees 10..230> <duration_ms 20..5000>"));
    }
  } else {
    Serial.println(F("# commands: s=stand,l=limp,i=IMU,q id=query,a=auto leg test,v=start CSV,x=stop CSV,m id deg ms"));
  }
}

void setup() {
  Serial.begin(115200);
  Serial2.begin(SERVO_BAUD, SERIAL_8N1, SERVO_RX_PIN, SERVO_TX_PIN);
  init_imu();
  if (!mpu_ok) Serial.println(F("# imu=offline; attitude fields are invalid"));
  Serial.println(F("# Alpha 1S characterization firmware; no CMD 0x02 during telemetry"));
  Serial.println(F("# keep robot tethered; CSV commands are targets, not measured angles"));
  last_sample_ms = millis();
}

void loop() {
  while (Serial.available()) {
    char character = static_cast<char>(Serial.read());
    if (character == '\n' || character == '\r') {
      handle_line(line);
      line = "";
    } else if (line.length() < 96) {
      line += character;
      Serial.write(character);
    }
  }

  uint32_t now = millis();
  if (now - last_sample_ms >= SAMPLE_PERIOD_MS) {
    last_sample_ms += SAMPLE_PERIOD_MS;
    if (mpu_ok) read_mpu();
  }
  if (telemetry && now - last_csv_ms >= SAMPLE_PERIOD_MS) {
    last_csv_ms = now;
    print_csv_row();
  }
  update_auto_test(now);
  delay(1);
}
