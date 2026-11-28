# Goliath1S — Pure-RL Humanoid Locomotion & Balance for UBTech Alpha 1S

[![MuJoCo](https://img.shields.io/badge/MuJoCo-4.0.1-blue.svg)](https://mujoco.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-PPO%20%2B%20RSL--RL%20Symmetry-ee4c2c.svg)](https://pytorch.org/)
[![ESP32](https://img.shields.io/badge/ESP32--WROOM--32-%3C1ms%20DRAM%20Inference-00979D.svg)](https://www.espressif.com/)
[![PlatformIO](https://img.shields.io/badge/PlatformIO-Build%20Passing-orange.svg)](https://platformio.org/)
[![DOF](https://img.shields.io/badge/16--DOF-UBTech%20Alpha%201S-lightgrey.svg)](#hardware-architecture)

**Goliath1S** is a real-hardware-first, single-source-of-truth **MuJoCo 4.0.1** sim-to-real reinforcement learning stack and **ESP32-WROOM-32** controller for the **16-DOF UBTech Alpha 1S** humanoid (`1.650 kg` ESP32-only configuration, `16× UBT-12HC` half-duplex serial servos, `MPU-6050` 6-axis IMU).

Both **standing push recovery** and **omnidirectional walking** run as **100% Pure-RL** compact MLPs (`69 → 128 → 64 → 16`, `18,256` parameters) directly from internal ESP32 DRAM in **`< 1.0 ms`** at **`20.0 Hz`** (`50.00 ms` exact period) — with zero hardcoded gait sine-waves or standing priors on the robot.

---

## Demo Showcase (MuJoCo 4.0.1 — Real-Alpha-1S Calibrated Physics)

### Policy A: Pure-RL Compliant Standing & Push Recovery (`stand_v5`)

| Dynamic Tiltboard (`±8°`) | Slow Hand-Tip (`1.8 N`, `1.0 s`) | Forward Shove (`5.0 N`) |
| :---: | :---: | :---: |
| ![Tiltboard](eval_results/v5_stand_tiltboard.gif) | ![Handtip](eval_results/v5_stand_handtip.gif) | ![Forward Push](eval_results/v5_stand_push_fwd.gif) |

### Policy B: Pure-RL Reactive Omnidirectional Walking (`walk_v5`)

| Forward Walk | Backward Walk | Lateral Strafe |
| :---: | :---: | :---: |
| ![Walk Forward](eval_results/v5_walk_fwd.gif) | ![Walk Backward](eval_results/v5_walk_bwd.gif) | ![Walk Lateral](eval_results/v5_walk_lat.gif) |

| In-Place Yaw Turn | Mid-Walk `4.0 N` Push Recovery |
| :---: | :---: |
| ![Walk Turn](eval_results/v5_walk_turn.gif) | ![Walk Push](eval_results/v5_walk_push.gif) |

---

## V5.2 Real-Hardware Engineering Highlights

1. **Collision-Free `40 ms` UBT-12HC Half-Duplex Bus Driver (`firmware/goliath1s_esp32/src/main.cpp`)**
   - UBT-12HC servos return a 1-byte `(0xAA + id)` ACK `~250–450 µs` after every `0x01` move command on the shared single-wire bus.
   - Commands use **`40 ms` interpolation (`dur_units = 2`)** inside the `50 ms` (`20.0 Hz`) control tick so each move completes `10 ms` before the next packet arrives — verified on hardware at **`ack = 16/16`** (`~24.5 ms` full-body TX) even while all 16 servos are actively moving.
   - Drains the 10-byte TX echo and polls hardware UART FIFO completion (`uart_wait_tx_idle_polling`) with zero FreeRTOS tick stalls.

2. **`< 1 ms` Internal-DRAM Pure-RL Inference (`policy_nn.h`) & `100 kHz` EMI-Hardened I2C**
   - Compact `69 → 128 → 64 → 16` (`18,256` weights, `~71.3 KB`) MLP copied into internal ESP32 DRAM on mode engage (`loadPolicyToDRAM`), eliminating SPI Flash cache thrashing.
   - Measured on hardware: **`inf_ms = 0.93–0.95 ms`**, **`dt_ms = 50.00 ms`**.
   - MPU-6050 runs at `100 kHz` I2C (`100 Hz` complementary filter) with automatic bus-recovery on transient EMI glitches, plus slew-rate-ramped walking commands and live `','`/`'.'` (`±1°`) ankle-pitch COM trim.

3. **True Zero-Torque Mechanical Freeplay Sim & Zero-Lag Compliance Filter (`sim/actuator_model.py`, `sim/env_v5.py`)**
   - Models real Alpha 1S gear train slop (`±0.3°–2.0°` true zero-torque freeplay deadband per leg joint, underdamped `kv` down to `0.35×`, `16–44 ms` bus latency, `±2.5°` horn bias, `±22%` mass DR, `±1.5 cm` COM offset, `±3.5°` slopes, plastic/tile/carpet friction `0.22–1.35`, and tilting floor `geom_sameframe=0`).
   - Identical **V5.2 zero-deadzone low-lag filter** (`action_lpf = 0.15`, `imu_dz = 0.0°`, `gyro_lpf = 0.20`) runs in both MuJoCo and ESP32 C++ (`config/robot_spec.json` → `robot_contract.h`), eliminating phase-lag oscillation (`0.00°` tilt std across `-1.5 cm` to `+1.0 cm` COM offsets under `2.0°` freeplay at `kv=0.15×`) while preserving immediate compliance from `1°` tilt upward.

4. **Single-Source-of-Truth Sim-to-Real Contract (`tools/verify_sim2real_contract.py`)**
   - Verifies exact FLU IMU polarity, all 16 joint signs/limits, bilateral mirror involution (`< 1e-6`), `robot_contract.h` macro parity, and C-vs-PyTorch MLP float parity (`< 1e-5`).

---

## Verified V5.1 Benchmarks

| Metric | `stand_v5` (Policy A) | `walk_v5` (Policy B) |
| :--- | :--- | :--- |
| **Deterministic Suite** | **15 / 16 PASS** (`calm`, both `±8°` tiltboards, all 4 hand-tips, `4.5–5 N` F/B shoves, `6 N` lat, `8 N` slap, velocity kick) | **12 / 12 PASS** (`standstill`, `fwd +0.053`, `fwd_fast +0.074`, `plastic`, `tile`, `carpet`, `±2°` slopes, `bwd -0.010`, `lat +0.044`, `turn +0.184 rad/s`, `4 N` mid-walk push) |
| **100-Ep Real-Alpha-1S DR (No Push)** | **100 / 100 (100.0%)** (`mean_pk = 5.5°`) | **98 / 100 (98.0%)** (`mean_pk = 10.3°`) |
| **100-Ep Real-Alpha-1S DR (Pushes)** | **52 / 100 (52.0%)** (`mean_pk = 28.9°`) | **69 / 100 (69.0%)** (`mean_pk = 23.3°`) |
| **Severe `2.0°` Freeplay + `kv=0.15×` Calm Sway** | **OK** (`pk = 3.95°`, `std = 0.023°`, `Δact = 0.001°/tick`) | **OK** (`pk = 4.24°`, `std = 0.003°`, `Δact = 0.000°/tick`, all 4 walk cmds `OK`) |
| **Closed-Loop `10°` IMU Reactivity** | `11.9–14.4°` slow / `29.4–29.9°` fast | `6.2–13.0°` slow / `16.4–28.0°` fast |
| **C-vs-PyTorch Parity (`max_abs_diff`)** | **`2.09e-07`** | **`3.28e-07`** |
| **ESP32 Memory (PlatformIO Build)** | **RAM:** `95,852 / 532,480 B (18.0%)` | **Flash:** `450,205 / 3,145,728 B (14.3%)` |

---

## Hardware Architecture & Wiring

| Subsystem | Interface / Pins | Notes |
| :--- | :--- | :--- |
| **MCU** | AZ-Delivery ESP32-WROOM-32 | `240 MHz`, `huge_app.csv`, `-O3 -ffast-math` |
| **Servos (16× UBT-12HC)** | `Serial2` (`RX=16`, `TX=17`, `115200 8N1`) | Single-wire half-duplex bus, IDs `1–6` (arms), `7–16` (legs) |
| **IMU (MPU-6050)** | `I2C` (`SDA=21`, `SCL=22`, `400 kHz`) | `44 Hz` DLPF, `200 Hz` complementary filter (`α = 0.98`) |
| **FLU Frame Convention** | `+X` forward, `+Y` left, `+Z` up | Right-down → `+roll`, Chest-forward → `+pitch` |

---

## Project Structure

```text
Goliath1S/
├── checkpoints/
│   ├── stand_v5/model_best.pt          # Trained V5.1 standing policy (69->128->64->16)
│   └── walk_v5/model_best.pt           # Trained V5.1 walking policy (69->128->64->16)
├── config/robot_spec.json              # Single-source-of-truth joint signs, limits, filter & bus params
├── eval_results/                       # V5.1 evaluation JSONs, GIFs, and contact strips
├── firmware/goliath1s_esp32/           # PlatformIO ESP32-WROOM-32 firmware + exported headers
├── models/                             # MuJoCo XMLs (alpha1s_v5.xml) & 98 STL meshes
├── sim/                                # MuJoCo environments, actuator/freeplay model, symmetry ops
├── tools/
│   ├── live_viewer.py                  # Interactive MuJoCo viewer
│   └── verify_sim2real_contract.py     # End-to-end sim, symmetry, and C-header parity verifier
└── training/                           # Asymmetric PPO trainer (ppo_v5.py), evaluator, C++ exporter
```

---

## Quickstart

### 1. Python Setup & Verification
```powershell
pip install -r requirements.txt

# Export C++ headers from checkpoints & verify < 1e-5 C-vs-PyTorch parity
python training\export_esp32.py
python tools\verify_sim2real_contract.py --check-headers --no-render

# Run interactive MuJoCo viewer
python tools\live_viewer.py --task stand_v5 --checkpoint checkpoints\stand_v5\model_best.pt
python tools\live_viewer.py --task walk_v5  --checkpoint checkpoints\walk_v5\model_best.pt --vx 0.10

# Run full evaluation suites
python training\evaluate_v5.py --task stand_v5 --checkpoint checkpoints\stand_v5\model_best.pt --gif --stress 100
python training\evaluate_v5.py --task walk_v5  --checkpoint checkpoints\walk_v5\model_best.pt  --gif --stress 100
```

### 2. Build, Flash & Test on Real Hardware
```powershell
pio run -d firmware\goliath1s_esp32 -t upload
pio device monitor -d firmware\goliath1s_esp32 -b 115200
```

**Serial Console Sequence (`115200` baud):**
1. Boot unlocks all 16 servos (`'l'`) and auto-tares the MPU-6050.
2. Press `'i'` and tilt the robot manually to confirm FLU polarity (`right-down → +roll`, `chest-fwd → +pitch`). Place flat and press `'z'` to zero/tare.
3. Press `'m'` to run the 4-second **20 Hz bus-sweep self-test** (confirm `dt ~ 50 ms`, `tx ~ 24.5 ms`, and **`ack = 16/16`** on every tick).
4. Press `'s'` for **Active Pure-RL Standing + Push Recovery** (press `'v'` to stream live `dt_ms, inf_ms, tx_ms, ack/16, mode, roll, pitch, max_delta`).
5. Press `'g'` for **Active Pure-RL Walking** at standstill, then `'w'` / `'b'` / `'a'` / `'d'` / `'q'` / `'e'` to walk/strafe/turn, `'x'` to stop, or `'l'` for instant emergency limp.
