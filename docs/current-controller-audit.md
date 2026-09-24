# Current standing controller audit

Audit source: `C:\Users\dvdga\.gemini\antigravity\scratch\alpha1s`

The source tree was inspected read-only. No files in that tree were changed.
The `goliath1s` repository initially contained only its README.

## Findings that can directly explain sway

### 1. The real controller does not observe real joint state

The simulator observation contains joint position error and joint velocity.
In `src/main.cpp`, those 32 values are replaced with:

```text
joint position error = previous commanded action * action scale
joint velocity       = 0
```

This is a contract break, not just sensor noise. If a servo stops short,
backlashes, moves late, or is pushed by the operator, the neural network
continues believing its command was achieved. The policy cannot compensate
for the exact error that is likely causing the sway.

The safe near-term response is not to guess an encoder protocol. First measure
whether the servo reply is usable without disturbing active hold, or add a
state estimator whose uncertainty is explicit. Querying the servos during
active hold is unsafe under the current protocol because `CMD 0x02` releases
torque.

The reference `RobotControl-master` source confirms that the UBT protocol has a
position reply (`getPos`) and that its safe wrapper queries then immediately
relocks with a move command. The characterization firmware now exposes this as
`q <id>`, but only in limp/manual mode with the robot supported.

### 2. The actuator model is not the physical actuator

The simulator uses a 20 Hz controller and a nominal 5.29 rad/s rate limit.
The firmware sends a new target to every servo every 50 ms, with a 70 ms
internal interpolation duration. That creates overlapping command trajectories
and an unmeasured transport/actuation delay. The model has no measured
backlash, dead zone, target quantization, asymmetric left/right response,
load-dependent speed, or battery-voltage effect.

A low-pass filter in the firmware (`0.50 * old + 0.50 * policy`) adds another
dynamic that is not present in the simulator (`ACTION_FILTER_ALPHA = 0.0`).
This can produce phase lag: the policy reacts to an old body angle while the
servos are still executing an old target.

### 3. IMU conventions are assumed, not demonstrated

The simulator derives torso attitude from a MuJoCo body quaternion relative to
an upright reference. The firmware derives roll and pitch from raw MPU-6050
axes and applies a complementary filter. There is no recorded calibration
mapping proving that the board axes, signs, upright offsets, and gyro axes
match the simulator. The real filter also starts with zero attitude instead of
an accelerometer-derived initial attitude.

Before policy tuning, record stationary readings in the actual mounted
orientation and perform controlled roll/pitch rotations. A sign or axis swap
will make a stabilizing action become destabilizing.

### 4. The nominal pose is not yet a proven policy reference

The firmware's factory angles and the simulator's `NOMINAL_QPOS` are separately
defined. They may represent the same posture, but no executable conversion
test currently proves that all 16 joints, including mirrored left-leg and arm
signs, map exactly. The action ordering is also manually duplicated between
Python and C.

The exported header has the expected 56-input/16-output architecture, but
architecture agreement alone does not establish semantic agreement.

The `RobotControl-master\info` materials list broad per-servo travel ranges,
including ranges beyond the current 10-230 degree software guard. Those are
not safe whole-robot limits: they do not encode collisions between arms,
thighs, shins, feet, wiring, or the floor. The characterization workflow must
use conservative joint-local steps first.

## Training decisions that should be revisited

The balance environment is a useful first approximation, but it rewards a
simulator that has idealized actuators and perfect joint state. Domain
randomization currently varies torso mass and floor friction; it does not
cover
servo delay/rate, backlash, dead zone, quantization, observation latency,
IMU bias/noise, or joint asymmetry. Those parameters should come from
measurements rather than arbitrary widening.

The reward also includes a foot-contact/flatness term that has no corresponding
hardware foot sensor. That is acceptable as a simulation shaping signal only
if it is validated as a useful proxy; it must not be treated as evidence that
the physical feet are flat.

The `model_best.pt` checkpoint should therefore be treated as an uncalibrated
candidate, not as a reliable real-robot controller. The overnight training
run is not evidence that another longer run will fix these mismatches.

## Positive decisions to keep

- Keeping the diagnostic scanner separate from production firmware is correct.
- Avoiding the voltage divider on the open-collector bus is correct.
- Avoiding active `CMD 0x02` queries during torque hold is a necessary safety
  rule.
- Using deterministic C inference and checking array-name collisions in the
  generated header is appropriate for this ESP32 target.
- A hard tilt watchdog and an explicit limp command are necessary, but they
  should be tested with a controlled fixture before relying on them.

## Required order of work

1. Freeze and hash the current external files.
2. Verify Python-to-C inference and all 16 action semantics offline.
3. Measure IMU axes/bias, command latency, servo repeatability, dead zone,
   backlash, and passive sway with low-rate command-triggered telemetry.
4. Close the observation and actuator contracts in a separate firmware
   revision.
5. Re-test the existing checkpoint against the measured model.
6. Retrain only if the corrected contract and measured model still require it.
7. Gate walking on quantitative standing and push-recovery thresholds.

No walking deployment should proceed while the controller is operating with
zero measured joint velocity and assumed command achievement.
