# Alpha 1S standing characterization

Run these tests with the robot on a safety tether, clear of people and hard
edges. Keep the existing `alpha1s` firmware unchanged until the procedure is
reviewed. Do not use servo position queries while active hold is enabled:
under the documented protocol, `CMD 0x02` releases torque.

The standalone firmware is in
`firmware\alpha1s_characterization_pio`. Build and flash that project from
PlatformIO, then open its 115200-baud serial monitor. It is intentionally
separate from the production controller.

Commands:

```text
s                         command the factory standing pose and hold
l                         explicitly release torque and stop telemetry
i                         print one IMU snapshot
v                         start 20 Hz CSV telemetry
x                         stop CSV telemetry
m <id> <deg> <duration>   command one servo step, for example: m 8 62 1000
q <id>                    query one actual servo position in limp/manual mode
a                         run guarded automatic six-joint small-step test
```

The `l` command is the only command that sends `CMD 0x02`. Never type `l`
during a standing capture. The CSV `cmd_*` fields are target commands only;
they are not encoder measurements. In limp or manual mode, support the robot
and use `q <id>` to read one servo's actual reported position; the firmware
immediately re-locks that servo. Never query during stand hold. The firmware
echoes received characters;

## Automatic response test

With the robot fully supported and in limp/manual mode, type:

```text
a
```

The firmware tests only IDs 8, 9, 10, 13, 14, and 15. These are the six
leg-pitch joints used first for balance characterization. For each joint it
commands `standing - 3°`, `standing + 3°`, and `standing`, waits for the
motion, queries the actual position, and immediately re-locks that servo. It
never sweeps the full electrical range and never moves two joints at once, so
the test does not intentionally fold limbs into one another.

The output lines have this form:

```text
# auto_position id=8 target_deg=57 actual_deg=58 error_deg=1 relocked=1
```

Type `l` to abort. Keep the robot supported for the entire sequence. If any
query fails, the sequence stops and leaves the robot supported/limp. The
datasheet ranges in `RobotControl-master\info` are not used as automatic
motion limits because they do not describe whole-robot collision geometry.
if characters still appear only after Enter, disable any serial-monitor
`send_on_enter` input filter so the monitor sends keystrokes immediately.

## Required log format

Record one row at the controller's normal control rate in CSV. The analyzer
expects these columns:

```text
time_s,mode,roll_deg,pitch_deg,gyro_roll_dps,gyro_pitch_dps,
cmd_1,...,cmd_16
```

`mode` must be one of `limp`, `stand`, or `manual` for this firmware. (`balance`
and `push` are reserved for production-controller captures.) Commands are the
targets sent to the servos, in servo-ID order. Do not infer measured joint
angles from these columns; they are command telemetry only.

## Test sequence

### A. IMU static and axis check

1. Power the ESP32 and MPU-6050 with the robot limp.
2. Leave the torso still for 60 seconds and capture `roll_deg`, `pitch_deg`,
   and gyro columns.
3. Rotate the torso by hand about one physical axis at a time while limp.
4. Confirm the expected angle changes sign and magnitude in the terminal.
5. Repeat after returning to the exact upright pose.

Record the board mounting orientation, zero offsets, sign for each physical
axis, and gyro mean/RMS. Reject the policy deployment until the mapping is
known.

### B. Passive mechanical sway

1. Command `l` and place the robot in its normal standing geometry.
2. Release the robot without touching it for 30 seconds.
3. Record torso attitude if available; otherwise record a fixed camera
   measurement and note that it is not comparable to IMU metrics.

This separates structural/foot instability from controller-induced sway.

### C. Active calm standing

1. Command `s` and wait for the ramp to finish.
2. Capture 60 seconds without touching the robot.
3. Repeat three times after power cycling.

Use `tools/analyze_standing_log.py` to compute RMS attitude, peak attitude,
command rate, and command chatter. Compare active against passive logs.

### D. Repeatability and deadzone

With the robot safely supported, apply small command steps to one joint at a
time around its standing target. Use an external protractor, video tracker,
or another independent measurement to record the first visible motion and the
settled angle. Test positive and negative directions and repeat three times.

Record:

- smallest command step producing motion;
- total backlash between direction reversals;
- settled angle error;
- time to 90% of the step;
- left/right and loaded/unloaded differences.

Do not use the policy during this test.

### E. Controlled push recovery

1. Use the same stance and battery state for all trials.
2. Apply a repeatable push at torso height in roll and pitch directions.
3. Start with the smallest safe push and increase only after three successful
   trials.
4. Capture 10 seconds before and 15 seconds after each push.
5. Mark the push start and approximate duration in the log.

Stop immediately on foot lift, rapid tilt growth, bus faults, servo chatter,
or a watchdog trip. Never test maximum push resistance without a tether and a
second person at the power switch.

## Initial acceptance gates

These are engineering gates, not claims about what the current controller
achieves. Establish a baseline first, then improve it:

| Metric | Initial gate |
| --- | ---: |
| Calm standing RMS roll | <= 2.0 deg |
| Calm standing RMS pitch | <= 2.0 deg |
| Calm standing peak combined tilt | <= 6.0 deg |
| Calm command change rate | <= 4 deg/s per joint median |
| Recovery without fall | 3/3 at each tested push level |
| Recovery settling time | <= 3.0 s |
| Gyro stationary mean | <= 0.5 deg/s per axis |

Do not advance to walking based on one successful push. Require three
power-cycle repetitions and no safety-trip events at the accepted level.
