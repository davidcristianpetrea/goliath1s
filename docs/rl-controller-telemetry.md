# RL controller telemetry

`firmware\alpha1s_balance_pio` is a repository-local copy of the previously
external `alpha1s_standing_pio` controller. The copy is intentional: the
external workspace is not edited, while this repository can add measurement
instrumentation and future controller changes under version control.

## Safe first run

Keep the robot tethered and have a physical way to cut power. With the robot
upright and supported:

1. Flash `alpha1s_balance_pio`.
2. Open the monitor at 115200 baud.
3. Send `s` and wait for the `ACTIVE` message.
4. Send `v`.
5. Record 30-60 seconds without pushing.
6. Apply only light, repeatable pushes while keeping the tether.
7. Send `x`, then `l` if the robot becomes unstable.

Telemetry lines are CSV:

```text
time_s,mode,roll_deg,pitch_deg,gyro_roll_dps,gyro_pitch_dps,gyro_yaw_dps,cmd_1,...,cmd_16
```

`cmd_1` through `cmd_16` are the latest commanded target angles, not actual
servo feedback. The `p` joint-query command is blocked while torque is active
because UBT position queries briefly release the servo. Use the separate
characterization firmware for position queries.

The current repository copy uses 25% more lower-body action authority than the
original controller (`ACTION_SCALE` for the ten leg outputs). This is an
intentional A/B calibration change based on the first loaded standing capture;
the arm authority and policy weights are unchanged. Stop the test immediately
with `l` if the increased response causes oscillation or unsafe motion.

Do not start policy retraining from one capture. First compare unloaded and
loaded standing behavior, verify the sign and magnitude of the response, and
then decide whether actuator modeling or controller changes are justified.

## Instrumented action trace

The isolated project `firmware\alpha1s_balance_instrumented_pio` preserves the
calibrated policy and adds `raw_action_0..15`, `filtered_action_0..15`, and
`delta_deg_0..15` columns. These show whether small corrections originate in
the neural policy or in the output mapping.

Build and upload it only for diagnosis:

```powershell
pio run -d firmware\alpha1s_balance_instrumented_pio
pio run -d firmware\alpha1s_balance_instrumented_pio -t upload
```

Use the mousepad and a tether. Start `s`, wait 20 seconds, enter `v`, record
20 seconds of quiet standing, then apply one light and one moderate front push
10 seconds apart. Enter `x` and `l`, and save the output for analysis. This
project is not a replacement for the calibrated firmware.

## Bounded pitch-gain candidate

The isolated project `firmware\alpha1s_balance_pitchgain15_candidate_pio`
increases only the six pitch-joint action scales by 1.5x: IDs 8, 9, 10, 13,
14, and 15. Roll, arms, the ±18 degree output clamp, and the safety watchdog
are unchanged. This is a hardware A/B test, not a new trained policy.

Build and upload:

```powershell
pio run -d firmware\alpha1s_balance_pitchgain15_candidate_pio
pio run -d firmware\alpha1s_balance_pitchgain15_candidate_pio -t upload
```

Use the mousepad, tether, and reachable power cutoff. Start `s`, wait 20
seconds, enter `v`, then apply one light front push at about 30 seconds and
one moderate front push at about 40 seconds. Enter `x`, then `l`. Save the
capture as `balance_pitchgain15_mousepad.csv`. Stop immediately with `l` if a
foot lifts or tilt accelerates. Revert to `alpha1s_balance_pio` if the
baseline sways or the candidate becomes unsafe.
