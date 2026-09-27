# Trained policy validation

The completed standing run produced:

```text
models/standing_balance/checkpoints/model_best.pt
models/standing_balance/checkpoints/model_latest.pt
```

The best checkpoint was verified as a `56 -> 256 -> 256 -> 16` actor. Its
weights were exported to
`firmware/alpha1s_balance_pio/src/policy_weights_candidate.h` and checked
against the checkpoint. The existing `policy_weights.h` was not overwritten.

An isolated candidate firmware project is also provided at
`firmware/alpha1s_balance_candidate_pio`. It contains the trained header and
does not change the currently validated firmware project.

Build the candidate before flashing:

```powershell
pio run -d firmware\alpha1s_balance_candidate_pio
pio run -d firmware\alpha1s_balance_candidate_pio -t upload
```

Flash only with the robot tethered and a power cutoff ready. Start with `s`,
wait for active balance, then use `v` and capture a short no-push interval
followed by the same front/left/right push sequence used for `balance5.csv`.
Use `l` immediately if the robot becomes unsafe.

Do not replace the validated firmware project or its header until the
candidate passes the same standing and push-recovery metrics:

- no-push baseline peak tilt near the existing approximately 2.4 degree
  result;
- each directional push remains below approximately 10 degrees peak tilt;
- no fall or sustained oscillation.

## Candidate result

`balance6.csv` passed the safety gate with the trained checkpoint:

| Interval | Peak combined tilt |
| --- | ---: |
| Baseline before pushes | 3.25 deg |
| Front push, ~30 s | 8.03 deg |
| Left push, ~40 s | 6.40 deg |
| Right push, ~50 s | 6.18 deg |

The robot remained upright and did not show sustained oscillation. The
previous calibrated firmware remains the preferred rollback/reference because
its `balance5.csv` capture had a lower baseline peak (2.42 deg) and lower
worst push peak (5.42 deg). The trained policy is therefore a safe candidate,
but not yet a demonstrated improvement over the deployed baseline.

The low-grip candidate was subsequently tested as `balance7.csv`. Its overall
combined peak was 11.51 deg; using the same approximate test timing, the
front-push interval reached 11.51 deg and the later side interval reached
7.53 deg. It remains an evaluation-only candidate and must not replace the
calibrated firmware.

## Low-grip candidate

The low-grip/root-drift training revision uses the imported checkpoint at
`models/standing_balance/checkpoints/model_best.pt` and an isolated firmware
project at `firmware/alpha1s_balance_lowgrip_candidate_pio`. Its header was
exported and verified against the checkpoint without changing either the
calibrated firmware or the earlier candidate.

Build and flash this candidate only after installing PlatformIO on the
controller computer:

```powershell
pio run -d firmware\alpha1s_balance_lowgrip_candidate_pio
pio run -d firmware\alpha1s_balance_lowgrip_candidate_pio -t upload
```

Use the same tethered baseline and three-direction push test as `balance5.csv`.
Keep the calibrated firmware available as the immediate rollback. Do not
promote this candidate based on simulation alone; it must beat the calibrated
baseline on drift, peak tilt, and recovery without a fall or sustained
oscillation.

## Hard-push candidate

The hard-push training run is stored under
`models/standing_balance_hardpush/checkpoints/model_best.pt`. Its actor was
verified as `56 -> 256 -> 256 -> 16` and exported to the isolated project
`firmware/alpha1s_balance_hardpush_candidate_pio`.

Build and upload from the controller computer:

```powershell
pio run -d firmware\alpha1s_balance_hardpush_candidate_pio
pio run -d firmware\alpha1s_balance_hardpush_candidate_pio -t upload
```

This remains an evaluation candidate. Use a tether and cutoff, start with
`s`, capture telemetry with `v`, and stop with `l` if recovery is unsafe.
Repeat the balance5 sequence, including baseline and front/left/right pushes.

The hard-push candidate watchdog allows a short recovery excursion up to 45
degrees, trips after 300 ms above that level, and trips immediately at 60
degrees. This reduces nuisance trips without removing the extreme-tilt cutoff;
test it only with a physical safety tether and a reachable power cutoff.

## Pitch-assist candidate

The supported pitch test `balance_supported_pitch.csv` confirmed that the
calibrated policy commands opposite corrective pitch patterns for forward and
backward tilt, but the pitch targets moved only about 2-3 degrees. An isolated
candidate at `firmware/alpha1s_balance_pitchassist_candidate_pio` increases
only hip/knee/ankle pitch authority by approximately 30%; roll, arms, watchdog,
policy weights, and the calibrated project are unchanged.

Build and upload:

```powershell
pio run -d firmware\alpha1s_balance_pitchassist_candidate_pio
pio run -d firmware\alpha1s_balance_pitchassist_candidate_pio -t upload
```

Use a tether. First run 20 seconds of quiet standing, then one supported
forward lean and one supported backward lean. If both directions remain
stable, repeat exactly two front pushes (light, then moderate, 10 seconds
apart). Save telemetry as `balance_pitchassist.csv`. Stop with `l` or the
power cutoff if the feet lift or tilt accelerates.
