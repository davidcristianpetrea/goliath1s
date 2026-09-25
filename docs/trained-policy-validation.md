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
