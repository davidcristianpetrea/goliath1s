# Alpha 1S standing control

This repository is the safe, versioned workspace for improving standing and
push recovery on the UBTech Alpha 1S. The existing controller remains in
`C:\Users\dvdga\.gemini\antigravity\scratch\alpha1s` and is **read-only** for
this project.

The first objective is reliable standing, not walking. Changes must be
validated against measured robot behavior and deterministic simulation tests
before a policy is flashed.

## Current first steps

```text
docs/current-controller-audit.md
docs/hardware-characterization.md
tools/check_policy_contract.py
tools/analyze_standing_log.py
```

Run the contract checker against the external files without modifying them:

```powershell
python tools\check_policy_contract.py `
  --checkpoint C:\Users\dvdga\.gemini\antigravity\scratch\alpha1s\checkpoints\balance_compliant\model_best.pt `
  --weights C:\Users\dvdga\.gemini\antigravity\scratch\alpha1s\firmware\alpha1s_standing_pio\src\policy_weights.h
```

The checker is deliberately offline. It validates checkpoint/header dimensions
and exported C array values; it does not validate semantic observation ordering
or action signs, flash hardware, or edit the external workspace.

Analyze a captured telemetry CSV after a standing run:

```powershell
python tools\analyze_standing_log.py standing.csv --mode balance
```

The copied RL controller with telemetry is built separately with PlatformIO.
It is based on the external standing controller, but the external project is
not modified:

```powershell
pio run -d firmware\alpha1s_balance_pio
pio run -d firmware\alpha1s_balance_pio -t upload
```

After flashing, use `s` for active balance, then `v` to emit 20 Hz CSV
telemetry and `x` to stop it. The telemetry includes IMU roll/pitch/rates and
the 16 commanded targets; it does not claim to be measured joint position.
Keep the robot tethered during the first run.

The characterization firmware remains separate:

```powershell
pio run -d firmware\alpha1s_characterization_pio
pio run -d firmware\alpha1s_characterization_pio -t upload
```

## Standing training package

Training code is separate from generated model artifacts:

```text
training\
  ppo_alpha1s_balance.py
  alpha1s_env.py
models\
  standing_balance\
    alpha1s.xml
    checkpoints\
    runs\
```

On the server, install the existing Python dependencies (`torch`, `gymnasium`,
`mujoco`, `numpy`, and `tensorboard`) and run a standing-only candidate job:

```bash
python3 training/ppo_alpha1s_balance.py \
  --num-envs 36 \
  --total-timesteps 100000000 \
  --output-dir models/standing_balance
```

Checkpoints are written to
`models/standing_balance/checkpoints/model_best.pt` and `model_latest.pt`.
TensorBoard data is written under `models/standing_balance/runs`. This is not
the walking command and a generated policy must pass contract validation and
tethered hardware testing before flashing.

## Trained checkpoint candidate

The completed run has been exported and contract-checked without replacing
the deployed policy. Build and test the isolated candidate project:

```powershell
pio run -d firmware\alpha1s_balance_candidate_pio
pio run -d firmware\alpha1s_balance_candidate_pio -t upload
```

Follow `docs\trained-policy-validation.md`. Keep
`firmware\alpha1s_balance_pio` as the rollback firmware until the candidate
passes the same three-push test as `balance5.csv`.

## Walking phase

Standing is frozen around `firmware\alpha1s_balance_pio`; do not flash the
failed gain or hard-push candidates. Walking is isolated in:

```text
training\alpha1s_walk_env.py
training\ppo_alpha1s_walk.py
models\walking\alpha1s.xml
```

The walking environment randomizes tile/carpet-like friction, contact
compliance, and small floor slopes. Run the documented 5M-step smoke job
before an overnight 200M-step run. See `docs\walking-roadmap.md`.