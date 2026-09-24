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