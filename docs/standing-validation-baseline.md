# Standing validation baseline

`balance5.csv` is the first repeatable loaded push-recovery capture after the
repository-local controller increased lower-body action authority by 25%.
Telemetry was recorded at about 20 Hz. The robot was left undisturbed before
three separate pushes:

| Interval | Direction | Peak combined tilt |
| --- | --- | ---: |
| ~20 s | front | 5.08 deg |
| ~30 s | left | 3.97 deg |
| ~40 s | right | 5.42 deg |

Across the complete capture, roll RMS was 1.28 deg, pitch RMS was 2.21 deg,
and the robot did not fall or enter a sustained oscillation. It returned near
its pre-push attitude after each push. This is the acceptance baseline for
future controller or policy changes.

## Training contract

Any standing-only training run must preserve the deployed controller contract:

- 20 Hz policy updates.
- 70 ms servo command interpolation.
- 50/50 action smoothing.
- Whole-degree command quantization.
- The measured upright pitch reference (approximately -1.7 deg in this
  capture), rather than assuming simulation zero is physically upright.
- Load-dependent position error of approximately 1-3 deg, with right-leg
  asymmetry represented in the actuator model.
- Front, left, and right disturbances.

Walking remains out of scope. A candidate policy must pass the same tethered
three-push test and the policy/header contract check before it replaces the
current firmware weights.
