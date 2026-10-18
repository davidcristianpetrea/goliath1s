# Walking, navigation, and manipulation roadmap

Standing is now frozen around the calibrated rollback controller:
`firmware\alpha1s_balance_pio`. The failed hard-push and gain candidates remain
historical evaluation artifacts and are not deployment targets.

## Phase 1: simulation walking

The repository now contains a separate walking package:

- `training\alpha1s_walk_env.py`
- `training\ppo_alpha1s_walk.py`
- `models\walking\alpha1s.xml`

The environment is command-conditioned and uses a phase-conditioned reference
gait with residual policy control. Domain randomization covers low-friction
tile, higher-friction carpet-like contact, compliant contact, and small floor
slopes. It also measures clearance and stance-foot slip.

Run the 5M-step smoke job before committing to an overnight run:

```bash
python3 training/ppo_alpha1s_walk.py --num-envs 36 --total-timesteps 5000000
```

If the smoke job completes without NaNs, falls caused by reset defects, or
missing terrain info, run 200M steps into `models/walking`. A checkpoint is
not hardware-ready merely because training completes.

## Phase 2: physical walking

Walking hardware work requires a separate walking firmware and a physical
stop/fallback state. The standing firmware remains the rollback image. Start
with a tether, a flat high-grip surface, low commanded speed, and straight
walking only. Add lateral motion, turns, carpet, and mild floor variation one
at a time.

## Phase 3: navigation

Navigation is feasible after repeatable walking. It needs localization,
obstacle sensing, a velocity-command interface, and a planner. A live AI model
should generate goals or task commands, not directly command servo packets.

## Phase 4: manipulation and recovery

Object tasks such as “take the red ball and put it there” are possible, but
they require substantially more hardware than the current 16-DOF walking
controller: vision, object localization, a reachable gripper or hand,
grasp-force feedback, and a place/release controller. Self-righting is a
separate behavior and should be developed after walking is reliable.
