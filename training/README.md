# Standing training package

This directory contains the standing-only PPO entry point and simulation
environment. Walking training is intentionally not included.

The MuJoCo model and all generated checkpoints/TensorBoard data live under
`models\standing_balance`, keeping training code separate from model artifacts.

The environment uses randomized floor friction from 0.18 to 0.45 to represent
the low-grip plastic feet. It also penalizes root translation so a policy
cannot obtain push-recovery reward by sliding away. The measured target is
approximately 1-3 cm drift for concentrated front pushes and 0.5-1 cm for
side pushes. Use the run to produce a candidate for evaluation, not as
permission to flash it directly.

## Walking package

Walking is isolated from standing in `alpha1s_walk_env.py` and
`ppo_alpha1s_walk.py`. The walking environment uses a phase-conditioned
reference gait with residual RL, command-conditioned forward/lateral/yaw
motion, push disturbances, foot-clearance and slip penalties, and randomized
tile/carpet/slight-slope terrain contact.

The model and generated artifacts live under `models\walking`:

```text
models\
  walking\
    alpha1s.xml
    checkpoints\
    runs\
```

Run a short smoke training job first:

```bash
python3 training/ppo_alpha1s_walk.py \
  --num-envs 36 \
  --total-timesteps 5000000
```

Only after the smoke run is stable should the server run be expanded to
`200000000` steps. Walking policies must first be evaluated in simulation
across every terrain label and then tested on the physical robot with a
tether; they must not replace `firmware\alpha1s_balance_pio` until a standing
fallback and a stop command are implemented.
