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
