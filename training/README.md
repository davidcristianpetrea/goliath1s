# Standing training package

This directory contains the standing-only PPO entry point and simulation
environment. Walking training is intentionally not included.

The MuJoCo model and all generated checkpoints/TensorBoard data live under
`models\standing_balance`, keeping training code separate from model artifacts.

The copied environment is the existing 56-observation balance environment. It
is the starting point for the server run, but it does not yet model every
measured real-servo effect. Use the run to produce a candidate for evaluation,
not as permission to flash it directly.
