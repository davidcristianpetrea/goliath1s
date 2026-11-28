"""Interactive MuJoCo viewer for Goliath1S standing pushes and walking teleop."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
import numpy as np
import torch
import mujoco
import mujoco.viewer

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from sim.env_standing import GoliathStandingEnv
from sim.env_walking import GoliathWalkingEnv
from sim.env_v5 import GoliathV5Env
from training.ppo_asymmetric import AsymmetricActorCritic
from training.ppo_v5 import V5ActorCritic


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["stand_v5", "walk_v5", "standing", "walking"], required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--vx", type=float, default=0.10)
    ap.add_argument("--vy", type=float, default=0.0)
    ap.add_argument("--wz", type=float, default=0.0)
    args = ap.parse_args()

    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if args.task in ("stand_v5", "walk_v5"):
        env = GoliathV5Env(push_training=(args.task == "stand_v5"), domain_randomization=False, max_episode_steps=2000, mode=args.task)
        if args.task == "walk_v5":
            env.set_command(args.vx, args.vy, args.wz)
        policy = V5ActorCritic()
    elif args.task == "standing":
        env = GoliathStandingEnv(push_training=True, domain_randomization=False, max_episode_steps=2000)
        policy = AsymmetricActorCritic(env.ACTOR_OBS_DIM, env.TOTAL_OBS_DIM, 16)
    else:
        env = GoliathWalkingEnv(push_training=False, domain_randomization=False, max_episode_steps=2000)
        env.set_command(args.vx, args.vy, args.wz)
        policy = AsymmetricActorCritic(env.ACTOR_OBS_DIM, env.TOTAL_OBS_DIM, 16)

    policy.load_state_dict(state, strict=True)
    policy.eval()

    obs, _ = env.reset(seed=42)
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        while viewer.is_running():
            t0 = time.time()
            with torch.no_grad():
                act = policy.act_deterministic(torch.from_numpy(obs).unsqueeze(0))[0].numpy()
            obs, _, term, trunc, _ = env.step(act)
            viewer.sync()
            if term or trunc:
                obs, _ = env.reset()
                if args.task == "walking":
                    env.set_command(args.vx, args.vy, args.wz)
            dt_rem = env.dt - (time.time() - t0)
            if dt_rem > 0:
                time.sleep(dt_rem)
    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
