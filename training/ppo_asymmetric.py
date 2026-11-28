"""CleanRL-style Asymmetric Actor-Critic PPO trainer (with exact bilateral symmetry for Unified V2)."""

from __future__ import annotations

import argparse
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions.normal import Normal
from torch.utils.tensorboard import SummaryWriter

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from sim.env_standing import GoliathStandingEnv
from sim.env_walking import GoliathWalkingEnv
from sim.env_unified import GoliathUnifiedEnv
from sim.symmetry import mirror_actor_obs_torch, mirror_full_obs_torch, mirror_action_torch


def layer_init(layer: nn.Linear, std: float = np.sqrt(2.0), bias_const: float = 0.0) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class AsymmetricActorCritic(nn.Module):
    """Actor sees ONLY ESP32-realizable obs[:, :actor_dim]; Critic sees full privileged obs."""

    def __init__(
        self,
        actor_dim: int,
        full_dim: int,
        act_dim: int,
        hidden_dim: int = 256,
        equivariant: bool = False,
        init_logstd: float = -1.1,
        logstd_min: float = -2.2,
        logstd_max: float = -0.5,
    ):
        super().__init__()
        self.actor_dim = actor_dim
        self.full_dim = full_dim
        self.act_dim = act_dim
        self.equivariant = bool(equivariant)
        self.logstd_min = float(logstd_min)
        self.logstd_max = float(logstd_max)

        self.actor_mean = nn.Sequential(
            layer_init(nn.Linear(actor_dim, hidden_dim)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_dim, act_dim), std=0.01),
            nn.Tanh(),
        )
        self.actor_logstd = nn.Parameter(torch.full((1, act_dim), float(init_logstd)))

        self.critic = nn.Sequential(
            layer_init(nn.Linear(full_dim, 256)),
            nn.ELU(),
            layer_init(nn.Linear(256, 256)),
            nn.ELU(),
            layer_init(nn.Linear(256, 128)),
            nn.ELU(),
            layer_init(nn.Linear(128, 1), std=1.0),
        )

    def act_deterministic(self, obs: torch.Tensor) -> torch.Tensor:
        x = obs[..., :self.actor_dim]
        y = self.actor_mean(x)
        if self.equivariant:
            y_m = mirror_action_torch(self.actor_mean(mirror_actor_obs_torch(x)))
            return 0.5 * (y + y_m)
        return y

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        v = self.critic(obs)
        if self.equivariant:
            v_m = self.critic(mirror_full_obs_torch(obs))
            return 0.5 * (v + v_m)
        return v

    def get_action_and_value(self, obs: torch.Tensor, action: torch.Tensor | None = None):
        mean = self.act_deterministic(obs)
        ls = 0.5 * (self.actor_logstd + mirror_action_torch(self.actor_logstd)) if self.equivariant else self.actor_logstd
        logstd = torch.clamp(ls, self.logstd_min, self.logstd_max).expand_as(mean)
        std = torch.exp(logstd)
        dist = Normal(mean, std)
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action).sum(1), dist.entropy().sum(1), self.get_value(obs)


def make_env(task: str, seed: int, idx: int, push_training: bool, domain_rand: bool, curriculum_stage: int = 2):
    def thunk():
        if task == "standing":
            env = GoliathStandingEnv(push_training=push_training, domain_randomization=domain_rand)
        elif task == "walking":
            env = GoliathWalkingEnv(push_training=push_training, domain_randomization=domain_rand, curriculum_stage=curriculum_stage)
        elif task == "stand_v4":
            env = GoliathUnifiedEnv(push_training=push_training, domain_randomization=domain_rand, curriculum_stage=curriculum_stage, mode="stand_only")
        elif task == "walk_v4":
            env = GoliathUnifiedEnv(push_training=push_training, domain_randomization=domain_rand, curriculum_stage=curriculum_stage, mode="walk_only")
        else:
            env = GoliathUnifiedEnv(push_training=push_training, domain_randomization=domain_rand, curriculum_stage=curriculum_stage)
        env = gym.wrappers.RecordEpisodeStatistics(env)
        env.action_space.seed(seed + idx)
        return env
    return thunk


def fast_deterministic_eval(task: str, agent: AsymmetricActorCritic, device: torch.device) -> tuple[float, dict]:
    """Deterministic multi-scenario checkpoint scorer."""
    agent.eval()
    if task == "standing":
        env = GoliathStandingEnv(push_training=False, domain_randomization=False, max_episode_steps=200)
        scenarios = [
            ("calm", 0.85, None),
            ("front_6N", 0.85, (0.0, 6.0, 3, 0.02)),
            ("back_6N", 0.85, (0.0, -6.0, 3, 0.02)),
            ("left_8N", 0.85, (8.0, 0.0, 3, 0.02)),
            ("right_8N", 0.85, (-8.0, 0.0, 3, 0.02)),
            ("front_5N_plastic", 0.28, (0.0, 5.0, 3, 0.02)),
        ]
        scores, survives, peaks, deltas = [], 0, [], []
        for name, mu, push in scenarios:
            obs, _ = env.reset(seed=100, options={"friction": mu})
            ep_peak = 0.0
            fell = False
            for t in range(180):
                if push is not None and t == 30:
                    env.apply_push(push[0], push[1], duration_steps=push[2], z_offset=push[3])
                with torch.no_grad():
                    act = agent.act_deterministic(torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0))[0].cpu().numpy()
                obs, _, term, trunc, info = env.step(act)
                ep_peak = max(ep_peak, info["tilt_deg"])
                if push is not None and 30 <= t <= 55:
                    deltas.append(info["max_joint_delta_deg"])
                if term:
                    fell = True
                    break
                if trunc:
                    break
            survives += int(not fell)
            peaks.append(ep_peak)
            pen = (2.0 * ep_peak) if name == "calm" else ep_peak
            scores.append((100.0 if not fell else -100.0) - pen)
        env.close()
        agent.train()
        return float(np.mean(scores)), {
            "survives": survives,
            "total": len(scenarios),
            "mean_peak_deg": float(np.mean(peaks)),
            "push_delta_deg": float(np.mean(deltas)) if deltas else 0.0,
        }

    elif task == "walking":
        env = GoliathWalkingEnv(push_training=False, domain_randomization=False, max_episode_steps=260, curriculum_stage=2)
        scenarios = [
            ("stand", (0.0, 0.0, 0.0)),
            ("fwd", (0.10, 0.0, 0.0)),
            ("bwd", (-0.07, 0.0, 0.0)),
            ("turn_l", (0.04, 0.0, 0.35)),
            ("lat_l", (0.0, 0.05, 0.0)),
        ]
        scores, survives = [], 0
        metrics = {"fwd": 0.0, "bwd": 0.0, "lat": 0.0, "turn": 0.0}
        all_clrs = []
        for name, cmd in scenarios:
            obs, _ = env.reset(seed=100, options={"terrain": "flat_good"})
            env.set_command(*cmd)
            fell = False
            vfs, vys, wzs, tilts, clrs = [], [], [], [], []
            for t in range(240):
                with torch.no_grad():
                    act = agent.act_deterministic(torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0))[0].cpu().numpy()
                obs, _, term, trunc, info = env.step(act)
                if t >= 40:
                    vfs.append(info["v_forward"])
                    vys.append(info["v_lateral"])
                    wzs.append(info["yaw_rate"])
                    tilts.append(info["tilt_deg"])
                    if not info["is_ds"] and not info["drag_now"]:
                        clrs.append(info["clearance_cm"])
                if term:
                    fell = True
                    break
                if trunc:
                    break
            survives += int(not fell)
            vf_m = float(np.mean(vfs)) if vfs else 0.0
            vy_m = float(np.mean(vys)) if vys else 0.0
            wz_m = float(np.mean(wzs)) if wzs else 0.0
            tilt_m = float(np.max(tilts)) if tilts else 45.0
            clr_m = float(np.median(clrs)) if clrs else 0.0
            is_move = (abs(cmd[0]) > 0.01) or (abs(cmd[1]) > 0.01) or (abs(cmd[2]) > 0.05)
            if is_move:
                track_err = abs(vf_m - cmd[0]) * 300.0 + abs(vy_m - cmd[1]) * 300.0 + abs(wz_m - cmd[2]) * 80.0
                clr_bonus = min(15.0, clr_m * 10.0)
                sc = (100.0 if not fell else -120.0) - track_err + clr_bonus - 0.25 * max(0.0, tilt_m - 10.0)
                all_clrs.append(clr_m)
            else:
                still_err = (abs(vf_m) + abs(vy_m)) * 200.0 + abs(wz_m) * 40.0
                sc = (100.0 if not fell else -120.0) - still_err - 0.5 * tilt_m
            scores.append(sc)
            if name == "fwd":
                metrics["fwd"] = round(vf_m, 4)
            elif name == "bwd":
                metrics["bwd"] = round(vf_m, 4)
            elif name == "lat_l":
                metrics["lat"] = round(vy_m, 4)
            elif name == "turn_l":
                metrics["turn"] = round(wz_m, 3)
        env.close()
        agent.train()
        return float(np.mean(scores)), {
            "survives": survives,
            "total": len(scenarios),
            "fwd": metrics["fwd"],
            "bwd": metrics["bwd"],
            "lat": metrics["lat"],
            "turn": metrics["turn"],
            "clr_cm": round(float(np.mean(all_clrs)) if all_clrs else 0.0, 2),
        }

    elif task == "stand_v4":
        env = GoliathUnifiedEnv(push_training=False, domain_randomization=False, max_episode_steps=220, curriculum_stage=2, mode="stand_only")
        scenarios = [
            ("calm", "push", None),
            ("front_5.5N", "push", (0.0, 5.5, 3, 0.02)),
            ("back_4.5N", "push", (0.0, -4.5, 3, 0.02)),
            ("back_5N", "push", (0.0, -5.0, 3, 0.02)),
            ("left_8N", "push", (8.0, 0.0, 3, 0.02)),
            ("head_6N", "push", (0.0, 6.0, 2, 0.06)),
            ("kick_035_fwd", "kick", (0.0, -0.35, 0.0)),
        ]
        scores, survives, peaks, deltas = [], 0, [], []
        calm_deg = 0.0
        for name, kind, dist in scenarios:
            obs, _ = env.reset(seed=100, options={"terrain": "flat_good"})
            env.set_command(0.0, 0.0, 0.0)
            tilts = []
            fell = False
            for t in range(200):
                if dist is not None and t == 35:
                    if kind == "push":
                        env.apply_push(*dist)
                    else:
                        env.apply_velocity_kick(*dist)
                with torch.no_grad():
                    act = agent.act_deterministic(torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0))[0].cpu().numpy()
                obs, _, term, trunc, info = env.step(act)
                tilts.append(info["tilt_deg"])
                if dist is not None and 35 <= t <= 70:
                    deltas.append(info["max_joint_delta_deg"])
                if term:
                    fell = True
                    break
                if trunc:
                    break
            survives += int(not fell)
            tilt_m = float(np.max(tilts)) if tilts else 45.0
            peaks.append(tilt_m)
            if name == "calm":
                calm_deg = round(float(np.mean(tilts)) if tilts else 45.0, 2)
                sc = (100.0 if not fell else -140.0) - 2.5 * tilt_m
            else:
                sc = (100.0 if not fell else -140.0) - 0.7 * tilt_m
            scores.append(sc)
        env.close()
        agent.train()
        return float(np.mean(scores)), {
            "survives": survives,
            "total": len(scenarios),
            "calm_deg": calm_deg,
            "mean_peak": round(float(np.mean(peaks)), 1),
            "push_delta": round(float(np.max(deltas)) if deltas else 0.0, 1),
        }

    elif task == "walk_v4":
        env = GoliathUnifiedEnv(push_training=False, domain_randomization=False, max_episode_steps=260, curriculum_stage=2, mode="walk_only")
        scenarios = [
            ("standstill", (0.0, 0.0, 0.0), None),
            ("fwd", (0.10, 0.0, 0.0), None),
            ("bwd", (-0.07, 0.0, 0.0), None),
            ("lat_l", (0.0, 0.05, 0.0), None),
            ("turn_l", (0.03, 0.0, 0.25), None),
            ("fwd_fast", (0.14, 0.0, 0.0), None),
            ("push_walk_fwd", (0.10, 0.0, 0.0), (0.0, 3.5, 3, 0.03)),
        ]
        scores, survives = [], 0
        metrics = {"fwd": 0.0, "bwd": 0.0, "lat": 0.0, "turn": 0.0}
        all_clrs = []
        for name, cmd, push in scenarios:
            obs, _ = env.reset(seed=100, options={"terrain": "flat_good"})
            env.set_command(*cmd)
            fell = False
            vfs, vys, wzs, tilts, clrs = [], [], [], [], []
            is_move = (abs(cmd[0]) > 0.01) or (abs(cmd[1]) > 0.01) or (abs(cmd[2]) > 0.05)
            for t in range(240):
                if push is not None and t == 100:
                    env.apply_push(*push)
                with torch.no_grad():
                    act = agent.act_deterministic(torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0))[0].cpu().numpy()
                obs, _, term, trunc, info = env.step(act)
                if t >= 40:
                    vfs.append(info["v_forward"])
                    vys.append(info["v_lateral"])
                    wzs.append(info["yaw_rate"])
                    tilts.append(info["tilt_deg"])
                    if not info["is_ds"] and not info["drag_now"]:
                        clrs.append(info["clearance_cm"])
                if term:
                    fell = True
                    break
                if trunc:
                    break
            survives += int(not fell)
            vf_m = float(np.mean(vfs)) if vfs else 0.0
            vy_m = float(np.mean(vys)) if vys else 0.0
            wz_m = float(np.mean(wzs)) if wzs else 0.0
            tilt_m = float(np.max(tilts)) if tilts else 45.0
            clr_m = float(np.median(clrs)) if clrs else 0.0
            if not is_move:
                sc = (100.0 if not fell else -120.0) - 2.0 * tilt_m - 150.0 * (abs(vf_m) + abs(vy_m))
            else:
                track_err = abs(vf_m - cmd[0]) * 350.0 + abs(vy_m - cmd[1]) * 450.0 + abs(wz_m - cmd[2]) * 140.0
                clr_bonus = min(15.0, clr_m * 10.0)
                sc = (100.0 if not fell else -120.0) - track_err + clr_bonus - 0.25 * max(0.0, tilt_m - 10.0)
                all_clrs.append(clr_m)
            scores.append(sc)
            if name == "fwd":
                metrics["fwd"] = round(vf_m, 4)
            elif name == "bwd":
                metrics["bwd"] = round(vf_m, 4)
            elif name == "lat_l":
                metrics["lat"] = round(vy_m, 4)
            elif name == "turn_l":
                metrics["turn"] = round(wz_m, 3)
        env.close()
        agent.train()
        return float(np.mean(scores)), {
            "survives": survives,
            "total": len(scenarios),
            "fwd": metrics["fwd"],
            "bwd": metrics["bwd"],
            "lat": metrics["lat"],
            "turn": metrics["turn"],
            "clr_cm": round(float(np.mean(all_clrs)) if all_clrs else 0.0, 2),
        }

    else:
        env = GoliathUnifiedEnv(push_training=False, domain_randomization=False, max_episode_steps=260, curriculum_stage=2)
        scenarios = [
            ("calm", (0.0, 0.0, 0.0), None),
            ("push_front_5.5N", (0.0, 0.0, 0.0), (0.0, 5.5, 3, 0.02)),
            ("push_back_5N", (0.0, 0.0, 0.0), (0.0, -5.0, 3, 0.02)),
            ("push_left_8N", (0.0, 0.0, 0.0), (8.0, 0.0, 3, 0.02)),
            ("fwd", (0.10, 0.0, 0.0), None),
            ("bwd", (-0.07, 0.0, 0.0), None),
            ("lat_l", (0.0, 0.05, 0.0), None),
            ("turn_l", (0.03, 0.0, 0.40), None),
            ("push_walk_fwd", (0.10, 0.0, 0.0), (0.0, 3.5, 3, 0.03)),
        ]
        scores, survives = [], 0
        metrics = {"calm_deg": 0.0, "fwd": 0.0, "bwd": 0.0, "lat": 0.0, "turn": 0.0}
        all_clrs, push_deltas = [], []
        for name, cmd, push in scenarios:
            obs, _ = env.reset(seed=100, options={"terrain": "flat_good"})
            env.set_command(*cmd)
            fell = False
            vfs, vys, wzs, tilts, clrs = [], [], [], [], []
            is_move = (abs(cmd[0]) > 0.01) or (abs(cmd[1]) > 0.01) or (abs(cmd[2]) > 0.05)
            horizon = 240 if is_move else 200
            push_tick = 100 if is_move else 35
            for t in range(horizon):
                if push is not None and t == push_tick:
                    env.apply_push(*push)
                with torch.no_grad():
                    act = agent.act_deterministic(torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0))[0].cpu().numpy()
                obs, _, term, trunc, info = env.step(act)
                if (not is_move) and (push is not None) and (push_tick <= t <= push_tick + 30):
                    push_deltas.append(info["max_joint_delta_deg"])
                if t >= 40:
                    vfs.append(info["v_forward"])
                    vys.append(info["v_lateral"])
                    wzs.append(info["yaw_rate"])
                    tilts.append(info["tilt_deg"])
                    if not info["is_ds"] and not info["drag_now"]:
                        clrs.append(info["clearance_cm"])
                if term:
                    fell = True
                    break
                if trunc:
                    break
            survives += int(not fell)
            vf_m = float(np.mean(vfs)) if vfs else 0.0
            vy_m = float(np.mean(vys)) if vys else 0.0
            wz_m = float(np.mean(wzs)) if wzs else 0.0
            tilt_m = float(np.max(tilts)) if tilts else 45.0
            clr_m = float(np.median(clrs)) if clrs else 0.0
            if name == "calm":
                metrics["calm_deg"] = round(float(np.mean(tilts)) if tilts else 45.0, 2)
                sc = (100.0 if not fell else -120.0) - 2.0 * tilt_m - 150.0 * (abs(vf_m) + abs(vy_m))
            elif is_move:
                track_err = abs(vf_m - cmd[0]) * 350.0 + abs(vy_m - cmd[1]) * 450.0 + abs(wz_m - cmd[2]) * 120.0
                clr_bonus = min(15.0, clr_m * 10.0)
                sc = (100.0 if not fell else -120.0) - track_err + clr_bonus - 0.25 * max(0.0, tilt_m - 10.0)
                all_clrs.append(clr_m)
            elif push is not None:
                sc = (100.0 if not fell else -120.0) - 0.8 * tilt_m
            scores.append(sc)
            if name == "fwd":
                metrics["fwd"] = round(vf_m, 4)
            elif name == "bwd":
                metrics["bwd"] = round(vf_m, 4)
            elif name == "lat_l":
                metrics["lat"] = round(vy_m, 4)
            elif name == "turn_l":
                metrics["turn"] = round(wz_m, 3)
        env.close()
        agent.train()
        return float(np.mean(scores)), {
            "survives": survives,
            "total": len(scenarios),
            "calm_deg": metrics["calm_deg"],
            "push_delta": round(float(np.mean(push_deltas)) if push_deltas else 0.0, 1),
            "fwd": metrics["fwd"],
            "bwd": metrics["bwd"],
            "lat": metrics["lat"],
            "turn": metrics["turn"],
            "clr_cm": round(float(np.mean(all_clrs)) if all_clrs else 0.0, 2),
        }


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=["standing", "walking", "unified", "stand_v4", "walk_v4"], required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-envs", type=int, default=32)
    p.add_argument("--num-steps", type=int, default=512)
    p.add_argument("--total-timesteps", type=int, default=20_000_000)
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--ent-coef", type=float, default=0.0015)
    p.add_argument("--init-logstd", type=float, default=None)
    p.add_argument("--sym-coef", type=float, default=0.25)
    p.add_argument("--no-sym", action="store_true")
    p.add_argument("--target-kl", type=float, default=0.035)
    p.add_argument("--num-minibatches", type=int, default=8)
    p.add_argument("--update-epochs", type=int, default=8)
    p.add_argument("--eval-every", type=int, default=20, help="Deterministic eval every N iterations")
    p.add_argument("--output-dir", type=str, default=None)
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--no-push", action="store_true")
    p.add_argument("--no-dr", action="store_true")
    p.add_argument("--stage", type=int, default=2, choices=[1, 2])
    return p.parse_args()


def train():
    args = parse_args()
    out_dir = Path(args.output_dir) if args.output_dir else (ROOT_DIR / "checkpoints" / args.task)
    runs_dir = out_dir / "runs" / f"{args.task}__s{args.seed}__{int(time.time())}"
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)

    writer = SummaryWriter(str(runs_dir))
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)

    device = torch.device("cpu")
    batch_size = args.num_envs * args.num_steps
    num_iterations = max(1, args.total_timesteps // batch_size)

    env_fns = [make_env(args.task, args.seed, i, not args.no_push, not args.no_dr, args.stage) for i in range(args.num_envs)]
    envs = gym.vector.AsyncVectorEnv(env_fns) if args.num_envs > 1 else gym.vector.SyncVectorEnv(env_fns)

    if args.task == "standing":
        actor_dim = GoliathStandingEnv.ACTOR_OBS_DIM
    elif args.task == "walking":
        actor_dim = GoliathWalkingEnv.ACTOR_OBS_DIM
    else:
        actor_dim = GoliathUnifiedEnv.ACTOR_OBS_DIM

    full_dim = int(np.prod(envs.single_observation_space.shape))
    act_dim = int(np.prod(envs.single_action_space.shape))
    use_sym = (args.task in ("unified", "stand_v4", "walk_v4")) and (not args.no_sym)
    if args.task == "stand_v4":
        def_ls, (ls_min, ls_max) = -1.95, (-2.7, -1.1)
    elif args.task == "walk_v4":
        def_ls, (ls_min, ls_max) = -1.85, (-2.7, -1.0)
    elif args.task == "unified":
        def_ls, (ls_min, ls_max) = -1.75, (-2.6, -0.9)
    else:
        def_ls, (ls_min, ls_max) = -1.1, (-2.2, -0.5)
    init_ls = args.init_logstd if args.init_logstd is not None else def_ls

    agent = AsymmetricActorCritic(
        actor_dim,
        full_dim,
        act_dim,
        hidden_dim=256,
        equivariant=use_sym,
        init_logstd=init_ls,
        logstd_min=ls_min,
        logstd_max=ls_max,
    ).to(device)
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        agent.load_state_dict(state, strict=True)
        if args.init_logstd is not None:
            agent.actor_logstd.data.fill_(float(args.init_logstd))
        print(f"[*] Resumed weights from {args.resume} (std={float(torch.exp(torch.clamp(agent.actor_logstd, ls_min, ls_max)).mean().item()):.3f})")

    actor_params = list(agent.actor_mean.parameters()) + [agent.actor_logstd]
    critic_params = list(agent.critic.parameters())
    actor_opt = optim.Adam(actor_params, lr=args.learning_rate, eps=1e-5)
    critic_opt = optim.Adam(critic_params, lr=args.learning_rate * 2.0, eps=1e-5)

    obs_buf = torch.zeros((args.num_steps, args.num_envs, full_dim), device=device)
    actions = torch.zeros((args.num_steps, args.num_envs, act_dim), device=device)
    logprobs = torch.zeros((args.num_steps, args.num_envs), device=device)
    rewards = torch.zeros((args.num_steps, args.num_envs), device=device)
    dones = torch.zeros((args.num_steps, args.num_envs), device=device)
    values = torch.zeros((args.num_steps, args.num_envs), device=device)

    next_obs = torch.as_tensor(envs.reset(seed=args.seed)[0], dtype=torch.float32, device=device)
    next_done = torch.zeros(args.num_envs, device=device)
    global_step = 0
    best_eval_score = -float("inf")
    t0 = time.time()

    print(f"[*] Task={args.task} (stage={args.stage}, equivariant={use_sym}) | Envs={args.num_envs} | Steps={args.total_timesteps:,} | Iters={num_iterations} | Actor={actor_dim} Critic={full_dim}")

    ep_ret_window, ep_len_window = [], []

    for iteration in range(1, num_iterations + 1):
        frac = 1.0 - (iteration - 1.0) / num_iterations
        cur_lr = frac * (args.learning_rate - 1.5e-5) + 1.5e-5
        actor_opt.param_groups[0]["lr"] = cur_lr
        critic_opt.param_groups[0]["lr"] = cur_lr * 2.0

        for step in range(args.num_steps):
            global_step += args.num_envs
            obs_buf[step] = next_obs
            dones[step] = next_done
            with torch.no_grad():
                action, logprob, _, value = agent.get_action_and_value(next_obs)
                values[step] = value.flatten()
            actions[step] = action
            logprobs[step] = logprob

            raw_obs, reward, terms, truncs, infos = envs.step(action.cpu().numpy())
            next_done = torch.as_tensor(np.logical_or(terms, truncs), dtype=torch.float32, device=device)
            rewards[step] = torch.as_tensor(reward, dtype=torch.float32, device=device) * 0.1
            next_obs = torch.as_tensor(raw_obs, dtype=torch.float32, device=device)

            if "episode" in infos and "_episode" in infos:
                for idx, done_flag in enumerate(infos["_episode"]):
                    if done_flag:
                        r_ep = float(infos["episode"]["r"][idx])
                        l_ep = int(infos["episode"]["l"][idx])
                        ep_ret_window.append(r_ep)
                        ep_len_window.append(l_ep)
                        writer.add_scalar("charts/episodic_return", r_ep, global_step)
                        writer.add_scalar("charts/episodic_length", l_ep, global_step)

        with torch.no_grad():
            next_value = agent.get_value(next_obs).reshape(1, -1)
            advantages = torch.zeros_like(rewards)
            lastgaelam = 0.0
            for t in reversed(range(args.num_steps)):
                nonterm = 1.0 - (next_done if t == args.num_steps - 1 else dones[t + 1])
                nextval = next_value if t == args.num_steps - 1 else values[t + 1]
                delta = rewards[t] + 0.99 * nextval * nonterm - values[t]
                advantages[t] = lastgaelam = delta + 0.99 * 0.95 * nonterm * lastgaelam
            returns = advantages + values

        b_obs = obs_buf.reshape((-1, full_dim))
        b_logprobs = logprobs.reshape(-1)
        b_actions = actions.reshape((-1, act_dim))
        b_adv = advantages.reshape(-1)
        b_ret = returns.reshape(-1)
        b_val = values.reshape(-1)

        total_batch = b_obs.shape[0]
        minibatch_size = max(1, total_batch // args.num_minibatches)
        b_inds = np.arange(total_batch)
        stop_kl = False
        for _ in range(args.update_epochs):
            np.random.shuffle(b_inds)
            for start in range(0, total_batch, minibatch_size):
                mb = b_inds[start:start + minibatch_size]
                _, newlogprob, entropy, newvalue = agent.get_action_and_value(b_obs[mb], b_actions[mb])
                logratio = torch.clamp(newlogprob - b_logprobs[mb], -10.0, 10.0)
                ratio = logratio.exp()
                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - logratio).mean()
                if args.target_kl is not None and approx_kl > 1.8 * args.target_kl:
                    stop_kl = True
                    break

                mb_adv = (b_adv[mb] - b_adv[mb].mean()) / (b_adv[mb].std() + 1e-8)
                pg_loss = torch.max(
                    -mb_adv * ratio,
                    -mb_adv * torch.clamp(ratio, 0.8, 1.2),
                ).mean()

                newvalue = newvalue.view(-1)
                v_loss = 0.5 * ((newvalue - b_ret[mb]) ** 2).mean()

                ent_loss = entropy.mean()
                actor_loss = pg_loss - args.ent_coef * ent_loss

                actor_opt.zero_grad()
                critic_opt.zero_grad()
                (actor_loss + v_loss).backward()
                nn.utils.clip_grad_norm_(actor_params, 0.5)
                nn.utils.clip_grad_norm_(critic_params, 1.0)
                actor_opt.step()
                critic_opt.step()

            if stop_kl or (args.target_kl is not None and approx_kl > args.target_kl):
                break

        fps = int(global_step / max(1e-6, time.time() - t0))
        std_val = float(torch.exp(torch.clamp(agent.actor_logstd, agent.logstd_min, agent.logstd_max)).mean().item())
        ret_m = float(np.mean(ep_ret_window[-64:])) if ep_ret_window else 0.0
        len_m = float(np.mean(ep_len_window[-64:])) if ep_len_window else 0.0

        writer.add_scalar("charts/SPS", fps, global_step)
        writer.add_scalar("charts/action_std", std_val, global_step)
        writer.add_scalar("losses/value_loss", v_loss.item(), global_step)
        writer.add_scalar("losses/approx_kl", approx_kl.item(), global_step)

        if iteration % 5 == 0 or iteration == 1:
            print(
                f"[Iter {iteration:4d}/{num_iterations}] Step {global_step:9d} | FPS {fps:5d} | "
                f"EpRet {ret_m:6.1f} | EpLen {len_m:5.1f} | VLoss {v_loss.item():.2f} | "
                f"KL {approx_kl.item():.4f} | Std {std_val:.3f}",
                flush=True,
            )

        if iteration % args.eval_every == 0 or iteration == num_iterations:
            torch.save(agent.state_dict(), out_dir / "model_latest.pt")
            eval_score, eval_info = fast_deterministic_eval(args.task, agent, device)
            writer.add_scalar("eval/score", eval_score, global_step)
            for k, v in eval_info.items():
                writer.add_scalar(f"eval/{k}", float(v), global_step)
            msg = f"  [EVAL] score={eval_score:6.2f} info={eval_info}"
            if eval_score > best_eval_score:
                best_eval_score = eval_score
                torch.save(agent.state_dict(), out_dir / "model_best.pt")
                msg += " -> SAVED model_best.pt"
            print(msg, flush=True)

    envs.close()
    writer.close()
    print(f"[DONE] Best deterministic eval score: {best_eval_score:.2f}")


if __name__ == "__main__":
    train()
