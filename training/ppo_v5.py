"""V5 Compact DRAM-Ready Asymmetric Actor-Critic PPO Trainer (RSL-RL Symmetry Augmentation)."""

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

from sim.env_v5 import (
    GoliathV5Env,
    _compute_human_balance_target,
    compute_v5_base_qpos,
    compute_v5_reactive_walk_target,
    V5_ACTION_SCALE,
)
from sim.robot_config import load_robot_spec
from sim.symmetry_v5 import mirror_actor_obs_torch, mirror_full_obs_torch, mirror_action_torch


def layer_init(layer: nn.Linear, std: float = np.sqrt(2.0), bias_const: float = 0.0) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class V5ActorCritic(nn.Module):
    """Compact 69->128->64->16 Actor (18,048 weights = 72 KB DRAM) + 134->256->256->128->1 Critic."""

    def __init__(
        self,
        actor_dim: int = GoliathV5Env.ACTOR_OBS_DIM,
        full_dim: int = GoliathV5Env.TOTAL_OBS_DIM,
        act_dim: int = 16,
        init_logstd: float = -1.5,
        logstd_min: float = -2.7,
        logstd_max: float = -0.6,
    ):
        super().__init__()
        self.actor_dim = int(actor_dim)
        self.full_dim = int(full_dim)
        self.act_dim = int(act_dim)
        self.logstd_min = float(logstd_min)
        self.logstd_max = float(logstd_max)

        self.actor_mean = nn.Sequential(
            layer_init(nn.Linear(self.actor_dim, 128)),
            nn.Tanh(),
            layer_init(nn.Linear(128, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, self.act_dim), std=0.01),
            nn.Tanh(),
        )
        self.actor_logstd = nn.Parameter(torch.full((1, self.act_dim), float(init_logstd)))

        self.critic = nn.Sequential(
            layer_init(nn.Linear(self.full_dim, 256)),
            nn.ELU(),
            layer_init(nn.Linear(256, 256)),
            nn.ELU(),
            layer_init(nn.Linear(256, 128)),
            nn.ELU(),
            layer_init(nn.Linear(128, 1), std=1.0),
        )

    def act_deterministic(self, obs: torch.Tensor) -> torch.Tensor:
        return self.actor_mean(obs[..., :self.actor_dim])

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs)

    def get_action_and_value(self, obs: torch.Tensor, action: torch.Tensor | None = None):
        mean = self.act_deterministic(obs)
        logstd = torch.clamp(self.actor_logstd, self.logstd_min, self.logstd_max).expand_as(mean)
        std = torch.exp(logstd)
        dist = Normal(mean, std)
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action).sum(1), dist.entropy().sum(1), self.get_value(obs)


def make_env(task: str, seed: int, idx: int, push_training: bool, domain_rand: bool, curriculum_stage: int):
    def thunk():
        env = GoliathV5Env(
            push_training=push_training,
            domain_randomization=domain_rand,
            curriculum_stage=curriculum_stage,
            mode=task,
        )
        env = gym.wrappers.RecordEpisodeStatistics(env)
        env.action_space.seed(seed + idx)
        return env
    return thunk


def fast_eval_v5(task: str, agent: V5ActorCritic, device: torch.device) -> tuple[float, dict]:
    agent.eval()
    if task == "stand_v5":
        env = GoliathV5Env(push_training=False, domain_randomization=False, max_episode_steps=260, curriculum_stage=2, mode="stand_v5")
        scenarios = [
            ("calm_plastic", "plastic_low", "none", None),
            ("tiltboard_fwd_8deg", "flat_good", "tilt", (8.0, 0.0)),
            ("tiltboard_lat_8deg", "flat_good", "tilt", (0.0, 8.0)),
            ("handtip_fwd_1.8N_1s", "flat_good", "push", (0.0, -1.8, 20, 0.05)),
            ("handtip_lat_2.4N_1s", "flat_good", "push", (2.4, 0.0, 20, 0.05)),
            ("push_front_5N", "flat_good", "push", (0.0, 5.0, 3, 0.02)),
            ("push_left_7N", "flat_good", "push", (7.0, 0.0, 3, 0.02)),
            ("kick_038_fwd", "flat_good", "kick", (0.0, -0.38, 0.0)),
        ]
        scores, survives, calm_tilts, calm_jits, tip_reacts, push_reacts = [], 0, [], [], [], []
        step_count = 0
        for name, terr, kind, dist in scenarios:
            obs, _ = env.reset(seed=100, options={"terrain": terr})
            tilts, prev_deg, max_clr = [], None, 0.0
            fell = False
            tip_d, push_d = [], []
            for t in range(220):
                if kind == "tilt" and t >= 30:
                    f = min(1.0, (t - 30) / 30.0)
                    env.set_floor_tilt(dist[0] * f, dist[1] * f)
                elif dist is not None and t == 35:
                    if kind == "push":
                        env.apply_push(*dist)
                    elif kind == "kick":
                        env.apply_velocity_kick(*dist)
                with torch.no_grad():
                    act = agent.act_deterministic(torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0))[0].cpu().numpy()
                obs, _, term, trunc, info = env.step(act)
                tilts.append(info["tilt_deg"])
                cur_deg = env.spec_cfg.rad_to_clamped_deg(env.v5_base_qpos + act * env.v5_action_scale)
                if name == "calm_plastic" and t >= 20:
                    calm_tilts.append(info["tilt_deg"])
                    if prev_deg is not None:
                        calm_jits.append(float(np.max(np.abs(cur_deg - prev_deg))))
                prev_deg = cur_deg
                if kind != "none" and 35 <= t <= 120:
                    max_clr = max(max_clr, info["clearance_cm"])
                    react_deg = float(np.max(np.abs(cur_deg - env.spec_cfg.rad_to_clamped_deg(env.v5_base_qpos))))
                    if kind == "tilt" or "handtip" in name:
                        tip_d.append(react_deg)
                    else:
                        push_d.append(react_deg)
                if term:
                    fell = True
                    break
                if trunc:
                    break
            survives += int(not fell)
            if kind in ("push", "kick") and max_clr > 0.6:
                step_count += 1
            if tip_d:
                tip_reacts.append(max(tip_d))
            if push_d:
                push_reacts.append(max(push_d))
            pk = float(np.max(tilts)) if tilts else 45.0
            if name == "calm_plastic":
                sc = (100.0 if not fell else -140.0) - 2.5 * pk
            else:
                sc = (100.0 if not fell else -140.0) - 0.5 * pk
            scores.append(sc)

        # Static +10 deg slow-tilt IMU reactivity probe (gyro=0)
        def _mk_probe(r_deg, p_deg):
            o = np.zeros(env.ACTOR_OBS_DIM, dtype=np.float32)
            r, p = np.radians(r_deg), np.radians(p_deg)
            for k in range(3):
                o[6 + k * 5 : 6 + (k + 1) * 5] = [r * 2.0, p * 2.0, 0.0, 0.0, 0.0]
            return o
        with torch.no_grad():
            a0 = agent.act_deterministic(torch.as_tensor(_mk_probe(0.0, 0.0), dtype=torch.float32, device=device).unsqueeze(0))[0].cpu().numpy()
            ap = agent.act_deterministic(torch.as_tensor(_mk_probe(0.0, 10.0), dtype=torch.float32, device=device).unsqueeze(0))[0].cpu().numpy()
            ar = agent.act_deterministic(torch.as_tensor(_mk_probe(10.0, 0.0), dtype=torch.float32, device=device).unsqueeze(0))[0].cpu().numpy()
        d0 = np.degrees(a0 * env.v5_action_scale)
        probe_10 = 0.5 * (float(np.max(np.abs(np.degrees(ap * env.v5_action_scale) - d0))) + float(np.max(np.abs(np.degrees(ar * env.v5_action_scale) - d0))))

        env.close()
        agent.train()
        calm_jit = float(np.mean(calm_jits)) if calm_jits else 0.0
        final_score = float(np.mean(scores)) + 2.0 * min(18.0, probe_10) - 8.0 * max(0.0, calm_jit - 0.4)
        return final_score, {
            "survives": survives,
            "total": len(scenarios),
            "calm_deg": round(float(np.mean(calm_tilts)) if calm_tilts else 45.0, 2),
            "calm_jit_deg": round(calm_jit, 2),
            "probe_10deg": round(probe_10, 1),
            "tip_react_deg": round(float(np.mean(tip_reacts)) if tip_reacts else 0.0, 1),
            "push_react_deg": round(float(np.mean(push_reacts)) if push_reacts else 0.0, 1),
            "step_count": step_count,
        }
    else:
        env = GoliathV5Env(push_training=False, domain_randomization=False, max_episode_steps=260, curriculum_stage=2, mode="walk_v5")
        scenarios = [
            ("standstill", "flat_good", (0.0, 0.0, 0.0), None),
            ("fwd", "flat_good", (0.10, 0.0, 0.0), None),
            ("fwd_plastic", "plastic_low", (0.10, 0.0, 0.0), None),
            ("fwd_slope", "slope_fwd_p2", (0.10, 0.0, 0.0), None),
            ("bwd", "flat_good", (-0.07, 0.0, 0.0), None),
            ("lat_l", "flat_good", (0.0, 0.05, 0.0), None),
            ("turn_l", "flat_good", (0.03, 0.0, 0.25), None),
            ("fwd_push", "flat_good", (0.10, 0.0, 0.0), (3.5, 0.0, 3, 0.02)),
        ]
        scores, survives, clr_list = [], 0, []
        metrics = {"fwd": 0.0, "bwd": 0.0, "lat": 0.0, "turn": 0.0}
        for name, terr, cmd, push in scenarios:
            obs, _ = env.reset(seed=100, options={"terrain": terr})
            env.set_command(*cmd)
            fell = False
            vfs, vys, wzs, tilts, clrs = [], [], [], [], []
            for t in range(240):
                if push is not None and t == 90:
                    env.apply_push(*push)
                with torch.no_grad():
                    act = agent.act_deterministic(torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0))[0].cpu().numpy()
                obs, _, term, trunc, info = env.step(act)
                if t >= 40:
                    vfs.append(info["v_forward"]); vys.append(info["v_lateral"]); wzs.append(info["yaw_rate"]); tilts.append(info["tilt_deg"])
                    clrs.append(info["clearance_cm"])
                if term:
                    fell = True; break
                if trunc:
                    break
            survives += int(not fell)
            if cmd[0] != 0.0 or cmd[1] != 0.0 or cmd[2] != 0.0:
                clr_list.append(float(np.max(clrs or [0.0])))
            vf_m, vy_m, wz_m = float(np.mean(vfs or [0.0])), float(np.mean(vys or [0.0])), float(np.mean(wzs or [0.0]))
            tilt_m = float(np.max(tilts or [45.0]))
            err = abs(vf_m - cmd[0]) * 300.0 + abs(vy_m - cmd[1]) * 400.0 + abs(wz_m - cmd[2]) * 120.0
            scores.append((100.0 if not fell else -120.0) - err - 0.3 * max(0.0, tilt_m - 10.0))
            if name == "fwd":
                metrics["fwd"] = round(vf_m, 3)
            elif name == "bwd":
                metrics["bwd"] = round(vf_m, 3)
            elif name == "lat_l":
                metrics["lat"] = round(vy_m, 4)
            elif name == "turn_l":
                metrics["turn"] = round(wz_m, 3)

        # Mid-walk +10 deg IMU reactivity probe averaged over 4 gait phases
        def _mk_walk_probe(ph, r_deg, p_deg):
            o = np.zeros(env.ACTOR_OBS_DIM, dtype=np.float32)
            o[0] = 0.10 * 6.0
            o[3:6] = [np.sin(ph), np.cos(ph), 1.0]
            r, p = np.radians(r_deg), np.radians(p_deg)
            for k in range(3):
                o[6 + k * 5 : 6 + (k + 1) * 5] = [r * 2.0, p * 2.0, 0.0, 0.0, 0.0]
            return o
        probe_vals = []
        with torch.no_grad():
            for ph in [0.0, 0.5 * np.pi, np.pi, 1.5 * np.pi]:
                a0 = agent.act_deterministic(torch.as_tensor(_mk_walk_probe(ph, 0.0, 0.0), dtype=torch.float32, device=device).unsqueeze(0))[0].cpu().numpy()
                ap = agent.act_deterministic(torch.as_tensor(_mk_walk_probe(ph, 0.0, 10.0), dtype=torch.float32, device=device).unsqueeze(0))[0].cpu().numpy()
                ar = agent.act_deterministic(torch.as_tensor(_mk_walk_probe(ph, 10.0, 0.0), dtype=torch.float32, device=device).unsqueeze(0))[0].cpu().numpy()
                d0 = np.degrees(a0 * env.v5_action_scale)
                probe_vals.append(0.5 * (float(np.max(np.abs(np.degrees(ap * env.v5_action_scale) - d0))) + float(np.max(np.abs(np.degrees(ar * env.v5_action_scale) - d0)))))
        probe_walk_10 = float(np.mean(probe_vals))
        mean_clr_cm = float(np.mean(clr_list)) if clr_list else 0.0
        env.close()
        agent.train()
        final_score = float(np.mean(scores)) + 1.8 * min(16.0, probe_walk_10) + 8.0 * min(1.5, mean_clr_cm)
        return final_score, {
            "survives": survives,
            "total": len(scenarios),
            **metrics,
            "clr_cm": round(mean_clr_cm, 2),
            "probe_walk_10deg": round(probe_walk_10, 1),
        }


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=["stand_v5", "walk_v5"], required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-envs", type=int, default=32)
    p.add_argument("--num-steps", type=int, default=512)
    p.add_argument("--total-timesteps", type=int, default=3_500_000)
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--ent-coef", type=float, default=0.0006)
    p.add_argument("--init-logstd", type=float, default=-1.5)
    p.add_argument("--sym-coef", type=float, default=1.0)
    p.add_argument("--target-kl", type=float, default=0.025)
    p.add_argument("--num-minibatches", type=int, default=8)
    p.add_argument("--update-epochs", type=int, default=8)
    p.add_argument("--eval-every", type=int, default=20)
    p.add_argument("--output-dir", type=str, default=None)
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--no-push", action="store_true")
    p.add_argument("--no-dr", action="store_true")
    p.add_argument("--stage", type=int, default=2, choices=[1, 2])
    p.add_argument("--bc-warmstart", action="store_true")
    return p.parse_args()


def bc_warmstart_stand_v5(agent: V5ActorCritic, device: torch.device, seed: int = 42) -> None:
    """Fast supervised BC pretraining of stand_v5 actor on physics-verified human compliance target."""
    rng = np.random.default_rng(seed + 1000)
    spec_cfg = load_robot_spec()
    base_q = compute_v5_base_qpos(spec_cfg.nominal_qpos)
    n_samples = 8192
    n_calm = int(0.20 * n_samples)

    obs_np = np.zeros((n_samples, GoliathV5Env.ACTOR_OBS_DIM), dtype=np.float32)
    tgt_np = np.zeros((n_samples, 16), dtype=np.float32)

    for i in range(n_samples):
        if i < n_calm:
            r = float(rng.uniform(-0.022, 0.022))
            p = float(rng.uniform(-0.022, 0.022))
            gx = float(rng.uniform(-0.08, 0.08))
            gy = float(rng.uniform(-0.08, 0.08))
            gz = float(rng.uniform(-0.15, 0.15))
            for k in range(3):
                rk = r + float(rng.uniform(-0.004, 0.004))
                pk = p + float(rng.uniform(-0.004, 0.004))
                obs_np[i, 6 + k * 5 : 6 + (k + 1) * 5] = [rk * 2.0, pk * 2.0, gx * 0.25, gy * 0.25, gz * 0.25]
            obs_np[i, 21:69] = rng.uniform(-0.05, 0.05, size=48).astype(np.float32)
            tgt_np[i] = 0.0
        else:
            r = float(rng.uniform(-0.42, 0.42))
            p = float(rng.uniform(-0.42, 0.42))
            gx = float(rng.uniform(-2.0, 2.0))
            gy = float(rng.uniform(-2.0, 2.0))
            gz = float(rng.uniform(-0.8, 0.8))
            for k in range(3):
                drift = 0.0 if k == 2 else float(rng.uniform(-0.05, 0.05))
                rk = r + drift
                pk = p + (0.0 if k == 2 else float(rng.uniform(-0.05, 0.05)))
                gxk = gx + (0.0 if k == 2 else float(rng.uniform(-0.20, 0.20)))
                gyk = gy + (0.0 if k == 2 else float(rng.uniform(-0.20, 0.20)))
                obs_np[i, 6 + k * 5 : 6 + (k + 1) * 5] = [rk * 2.0, pk * 2.0, gxk * 0.25, gyk * 0.25, gz * 0.25]
            qt = _compute_human_balance_target(base_q, r, p, gx, gy)
            act_t = np.clip((qt - base_q) / V5_ACTION_SCALE, -0.95, 0.95).astype(np.float32)
            tgt_np[i] = act_t
            hist_scale = float(rng.choice([0.0, 0.3, 0.7, 1.0]))
            for k in range(3):
                obs_np[i, 21 + k * 16 : 21 + (k + 1) * 16] = np.clip(
                    hist_scale * act_t + rng.uniform(-0.08, 0.08, size=16), -1.0, 1.0
                ).astype(np.float32)

    obs_t = torch.as_tensor(obs_np, dtype=torch.float32, device=device)
    tgt_t = torch.as_tensor(tgt_np, dtype=torch.float32, device=device)
    opt = optim.Adam(agent.actor_mean.parameters(), lr=3e-3, eps=1e-5)

    agent.train()
    last_mse = 0.0
    for step in range(800):
        idx = torch.randint(0, n_samples, (512,), device=device)
        mb_obs = obs_t[idx]
        mb_tgt = tgt_t[idx]
        mb_obs_aug = torch.cat([mb_obs, mirror_actor_obs_torch(mb_obs)], dim=0)
        mb_tgt_aug = torch.cat([mb_tgt, mirror_action_torch(mb_tgt)], dim=0)

        pred = agent.actor_mean(mb_obs_aug)
        mse = F.mse_loss(pred, mb_tgt_aug)
        pred_orig = agent.actor_mean(mb_obs)
        pred_mir = mirror_action_torch(agent.actor_mean(mirror_actor_obs_torch(mb_obs)))
        sym_loss = F.mse_loss(pred_orig, pred_mir)
        loss = mse + 1.0 * sym_loss

        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(agent.actor_mean.parameters(), 1.0)
        opt.step()
        last_mse = float(mse.item())

    print(f"[BC] stand_v5 warmstart done (800 steps): BC MSE={last_mse:.6f}", flush=True)


def bc_warmstart_walk_v5(agent: V5ActorCritic, device: torch.device, seed: int = 42) -> None:
    """Fast supervised BC pretraining of walk_v5 actor on physics-verified reactive gait target."""
    rng = np.random.default_rng(seed + 2000)
    spec_cfg = load_robot_spec()
    base_q = compute_v5_base_qpos(spec_cfg.nominal_qpos)
    n_samples = 16384
    n_stand = int(0.15 * n_samples)

    obs_np = np.zeros((n_samples, GoliathV5Env.ACTOR_OBS_DIM), dtype=np.float32)
    tgt_np = np.zeros((n_samples, 16), dtype=np.float32)

    for i in range(n_samples):
        if i < n_stand:
            vx, vy, wz, gate, ph = 0.0, 0.0, 0.0, 0.0, 0.0
            calm = (rng.random() < 0.40)
            r = float(rng.uniform(-0.02, 0.02) if calm else rng.uniform(-0.36, 0.36))
            p = float(rng.uniform(-0.02, 0.02) if calm else rng.uniform(-0.36, 0.36))
            gx = float(rng.uniform(-0.08, 0.08) if calm else rng.uniform(-1.8, 1.8))
            gy = float(rng.uniform(-0.08, 0.08) if calm else rng.uniform(-1.8, 1.8))
            gz = float(rng.uniform(-0.15, 0.15) if calm else rng.uniform(-0.8, 0.8))
        else:
            gate = 1.0
            ph = float(rng.uniform(0.0, 2.0 * np.pi))
            u = float(rng.random())
            if u < 0.35:
                vx, vy, wz = float(rng.uniform(0.04, 0.16)), float(rng.uniform(-0.02, 0.02)), float(rng.uniform(-0.20, 0.20))
            elif u < 0.55:
                vx, vy, wz = float(rng.uniform(-0.10, -0.04)), float(rng.uniform(-0.015, 0.015)), float(rng.uniform(-0.15, 0.15))
            elif u < 0.78:
                vx, vy, wz = float(rng.uniform(-0.02, 0.02)), float(rng.choice([-1.0, 1.0]) * rng.uniform(0.02, 0.07)), float(rng.uniform(-0.08, 0.08))
            else:
                vx, vy, wz = float(rng.uniform(-0.01, 0.06)), float(rng.uniform(-0.01, 0.01)), float(rng.choice([-1.0, 1.0]) * rng.uniform(0.12, 0.38))
            calm = (rng.random() < 0.35)
            r = float(rng.uniform(-0.02, 0.02) if calm else rng.uniform(-0.36, 0.36))
            p = float(rng.uniform(-0.02, 0.02) if calm else rng.uniform(-0.36, 0.36))
            gx = float(rng.uniform(-0.08, 0.08) if calm else rng.uniform(-1.8, 1.8))
            gy = float(rng.uniform(-0.08, 0.08) if calm else rng.uniform(-1.8, 1.8))
            gz = float(rng.uniform(-0.15, 0.15) if calm else rng.uniform(-0.8, 0.8))

        obs_np[i, 0:3] = [vx * 6.0, vy * 10.0, wz * 2.5]
        obs_np[i, 3:6] = [np.sin(ph) * gate, np.cos(ph) * gate, gate]
        for k in range(3):
            rk = r + (0.0 if k == 2 else float(rng.uniform(-0.04, 0.04)))
            pk = p + (0.0 if k == 2 else float(rng.uniform(-0.04, 0.04)))
            gxk = gx + (0.0 if k == 2 else float(rng.uniform(-0.15, 0.15)))
            gyk = gy + (0.0 if k == 2 else float(rng.uniform(-0.15, 0.15)))
            obs_np[i, 6 + k * 5 : 6 + (k + 1) * 5] = [rk * 2.0, pk * 2.0, gxk * 0.25, gyk * 0.25, gz * 0.25]

        qt = compute_v5_reactive_walk_target(base_q, ph, vx, vy, wz, gate, r, p, gx, gy, bal_w=0.65)
        act_t = np.clip((qt - base_q) / V5_ACTION_SCALE, -0.95, 0.95).astype(np.float32)
        tgt_np[i] = act_t
        hist_scale = float(rng.choice([0.0, 0.3, 0.7, 1.0]))
        for k in range(3):
            obs_np[i, 21 + k * 16 : 21 + (k + 1) * 16] = np.clip(
                hist_scale * act_t + rng.uniform(-0.08, 0.08, size=16), -1.0, 1.0
            ).astype(np.float32)

    obs_t = torch.as_tensor(obs_np, dtype=torch.float32, device=device)
    tgt_t = torch.as_tensor(tgt_np, dtype=torch.float32, device=device)
    opt = optim.Adam(agent.actor_mean.parameters(), lr=3e-3, eps=1e-5)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=2200, eta_min=3e-4)

    agent.train()
    last_mse = 0.0
    for step in range(2200):
        idx = torch.randint(0, n_samples, (512,), device=device)
        mb_obs = obs_t[idx]
        mb_tgt = tgt_t[idx]
        mb_obs_aug = torch.cat([mb_obs, mirror_actor_obs_torch(mb_obs)], dim=0)
        mb_tgt_aug = torch.cat([mb_tgt, mirror_action_torch(mb_tgt)], dim=0)

        pred = agent.actor_mean(mb_obs_aug)
        mse = F.mse_loss(pred, mb_tgt_aug)
        pred_orig = agent.actor_mean(mb_obs)
        pred_mir = mirror_action_torch(agent.actor_mean(mirror_actor_obs_torch(mb_obs)))
        sym_loss = F.mse_loss(pred_orig, pred_mir)
        loss = mse + 1.0 * sym_loss

        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(agent.actor_mean.parameters(), 1.0)
        opt.step()
        sched.step()
        last_mse = float(mse.item())

    print(f"[BC] walk_v5 warmstart done (2200 steps): BC MSE={last_mse:.6f}", flush=True)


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

    actor_dim = GoliathV5Env.ACTOR_OBS_DIM
    full_dim = GoliathV5Env.TOTAL_OBS_DIM
    act_dim = 16

    agent = V5ActorCritic(actor_dim, full_dim, act_dim, init_logstd=args.init_logstd).to(device)
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        agent.load_state_dict(state, strict=True)
        agent.actor_logstd.data.fill_(float(args.init_logstd))
        print(f"[*] Resumed weights from {args.resume} (std={float(torch.exp(torch.clamp(agent.actor_logstd, agent.logstd_min, agent.logstd_max)).mean().item()):.3f})")

    best_eval_score = -float("inf")
    if args.bc_warmstart and not args.resume:
        if args.task == "stand_v5":
            bc_warmstart_stand_v5(agent, device, seed=args.seed)
        else:
            bc_warmstart_walk_v5(agent, device, seed=args.seed)
        eval_score, eval_info = fast_eval_v5(args.task, agent, device)
        best_eval_score = eval_score
        torch.save(agent.state_dict(), out_dir / "model_best.pt")
        print(f"  [EVAL Iter 0 BC] score={eval_score:6.2f} info={eval_info} -> SAVED model_best.pt", flush=True)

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
    t0 = time.time()

    n_weights = sum(p.numel() for p in agent.actor_mean.parameters())
    print(f"[*] V5 Task={args.task} (stage={args.stage}, sym_aug=True, actor_weights={n_weights}) | Envs={args.num_envs} | Steps={args.total_timesteps:,} | Iters={num_iterations}")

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
        with torch.no_grad():
            _, b_logprobs_mir, _, _ = agent.get_action_and_value(
                mirror_full_obs_torch(b_obs), mirror_action_torch(b_actions)
            )

        total_batch = b_obs.shape[0]
        minibatch_size = max(1, total_batch // args.num_minibatches)
        b_inds = np.arange(total_batch)
        stop_kl = False
        v_loss = torch.tensor(0.0, device=device)
        approx_kl = torch.tensor(0.0, device=device)
        for _ in range(args.update_epochs):
            np.random.shuffle(b_inds)
            for start in range(0, total_batch, minibatch_size):
                mb = b_inds[start:start + minibatch_size]
                mb_obs_orig = b_obs[mb]
                mb_act_orig = b_actions[mb]
                mb_obs_aug = torch.cat([mb_obs_orig, mirror_full_obs_torch(mb_obs_orig)], dim=0)
                mb_act_aug = torch.cat([mb_act_orig, mirror_action_torch(mb_act_orig)], dim=0)
                mb_logp_aug = torch.cat([b_logprobs[mb], b_logprobs_mir[mb]], dim=0)
                mb_adv_raw = torch.cat([b_adv[mb], b_adv[mb]], dim=0)
                mb_ret_aug = torch.cat([b_ret[mb], b_ret[mb]], dim=0)

                _, newlogprob, entropy, newvalue = agent.get_action_and_value(mb_obs_aug, mb_act_aug)
                logratio = torch.clamp(newlogprob - mb_logp_aug, -10.0, 10.0)
                ratio = logratio.exp()
                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - logratio).mean()
                if args.target_kl is not None and approx_kl > 1.8 * args.target_kl:
                    stop_kl = True
                    break

                mb_adv = (mb_adv_raw - mb_adv_raw.mean()) / (mb_adv_raw.std() + 1e-8)
                pg_loss = torch.max(-mb_adv * ratio, -mb_adv * torch.clamp(ratio, 0.8, 1.2)).mean()

                mean_orig = agent.act_deterministic(mb_obs_orig)
                mean_mir = mirror_action_torch(agent.act_deterministic(mirror_actor_obs_torch(mb_obs_orig)))
                sym_loss = F.mse_loss(mean_orig, mean_mir)

                newvalue = newvalue.view(-1)
                v_loss = 0.5 * ((newvalue - mb_ret_aug) ** 2).mean()
                actor_loss = pg_loss - args.ent_coef * entropy.mean() + args.sym_coef * sym_loss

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
            eval_score, eval_info = fast_eval_v5(args.task, agent, device)
            writer.add_scalar("eval/score", eval_score, global_step)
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
