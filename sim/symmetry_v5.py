"""Exact bilateral left-right mirror operators for V5 (69-dim Actor, 134-dim Critic, 16-dim Action)."""

from __future__ import annotations

import numpy as np
import torch

PERM_16: tuple[int, ...] = (5, 6, 7, 8, 9, 0, 1, 2, 3, 4, 13, 14, 15, 10, 11, 12)
PERM_16_NP = np.array(PERM_16, dtype=np.int64)


def mirror_action_np(act: np.ndarray) -> np.ndarray:
    """Mirror a (..., 16) action or joint vector."""
    return act[..., PERM_16_NP]


def mirror_action_torch(act: torch.Tensor) -> torch.Tensor:
    """Mirror a (..., 16) torch tensor."""
    idx = torch.as_tensor(PERM_16, dtype=torch.long, device=act.device)
    return act.index_select(-1, idx)


def mirror_actor_obs_torch(obs: torch.Tensor) -> torch.Tensor:
    """Mirror 69-dim V5 actor observations (works on [..., >=69]).

    Layout (69):
      [0..3]   cmd: [vx, vy, wz] -> [+vx, -vy, -wz]
      [3..6]   clk: [sin, cos, gate] -> [-sin, -cos, +gate]
      [6..21]  3 IMU frames x 5: [r, p, gx, gy, gz] -> [-r, +p, -gx, +gy, -gz]
      [21..69] 3 action frames x 16 -> PERM_16 per frame
    """
    m = obs.clone()
    m[..., 1] = -obs[..., 1]
    m[..., 2] = -obs[..., 2]
    m[..., 3] = -obs[..., 3]
    m[..., 4] = -obs[..., 4]

    for k in range(3):
        base = 6 + k * 5
        m[..., base + 0] = -obs[..., base + 0]
        m[..., base + 2] = -obs[..., base + 2]
        m[..., base + 4] = -obs[..., base + 4]

    idx = torch.as_tensor(PERM_16, dtype=torch.long, device=obs.device)
    for k in range(3):
        base = 21 + k * 16
        m[..., base : base + 16] = obs[..., base : base + 16].index_select(-1, idx)

    return m


def mirror_full_obs_torch(obs: torch.Tensor) -> torch.Tensor:
    """Mirror full 134-dim V5 observation (Actor 69 + Privileged 65)."""
    m = mirror_actor_obs_torch(obs)
    p = 69
    idx = torch.as_tensor(PERM_16, dtype=torch.long, device=obs.device)

    m[..., p + 2] = -obs[..., p + 2]
    m[..., p + 5] = -obs[..., p + 5]
    m[..., p + 7 : p + 23] = obs[..., p + 7 : p + 23].index_select(-1, idx)
    m[..., p + 23 : p + 39] = obs[..., p + 23 : p + 39].index_select(-1, idx)
    m[..., p + 39] = obs[..., p + 40]
    m[..., p + 40] = obs[..., p + 39]
    m[..., p + 41] = obs[..., p + 42]
    m[..., p + 42] = obs[..., p + 41]
    m[..., p + 43] = obs[..., p + 44]
    m[..., p + 44] = obs[..., p + 43]
    m[..., p + 45] = obs[..., p + 46]
    m[..., p + 46] = obs[..., p + 45]
    m[..., p + 49] = -obs[..., p + 49]
    m[..., p + 51] = -obs[..., p + 51]
    m[..., p + 57] = -obs[..., p + 57]
    return m
