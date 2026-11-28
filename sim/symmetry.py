"""Exact bilateral left-right mirror operators for Goliath1S (ETH Zurich RSL-RL style).

All 8 right/left joint pairs in alpha1s.xml mirror across world X=0 with pure
index swap PERM_16 and sign +1 (verified geometrically in MuJoCo).
"""

from __future__ import annotations

import numpy as np
import torch

# Action/joint order: R_leg(0..4), L_leg(5..9), R_arm(10..12), L_arm(13..15)
PERM_16: tuple[int, ...] = (5, 6, 7, 8, 9, 0, 1, 2, 3, 4, 13, 14, 15, 10, 11, 12)
PERM_16_NP = np.array(PERM_16, dtype=np.int64)


def mirror_action_np(act: np.ndarray) -> np.ndarray:
    """Mirror a (..., 16) action or joint-space vector."""
    return act[..., PERM_16_NP]


def mirror_action_torch(act: torch.Tensor) -> torch.Tensor:
    """Mirror a (..., 16) torch tensor of actions or joint vectors."""
    idx = torch.as_tensor(PERM_16, dtype=torch.long, device=act.device)
    return act.index_select(-1, idx)


def mirror_actor_obs_torch(obs: torch.Tensor) -> torch.Tensor:
    """Mirror 111-dim GoliathUnifiedEnv actor observations (works on [..., >=111]).

    Actor layout (111):
      [0..3]   cmd: [vx, vy, wz] -> [+vx, -vy, -wz]
      [3..6]   clk: [sin, cos, gate] -> [-sin, -cos, +gate] (phase -> phase + pi)
      [6..31]  5 IMU frames x 5: [r, p, gx, gy, gz] -> [-r, +p, -gx, +gy, -gz]
      [31..111] 5 action frames x 16 -> PERM_16 per frame
    """
    m = obs.clone()
    # Command vy, wz flip sign; sin, cos flip sign (phase + pi)
    m[..., 1] = -obs[..., 1]
    m[..., 2] = -obs[..., 2]
    m[..., 3] = -obs[..., 3]
    m[..., 4] = -obs[..., 4]

    # 5 IMU frames (indices 6..31)
    for k in range(5):
        base = 6 + k * 5
        m[..., base + 0] = -obs[..., base + 0]  # roll
        m[..., base + 2] = -obs[..., base + 2]  # gyro_x (roll rate)
        m[..., base + 4] = -obs[..., base + 4]  # gyro_z (yaw rate)

    # 5 action frames (indices 31..111)
    idx = torch.as_tensor(PERM_16, dtype=torch.long, device=obs.device)
    for k in range(5):
        base = 31 + k * 16
        m[..., base : base + 16] = obs[..., base : base + 16].index_select(-1, idx)

    return m


def mirror_full_obs_torch(obs: torch.Tensor) -> torch.Tensor:
    """Mirror full 176-dim GoliathUnifiedEnv observation (Actor 111 + Critic 65)."""
    m = mirror_actor_obs_torch(obs)
    p = 111
    idx = torch.as_tensor(PERM_16, dtype=torch.long, device=obs.device)

    # [111+0] torso_h_err (+)
    # [111+1..4] v_fwd(+), v_lat(-), v_z(+)
    m[..., p + 2] = -obs[..., p + 2]
    # [111+4..7] dcm_err_fwd(+), dcm_err_lat(-), is_disturbed(+)
    m[..., p + 5] = -obs[..., p + 5]
    # [111+7..23] qpos_err (16) -> PERM_16
    m[..., p + 7 : p + 23] = obs[..., p + 7 : p + 23].index_select(-1, idx)
    # [111+23..39] qvel (16) -> PERM_16
    m[..., p + 23 : p + 39] = obs[..., p + 23 : p + 39].index_select(-1, idx)
    # [111+39..43] [r_con, l_con, clr_r, clr_l] -> [l_con, r_con, clr_l, clr_r]
    m[..., p + 39] = obs[..., p + 40]
    m[..., p + 40] = obs[..., p + 39]
    m[..., p + 41] = obs[..., p + 42]
    m[..., p + 42] = obs[..., p + 41]
    # [111+43..45] [r_tilt, l_tilt] -> [l_tilt, r_tilt]
    m[..., p + 43] = obs[..., p + 44]
    m[..., p + 44] = obs[..., p + 43]
    # [111+45..47] [slip_r, slip_l] -> [slip_l, slip_r]
    m[..., p + 45] = obs[..., p + 46]
    m[..., p + 46] = obs[..., p + 45]
    # [111+47..50] [friction(+), slope_p(+), slope_r(-)]
    m[..., p + 49] = -obs[..., p + 49]
    # [111+50..54] [push_fwd(+), push_lat(-), push_z(+), push_z_off(+)]
    m[..., p + 51] = -obs[..., p + 51]
    # [111+54..62] dr_summary: [mass_s(+), payload(+), com_fwd(+), com_left(-), kp_s(+), torque(+), delay(+), backlash(+)]
    m[..., p + 57] = -obs[..., p + 57]
    # [111+62..65] [foot_lat_sep(+), true_tilt_sq(+), com_z_off(+)]
    return m
