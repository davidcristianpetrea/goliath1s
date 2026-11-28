"""Symmetric kinematic reference gait prior for Goliath1S (exact bilateral equivariant)."""

from __future__ import annotations

import numpy as np


def compute_reference_qpos(
    nominal_qpos: np.ndarray,
    phase: float,
    cmd_vx: float,
    cmd_vy: float,
    cmd_wz: float,
    gate: float,
) -> np.ndarray:
    """Compute a soft reference joint configuration q_ref(16) for natural gait shaping.

    Satisfies exact mirror equivariance:
      q_ref(phase + pi, vx, -vy, -wz, gate) == PERM_16(q_ref(phase, vx, vy, wz, gate))
    """
    q = np.array(nominal_qpos, dtype=np.float32, copy=True)
    if gate < 0.5:
        return q

    s = float(np.sin(phase))   # >0: R stance / L swing; <0: L stance / R swing
    c = float(np.cos(phase))
    l_sw = max(0.0, s)
    r_sw = max(0.0, -s)

    # Lateral COM weight shift onto stance leg (boosted during wide-straddle lateral steps)
    lat = float(np.clip(cmd_vy * 2.2, -0.13, 0.13))
    sway = 0.215 + 0.75 * abs(lat)
    q[0] += -sway * s
    q[4] += +sway * s
    q[5] += +sway * s
    q[9] += -sway * s

    # Clean swing foot lift via coordinated hip/knee/ankle pitch
    lift = 0.65 + 0.80 * abs(lat)
    q[6] += -0.46 * lift * l_sw
    q[7] += +1.00 * lift * l_sw
    q[8] += -0.54 * lift * l_sw

    q[1] += -0.46 * lift * r_sw
    q[2] += +1.00 * lift * r_sw
    q[3] += -0.54 * lift * r_sw

    # Sagittal + differential yaw stride + double-support yaw scissor (+wz = turn left / CCW)
    stride_r = float(np.clip(cmd_vx * 2.5 + cmd_wz * 1.08, -0.40, 0.40))
    stride_l = float(np.clip(cmd_vx * 2.5 - cmd_wz * 1.08, -0.40, 0.40))
    s2 = float(np.sin(2.0 * phase))
    yaw_sc = float(np.clip(cmd_wz * 0.24, -0.10, 0.10))
    q[6] += +stride_l * c - yaw_sc * s2
    q[8] += -0.85 * stride_l * c + 0.80 * yaw_sc * s2
    q[1] += -stride_r * c + yaw_sc * s2
    q[3] += +0.85 * stride_r * c - 0.80 * yaw_sc * s2

    # Non-colliding wide-straddle lateral strafe (+vy = left, exact mirror under ph+pi, vy->-vy)
    ab = abs(lat) - lat * c
    q[0] += +ab
    q[4] += -0.95 * ab
    q[5] += +ab
    q[9] += -0.95 * ab

    # Contralateral arm swing (+sh_pitch swings arm forward) + opposing yaw arm couple
    yaw_arm = float(np.clip(cmd_wz * 1.70, -0.65, 0.65))
    q[10] += -stride_l * c - yaw_arm * s2
    q[13] += +stride_r * c + yaw_arm * s2
    return q


def _deadzone(x: float, d: float) -> float:
    return float(np.sign(x) * max(0.0, abs(x) - d))


def compute_stand_base(nominal_qpos: np.ndarray) -> np.ndarray:
    """Centered upright standing base (2 deg ankle/hip COM centering, 0.65 deg vertical torso)."""
    q = np.array(nominal_qpos, dtype=np.float32, copy=True)
    q[1] -= 0.04
    q[6] -= 0.04
    q[3] += 0.04
    q[8] += 0.04
    return q


def compute_stand_prior(
    nominal_qpos: np.ndarray,
    roll: float,
    pitch: float,
    gx: float,
    gy: float,
) -> np.ndarray:
    """Exact L/R mirror-equivariant whole-body IMU standing balance prior (ESP32 FLU IMU).

    Satisfies:
      compute_stand_prior(nom, -roll, pitch, -gx, gy) == PERM_16(compute_stand_prior(nom, roll, pitch, gx, gy))
    """
    q = compute_stand_base(nominal_qpos)
    p_e = _deadzone(pitch, 0.015)
    r_e = _deadzone(roll, 0.015)
    gy_e = _deadzone(gy, 0.08)
    gx_e = _deadzone(gx, 0.08)

    up = float(np.clip(1.6 * p_e + 0.45 * gy_e, -1.0, 1.0))
    ur = float(np.clip(1.2 * r_e + 0.35 * gx_e, -1.0, 1.0))

    # Sagittal ankle + hip-hinge + knee crouch + forward arm counterbalance
    q[3] += +0.32 * up
    q[8] += +0.32 * up
    q[1] += -0.20 * up
    q[6] += -0.20 * up
    q[2] += +0.18 * abs(up)
    q[7] += +0.18 * abs(up)
    q[10] += +0.55 * up
    q[13] += +0.55 * up

    # Lateral hip/ankle roll + stance widening + outward-only arm windmill
    q[0] += +0.16 * ur + 0.10 * abs(ur)
    q[5] += -0.16 * ur + 0.10 * abs(ur)
    q[4] += -0.16 * ur - 0.10 * abs(ur)
    q[9] += +0.16 * ur - 0.10 * abs(ur)
    q[11] += +0.45 * max(0.0, -ur)
    q[14] += +0.45 * max(0.0, +ur)
    return q
