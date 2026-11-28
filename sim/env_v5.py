"""V5 Pure-RL Real-Hardware-First Environment for Goliath1S (Zero Hardcoded Priors).

- Actor obs (69-dim, 100% ESP32 DRAM-realizable in <1 ms):
    [0..3]   [cmd_vx*6.0, cmd_vy*10.0, cmd_wz*2.5]
    [3..6]   [sin(phase)*gate, cos(phase)*gate, gate]
    [6..21]  3-step FLU IMU history (oldest->newest): [roll*2, pitch*2, gx*0.25, gy*0.25, gz*0.25] x 3
    [21..69] 3-step raw action history (oldest->newest): a_{t-3}..a_{t-1} x 16
- Critic privileged obs (65-dim, total 134-dim).
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import mujoco

from sim.robot_config import RobotSpec, load_robot_spec, ROOT_DIR
from sim.actuator_model import ActuatorAndImuSim
from sim.gait_reference import compute_reference_qpos

V5_XML_PATH = ROOT_DIR / "models" / "alpha1s_v5.xml"

TERRAIN_PRESETS_V5 = {
    "flat_good":    dict(friction=0.85, tors=0.010, slope_p=0.0, slope_r=0.0, solref=(0.004, 1.0)),
    "plastic_low":  dict(friction=0.30, tors=0.004, slope_p=0.0, slope_r=0.0, solref=(0.004, 1.0)),
    "tile_low":     dict(friction=0.45, tors=0.006, slope_p=0.0, slope_r=0.0, solref=(0.005, 1.0)),
    "carpet":       dict(friction=1.20, tors=0.018, slope_p=0.0, slope_r=0.0, solref=(0.014, 0.9)),
    "slope_fwd_p2": dict(friction=0.85, tors=0.010, slope_p=+2.0, slope_r=0.0, solref=(0.004, 1.0)),
    "slope_fwd_n2": dict(friction=0.85, tors=0.010, slope_p=-2.0, slope_r=0.0, solref=(0.004, 1.0)),
    "slope_lat_p2": dict(friction=0.85, tors=0.010, slope_p=0.0, slope_r=+2.0, solref=(0.004, 1.0)),
    "slope_lat_n2": dict(friction=0.85, tors=0.010, slope_p=0.0, slope_r=-2.0, solref=(0.004, 1.0)),
}

V5_ACTION_SCALE = np.array(
    [
        0.45, 0.65, 0.75, 0.55, 0.35,  # R-leg
        0.45, 0.65, 0.75, 0.55, 0.35,  # L-leg
        0.80, 0.65, 0.55,              # R-arm
        0.80, 0.65, 0.55,              # L-arm
    ],
    dtype=np.float32,
)


def compute_v5_base_qpos(nominal_qpos: np.ndarray) -> np.ndarray:
    """Athletic natural base stance with subtle ~4.5 deg compliant knee bend."""
    q = np.array(nominal_qpos, dtype=np.float32, copy=True)
    q[1] -= 0.05
    q[6] -= 0.05
    q[2] += 0.08
    q[7] += 0.08
    q[3] -= 0.03
    q[8] -= 0.03
    return q


def _dz(x: float, d: float) -> float:
    return float(np.sign(x) * max(0.0, abs(x) - d))


def _compute_human_balance_target(
    base_qpos: np.ndarray,
    roll: float,
    pitch: float,
    gx: float,
    gy: float,
) -> np.ndarray:
    """Exact L/R mirror-equivariant closed-chain human compliance target (reward shaping & BC warmstart ONLY)."""
    p_e = _dz(pitch, 0.025)
    r_e = _dz(roll, 0.025)
    gy_e = _dz(gy, 0.12)
    gx_e = _dz(gx, 0.12)
    up = float(np.clip(0.95 * p_e + 0.10 * gy_e, -0.40, 0.40))
    ur = float(np.clip(0.95 * r_e + 0.10 * gx_e, -0.40, 0.40))
    crouch = float(np.clip(0.65 * abs(up) + 0.45 * abs(ur), 0.0, 0.30))

    q = np.array(base_qpos, dtype=np.float32, copy=True)
    # Closed-chain sagittal balance + athletic crouch (-0.5h, +1.0k, -0.5a)
    q[3] += +0.70 * up - 0.50 * crouch
    q[8] += +0.70 * up - 0.50 * crouch
    q[1] += +0.35 * up - 0.50 * crouch
    q[6] += +0.35 * up - 0.50 * crouch
    q[2] += +1.00 * crouch
    q[7] += +1.00 * crouch
    # Counter-swing arms (negative sh_p swings backward +Y when falling forward +pitch)
    q[10] += -1.65 * up
    q[13] += -1.65 * up
    # Closed-chain lateral parallelogram + ankle roll floor conformance
    q[0] += +0.55 * ur
    q[5] += -0.55 * ur
    q[4] += -0.80 * ur
    q[9] += +0.80 * ur
    # Opposite arm abduction to counter roll
    q[11] += +1.75 * max(0.0, -ur)
    q[14] += +1.75 * max(0.0, +ur)
    return q


def compute_v5_reactive_walk_target(
    base_qpos: np.ndarray,
    phase: float,
    cmd_vx: float,
    cmd_vy: float,
    cmd_wz: float,
    gate: float,
    roll: float,
    pitch: float,
    gx: float,
    gy: float,
    bal_w: float = 0.65,
) -> np.ndarray:
    """Exact L/R mirror-equivariant reactive walking target (reward shaping & BC warmstart ONLY)."""
    if gate < 0.5:
        return _compute_human_balance_target(base_qpos, roll, pitch, gx, gy)
    q_gait = compute_reference_qpos(base_qpos, phase, cmd_vx, cmd_vy, cmd_wz, gate)
    dq_bal = _compute_human_balance_target(base_qpos, roll, pitch, gx, gy) - base_qpos
    return (q_gait + bal_w * dq_bal).astype(np.float32)


class GoliathV5Env(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 20}

    HIST_LEN = 3
    ACTOR_OBS_DIM = 3 + 3 + HIST_LEN * 5 + HIST_LEN * 16  # 69
    PRIV_OBS_DIM = 65
    TOTAL_OBS_DIM = ACTOR_OBS_DIM + PRIV_OBS_DIM  # 134
    OMEGA_0 = float(np.sqrt(9.81 / 0.24))

    def __init__(
        self,
        model_path: str | Path | None = None,
        render_mode: str | None = None,
        max_episode_steps: int = 400,
        push_training: bool = True,
        domain_randomization: bool = True,
        curriculum_stage: int = 2,
        mode: str = "stand_v5",
    ):
        super().__init__()
        self.spec_cfg: RobotSpec = load_robot_spec()
        self.model_path = str(model_path or V5_XML_PATH)
        self.render_mode = render_mode
        self.max_episode_steps = int(max_episode_steps)
        self.push_training = bool(push_training)
        self.domain_randomization = bool(domain_randomization)
        self.curriculum_stage = int(curriculum_stage)
        self.mode = str(mode)

        self.v5_base_qpos = compute_v5_base_qpos(self.spec_cfg.nominal_qpos)
        self.v5_action_scale = V5_ACTION_SCALE.copy()

        self.model = mujoco.MjModel.from_xml_path(self.model_path)
        self.data = mujoco.MjData(self.model)

        self.sim_dt = float(self.model.opt.timestep)
        self.substeps = int(round(self.spec_cfg.control_dt_s / self.sim_dt))
        self.dt = self.sim_dt * self.substeps

        self.joint_ids = [self.model.joint(n).id for n in self.spec_cfg.joint_names]
        self.qpos_indices = np.array([self.model.jnt_qposadr[j] for j in self.joint_ids], dtype=np.int32)
        self.qvel_indices = np.array([self.model.jnt_dofadr[j] for j in self.joint_ids], dtype=np.int32)
        self.actuator_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{n.replace('_joint', '')}")
            for n in self.spec_cfg.joint_names
        ]

        self.imu_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "imu_site")
        self.gyro_adr = int(self.model.sensor("imu_gyro").adr[0])
        self.torso_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "body")
        self.floor_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.model.geom_sameframe[self.floor_geom_id] = int(mujoco.mjtSameFrame.mjSAMEFRAME_NONE)
        self.r_foot_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "collision_rightleg1link")
        self.l_foot_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "collision_leftleg1link")
        self.r_foot_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "rightleg1link")
        self.l_foot_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "leftleg1link")

        self.act_sim = ActuatorAndImuSim(
            self.spec_cfg, self.model, self.actuator_ids, self.joint_ids,
            self.imu_site_id, self.gyro_adr, self.sim_dt, v5_realism=True,
        )

        obs_high = np.ones(self.TOTAL_OBS_DIM, dtype=np.float32) * 10.0
        self.observation_space = spaces.Box(low=-obs_high, high=obs_high, dtype=np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(self.spec_cfg.num_joints,), dtype=np.float32)

        self.rng = np.random.default_rng(42)
        self.current_step = 0
        self.phase = 0.0
        self.next_resample_step = 240
        self.h_base = float(self.spec_cfg.nominal_torso_z_m - 0.002)

        self.cmd_vx = 0.0
        self.cmd_vy = 0.0
        self.cmd_wz = 0.0
        self.manual_cmd = False

        self.imu_hist: deque[np.ndarray] = deque(maxlen=self.HIST_LEN)
        self.act_hist: deque[np.ndarray] = deque(maxlen=self.HIST_LEN)
        self.vel_hist: deque[tuple[float, float, float]] = deque(maxlen=22)
        self.smoothed_action = np.zeros(self.spec_cfg.num_joints, dtype=np.float32)
        self.prev_raw_action = np.zeros(self.spec_cfg.num_joints, dtype=np.float32)
        self.prev2_raw_action = np.zeros(self.spec_cfg.num_joints, dtype=np.float32)
        self.filt_gyro = np.zeros(3, dtype=np.float32)

        self.push_steps_remaining = 0
        self.push_force = np.zeros(3, dtype=np.float64)
        self.push_z_offset = 0.0
        self.steps_since_push = 999
        self.next_push_step = 999
        self.calm_ep = False
        self.tilt_board_ep = False
        self.tilt_amp_deg = 0.0
        self.tilt_ang = 0.0
        self.tilt_freq = 0.35
        self.tilt_start = 20
        self.prev_dcm_err = 0.0

        self.floor_friction = 0.85
        self.slope_pitch_rad = 0.0
        self.slope_roll_rad = 0.0

    def set_command(self, vx: float = 0.0, vy: float = 0.0, wz: float = 0.0) -> None:
        self.cmd_vx = float(vx)
        self.cmd_vy = float(vy)
        self.cmd_wz = float(wz)
        self.manual_cmd = True
        self.vel_hist.clear()

    def _move_gate(self) -> float:
        mag = np.hypot(self.cmd_vx, self.cmd_vy) + 0.08 * abs(self.cmd_wz)
        return 1.0 if mag > 0.015 else 0.0

    def _filter_params(self, gate: float) -> tuple[float, float, float]:
        if gate > 0.5:
            return (self.spec_cfg.walk_action_lpf, self.spec_cfg.walk_imu_dz_rad, self.spec_cfg.walk_gyro_lpf)
        return (self.spec_cfg.stand_action_lpf, self.spec_cfg.stand_imu_dz_rad, self.spec_cfg.stand_gyro_lpf)

    def _resample_commands(self) -> None:
        if self.manual_cmd:
            return
        if self.mode == "stand_v5":
            self.cmd_vx, self.cmd_vy, self.cmd_wz = 0.0, 0.0, 0.0
            self.vel_hist.clear()
            return
        u = float(self.rng.random())
        if u < 0.12:
            self.cmd_vx, self.cmd_vy, self.cmd_wz = 0.0, 0.0, 0.0
        elif u < 0.42:
            self.cmd_vx = float(self.rng.uniform(0.05, 0.16))
            self.cmd_vy = float(self.rng.uniform(-0.02, 0.02))
            self.cmd_wz = float(self.rng.uniform(-0.20, 0.20))
        elif u < 0.62:
            self.cmd_vx = float(self.rng.uniform(-0.09, -0.04))
            self.cmd_vy = float(self.rng.uniform(-0.015, 0.015))
            self.cmd_wz = float(self.rng.uniform(-0.15, 0.15))
        elif u < 0.82:
            self.cmd_vx = float(self.rng.uniform(-0.02, 0.02))
            self.cmd_vy = float(self.rng.choice([-1.0, 1.0]) * self.rng.uniform(0.03, 0.07))
            self.cmd_wz = float(self.rng.uniform(-0.08, 0.08))
        else:
            self.cmd_vx = float(self.rng.uniform(-0.01, 0.05))
            self.cmd_vy = 0.0
            self.cmd_wz = float(self.rng.choice([-1.0, 1.0]) * self.rng.uniform(0.15, 0.35))
        self.vel_hist.clear()

    def apply_terrain(self, spec: str | dict) -> None:
        p = dict(TERRAIN_PRESETS_V5[spec]) if isinstance(spec, str) else dict(spec)
        self.floor_friction = float(p.get("friction", 0.85))
        self.model.geom_friction[self.floor_geom_id, 0] = self.floor_friction
        self.model.geom_friction[self.floor_geom_id, 1] = float(p.get("tors", 0.010))
        sr = p.get("solref", (0.004, 1.0))
        self.model.geom_solref[self.floor_geom_id, 0] = float(sr[0])
        self.model.geom_solref[self.floor_geom_id, 1] = float(sr[1])
        sp = float(np.radians(p.get("slope_p", 0.0)))
        sr_ang = float(np.radians(p.get("slope_r", 0.0)))
        self.slope_pitch_rad = sp
        self.slope_roll_rad = sr_ang
        cp, sp_h = np.cos(sp / 2), np.sin(sp / 2)
        cr, sr_h = np.cos(sr_ang / 2), np.sin(sr_ang / 2)
        self.model.geom_quat[self.floor_geom_id] = np.array(
            [cr * cp, cr * sp_h, sr_h * cp, -sr_h * sp_h], dtype=np.float64
        )

    def set_floor_tilt(self, pitch_deg: float, roll_deg: float) -> None:
        """Dynamically set floor tilt (deg) during an episode (balance-board / slope)."""
        sp = float(np.radians(pitch_deg))
        sr_ang = float(np.radians(roll_deg))
        self.slope_pitch_rad = sp
        self.slope_roll_rad = sr_ang
        cp, sp_h = np.cos(sp / 2), np.sin(sp / 2)
        cr, sr_h = np.cos(sr_ang / 2), np.sin(sr_ang / 2)
        self.model.geom_quat[self.floor_geom_id] = np.array(
            [cr * cp, cr * sp_h, sr_h * cp, -sr_h * sp_h], dtype=np.float64
        )

    def apply_push(
        self,
        force_x: float = 0.0,
        force_y: float = 0.0,
        duration_steps: int = 3,
        z_offset: float = 0.02,
    ) -> None:
        self.push_force = np.array([force_x, force_y, 0.0], dtype=np.float64)
        self.push_z_offset = float(z_offset)
        self.push_steps_remaining = int(duration_steps)
        self.steps_since_push = 0

    def apply_velocity_kick(self, dv_x: float, dv_y: float, dw_z: float = 0.0) -> None:
        self.data.qvel[0] += float(dv_x)
        self.data.qvel[1] += float(dv_y)
        self.data.qvel[5] += float(dw_z)
        self.steps_since_push = 0

    def _compute_kinematics(self) -> dict:
        mujoco.mj_subtreeVel(self.model, self.data)
        mat = self.data.site_xmat[self.imu_site_id].reshape(3, 3)
        fwd_xy = mat[:2, 0]
        fn = np.linalg.norm(fwd_xy)
        fwd_xy = fwd_xy / fn if fn > 1e-6 else np.array([0.0, -1.0])
        left_xy = np.array([-fwd_xy[1], fwd_xy[0]])

        v_fwd = float(np.dot(self.data.qvel[:2], fwd_xy))
        v_lat = float(np.dot(self.data.qvel[:2], left_xy))
        v_z = float(self.data.qvel[2])

        r_con, l_con = 0, 0
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            if (c.geom1 == self.floor_geom_id and c.geom2 == self.r_foot_geom_id) or \
               (c.geom2 == self.floor_geom_id and c.geom1 == self.r_foot_geom_id):
                r_con += 1
            elif (c.geom1 == self.floor_geom_id and c.geom2 == self.l_foot_geom_id) or \
                 (c.geom2 == self.floor_geom_id and c.geom1 == self.l_foot_geom_id):
                l_con += 1

        floor_n = self.data.geom_xmat[self.floor_geom_id].reshape(3, 3)[:, 2]
        rf_pos = self.data.geom_xpos[self.r_foot_geom_id]
        lf_pos = self.data.geom_xpos[self.l_foot_geom_id]
        clr_r = max(0.0, float(np.dot(rf_pos, floor_n)) - self.spec_cfg.foot_rest_z_m)
        clr_l = max(0.0, float(np.dot(lf_pos, floor_n)) - self.spec_cfg.foot_rest_z_m)
        torso_h = float(np.dot(self.data.qpos[:3], floor_n))

        rmat = self.data.geom_xmat[self.r_foot_geom_id].reshape(3, 3)
        lmat = self.data.geom_xmat[self.l_foot_geom_id].reshape(3, 3)
        r_tilt_sq = max(0.0, 1.0 - float(abs(np.dot(rmat[:, 1], floor_n))) ** 2)
        l_tilt_sq = max(0.0, 1.0 - float(abs(np.dot(lmat[:, 1], floor_n))) ** 2)

        v6r = np.zeros(6, dtype=np.float64)
        v6l = np.zeros(6, dtype=np.float64)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, self.r_foot_body_id, v6r, 0)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, self.l_foot_body_id, v6l, 0)
        slip_r_sq = float(v6r[3] ** 2 + v6r[4] ** 2)
        slip_l_sq = float(v6l[3] ** 2 + v6l[4] ** 2)

        foot_lat_sep = abs(float(np.dot(lf_pos[:2] - rf_pos[:2], left_xy)))

        com_xy = self.data.subtree_com[0][:2]
        com_vel_xy = self.data.subtree_linvel[0][:2]
        dcm_xy = com_xy + com_vel_xy / self.OMEGA_0
        support_xy = 0.5 * (rf_pos[:2] + lf_pos[:2])
        dcm_diff = dcm_xy - support_xy
        dcm_err_fwd = float(np.dot(dcm_diff, fwd_xy))
        dcm_err_lat = float(np.dot(dcm_diff, left_xy))

        return dict(
            fwd_xy=fwd_xy, left_xy=left_xy,
            v_fwd=v_fwd, v_lat=v_lat, v_z=v_z, torso_h=torso_h,
            r_con=r_con, l_con=l_con, clr_r=clr_r, clr_l=clr_l,
            r_tilt_sq=r_tilt_sq, l_tilt_sq=l_tilt_sq,
            slip_r_sq=slip_r_sq, slip_l_sq=slip_l_sq,
            foot_lat_sep=foot_lat_sep,
            dcm_err_fwd=dcm_err_fwd, dcm_err_lat=dcm_err_lat,
            com_speed=float(np.hypot(com_vel_xy[0], com_vel_xy[1])),
        )

    def _get_obs(self, kin: dict, true_tilt_sq: float, is_disturbed: bool) -> np.ndarray:
        gate = self._move_gate()
        cmd_obs = np.array([self.cmd_vx * 6.0, self.cmd_vy * 10.0, self.cmd_wz * 2.5], dtype=np.float32)
        clk_obs = np.array([np.sin(self.phase) * gate, np.cos(self.phase) * gate, gate], dtype=np.float32)
        actor_obs = np.concatenate([cmd_obs, clk_obs] + list(self.imu_hist) + list(self.act_hist)).astype(np.float32)

        qpos_err = (self.data.qpos[self.qpos_indices] - self.v5_base_qpos).astype(np.float32)
        qvel = self.data.qvel[self.qvel_indices].astype(np.float32)

        push_fwd = float(np.dot(self.push_force[:2], kin["fwd_xy"]))
        push_lat = float(np.dot(self.push_force[:2], kin["left_xy"]))
        com_z_off = float(self.act_sim.dr_com_offset[2]) * 50.0

        priv = np.concatenate([
            [(kin["torso_h"] - self.h_base) * 10.0],
            [kin["v_fwd"] * 4.0, kin["v_lat"] * 4.0, kin["v_z"] * 4.0],
            [kin["dcm_err_fwd"] * 10.0, kin["dcm_err_lat"] * 10.0, 1.0 if is_disturbed else 0.0],
            qpos_err * 5.0,
            qvel * 0.2,
            [min(kin["r_con"], 4) / 4.0, min(kin["l_con"], 4) / 4.0, kin["clr_r"] * 30.0, kin["clr_l"] * 30.0],
            [np.sqrt(kin["r_tilt_sq"]) * 5.0, np.sqrt(kin["l_tilt_sq"]) * 5.0],
            [np.sqrt(kin["slip_r_sq"]) * 5.0, np.sqrt(kin["slip_l_sq"]) * 5.0],
            [self.floor_friction, self.slope_pitch_rad * 20.0, self.slope_roll_rad * 20.0],
            [push_fwd / 10.0, push_lat / 10.0, self.push_force[2] / 10.0, self.push_z_offset * 20.0],
            self.act_sim.dr_summary(),
            [kin["foot_lat_sep"] * 10.0, true_tilt_sq * 10.0, com_z_off],
        ]).astype(np.float32)

        full = np.concatenate([actor_obs, priv]).astype(np.float32)
        return np.clip(full, -10.0, 10.0)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self.current_step = 0
        self.phase = 0.0
        self.next_resample_step = int(self.rng.integers(240, 380))
        self.push_steps_remaining = 0
        self.push_force[:] = 0.0
        self.push_z_offset = 0.0
        self.steps_since_push = 999
        u_ep = float(self.rng.random())
        if self.mode == "stand_v5" and self.push_training:
            self.calm_ep = (u_ep < 0.15)
            self.tilt_board_ep = (0.15 <= u_ep < 0.50)
            self.tilt_amp_deg = float(self.rng.uniform(6.0, 10.5) if self.curriculum_stage == 1 else self.rng.uniform(6.0, 12.5))
        elif self.mode != "stand_v5" and self.push_training:
            self.calm_ep = (u_ep < 0.15)
            self.tilt_board_ep = (0.15 <= u_ep < 0.35)
            self.tilt_amp_deg = float(self.rng.uniform(2.5, 4.0) if self.curriculum_stage == 1 else self.rng.uniform(3.0, 5.5))
        else:
            self.calm_ep = (u_ep < 0.15)
            self.tilt_board_ep = False
            self.tilt_amp_deg = 0.0
        self.tilt_ang = float(self.rng.uniform(0.0, 2.0 * np.pi))
        self.tilt_freq = float(self.rng.uniform(0.22, 0.48))
        self.tilt_start = int(self.rng.integers(15, 36))
        self.next_push_step = int(self.rng.integers(20, 45))

        self._resample_commands()
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[0] = 0.0
        self.data.qpos[1] = 0.0
        self.data.qpos[2] = self.spec_cfg.nominal_torso_z_m

        q_start = np.array(self.spec_cfg.q_nom_upright, dtype=np.float64)
        if self.domain_randomization and self.curriculum_stage == 2 and self.rng.random() < 0.25:
            rp = float(np.radians(self.rng.uniform(-5.0, 5.0)))
            rr = float(np.radians(self.rng.uniform(-5.0, 5.0)))
            qp = np.array([np.cos(rp / 2), np.sin(rp / 2), 0.0, 0.0], dtype=np.float64)
            qr = np.array([np.cos(rr / 2), 0.0, np.sin(rr / 2), 0.0], dtype=np.float64)
            qt = np.zeros(4, dtype=np.float64)
            mujoco.mju_mulQuat(qt, qp, qr)
            mujoco.mju_mulQuat(q_start, qt, q_start)
        self.data.qpos[3:7] = q_start

        noise = 0.020 if self.domain_randomization else 0.0
        init_q = self.v5_base_qpos + self.rng.uniform(-noise, noise, size=self.spec_cfg.num_joints)
        init_q = np.clip(init_q, self.spec_cfg.safe_rad_low, self.spec_cfg.safe_rad_high).astype(np.float32)
        self.data.qpos[self.qpos_indices] = init_q

        dr_level = 0.35 if self.curriculum_stage == 1 else 1.0
        if self.domain_randomization:
            u_surf = float(self.rng.random())
            if u_surf < 0.50:
                fric = float(self.rng.uniform(0.25 if self.curriculum_stage == 1 else 0.22, 0.50))
                tors = float(self.rng.uniform(0.003, 0.008))
                sr = (float(self.rng.uniform(0.003, 0.006)), 1.0)
            elif u_surf < 0.80:
                fric = float(self.rng.uniform(0.50, 1.05))
                tors = float(self.rng.uniform(0.007, 0.015))
                sr = (float(self.rng.uniform(0.004, 0.008)), 1.0)
            else:
                fric = float(self.rng.uniform(1.05, 1.35))
                tors = float(self.rng.uniform(0.012, 0.024))
                sr = (float(self.rng.uniform(0.010, 0.018)), float(self.rng.uniform(0.80, 1.0)))

            if self.curriculum_stage == 1:
                is_flat = self.rng.random() < 0.70
                sp = 0.0 if is_flat else float(self.rng.uniform(-1.5, 1.5))
                sroll = 0.0 if is_flat else float(self.rng.uniform(-1.5, 1.5))
            else:
                is_flat = self.rng.random() < 0.40
                sp = 0.0 if is_flat else float(self.rng.uniform(-3.5, 3.5))
                sroll = 0.0 if is_flat else float(self.rng.uniform(-3.5, 3.5))
            self.apply_terrain(dict(friction=fric, tors=tors, slope_p=sp, slope_r=sroll, solref=sr))
        else:
            self.apply_terrain("flat_good")

        if options and "terrain" in options:
            self.apply_terrain(options["terrain"])

        self.act_sim.reset(self.rng, self.domain_randomization, init_q, self.data, dr_level=dr_level)

        q_base_quant = self.spec_cfg.quantize_rad(self.v5_base_qpos)
        for _ in range(45):
            self.data.ctrl[self.actuator_ids] = q_base_quant
            mujoco.mj_step(self.model, self.data)
        self.h_base = float(self.data.qpos[2])

        self.smoothed_action[:] = 0.0
        self.prev_raw_action[:] = 0.0
        self.prev2_raw_action[:] = 0.0

        roll, pitch, gyro = self.act_sim.read_imu_obs(self.data, self.rng, self.dt, self.domain_randomization)
        _, dz, _ = self._filter_params(self._move_gate())
        self.filt_gyro = gyro.astype(np.float32).copy()
        imu_vec = np.array(
            [_dz(roll, dz) * 2.0, _dz(pitch, dz) * 2.0, self.filt_gyro[0] * 0.25, self.filt_gyro[1] * 0.25, self.filt_gyro[2] * 0.25],
            dtype=np.float32,
        )
        zeros_act = np.zeros(self.spec_cfg.num_joints, dtype=np.float32)
        self.imu_hist.clear()
        self.act_hist.clear()
        for _ in range(self.HIST_LEN):
            self.imu_hist.append(imu_vec.copy())
            self.act_hist.append(zeros_act.copy())
        self.vel_hist.clear()

        kin = self._compute_kinematics()
        self.prev_dcm_err = float(np.hypot(kin["dcm_err_fwd"], kin["dcm_err_lat"]))
        tr, tp = self.act_sim.read_true_imu_angles(self.data)
        return self._get_obs(kin, tr * tr + tp * tp, False), {}

    def _maybe_trigger_disturbance(self, gate: float) -> None:
        if not self.push_training or self.push_steps_remaining > 0:
            return
        if self.mode == "stand_v5" and gate < 0.5:
            if self.calm_ep or self.tilt_board_ep or self.current_step < self.next_push_step:
                return
            self.next_push_step = self.current_step + int(self.rng.integers(55, 86))
            if self.rng.random() < 0.55:
                ang = float(self.rng.choice([0.0, 0.5 * np.pi, np.pi, 1.5 * np.pi]))
            else:
                ang = float(self.rng.uniform(0.0, 2.0 * np.pi))

            p = float(self.rng.random())
            s = 0.85 if self.curriculum_stage == 1 else 1.0
            if p < 0.35:
                # Sustained slow hand-tipping push (0.60-1.30 s at chest/shoulder, survivable via yielding)
                fx = np.cos(ang) * float(self.rng.uniform(1.6, 3.0 * s))
                fy = np.sin(ang) * float(self.rng.uniform(1.2, 2.2 * s))
                dur = int(self.rng.integers(12, 27))
                self.apply_push(fx, fy, duration_steps=dur, z_offset=float(self.rng.uniform(0.02, 0.07)))
            elif p < 0.70:
                # Medium/strong shove
                fx = np.cos(ang) * float(self.rng.uniform(4.5, 9.0 * s))
                fy = np.sin(ang) * float(self.rng.uniform(3.2, 6.0 * s))
                self.apply_push(fx, fy, duration_steps=int(self.rng.integers(2, 6)),
                                z_offset=float(self.rng.uniform(0.0, 0.06)))
            elif p < 0.85:
                # Quick slap
                mag = float(self.rng.uniform(6.0, 9.5 * s))
                self.apply_push(np.cos(ang) * mag, np.sin(ang) * mag, duration_steps=int(self.rng.integers(1, 3)),
                                z_offset=float(self.rng.uniform(0.01, 0.05)))
            else:
                # Velocity kick
                dv = float(self.rng.uniform(0.24, 0.45 * s))
                dw = float(self.rng.uniform(-0.5, 0.5))
                self.apply_velocity_kick(np.cos(ang) * dv, np.sin(ang) * dv, dw)
        else:
            if self.calm_ep:
                return
            prob = 0.010 if self.curriculum_stage == 1 else 0.016
            if self.rng.random() >= prob:
                return
            ang = float(self.rng.uniform(0.0, 2.0 * np.pi))
            p = float(self.rng.random())
            if p < 0.60:
                mag = float(self.rng.uniform(2.0, 4.2) if self.curriculum_stage == 1 else self.rng.uniform(2.5, 5.8))
                self.apply_push(np.cos(ang) * mag, np.sin(ang) * mag, duration_steps=int(self.rng.integers(2, 5)),
                                z_offset=float(self.rng.uniform(0.0, 0.05)))
            elif p < 0.85:
                mag = float(self.rng.uniform(1.2, 2.0))
                self.apply_push(np.cos(ang) * mag, np.sin(ang) * mag, duration_steps=int(self.rng.integers(10, 19)),
                                z_offset=float(self.rng.uniform(0.02, 0.06)))
            else:
                dv = float(self.rng.uniform(0.14, 0.26))
                self.apply_velocity_kick(np.cos(ang) * dv, np.sin(ang) * dv, float(self.rng.uniform(-0.3, 0.3)))

    def step(self, action):
        self.current_step += 1
        raw_action = np.clip(action, -1.0, 1.0).astype(np.float32)

        gate = self._move_gate()
        act_lpf, dz, glpf = self._filter_params(gate)
        applied_action = (act_lpf * self.smoothed_action + (1.0 - act_lpf) * raw_action).astype(np.float32)
        self.smoothed_action = applied_action.copy()

        if gate > 0.5:
            speed = np.hypot(self.cmd_vx, self.cmd_vy)
            step_freq = 0.90 + 0.25 * float(np.clip(speed / 0.16, 0.0, 1.0))
            self.phase = float((self.phase + 2.0 * np.pi * step_freq * self.dt) % (2.0 * np.pi))
        else:
            self.phase = 0.0

        if not self.manual_cmd and self.mode != "stand_v5" and self.current_step >= self.next_resample_step:
            if gate < 0.5 or abs(np.sin(self.phase)) < 0.25:
                self._resample_commands()
                self.next_resample_step = self.current_step + int(self.rng.integers(240, 380))

        if self.tilt_board_ep and self.current_step >= self.tilt_start:
            tau = (self.current_step - self.tilt_start) * self.dt
            ramp = min(1.0, (self.current_step - self.tilt_start) / 20.0)
            wave = float(np.clip(1.4 * np.sin(2.0 * np.pi * self.tilt_freq * tau), -1.0, 1.0)) * ramp
            self.set_floor_tilt(
                self.tilt_amp_deg * float(np.cos(self.tilt_ang)) * wave,
                self.tilt_amp_deg * float(np.sin(self.tilt_ang)) * wave,
            )

        self._maybe_trigger_disturbance(gate)

        # Pure RL target: zero hardcoded stand_prior or gait_reference!
        target_qpos = self.v5_base_qpos + applied_action * self.v5_action_scale
        self.act_sim.start_command(target_qpos)

        pushing_now = self.push_steps_remaining > 0
        if pushing_now:
            self.push_steps_remaining -= 1
            self.steps_since_push = 0
        else:
            self.steps_since_push += 1

        zero_torque = np.zeros(3, dtype=np.float64)
        for _ in range(self.substeps):
            self.data.qfrc_applied[:] = 0.0
            if pushing_now:
                pt = self.data.xpos[self.torso_body_id].copy()
                pt[2] += self.push_z_offset
                mujoco.mj_applyFT(
                    self.model, self.data, self.push_force, zero_torque,
                    pt, self.torso_body_id, self.data.qfrc_applied,
                )
            self.act_sim.step_substep(self.data, apply_quantized=True)
            mujoco.mj_step(self.model, self.data)
        self.data.qfrc_applied[:] = 0.0
        if not pushing_now:
            self.push_force[:] = 0.0

        roll_obs, pitch_obs, gyro_obs = self.act_sim.read_imu_obs(
            self.data, self.rng, self.dt, self.domain_randomization
        )
        self.filt_gyro = (glpf * self.filt_gyro + (1.0 - glpf) * gyro_obs).astype(np.float32)
        imu_vec = np.array(
            [
                _dz(roll_obs, dz) * 2.0,
                _dz(pitch_obs, dz) * 2.0,
                self.filt_gyro[0] * 0.25,
                self.filt_gyro[1] * 0.25,
                self.filt_gyro[2] * 0.25,
            ],
            dtype=np.float32,
        )
        self.imu_hist.append(imu_vec)
        self.act_hist.append(applied_action.copy())

        true_roll, true_pitch = self.act_sim.read_true_imu_angles(self.data)
        true_tilt_sq = true_roll * true_roll + true_pitch * true_pitch
        true_tilt_deg = float(np.degrees(np.sqrt(true_tilt_sq)))
        true_gyro = self.data.sensordata[self.gyro_adr : self.gyro_adr + 3]
        yaw_rate = float(true_gyro[2])
        qpos = self.data.qpos[self.qpos_indices]
        torques = self.data.actuator_force[self.actuator_ids]

        kin = self._compute_kinematics()
        self.vel_hist.append((kin["v_fwd"], kin["v_lat"], yaw_rate))
        n_vh = len(self.vel_hist)
        avg_vf = sum(v[0] for v in self.vel_hist) / n_vh
        avg_vy = sum(v[1] for v in self.vel_hist) / n_vh
        avg_wz = sum(v[2] for v in self.vel_hist) / n_vh

        torso_h = kin["torso_h"]
        dcm_err_sq = kin["dcm_err_fwd"] ** 2 + kin["dcm_err_lat"] ** 2
        dcm_err = float(np.sqrt(dcm_err_sq))
        dcm_progress = self.prev_dcm_err - dcm_err
        self.prev_dcm_err = dcm_err

        da_sq = float(np.sum(np.square(raw_action - self.prev_raw_action)))
        dda_sq = float(np.sum(np.square(raw_action - 2.0 * self.prev_raw_action + self.prev2_raw_action)))
        self.prev2_raw_action = self.prev_raw_action.copy()
        self.prev_raw_action = raw_action.copy()
        push_active = pushing_now or (self.steps_since_push < 25)
        disturbed = push_active or (true_tilt_deg >= 4.5) or (dcm_err >= 0.024) or (kin["com_speed"] >= 0.045)

        cur_clr_cm = max(kin["clr_r"], kin["clr_l"]) * 100.0
        drag_now = (kin["r_con"] > 0 and kin["l_con"] > 0)
        is_ds = drag_now

        if gate < 0.5:
            board_tilted = (abs(self.slope_pitch_rad) > 0.025) or (abs(self.slope_roll_rad) > 0.025)
            calm_w = 0.0 if (push_active or board_tilted) else float(np.exp(-40.0 * true_tilt_sq) * np.exp(-30.0 * dcm_err_sq))
            q_human = _compute_human_balance_target(
                self.v5_base_qpos, true_roll, true_pitch, float(true_gyro[0]), float(true_gyro[1])
            )
            react_w = 0.0 if (dcm_err > 0.042) else 1.0

            r_upright = (
                3.2 * float(np.exp(-16.0 * true_tilt_sq))
                + 0.7 * float(np.exp(-35.0 * (torso_h - (self.h_base - 0.012 * (1.0 - calm_w))) ** 2))
            )
            r_dcm = (
                3.2 * float(np.exp(-dcm_err_sq / (0.030 ** 2)))
                + (1.0 - calm_w) * 2.2 * float(np.clip(dcm_progress / 0.015, -1.0, 1.5))
            )
            r_pose = 3.5 * react_w * float(np.exp(-4.0 * np.sum(np.square(qpos - q_human))))
            r_still = (
                1.0 * calm_w * float(np.exp(-(kin["v_fwd"] ** 2 + kin["v_lat"] ** 2) / (0.030 ** 2)))
                + 0.4 * calm_w * float(np.exp(-(yaw_rate ** 2) / (0.15 ** 2)))
            )
            r_feet = 0.5 * calm_w * 0.5 * (min(kin["r_con"], 4) / 4.0 + min(kin["l_con"], 4) / 4.0)
            if dcm_err > 0.036 and ((kin["r_con"] > 0) != (kin["l_con"] > 0)):
                r_step = 1.2 * float(np.clip(max(kin["clr_r"], kin["clr_l"]) / 0.015, 0.0, 1.0))
            else:
                r_step = 0.0
            r_smooth = -(0.008 + 0.14 * calm_w) * da_sq - (0.003 + 0.05 * calm_w) * dda_sq - 0.015 * calm_w * float(np.sum(np.square(raw_action)))
            r_torque = -0.004 * calm_w * float(np.sum(np.square(torques)))
            r_wobble = -0.020 * calm_w * float(true_gyro[0] ** 2 + true_gyro[1] ** 2)

            r_alive = 2.0
            r_sep = -4.0 * max(0.0, 0.072 - kin["foot_lat_sep"])
            r_foot_flat = 0.0 if (dcm_err > 0.036) else (-0.25 * (kin["r_tilt_sq"] + kin["l_tilt_sq"]))
            reward = float(
                r_upright + r_pose + r_still + r_feet + r_dcm + r_step
                + r_smooth + r_wobble + r_alive + r_torque + r_sep + r_foot_flat
            )
        else:
            walk_disturbed = push_active or (true_tilt_deg >= 6.5) or (abs(self.slope_pitch_rad) > 0.03) or (abs(self.slope_roll_rad) > 0.03)
            q_walk_ref = compute_v5_reactive_walk_target(
                self.v5_base_qpos, self.phase, self.cmd_vx, self.cmd_vy, self.cmd_wz, gate,
                true_roll, true_pitch, float(true_gyro[0]), float(true_gyro[1]), bal_w=0.80,
            )

            lin_err = float(np.hypot(avg_vf - self.cmd_vx, 1.5 * (avg_vy - self.cmd_vy)))
            r_lin = 6.0 * float(np.exp(-(lin_err ** 2) / (0.022 ** 2))) + 2.0 * float(np.exp(-lin_err / 0.055))
            cmd_speed = float(np.hypot(self.cmd_vx, self.cmd_vy))
            v_proj = (avg_vf * self.cmd_vx + avg_vy * self.cmd_vy) / cmd_speed if cmd_speed > 0.01 else 0.0
            r_prog = 2.5 * float(np.clip(v_proj / cmd_speed, -0.5, 1.2)) if cmd_speed > 0.01 else 0.0
            yaw_err = abs(avg_wz - self.cmd_wz)
            r_yaw = (
                (5.0 * float(np.exp(-(yaw_err ** 2) / (0.10 ** 2))) + 2.8 * float(np.clip(avg_wz / self.cmd_wz, -0.5, 1.2)))
                if abs(self.cmd_wz) > 0.08
                else (1.2 * float(np.exp(-(yaw_err ** 2) / (0.08 ** 2))) - 1.5 * float(yaw_err ** 2))
            )
            r_drift = (-3.0 * (avg_vy ** 2) if abs(self.cmd_vy) < 0.01 else 0.0) + (-2.0 * (avg_vf ** 2) if abs(self.cmd_vx) < 0.01 else 0.0)

            pm = self.phase
            delta = np.pi * 0.10
            is_ds = (pm < delta) or (np.pi - delta < pm < np.pi + delta) or (pm > 2.0 * np.pi - delta)
            if push_active or true_tilt_deg >= 9.0:
                r_feet = 0.0
                r_slip = 0.0
                cur_clr_cm = max(kin["clr_r"], kin["clr_l"]) * 100.0
                drag_now = False
            elif is_ds:
                r_feet = 0.25 if (kin["r_con"] > 0 and kin["l_con"] > 0) else 0.0
                r_slip = -0.6 * (kin["slip_r_sq"] + kin["slip_l_sq"])
                drag_now = False
            elif pm < np.pi:
                r_feet = (1.2 + 2.0 * float(np.clip(kin["clr_l"] / 0.018, 0.0, 1.0))) if (kin["r_con"] > 0 and kin["l_con"] == 0) else -0.55
                r_slip = -1.2 * kin["slip_r_sq"] if kin["r_con"] > 0 else 0.0
                cur_clr_cm = kin["clr_l"] * 100.0
                drag_now = kin["l_con"] > 0
            else:
                r_feet = (1.2 + 2.0 * float(np.clip(kin["clr_r"] / 0.018, 0.0, 1.0))) if (kin["l_con"] > 0 and kin["r_con"] == 0) else -0.55
                r_slip = -1.2 * kin["slip_l_sq"] if kin["l_con"] > 0 else 0.0
                cur_clr_cm = kin["clr_r"] * 100.0
                drag_now = kin["r_con"] > 0

            r_style = 0.0 if (true_tilt_deg >= 14.0) else (1.6 * float(np.exp(-2.8 * np.sum(np.square(qpos - q_walk_ref)))))
            r_upright = 2.2 * float(np.exp(-16.0 * true_tilt_sq)) + 0.6 * float(np.exp(-40.0 * (torso_h - self.h_base) ** 2))
            r_smooth = -(0.006 if walk_disturbed else 0.014) * da_sq - (0.002 if walk_disturbed else 0.005) * dda_sq - 0.003 * float(np.sum(np.square(torques)))
            r_sep = -4.5 * max(0.0, 0.074 - kin["foot_lat_sep"])
            r_foot_flat = 0.0 if walk_disturbed else (-0.45 * (kin["r_tilt_sq"] + kin["l_tilt_sq"]))
            reward = float(r_lin + r_prog + r_yaw + r_drift + r_feet + r_slip + r_style + r_upright + r_smooth + r_sep + r_foot_flat + 1.5)

        terminated = False
        if torso_h < 0.155 or true_tilt_sq > 0.65:
            terminated = True
            reward -= 100.0

        truncated = self.current_step >= self.max_episode_steps
        obs = self._get_obs(kin, true_tilt_sq, disturbed)

        target_deg = self.spec_cfg.rad_to_clamped_deg(target_qpos)
        max_delta_deg = float(np.max(np.abs(target_deg - self.spec_cfg.factory_stand_deg)))
        root_drift_m = float(np.hypot(self.data.qpos[0], self.data.qpos[1]))

        info = {
            "torso_z": torso_h,
            "torso_x": float(self.data.qpos[0]),
            "torso_y": float(self.data.qpos[1]),
            "v_forward": kin["v_fwd"],
            "v_lateral": kin["v_lat"],
            "yaw_rate": yaw_rate,
            "roll_deg": float(np.degrees(true_roll)),
            "pitch_deg": float(np.degrees(true_pitch)),
            "tilt_deg": true_tilt_deg,
            "clearance_cm": float(cur_clr_cm),
            "clr_r_cm": float(kin["clr_r"] * 100.0),
            "clr_l_cm": float(kin["clr_l"] * 100.0),
            "foot_slip": float(np.sqrt(kin["slip_r_sq"] if kin["r_con"] > 0 else 0.0) + np.sqrt(kin["slip_l_sq"] if kin["l_con"] > 0 else 0.0)),
            "r_contact": int(kin["r_con"]),
            "l_contact": int(kin["l_con"]),
            "max_joint_delta_deg": max_delta_deg,
            "root_drift_m": root_drift_m,
            "drag_now": bool(drag_now),
            "is_ds": bool(is_ds),
            "is_disturbed": bool(disturbed),
            "dcm_err": dcm_err,
        }
        return obs, reward, terminated, truncated, info
