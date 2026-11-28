"""Unified Whole-Body Asymmetric Actor-Critic Environment for Goliath1S (Standing + Push Recovery + Omnidirectional Walking).

Architecture:
- ONE policy handles crisp standing balance, compliant push absorption + DCM protective stepping,
  and omnidirectional walking (fwd, bwd, lateral strafe, turning) with contralateral arm swing.
- Actor obs (111-dim, 100% ESP32-realizable):
    [0..3]    [cmd_vx*8, cmd_vy*14, cmd_wz*2.5]
    [3..6]    [sin(phase)*gate, cos(phase)*gate, gate]
    [6..31]   5-step FLU IMU history (oldest->newest): [roll*2, pitch*2, gx*0.25, gy*0.25, gz*0.25] x 5
    [31..111] 5-step raw action history (oldest->newest): a_{t-5}..a_{t-1} x 16
- Critic privileged obs (65-dim, total 176-dim):
    torso_h_err(1), body_lin_vel(3), dcm_err_and_disturbed(3), qpos_err(16), qvel(16),
    foot_con_and_clr(4), foot_tilt(2), foot_slip(2), terrain(3), body_push(4),
    dr_summary(8), foot_sep_tilt_comz(3).
"""

from __future__ import annotations

from collections import deque
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import mujoco

from sim.robot_config import RobotSpec, load_robot_spec, DEFAULT_XML_PATH
from sim.actuator_model import ActuatorAndImuSim
from sim.gait_reference import compute_reference_qpos, compute_stand_base, compute_stand_prior


TERRAIN_PRESETS = {
    "flat_good":    dict(friction=0.85, tors=0.010, slope_p=0.0, slope_r=0.0, solref=(0.004, 1.0)),
    "plastic_low":  dict(friction=0.28, tors=0.004, slope_p=0.0, slope_r=0.0, solref=(0.004, 1.0)),
    "tile_low":     dict(friction=0.42, tors=0.006, slope_p=0.0, slope_r=0.0, solref=(0.005, 1.0)),
    "carpet":       dict(friction=1.25, tors=0.018, slope_p=0.0, slope_r=0.0, solref=(0.014, 0.9)),
    "slope_fwd_p2": dict(friction=0.85, tors=0.010, slope_p=+2.0, slope_r=0.0, solref=(0.004, 1.0)),
    "slope_fwd_n2": dict(friction=0.85, tors=0.010, slope_p=-2.0, slope_r=0.0, solref=(0.004, 1.0)),
    "slope_lat_p2": dict(friction=0.85, tors=0.010, slope_p=0.0, slope_r=+2.0, solref=(0.004, 1.0)),
    "slope_lat_n2": dict(friction=0.85, tors=0.010, slope_p=0.0, slope_r=-2.0, solref=(0.004, 1.0)),
}


class GoliathUnifiedEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 20}

    HIST_LEN = 5
    ACTOR_OBS_DIM = 3 + 3 + HIST_LEN * 5 + HIST_LEN * 16  # 111
    PRIV_OBS_DIM = 65
    TOTAL_OBS_DIM = ACTOR_OBS_DIM + PRIV_OBS_DIM  # 176
    OMEGA_0 = float(np.sqrt(9.81 / 0.24))

    def __init__(
        self,
        model_path: str | None = None,
        render_mode: str | None = None,
        max_episode_steps: int = 600,
        push_training: bool = True,
        domain_randomization: bool = True,
        curriculum_stage: int = 2,
        mode: str = "unified",
    ):
        super().__init__()
        self.spec_cfg: RobotSpec = load_robot_spec()
        self.model_path = str(model_path or DEFAULT_XML_PATH)
        self.render_mode = render_mode
        self.max_episode_steps = int(max_episode_steps)
        self.push_training = bool(push_training)
        self.domain_randomization = bool(domain_randomization)
        self.curriculum_stage = int(curriculum_stage)
        self.mode = str(mode)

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
        self.r_foot_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "collision_rightleg1link")
        self.l_foot_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "collision_leftleg1link")
        self.r_foot_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "rightleg1link")
        self.l_foot_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "leftleg1link")

        self.act_sim = ActuatorAndImuSim(
            self.spec_cfg, self.model, self.actuator_ids, self.joint_ids,
            self.imu_site_id, self.gyro_adr, self.sim_dt,
        )

        obs_high = np.ones(self.TOTAL_OBS_DIM, dtype=np.float32) * 10.0
        self.observation_space = spaces.Box(low=-obs_high, high=obs_high, dtype=np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(self.spec_cfg.num_joints,), dtype=np.float32)

        self.rng = np.random.default_rng(42)
        self.current_step = 0
        self.phase = 0.0
        self.next_resample_step = 180

        self.cmd_vx = 0.0
        self.cmd_vy = 0.0
        self.cmd_wz = 0.0
        self.manual_cmd = False

        self.imu_hist: deque[np.ndarray] = deque(maxlen=self.HIST_LEN)
        self.act_hist: deque[np.ndarray] = deque(maxlen=self.HIST_LEN)
        self.prev2_action = np.zeros(self.spec_cfg.num_joints, dtype=np.float32)
        self.vel_hist: deque[tuple[float, float, float]] = deque(maxlen=22)

        self.push_steps_remaining = 0
        self.push_force = np.zeros(3, dtype=np.float64)
        self.push_z_offset = 0.0
        self.steps_since_push = 999
        self.next_stand_push_step = 999
        self.calm_stand_ep = False

        self.floor_friction = 0.85
        self.slope_pitch_rad = 0.0
        self.slope_roll_rad = 0.0
        self.viewer = None

    def set_command(self, vx: float = 0.0, vy: float = 0.0, wz: float = 0.0) -> None:
        self.cmd_vx = float(vx)
        self.cmd_vy = float(vy)
        self.cmd_wz = float(wz)
        self.manual_cmd = True
        self.vel_hist.clear()

    def _move_gate(self) -> float:
        mag = np.hypot(self.cmd_vx, self.cmd_vy) + 0.08 * abs(self.cmd_wz)
        return 1.0 if mag > 0.015 else 0.0

    def _resample_commands(self) -> None:
        if self.manual_cmd:
            return
        if self.mode == "stand_only":
            self.cmd_vx, self.cmd_vy, self.cmd_wz = 0.0, 0.0, 0.0
            self.vel_hist.clear()
            return
        u = float(self.rng.random())
        if self.mode == "walk_only":
            if u < 0.10:
                self.cmd_vx, self.cmd_vy, self.cmd_wz = 0.0, 0.0, 0.0
            elif u < 0.30:
                self.cmd_vx = float(self.rng.uniform(0.04, 0.16))
                self.cmd_vy = float(self.rng.uniform(-0.02, 0.02))
                self.cmd_wz = float(self.rng.uniform(-0.20, 0.20))
            elif u < 0.52:
                self.cmd_vx = float(self.rng.uniform(-0.09, -0.04))
                self.cmd_vy = float(self.rng.uniform(-0.015, 0.015))
                self.cmd_wz = float(self.rng.uniform(-0.15, 0.15))
            elif u < 0.77:
                self.cmd_vx = float(self.rng.uniform(-0.02, 0.02))
                self.cmd_vy = float(self.rng.choice([-1.0, 1.0]) * self.rng.uniform(0.03, 0.065))
                self.cmd_wz = float(self.rng.uniform(-0.08, 0.08))
            else:
                self.cmd_vx = float(self.rng.uniform(-0.01, 0.05))
                self.cmd_vy = 0.0
                self.cmd_wz = float(self.rng.choice([-1.0, 1.0]) * self.rng.uniform(0.15, 0.35))
            self.vel_hist.clear()
            return
        if u < 0.30:
            # Standstill + dynamic push recovery
            self.cmd_vx, self.cmd_vy, self.cmd_wz = 0.0, 0.0, 0.0
        elif u < 0.48:
            # Forward walking
            self.cmd_vx = float(self.rng.uniform(0.04, 0.16))
            self.cmd_vy = float(self.rng.uniform(-0.02, 0.02))
            self.cmd_wz = float(self.rng.uniform(-0.25, 0.25))
        elif u < 0.66:
            # Backward walking
            self.cmd_vx = float(self.rng.uniform(-0.10, -0.04))
            self.cmd_vy = float(self.rng.uniform(-0.015, 0.015))
            self.cmd_wz = float(self.rng.uniform(-0.15, 0.15))
        elif u < 0.83:
            # Turning in place / gentle arc
            self.cmd_vx = float(self.rng.uniform(-0.02, 0.06))
            self.cmd_vy = 0.0
            self.cmd_wz = float(self.rng.choice([-1.0, 1.0]) * self.rng.uniform(0.20, 0.45))
        else:
            # Lateral strafe
            self.cmd_vx = float(self.rng.uniform(-0.02, 0.03))
            self.cmd_vy = float(self.rng.choice([-1.0, 1.0]) * self.rng.uniform(0.03, 0.07))
            self.cmd_wz = float(self.rng.uniform(-0.10, 0.10))
        self.vel_hist.clear()

    def apply_terrain(self, spec: str | dict) -> None:
        p = dict(TERRAIN_PRESETS[spec]) if isinstance(spec, str) else dict(spec)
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

        # Divergent Component of Motion (Capture Point) error in body FLU coords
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
        )

    def _get_obs(self, kin: dict, true_tilt_sq: float, is_disturbed: bool) -> np.ndarray:
        gate = self._move_gate()
        cmd_obs = np.array([self.cmd_vx * 8.0, self.cmd_vy * 14.0, self.cmd_wz * 2.5], dtype=np.float32)
        clk_obs = np.array([np.sin(self.phase) * gate, np.cos(self.phase) * gate, gate], dtype=np.float32)
        actor_obs = np.concatenate([cmd_obs, clk_obs] + list(self.imu_hist) + list(self.act_hist)).astype(np.float32)

        qpos_err = (self.data.qpos[self.qpos_indices] - self.spec_cfg.nominal_qpos).astype(np.float32)
        qvel = self.data.qvel[self.qvel_indices].astype(np.float32)

        push_fwd = float(np.dot(self.push_force[:2], kin["fwd_xy"]))
        push_lat = float(np.dot(self.push_force[:2], kin["left_xy"]))
        com_z_off = float(self.act_sim.dr_com_offset[2]) * 50.0

        priv = np.concatenate([
            [(kin["torso_h"] - self.spec_cfg.nominal_torso_z_m) * 10.0],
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
        self.next_resample_step = int(self.rng.integers(280, 420)) if self.mode == "walk_only" else int(self.rng.integers(150, 260))
        self.push_steps_remaining = 0
        self.push_force[:] = 0.0
        self.push_z_offset = 0.0
        self.steps_since_push = 999
        self.calm_stand_ep = bool(self.rng.random() < (0.15 if self.mode == "stand_only" else 0.18))
        self.next_stand_push_step = int(self.rng.integers(15, 36))

        self._resample_commands()
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[0] = 0.0
        self.data.qpos[1] = 0.0
        self.data.qpos[2] = self.spec_cfg.nominal_torso_z_m
        self.data.qpos[3:7] = self.spec_cfg.q_nom_upright

        noise = 0.015 if self.domain_randomization else 0.0
        init_q = self.spec_cfg.nominal_qpos + self.rng.uniform(-noise, noise, size=self.spec_cfg.num_joints)
        init_q = np.clip(init_q, self.spec_cfg.safe_rad_low, self.spec_cfg.safe_rad_high).astype(np.float32)
        self.data.qpos[self.qpos_indices] = init_q

        dr_level = (0.20 if self.mode == "walk_only" else 0.50) if self.curriculum_stage == 1 else 1.0
        if self.domain_randomization:
            if self.curriculum_stage == 1:
                if self.mode == "walk_only":
                    is_flat = self.rng.random() < 0.85
                    sp = 0.0 if is_flat else float(self.rng.uniform(-0.8, 0.8))
                    sr = 0.0 if is_flat else float(self.rng.uniform(-0.8, 0.8))
                    self.apply_terrain(dict(
                        friction=float(self.rng.uniform(0.65, 1.15)),
                        tors=float(self.rng.uniform(0.008, 0.016)),
                        slope_p=sp,
                        slope_r=sr,
                        solref=(float(self.rng.uniform(0.004, 0.008)), float(self.rng.uniform(0.90, 1.10))),
                    ))
                else:
                    is_flat = self.rng.random() < 0.70
                    sp = 0.0 if is_flat else float(self.rng.uniform(-1.5, 1.5))
                    sr = 0.0 if is_flat else float(self.rng.uniform(-1.5, 1.5))
                    self.apply_terrain(dict(
                        friction=float(self.rng.uniform(0.50, 1.30)),
                        tors=float(self.rng.uniform(0.006, 0.020)),
                        slope_p=sp,
                        slope_r=sr,
                        solref=(float(self.rng.uniform(0.004, 0.012)), float(self.rng.uniform(0.85, 1.15))),
                    ))
            else:
                is_flat = self.rng.random() < 0.30
                sp = 0.0 if is_flat else float(self.rng.uniform(-4.0, 4.0))
                sr = 0.0 if is_flat else float(self.rng.uniform(-4.0, 4.0))
                self.apply_terrain(dict(
                    friction=float(self.rng.uniform(0.25, 1.50)),
                    tors=float(self.rng.uniform(0.002, 0.030)),
                    slope_p=sp,
                    slope_r=sr,
                    solref=(float(self.rng.uniform(0.003, 0.020)), float(self.rng.uniform(0.75, 1.25))),
                ))
        else:
            self.apply_terrain("flat_good")

        if options and "terrain" in options:
            self.apply_terrain(options["terrain"])

        self.act_sim.reset(self.rng, self.domain_randomization, init_q, self.data, dr_level=dr_level)

        q_nom_quant = self.spec_cfg.quantize_rad(self.spec_cfg.nominal_qpos)
        for _ in range(50):
            self.data.ctrl[self.actuator_ids] = q_nom_quant
            mujoco.mj_step(self.model, self.data)

        roll, pitch, gyro = self.act_sim.read_imu_obs(self.data, self.rng, self.dt, self.domain_randomization)
        imu_vec = np.array([roll * 2.0, pitch * 2.0, gyro[0] * 0.25, gyro[1] * 0.25, gyro[2] * 0.25], dtype=np.float32)
        zeros_act = np.zeros(self.spec_cfg.num_joints, dtype=np.float32)
        self.imu_hist.clear()
        self.act_hist.clear()
        for _ in range(self.HIST_LEN):
            self.imu_hist.append(imu_vec.copy())
            self.act_hist.append(zeros_act.copy())
        self.prev2_action = zeros_act.copy()
        self.vel_hist.clear()

        kin = self._compute_kinematics()
        tr, tp = self.act_sim.read_true_imu_angles(self.data)
        return self._get_obs(kin, tr * tr + tp * tp, False), {}

    def _maybe_trigger_disturbance(self, gate: float) -> None:
        if not self.push_training or self.push_steps_remaining > 0:
            return
        if gate < 0.5:
            if self.calm_stand_ep or self.current_step < self.next_stand_push_step:
                return
            if self.mode == "stand_only":
                self.next_stand_push_step = self.current_step + int(self.rng.integers(45, 76))
                if self.rng.random() < 0.55:
                    ang = float(self.rng.choice([0.0, 0.5 * np.pi, np.pi, 1.5 * np.pi]))
                else:
                    ang = float(self.rng.uniform(0.0, 2.0 * np.pi))
                p = float(self.rng.random())
                if p < 0.75:
                    max_lat = 9.0 if self.curriculum_stage == 1 else 10.5
                    max_sag = 6.5 if self.curriculum_stage == 1 else 7.5
                    amp = float(self.rng.uniform(0.60, 1.0))
                    dur = int(self.rng.integers(2, 4)) if self.curriculum_stage == 1 else int(self.rng.integers(2, 5))
                    self.apply_push(
                        np.cos(ang) * max_lat * amp,
                        np.sin(ang) * max_sag * amp,
                        duration_steps=dur,
                        z_offset=float(self.rng.uniform(-0.02, 0.07)),
                    )
                elif p < 0.85:
                    mag = float(self.rng.uniform(8.0, 11.0))
                    self.apply_push(
                        np.cos(ang) * mag,
                        np.sin(ang) * mag,
                        duration_steps=1,
                        z_offset=float(self.rng.uniform(0.01, 0.05)),
                    )
                else:
                    max_dv = 0.42 if self.curriculum_stage == 1 else 0.50
                    dv = float(self.rng.uniform(0.22, max_dv))
                    dw = float(self.rng.uniform(-0.5, 0.5))
                    self.apply_velocity_kick(np.cos(ang) * dv, np.sin(ang) * dv, dw)
                return
            if self.mode == "walk_only":
                self.next_stand_push_step = self.current_step + int(self.rng.integers(80, 140))
                ang = float(self.rng.uniform(0.0, 2.0 * np.pi))
                mag = float(self.rng.uniform(2.0, 4.0))
                self.apply_push(
                    np.cos(ang) * mag,
                    np.sin(ang) * mag,
                    duration_steps=int(self.rng.integers(2, 4)),
                    z_offset=float(self.rng.uniform(0.0, 0.04)),
                )
                return
            self.next_stand_push_step = self.current_step + int(self.rng.integers(38, 68))
            if self.rng.random() < 0.30:
                ang = float(self.rng.choice([0.0, 0.5 * np.pi, np.pi, 1.5 * np.pi]))
            else:
                ang = float(self.rng.uniform(0.0, 2.0 * np.pi))
            if self.rng.random() < 0.75:
                max_lat = 9.0 if self.curriculum_stage == 1 else 10.0
                max_sag = 6.2 if self.curriculum_stage == 1 else 7.2
                amp = float(self.rng.uniform(0.55, 1.0))
                dur = int(self.rng.integers(2, 4)) if self.curriculum_stage == 1 else int(self.rng.integers(2, 5))
                self.apply_push(
                    np.cos(ang) * max_lat * amp,
                    np.sin(ang) * max_sag * amp,
                    duration_steps=dur,
                    z_offset=float(self.rng.uniform(-0.02, 0.06)),
                )
            else:
                max_dv = 0.38 if self.curriculum_stage == 1 else 0.45
                dv = float(self.rng.uniform(0.12, max_dv))
                dw = float(self.rng.uniform(-0.4, 0.4))
                self.apply_velocity_kick(np.cos(ang) * dv, np.sin(ang) * dv, dw)
        else:
            if self.mode == "walk_only":
                prob = 0.012 if self.curriculum_stage == 1 else 0.018
            else:
                prob = 0.010 if self.curriculum_stage == 1 else 0.016
            if self.rng.random() >= prob:
                return
            ang = float(self.rng.uniform(0.0, 2.0 * np.pi))
            if self.rng.random() < 0.75:
                max_f = 4.5 if self.curriculum_stage == 1 else 6.0
                mag = float(self.rng.uniform(2.0, max_f))
                self.apply_push(np.cos(ang) * mag, np.sin(ang) * mag,
                                duration_steps=int(self.rng.integers(2, 5)),
                                z_offset=float(self.rng.uniform(-0.02, 0.05)))
            else:
                max_dv = 0.20 if self.curriculum_stage == 1 else 0.30
                dv = float(self.rng.uniform(0.10, max_dv))
                self.apply_velocity_kick(np.cos(ang) * dv, np.sin(ang) * dv, 0.0)

    def step(self, action):
        self.current_step += 1
        raw_action = np.clip(action, -1.0, 1.0).astype(np.float32)
        prev_action = self.act_hist[-1]
        prev2_action = self.act_hist[-2]

        gate = self._move_gate()
        if gate > 0.5:
            speed = np.hypot(self.cmd_vx, self.cmd_vy)
            step_freq = 0.85 + 0.25 * float(np.clip(speed / 0.16, 0.0, 1.0))
            self.phase = float((self.phase + 2.0 * np.pi * step_freq * self.dt) % (2.0 * np.pi))
        else:
            self.phase = 0.0

        if not self.manual_cmd:
            if self.mode == "walk_only":
                if self.current_step >= self.next_resample_step and (gate < 0.5 or abs(np.sin(self.phase)) < 0.25):
                    self._resample_commands()
                    self.next_resample_step = self.current_step + int(self.rng.integers(280, 420))
            elif self.current_step >= self.next_resample_step:
                self._resample_commands()
                self.next_resample_step = self.current_step + int(self.rng.integers(150, 260))

        self._maybe_trigger_disturbance(gate)

        # Residual RL target around verified prior (stand prior for stand_only, gait prior otherwise)
        if self.mode == "stand_only" and gate < 0.5:
            last_imu = self.imu_hist[-1]
            q_ref = compute_stand_prior(
                self.spec_cfg.nominal_qpos,
                float(last_imu[0] * 0.5),
                float(last_imu[1] * 0.5),
                float(last_imu[2] * 4.0),
                float(last_imu[3] * 4.0),
            )
        else:
            q_ref = compute_reference_qpos(
                self.spec_cfg.nominal_qpos, self.phase, self.cmd_vx, self.cmd_vy, self.cmd_wz, gate
            )
        target_qpos = q_ref + raw_action * self.spec_cfg.walk_action_scale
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
        imu_vec = np.array(
            [roll_obs * 2.0, pitch_obs * 2.0, gyro_obs[0] * 0.25, gyro_obs[1] * 0.25, gyro_obs[2] * 0.25],
            dtype=np.float32,
        )
        self.imu_hist.append(imu_vec)
        self.act_hist.append(raw_action.copy())

        true_roll, true_pitch = self.act_sim.read_true_imu_angles(self.data)
        true_tilt_sq = true_roll * true_roll + true_pitch * true_pitch
        true_tilt_deg = float(np.degrees(np.sqrt(true_tilt_sq)))
        true_gyro = self.data.sensordata[self.gyro_adr : self.gyro_adr + 3]
        yaw_rate = float(true_gyro[2])
        qpos = self.data.qpos[self.qpos_indices]
        qvel = self.data.qvel[self.qvel_indices]
        torques = self.data.actuator_force[self.actuator_ids]

        kin = self._compute_kinematics()
        self.vel_hist.append((kin["v_fwd"], kin["v_lat"], yaw_rate))
        n_vh = len(self.vel_hist)
        avg_vf = sum(v[0] for v in self.vel_hist) / n_vh
        avg_vy = sum(v[1] for v in self.vel_hist) / n_vh
        avg_wz = sum(v[2] for v in self.vel_hist) / n_vh
        torso_h = kin["torso_h"]
        # Strictly track external pushes/kicks ONLY (unhackable by leaning)
        push_window = 35 if self.mode == "stand_only" else 30
        push_active = pushing_now or (self.steps_since_push < push_window)

        dcm_err_sq = kin["dcm_err_fwd"] ** 2 + kin["dcm_err_lat"] ** 2
        da_sq = float(np.sum(np.square(raw_action - prev_action)))
        dda_sq = float(np.sum(np.square(raw_action - 2.0 * prev_action + prev2_action)))
        cur_clr_cm = 0.0
        drag_now = False
        is_ds = True

        if gate < 0.5:
            # Standing + Unhackable Push Recovery (upright/dcm/track constant across calm & push!)
            r_upright = (
                2.5 * float(np.exp(-25.0 * true_tilt_sq))
                + 0.5 * float(np.exp(-40.0 * (torso_h - self.spec_cfg.nominal_torso_z_m) ** 2))
            )
            r_dcm = 2.0 * float(np.exp(-dcm_err_sq / (0.030 ** 2)))
            r_track = (
                1.2 * float(np.exp(-(kin["v_fwd"] ** 2 + kin["v_lat"] ** 2) / (0.050 ** 2)))
                + 0.5 * float(np.exp(-(yaw_rate ** 2) / (0.20 ** 2)))
            )
            if not push_active:
                base_q = compute_stand_base(self.spec_cfg.nominal_qpos) if self.mode == "stand_only" else self.spec_cfg.nominal_qpos
                q_err_sq = float(np.sum(np.square(qpos - base_q)))
                if self.mode == "stand_only":
                    r_pose = 1.2 * float(np.exp(-12.0 * q_err_sq))
                    r_smooth = -0.050 * da_sq - 0.020 * dda_sq - 0.015 * float(np.sum(np.square(raw_action)))
                else:
                    r_pose = 1.0 * float(np.exp(-10.0 * q_err_sq))
                    r_smooth = -0.045 * da_sq - 0.020 * dda_sq - 0.008 * float(np.sum(np.square(raw_action)))
                r_feet = 0.4 * 0.5 * (min(kin["r_con"], 4) / 4.0 + min(kin["l_con"], 4) / 4.0)
            else:
                r_pose = 0.0
                r_feet = 0.0
                if self.mode == "stand_only":
                    r_smooth = -0.002 * da_sq - 0.001 * dda_sq
                else:
                    r_smooth = -0.004 * da_sq - 0.002 * dda_sq
        else:
            # Omnidirectional Residual Walking + Contralateral Arm Swing (cycle-averaged tracking)
            lin_err = float(np.hypot(avg_vf - self.cmd_vx, 1.8 * (avg_vy - self.cmd_vy)))
            r_lin = 4.5 * float(np.exp(-(lin_err ** 2) / (0.022 ** 2))) + 1.5 * float(np.exp(-lin_err / 0.06))
            cmd_speed = float(np.hypot(self.cmd_vx, self.cmd_vy))
            if cmd_speed > 0.01:
                v_proj = (avg_vf * self.cmd_vx + avg_vy * self.cmd_vy) / cmd_speed
                r_prog = 2.5 * float(np.clip(v_proj / cmd_speed, -0.5, 1.15))
            else:
                r_prog = 0.0

            yaw_err = abs(avg_wz - self.cmd_wz)
            if abs(self.cmd_wz) > 0.08:
                r_yaw = 5.0 * float(np.exp(-(yaw_err ** 2) / (0.08 ** 2))) + 3.0 * float(np.clip(avg_wz / self.cmd_wz, -0.5, 1.15))
            else:
                r_yaw = -1.5 * float(yaw_err ** 2)

            r_track = r_lin + r_prog + r_yaw
            calm_w = 0.0 if push_active else float(np.exp(-8.0 * true_tilt_sq))
            q_ref_sq = float(np.sum(np.square(qpos - q_ref)))
            r_pose = 0.6 * calm_w * float(np.exp(-2.0 * q_ref_sq))

            pm = self.phase
            delta = np.pi * 0.10
            is_ds = (pm < delta) or (np.pi - delta < pm < np.pi + delta) or (pm > 2.0 * np.pi - delta)
            if is_ds:
                r_feet = 0.15 if (kin["r_con"] > 0 and kin["l_con"] > 0) else 0.0
            elif pm < np.pi:
                r_ss = 0.70 if (kin["r_con"] > 0 and kin["l_con"] == 0) else (-0.55 if (kin["r_con"] > 0 and kin["l_con"] > 0) else -0.40)
                r_clr = 0.90 * float(np.clip(kin["clr_l"] / 0.015, 0.0, 1.0)) if kin["l_con"] == 0 else 0.0
                r_feet = r_ss + r_clr
                cur_clr_cm = kin["clr_l"] * 100.0
                drag_now = kin["l_con"] > 0
            else:
                r_ss = 0.70 if (kin["l_con"] > 0 and kin["r_con"] == 0) else (-0.55 if (kin["l_con"] > 0 and kin["r_con"] > 0) else -0.40)
                r_clr = 0.90 * float(np.clip(kin["clr_r"] / 0.015, 0.0, 1.0)) if kin["r_con"] == 0 else 0.0
                r_feet = r_ss + r_clr
                cur_clr_cm = kin["clr_r"] * 100.0
                drag_now = kin["r_con"] > 0

            r_dcm = 0.0
            r_upright = (
                0.8 * float(np.exp(-10.0 * true_tilt_sq))
                + 0.3 * float(np.exp(-35.0 * (torso_h - self.spec_cfg.nominal_torso_z_m) ** 2))
            )
            rate_w = 0.018 if self.curriculum_stage == 1 else 0.025
            r_smooth = -rate_w * da_sq - 0.008 * dda_sq - 0.008 * float(np.sum(np.square(raw_action)))

        r_foot_flat = -0.45 * (kin["r_tilt_sq"] + kin["l_tilt_sq"])
        r_slip = -1.0 * ((kin["slip_r_sq"] if kin["r_con"] > 0 else 0.0) + (kin["slip_l_sq"] if kin["l_con"] > 0 else 0.0))
        r_sep = -4.0 * max(0.0, 0.076 - kin["foot_lat_sep"])
        r_wobble = -0.015 * float(true_gyro[0] ** 2 + true_gyro[1] ** 2) - 0.35 * (kin["v_z"] ** 2)
        r_eff = -0.0008 * float(np.sum(np.square(qvel))) - 0.002 * float(np.sum(np.square(torques))) + 0.10
        r_alive = 1.5 if self.mode == "stand_only" else 0.0
        if self.mode == "stand_only" and push_active:
            r_foot_flat = 0.0
            r_slip = 0.0
            r_wobble = 0.0
            r_eff = 0.10

        reward = float(
            r_track + r_dcm + r_pose + r_feet + r_upright + r_smooth + r_alive
            + r_foot_flat + r_slip + r_sep + r_wobble + r_eff
        )

        terminated = False
        if torso_h < 0.165 or true_tilt_sq > 0.55:
            terminated = True
            reward -= (80.0 if self.mode == "stand_only" else 30.0)

        truncated = self.current_step >= self.max_episode_steps
        obs = self._get_obs(kin, true_tilt_sq, push_active)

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
            "cmd_vx": float(self.cmd_vx),
            "cmd_vy": float(self.cmd_vy),
            "cmd_wz": float(self.cmd_wz),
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
            "is_disturbed": bool(push_active),
        }
        return obs, reward, terminated, truncated, info
