"""Asymmetric Actor-Critic Direct-RL Omnidirectional Walking Environment for Alpha 1S.

No brittle analytical IK CPG! A phase clock + move_gate drives alternating contact
& clearance rewards while the RL policy learns the complete dynamic walking gait
across flat, low-friction plastic/tile, compliant carpet, and 2D slopes.

Actor obs (obs[:69], 100% ESP32-realizable):
  [0..3]   [cmd_vx*5, cmd_vy*5, cmd_wz*2]
  [3..6]   [sin(phase)*move_gate, cos(phase)*move_gate, move_gate]
  [6..21]  3-step FLU IMU history: [roll*2, pitch*2, gx*0.25, gy*0.25, gz*0.25] x 3
  [21..69] 3-step raw action history: a_{t-1}, a_{t-2}, a_{t-3} (48)

Critic privileged slice (obs[69:127], 58 dims):
  torso_z, body lin_vel(3), qpos_err(16), qvel(16), foot_contacts_clr(4),
  foot_tilt(2), terrain(3), push(4), dr_summary(5), com_offset_xy(2),
  foot_sep_and_tilt(2).
"""

from __future__ import annotations

from collections import deque
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import mujoco

from sim.robot_config import RobotSpec, load_robot_spec, DEFAULT_XML_PATH
from sim.actuator_model import ActuatorAndImuSim


TERRAIN_PRESETS = {
    "flat_good":    dict(friction=0.85, tors=0.010, slope_p=0.0, slope_r=0.0, solref=(0.004, 1.0)),
    "tile_low":     dict(friction=0.42, tors=0.006, slope_p=0.0, slope_r=0.0, solref=(0.005, 1.0)),
    "carpet":       dict(friction=1.25, tors=0.018, slope_p=0.0, slope_r=0.0, solref=(0.012, 0.9)),
    "slope_fwd_p2": dict(friction=0.85, tors=0.010, slope_p=+2.0, slope_r=0.0, solref=(0.004, 1.0)),
    "slope_fwd_n2": dict(friction=0.85, tors=0.010, slope_p=-2.0, slope_r=0.0, solref=(0.004, 1.0)),
    "slope_lat_p2": dict(friction=0.85, tors=0.010, slope_p=0.0, slope_r=+2.0, solref=(0.004, 1.0)),
    "slope_lat_n2": dict(friction=0.85, tors=0.010, slope_p=0.0, slope_r=-2.0, solref=(0.004, 1.0)),
}


class GoliathWalkingEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 20}

    ACTOR_OBS_DIM = 69
    PRIV_OBS_DIM = 58
    TOTAL_OBS_DIM = ACTOR_OBS_DIM + PRIV_OBS_DIM  # 127

    def __init__(
        self,
        model_path: str | None = None,
        render_mode: str | None = None,
        max_episode_steps: int = 600,
        push_training: bool = True,
        domain_randomization: bool = True,
        curriculum_stage: int = 2,
    ):
        super().__init__()
        self.spec_cfg: RobotSpec = load_robot_spec()
        self.model_path = str(model_path or DEFAULT_XML_PATH)
        self.render_mode = render_mode
        self.max_episode_steps = int(max_episode_steps)
        self.push_training = bool(push_training)
        self.domain_randomization = bool(domain_randomization)
        self.curriculum_stage = int(curriculum_stage)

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

        self.base_torso_mass = float(self.model.body_mass[self.torso_body_id])
        self.base_torso_ipos = self.model.body_ipos[self.torso_body_id].copy()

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
        self.next_resample_step = 200

        self.cmd_vx = 0.0
        self.cmd_vy = 0.0
        self.cmd_wz = 0.0
        self.manual_cmd = False

        self.imu_hist: deque[np.ndarray] = deque(maxlen=3)
        self.act_hist: deque[np.ndarray] = deque(maxlen=3)
        self.push_steps_remaining = 0
        self.push_force = np.zeros(3, dtype=np.float64)
        self.push_z_offset = 0.0
        self.floor_friction = 0.85
        self.slope_pitch_rad = 0.0
        self.slope_roll_rad = 0.0
        self.com_offset_xy = np.zeros(2, dtype=np.float32)
        self.viewer = None

    def set_command(self, vx: float = 0.0, vy: float = 0.0, wz: float = 0.0) -> None:
        self.cmd_vx = float(vx)
        self.cmd_vy = float(vy)
        self.cmd_wz = float(wz)
        self.manual_cmd = True

    def _move_gate(self) -> float:
        mag = np.hypot(self.cmd_vx, self.cmd_vy) + 0.08 * abs(self.cmd_wz)
        return 1.0 if mag > 0.015 else 0.0

    def _resample_commands(self) -> None:
        if self.manual_cmd:
            return
        u = float(self.rng.random())
        if self.curriculum_stage == 1:
            if u < 0.10:
                self.cmd_vx, self.cmd_vy, self.cmd_wz = 0.0, 0.0, 0.0
            elif u < 0.60:
                self.cmd_vx = float(self.rng.uniform(0.05, 0.15))
                self.cmd_vy = float(self.rng.uniform(-0.015, 0.015))
                self.cmd_wz = float(self.rng.uniform(-0.20, 0.20))
            elif u < 0.75:
                self.cmd_vx = float(self.rng.uniform(-0.09, -0.04))
                self.cmd_vy = float(self.rng.uniform(-0.01, 0.01))
                self.cmd_wz = float(self.rng.uniform(-0.15, 0.15))
            elif u < 0.90:
                self.cmd_vx = float(self.rng.uniform(0.00, 0.06))
                self.cmd_vy = 0.0
                self.cmd_wz = float(self.rng.choice([-1.0, 1.0]) * self.rng.uniform(0.25, 0.55))
            else:
                self.cmd_vx = float(self.rng.uniform(-0.01, 0.03))
                self.cmd_vy = float(self.rng.choice([-1.0, 1.0]) * self.rng.uniform(0.03, 0.06))
                self.cmd_wz = float(self.rng.uniform(-0.10, 0.10))
        else:
            if u < 0.18:
                self.cmd_vx, self.cmd_vy, self.cmd_wz = 0.0, 0.0, 0.0
            elif u < 0.60:
                self.cmd_vx = float(self.rng.uniform(0.05, 0.16))
                self.cmd_vy = float(self.rng.uniform(-0.02, 0.02))
                self.cmd_wz = float(self.rng.uniform(-0.25, 0.25))
            elif u < 0.74:
                self.cmd_vx = float(self.rng.uniform(-0.10, -0.04))
                self.cmd_vy = float(self.rng.uniform(-0.01, 0.01))
                self.cmd_wz = float(self.rng.uniform(-0.15, 0.15))
            elif u < 0.88:
                self.cmd_vx = float(self.rng.uniform(-0.02, 0.08))
                self.cmd_vy = 0.0
                self.cmd_wz = float(self.rng.choice([-1.0, 1.0]) * self.rng.uniform(0.25, 0.60))
            else:
                self.cmd_vx = float(self.rng.uniform(-0.02, 0.04))
                self.cmd_vy = float(self.rng.choice([-1.0, 1.0]) * self.rng.uniform(0.03, 0.07))
                self.cmd_wz = float(self.rng.uniform(-0.10, 0.10))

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
        # Pitch slope around X (world -Y is front), roll slope around Y
        cp, sp_h = np.cos(sp / 2), np.sin(sp / 2)
        cr, sr_h = np.cos(sr_ang / 2), np.sin(sr_ang / 2)
        self.model.geom_quat[self.floor_geom_id] = np.array(
            [cr * cp, cr * sp_h, sr_h * cp, -sr_h * sp_h], dtype=np.float64
        )

    def _compute_kinematics(self) -> dict:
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

        # Floor normal clearance & slope-invariant torso height
        floor_n = self.data.geom_xmat[self.floor_geom_id].reshape(3, 3)[:, 2]
        rf_pos = self.data.geom_xpos[self.r_foot_geom_id]
        lf_pos = self.data.geom_xpos[self.l_foot_geom_id]
        clr_r = max(0.0, float(np.dot(rf_pos, floor_n)) - self.spec_cfg.foot_rest_z_m)
        clr_l = max(0.0, float(np.dot(lf_pos, floor_n)) - self.spec_cfg.foot_rest_z_m)
        torso_h = float(np.dot(self.data.qpos[:3], floor_n))

        # Foot horizontal flatness (local Y of foot geom is vertical sole normal)
        rmat = self.data.geom_xmat[self.r_foot_geom_id].reshape(3, 3)
        lmat = self.data.geom_xmat[self.l_foot_geom_id].reshape(3, 3)
        r_tilt_sq = max(0.0, 1.0 - float(abs(np.dot(rmat[:, 1], floor_n))) ** 2)
        l_tilt_sq = max(0.0, 1.0 - float(abs(np.dot(lmat[:, 1], floor_n))) ** 2)

        # Foot linear velocity slip
        v6r = np.zeros(6, dtype=np.float64)
        v6l = np.zeros(6, dtype=np.float64)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, self.r_foot_body_id, v6r, 0)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, self.l_foot_body_id, v6l, 0)
        slip_r_sq = float(v6r[3] ** 2 + v6r[4] ** 2)
        slip_l_sq = float(v6l[3] ** 2 + v6l[4] ** 2)

        # Inter-foot lateral distance along body left axis
        foot_lat_sep = abs(float(np.dot(lf_pos[:2] - rf_pos[:2], left_xy)))

        return dict(
            v_fwd=v_fwd, v_lat=v_lat, v_z=v_z, torso_h=torso_h,
            r_con=r_con, l_con=l_con, clr_r=clr_r, clr_l=clr_l,
            r_tilt_sq=r_tilt_sq, l_tilt_sq=l_tilt_sq,
            slip_r_sq=slip_r_sq, slip_l_sq=slip_l_sq,
            foot_lat_sep=foot_lat_sep,
        )

    def _get_obs(self, imu_vec: np.ndarray, kin: dict, true_tilt_sq: float) -> np.ndarray:
        gate = self._move_gate()
        cmd_obs = np.array([self.cmd_vx * 5.0, self.cmd_vy * 5.0, self.cmd_wz * 2.0], dtype=np.float32)
        clk_obs = np.array([np.sin(self.phase) * gate, np.cos(self.phase) * gate, gate], dtype=np.float32)
        actor_obs = np.concatenate([cmd_obs, clk_obs] + list(self.imu_hist) + list(self.act_hist)).astype(np.float32)

        qpos_err = (self.data.qpos[self.qpos_indices] - self.spec_cfg.nominal_qpos).astype(np.float32)
        qvel = self.data.qvel[self.qvel_indices].astype(np.float32)
        dr_summary = np.array([
            self.act_sim.delay_substeps / 30.0,
            self.act_sim.interp_time_s * 10.0,
            float(np.mean(self.model.actuator_gainprm[self.actuator_ids, 0] / self.act_sim.base_kp)),
            float(self.model.actuator_forcerange[self.actuator_ids[0], 1]),
            float(np.mean(self.act_sim.half_backlash) * 50.0),
        ], dtype=np.float32)

        priv = np.concatenate([
            [(kin["torso_h"] - self.spec_cfg.nominal_torso_z_m) * 10.0],
            [kin["v_fwd"] * 4.0, kin["v_lat"] * 4.0, kin["v_z"] * 4.0],
            qpos_err * 5.0,
            qvel * 0.2,
            [min(kin["r_con"], 4) / 4.0, min(kin["l_con"], 4) / 4.0, kin["clr_r"] * 30.0, kin["clr_l"] * 30.0],
            [np.sqrt(kin["r_tilt_sq"]) * 5.0, np.sqrt(kin["l_tilt_sq"]) * 5.0],
            [self.floor_friction, self.slope_pitch_rad * 20.0, self.slope_roll_rad * 20.0],
            [self.push_force[0] / 10.0, self.push_force[1] / 10.0, self.push_force[2] / 10.0, self.push_z_offset * 20.0],
            dr_summary,
            self.com_offset_xy * 100.0,
            [kin["foot_lat_sep"] * 10.0, true_tilt_sq * 10.0],
        ]).astype(np.float32)

        full = np.concatenate([actor_obs, priv]).astype(np.float32)
        return np.clip(full, -10.0, 10.0)

    def apply_push(self, force_x: float = 0.0, force_y: float = 0.0, duration_steps: int = 3, z_offset: float = 0.02) -> None:
        self.push_force = np.array([force_x, force_y, 0.0], dtype=np.float64)
        self.push_z_offset = float(z_offset)
        self.push_steps_remaining = int(duration_steps)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self.current_step = 0
        self.phase = 0.0
        self.next_resample_step = int(self.rng.integers(160, 261))
        self.push_steps_remaining = 0
        self.push_force[:] = 0.0
        self.push_z_offset = 0.0

        self._resample_commands()
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[0] = 0.0
        self.data.qpos[1] = 0.0
        self.data.qpos[2] = self.spec_cfg.nominal_torso_z_m
        self.data.qpos[3:7] = self.spec_cfg.q_nom_upright

        noise = 0.012 if self.domain_randomization else 0.0
        init_q = self.spec_cfg.nominal_qpos + self.rng.uniform(-noise, noise, size=self.spec_cfg.num_joints)
        init_q = np.clip(init_q, self.spec_cfg.safe_rad_low, self.spec_cfg.safe_rad_high).astype(np.float32)
        self.data.qpos[self.qpos_indices] = init_q

        if self.domain_randomization:
            if self.curriculum_stage == 1:
                self.model.body_mass[self.torso_body_id] = self.base_torso_mass + float(self.rng.uniform(-0.05, 0.05))
                self.com_offset_xy = self.rng.uniform(-0.005, 0.005, size=2).astype(np.float32)
                self.model.body_ipos[self.torso_body_id, :2] = self.base_torso_ipos[:2] + self.com_offset_xy
                self.apply_terrain(dict(
                    friction=float(self.rng.uniform(0.65, 1.15)),
                    tors=float(self.rng.uniform(0.008, 0.018)),
                    slope_p=0.0,
                    slope_r=0.0,
                    solref=(0.004, 1.0),
                ))
            else:
                self.model.body_mass[self.torso_body_id] = self.base_torso_mass + float(self.rng.uniform(-0.07, 0.07))
                self.com_offset_xy = self.rng.uniform(-0.007, 0.007, size=2).astype(np.float32)
                self.model.body_ipos[self.torso_body_id, :2] = self.base_torso_ipos[:2] + self.com_offset_xy

                # Multi-terrain DR: 40% flat, 60% varied friction/compliance/2D slope
                is_flat = self.rng.random() < 0.40
                sp = 0.0 if is_flat else float(self.rng.uniform(-2.5, 2.5))
                sr = 0.0 if is_flat else float(self.rng.uniform(-2.5, 2.5))
                self.apply_terrain(dict(
                    friction=float(self.rng.uniform(0.38, 1.40)),
                    tors=float(self.rng.uniform(0.004, 0.025)),
                    slope_p=sp,
                    slope_r=sr,
                    solref=(float(self.rng.uniform(0.004, 0.015)), float(self.rng.uniform(0.8, 1.3))),
                ))
        else:
            self.model.body_mass[self.torso_body_id] = self.base_torso_mass
            self.com_offset_xy[:] = 0.0
            self.model.body_ipos[self.torso_body_id] = self.base_torso_ipos
            self.apply_terrain("flat_good")

        if options and "terrain" in options:
            self.apply_terrain(options["terrain"])

        self.act_sim.reset(self.rng, self.domain_randomization, init_q, self.data)

        q_nom_quant = self.spec_cfg.quantize_rad(self.spec_cfg.nominal_qpos)
        for _ in range(50):
            self.data.ctrl[self.actuator_ids] = q_nom_quant
            mujoco.mj_step(self.model, self.data)

        roll, pitch, gyro = self.act_sim.read_imu_obs(self.data, self.rng, self.dt, self.domain_randomization)
        imu_vec = np.array([roll * 2.0, pitch * 2.0, gyro[0] * 0.25, gyro[1] * 0.25, gyro[2] * 0.25], dtype=np.float32)
        zeros_act = np.zeros(self.spec_cfg.num_joints, dtype=np.float32)
        self.imu_hist.clear()
        self.act_hist.clear()
        for _ in range(3):
            self.imu_hist.append(imu_vec.copy())
            self.act_hist.append(zeros_act.copy())

        kin = self._compute_kinematics()
        tr, tp = self.act_sim.read_true_imu_angles(self.data)
        return self._get_obs(imu_vec, kin, tr * tr + tp * tp), {}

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

        if not self.manual_cmd and self.current_step >= self.next_resample_step:
            self._resample_commands()
            self.next_resample_step = self.current_step + int(self.rng.integers(160, 261))

        # Direct full-authority RL target around nominal athletic crouch
        target_qpos = self.spec_cfg.nominal_qpos + raw_action * self.spec_cfg.walk_action_scale
        self.act_sim.start_command(target_qpos)

        pushing_now = self.push_steps_remaining > 0
        if pushing_now:
            self.push_steps_remaining -= 1

        zero_torque = np.zeros(3, dtype=np.float64)
        for _ in range(self.substeps):
            self.data.qfrc_applied[:] = 0.0
            if pushing_now:
                pt = self.data.xpos[self.torso_body_id].copy()
                pt[2] += self.push_z_offset
                mujoco.mj_applyFT(self.model, self.data, self.push_force, zero_torque, pt, self.torso_body_id, self.data.qfrc_applied)
            self.act_sim.step_substep(self.data, apply_quantized=True)
            mujoco.mj_step(self.model, self.data)
        self.data.qfrc_applied[:] = 0.0

        if self.push_training and self.curriculum_stage >= 2 and self.push_steps_remaining == 0 and self.rng.random() < 0.012:
            angle = float(self.rng.uniform(0.0, 2.0 * np.pi))
            mag = float(self.rng.uniform(1.5, 4.5))
            self.apply_push(np.cos(angle) * mag, np.sin(angle) * mag,
                            duration_steps=int(self.rng.integers(2, 5)),
                            z_offset=float(self.rng.uniform(-0.02, 0.05)))

        roll_obs, pitch_obs, gyro_obs = self.act_sim.read_imu_obs(self.data, self.rng, self.dt, self.domain_randomization)
        imu_vec = np.array([roll_obs * 2.0, pitch_obs * 2.0, gyro_obs[0] * 0.25, gyro_obs[1] * 0.25, gyro_obs[2] * 0.25], dtype=np.float32)
        self.imu_hist.append(imu_vec)
        self.act_hist.append(raw_action.copy())

        true_roll, true_pitch = self.act_sim.read_true_imu_angles(self.data)
        true_tilt_sq = true_roll * true_roll + true_pitch * true_pitch
        true_gyro = self.data.sensordata[self.gyro_adr : self.gyro_adr + 3]
        yaw_rate = float(true_gyro[2])
        qpos = self.data.qpos[self.qpos_indices]
        qvel = self.data.qvel[self.qvel_indices]
        torques = self.data.actuator_force[self.actuator_ids]

        kin = self._compute_kinematics()
        torso_z = kin["torso_h"]

        # 1-2. Velocity tracking + phase-aligned stepping (separate standstill vs moving!)
        pm = self.phase
        delta = np.pi * 0.10
        is_ds = (pm < delta) or (np.pi - delta < pm < np.pi + delta) or (pm > 2.0 * np.pi - delta)

        if gate < 0.5:
            lin_err_sq = kin["v_fwd"] ** 2 + kin["v_lat"] ** 2
            r_lin = 1.5 * float(np.exp(-lin_err_sq / (0.04 ** 2)))
            r_prog = 0.0
            r_yaw = 0.6 * float(np.exp(-(yaw_rate ** 2) / (0.15 ** 2)))
            foot_flat = 0.5 * (min(kin["r_con"], 4) / 4.0 + min(kin["l_con"], 4) / 4.0)
            q_err_sq = float(np.sum(np.square(qpos - self.spec_cfg.nominal_qpos)))
            r_gait = 0.80 * foot_flat + 0.40 * float(np.exp(-6.0 * q_err_sq))
            r_action_mag = -0.025 * float(np.sum(np.square(raw_action)))
            r_upright = 0.50 * float(np.exp(-12.0 * true_tilt_sq))
            r_height = 0.30 * float(np.exp(-40.0 * (torso_z - self.spec_cfg.nominal_torso_z_m) ** 2))
            cur_clr_cm = 0.0
            drag_now = False
        else:
            lin_err = float(np.hypot(kin["v_fwd"] - self.cmd_vx, kin["v_lat"] - self.cmd_vy))
            # Multi-scale tracking + strong linear directional progress (eliminates v=0 dead-zone)
            r_lin = 2.0 * float(np.exp(-(lin_err ** 2) / (0.06 ** 2))) + 1.5 * float(np.exp(-lin_err / 0.12))
            cmd_speed = float(np.hypot(self.cmd_vx, self.cmd_vy))
            if cmd_speed > 0.01:
                v_proj = (kin["v_fwd"] * self.cmd_vx + kin["v_lat"] * self.cmd_vy) / cmd_speed
                r_prog = 1.5 * float(np.clip(v_proj / cmd_speed, -0.5, 1.15))
            else:
                r_prog = 0.0

            yaw_err = abs(yaw_rate - self.cmd_wz)
            if abs(self.cmd_wz) > 0.08:
                r_yaw = 1.8 * float(np.exp(-(yaw_err ** 2) / (0.22 ** 2))) + 1.2 * float(np.clip(yaw_rate / self.cmd_wz, -0.5, 1.15))
            else:
                # No free +1.0 bonus for standing still on straight commands
                r_yaw = -0.8 * float(yaw_err ** 2)

            r_action_mag = 0.0
            if is_ds:
                r_gait = 0.15 if (kin["r_con"] > 0 and kin["l_con"] > 0) else 0.0
                cur_clr_cm = 0.0
                drag_now = False
            elif pm < np.pi:
                # Right stance, Left swing
                if kin["r_con"] > 0 and kin["l_con"] == 0:
                    r_ss = 0.65
                elif kin["r_con"] > 0 and kin["l_con"] > 0:
                    r_ss = -0.30
                else:
                    r_ss = -0.40
                r_clr = 0.85 * float(np.clip(kin["clr_l"] / 0.016, 0.0, 1.0)) if kin["l_con"] == 0 else 0.0
                r_gait = r_ss + r_clr
                cur_clr_cm = kin["clr_l"] * 100.0
                drag_now = kin["l_con"] > 0
            else:
                # Left stance, Right swing
                if kin["l_con"] > 0 and kin["r_con"] == 0:
                    r_ss = 0.65
                elif kin["l_con"] > 0 and kin["r_con"] > 0:
                    r_ss = -0.30
                else:
                    r_ss = -0.40
                r_clr = 0.85 * float(np.clip(kin["clr_r"] / 0.016, 0.0, 1.0)) if kin["r_con"] == 0 else 0.0
                r_gait = r_ss + r_clr
                cur_clr_cm = kin["clr_r"] * 100.0
                drag_now = kin["r_con"] > 0

            r_upright = 0.30 * float(np.exp(-8.0 * true_tilt_sq))
            r_height = 0.20 * float(np.exp(-30.0 * (torso_z - self.spec_cfg.nominal_torso_z_m) ** 2))

        # 3. Foot flatness, stance slip, inter-foot collision safety
        r_foot_flat = -0.50 * (kin["r_tilt_sq"] + kin["l_tilt_sq"])
        r_slip = -1.5 * ((kin["slip_r_sq"] if kin["r_con"] > 0 else 0.0) + (kin["slip_l_sq"] if kin["l_con"] > 0 else 0.0))
        r_sep = -3.0 * max(0.0, 0.075 - kin["foot_lat_sep"])

        # 4. Vertical smoothness & hardware-friendly regularization
        r_wobble = -0.015 * float(true_gyro[0] ** 2 + true_gyro[1] ** 2) - 0.35 * (kin["v_z"] ** 2)
        rate_w = 0.012 if self.curriculum_stage == 1 else 0.020
        r_rate = -rate_w * float(np.sum(np.square(raw_action - prev_action)))
        r_accel = -0.006 * float(np.sum(np.square(raw_action - 2.0 * prev_action + prev2_action)))
        r_qvel = -0.0008 * float(np.sum(np.square(qvel)))
        r_torque = -0.002 * float(np.sum(np.square(torques)))
        r_alive = 0.05

        reward = float(
            r_lin + r_prog + r_yaw + r_gait + r_action_mag + r_foot_flat + r_slip + r_sep
            + r_upright + r_height + r_wobble + r_rate + r_accel + r_qvel + r_torque + r_alive
        )

        terminated = False
        if torso_z < 0.17 or true_tilt_sq > 0.45:
            terminated = True
            reward -= 15.0

        truncated = self.current_step >= self.max_episode_steps
        obs = self._get_obs(imu_vec, kin, true_tilt_sq)

        info = {
            "torso_z": torso_z,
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
            "tilt_deg": float(np.degrees(np.sqrt(true_tilt_sq))),
            "clearance_cm": float(cur_clr_cm),
            "clr_r_cm": float(kin["clr_r"] * 100.0),
            "clr_l_cm": float(kin["clr_l"] * 100.0),
            "foot_slip": float(np.sqrt(kin["slip_r_sq"] if kin["r_con"] > 0 else 0.0) + np.sqrt(kin["slip_l_sq"] if kin["l_con"] > 0 else 0.0)),
            "r_contact": int(kin["r_con"]),
            "l_contact": int(kin["l_con"]),
            "phase_mod": float(pm),
            "drag_now": bool(drag_now),
            "is_ds": bool(is_ds),
        }
        return obs, reward, terminated, truncated, info

    def render(self):
        if self.render_mode != "human":
            return
        if self.viewer is None:
            import mujoco.viewer
            self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
        self.viewer.sync()

    def close(self):
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None
