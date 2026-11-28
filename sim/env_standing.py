"""Asymmetric Actor-Critic Standing & Push-Recovery Environment for Alpha 1S.

Actor obs (obs[:63], 100% ESP32-realizable):
  [0..15]  3-step FLU IMU history: [roll*2, pitch*2, gx*0.25, gy*0.25, gz*0.25] x 3
  [15..63] 3-step raw action history: a_{t-1}, a_{t-2}, a_{t-3} (16 x 3 = 48)

Critic privileged slice (obs[63:119], 56 dims):
  torso_z, body lin_vel(3), root_xy_drift(2), qpos_err(16), qvel(16),
  foot_contacts(2), foot_tilt(2), floor_friction(1), push(4), dr_summary(5),
  disturbed_flag(1), com_offset_xy(2), true_tilt_sq(1).
"""

from __future__ import annotations

from collections import deque
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import mujoco

from sim.robot_config import RobotSpec, load_robot_spec, DEFAULT_XML_PATH
from sim.actuator_model import ActuatorAndImuSim


class GoliathStandingEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 20}

    ACTOR_OBS_DIM = 63
    PRIV_OBS_DIM = 56
    TOTAL_OBS_DIM = ACTOR_OBS_DIM + PRIV_OBS_DIM  # 119

    def __init__(
        self,
        model_path: str | None = None,
        render_mode: str | None = None,
        max_episode_steps: int = 500,
        push_training: bool = True,
        domain_randomization: bool = True,
    ):
        super().__init__()
        self.spec_cfg: RobotSpec = load_robot_spec()
        self.model_path = str(model_path or DEFAULT_XML_PATH)
        self.render_mode = render_mode
        self.max_episode_steps = int(max_episode_steps)
        self.push_training = bool(push_training)
        self.domain_randomization = bool(domain_randomization)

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
        self.imu_hist: deque[np.ndarray] = deque(maxlen=3)
        self.act_hist: deque[np.ndarray] = deque(maxlen=3)
        self.push_steps_remaining = 0
        self.recovery_steps_remaining = 0
        self.early_push_step = -1
        self.push_force = np.zeros(3, dtype=np.float64)
        self.push_z_offset = 0.0
        self.floor_friction = 0.6
        self.com_offset_xy = np.zeros(2, dtype=np.float32)
        self.viewer = None

    def _compute_body_vel_and_foot_tilt(self) -> tuple[np.ndarray, float, float]:
        mat = self.data.site_xmat[self.imu_site_id].reshape(3, 3)
        fwd_xy = mat[:2, 0]
        fn = np.linalg.norm(fwd_xy)
        fwd_xy = fwd_xy / fn if fn > 1e-6 else np.array([0.0, -1.0])
        left_xy = np.array([-fwd_xy[1], fwd_xy[0]])
        v_fwd = float(np.dot(self.data.qvel[:2], fwd_xy))
        v_lat = float(np.dot(self.data.qvel[:2], left_xy))
        v_z = float(self.data.qvel[2])

        # Local +Y of foot body is vertical up/down in world Z (from XML quat); check Z-alignment
        # Wait: at upright qpos=0, check foot geom orientation: world +Z in foot geom frame should stay constant!
        rmat = self.data.geom_xmat[self.r_foot_geom_id].reshape(3, 3)
        lmat = self.data.geom_xmat[self.l_foot_geom_id].reshape(3, 3)
        # In standing XML, collision_*leg1link has size (0.0399, 0.0175, 0.0546); check which local axis is world +Z:
        # From our earlier audit: R_foot_geom = R_body_flip? Let's measure tilt from resting axis:
        r_tilt_sq = float(1.0 - self.r_sole_world_z(rmat) ** 2)
        l_tilt_sq = float(1.0 - self.l_sole_world_z(lmat) ** 2)
        return np.array([v_fwd, v_lat, v_z], dtype=np.float32), max(0.0, r_tilt_sq), max(0.0, l_tilt_sq)

    def r_sole_world_z(self, rmat: np.ndarray) -> float:
        # Local Y of foot geom is the 1.75cm half-height sole normal
        return float(abs(rmat[2, 1]))

    def l_sole_world_z(self, lmat: np.ndarray) -> float:
        return float(abs(lmat[2, 1]))

    def _count_foot_contacts(self) -> tuple[int, int]:
        r_con, l_con = 0, 0
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            if (c.geom1 == self.floor_geom_id and c.geom2 == self.r_foot_geom_id) or \
               (c.geom2 == self.floor_geom_id and c.geom1 == self.r_foot_geom_id):
                r_con += 1
            elif (c.geom1 == self.floor_geom_id and c.geom2 == self.l_foot_geom_id) or \
                 (c.geom2 == self.floor_geom_id and c.geom1 == self.l_foot_geom_id):
                l_con += 1
        return r_con, l_con

    def _get_obs(self, imu_vec: np.ndarray, is_disturbed: bool) -> np.ndarray:
        actor_obs = np.concatenate(list(self.imu_hist) + list(self.act_hist)).astype(np.float32)

        lin_vel, r_tilt_sq, l_tilt_sq = self._compute_body_vel_and_foot_tilt()
        r_con, l_con = self._count_foot_contacts()
        true_roll, true_pitch = self.act_sim.read_true_imu_angles(self.data)
        true_tilt_sq = true_roll * true_roll + true_pitch * true_pitch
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
            [(self.data.qpos[2] - self.spec_cfg.nominal_torso_z_m) * 10.0],
            lin_vel * 4.0,
            [self.data.qpos[0] * 10.0, self.data.qpos[1] * 10.0],
            qpos_err * 5.0,
            qvel * 0.2,
            [min(r_con, 4) / 4.0, min(l_con, 4) / 4.0],
            [np.sqrt(r_tilt_sq) * 5.0, np.sqrt(l_tilt_sq) * 5.0],
            [self.floor_friction],
            [self.push_force[0] / 10.0, self.push_force[1] / 10.0, self.push_force[2] / 10.0, self.push_z_offset * 20.0],
            dr_summary,
            [1.0 if is_disturbed else 0.0],
            self.com_offset_xy * 100.0,
            [true_tilt_sq * 10.0],
        ]).astype(np.float32)

        full = np.concatenate([actor_obs, priv]).astype(np.float32)
        return np.clip(full, -10.0, 10.0)

    def apply_push(self, force_x: float = 0.0, force_y: float = 0.0, duration_steps: int = 3, z_offset: float = 0.02) -> None:
        self.push_force = np.array([force_x, force_y, 0.0], dtype=np.float64)
        self.push_z_offset = float(z_offset)
        self.push_steps_remaining = int(duration_steps)
        self.recovery_steps_remaining = int(duration_steps) + 16

    def set_floor_friction(self, mu: float) -> None:
        self.floor_friction = float(mu)
        self.model.geom_friction[self.floor_geom_id, 0] = self.floor_friction

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self.current_step = 0
        self.push_steps_remaining = 0
        self.recovery_steps_remaining = 0
        self.push_force[:] = 0.0
        self.push_z_offset = 0.0

        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[0] = 0.0
        self.data.qpos[1] = 0.0
        self.data.qpos[2] = self.spec_cfg.nominal_torso_z_m
        self.data.qpos[3:7] = self.spec_cfg.q_nom_upright

        noise = 0.015 if self.domain_randomization else 0.0
        init_q = self.spec_cfg.nominal_qpos + self.rng.uniform(-noise, noise, size=self.spec_cfg.num_joints)
        init_q = np.clip(init_q, self.spec_cfg.safe_rad_low, self.spec_cfg.safe_rad_high).astype(np.float32)
        self.data.qpos[self.qpos_indices] = init_q

        if self.domain_randomization:
            self.model.body_mass[self.torso_body_id] = self.base_torso_mass + float(self.rng.uniform(-0.08, 0.08))
            self.com_offset_xy = self.rng.uniform(-0.008, 0.008, size=2).astype(np.float32)
            self.model.body_ipos[self.torso_body_id, :2] = self.base_torso_ipos[:2] + self.com_offset_xy
            # Cover bare slippery plastic (0.22) up to grippy mousepad/rubber (1.15)
            self.floor_friction = float(self.rng.uniform(0.22, 1.15))
            self.model.geom_friction[self.floor_geom_id, 0] = self.floor_friction
            self.model.geom_friction[self.floor_geom_id, 1] = float(self.rng.uniform(0.003, 0.015))
        else:
            self.model.body_mass[self.torso_body_id] = self.base_torso_mass
            self.com_offset_xy[:] = 0.0
            self.model.body_ipos[self.torso_body_id] = self.base_torso_ipos
            self.floor_friction = 0.65
            self.model.geom_friction[self.floor_geom_id, 0] = self.floor_friction
            self.model.geom_friction[self.floor_geom_id, 1] = 0.005

        if options and "friction" in options:
            self.set_floor_friction(float(options["friction"]))

        self.act_sim.reset(self.rng, self.domain_randomization, init_q, self.data)

        # Settle cleanly into nominal crouch (feet planted on floor, zero clipping)
        q_nom_quant = self.spec_cfg.quantize_rad(self.spec_cfg.nominal_qpos)
        for _ in range(40):
            self.data.ctrl[self.actuator_ids] = q_nom_quant
            mujoco.mj_step(self.model, self.data)

        # Schedule an early realistic push at step 10 on 30% of training resets
        self.early_push_step = 10 if (self.domain_randomization and self.push_training and self.rng.random() < 0.30) else -1

        roll, pitch, gyro = self.act_sim.read_imu_obs(self.data, self.rng, self.dt, self.domain_randomization)
        imu_vec = np.array([roll * 2.0, pitch * 2.0, gyro[0] * 0.25, gyro[1] * 0.25, gyro[2] * 0.25], dtype=np.float32)
        zeros_act = np.zeros(self.spec_cfg.num_joints, dtype=np.float32)
        self.imu_hist.clear()
        self.act_hist.clear()
        for _ in range(3):
            self.imu_hist.append(imu_vec.copy())
            self.act_hist.append(zeros_act.copy())

        return self._get_obs(imu_vec, is_disturbed=False), {}

    def step(self, action):
        self.current_step += 1
        raw_action = np.clip(action, -1.0, 1.0).astype(np.float32)
        prev_action = self.act_hist[-1]
        prev2_action = self.act_hist[-2]

        target_qpos = self.spec_cfg.nominal_qpos + raw_action * self.spec_cfg.stand_action_scale
        self.act_sim.start_command(target_qpos)

        pushing_now = self.push_steps_remaining > 0
        if pushing_now:
            self.push_steps_remaining -= 1
        if self.recovery_steps_remaining > 0:
            self.recovery_steps_remaining -= 1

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

        # Sample realistic external pushes (55% pitch, 25% roll, 20% diag)
        trigger_early = (self.current_step == self.early_push_step)
        if self.push_training and self.push_steps_remaining == 0 and self.recovery_steps_remaining == 0:
            if trigger_early or self.rng.random() < 0.016:
                r = float(self.rng.random())
                if r < 0.55:
                    angle = float(self.rng.choice([np.pi / 2, 3 * np.pi / 2]) + self.rng.uniform(-0.25, 0.25))
                    if self.rng.random() < 0.20:
                        mag = float(self.rng.uniform(6.0, 10.0))
                        dur = 1
                        z_off = float(self.rng.uniform(0.0, 0.05))
                    else:
                        mag = float(self.rng.uniform(2.0, 7.0))
                        dur = int(self.rng.integers(2, 4))
                        z_off = float(self.rng.uniform(-0.02, 0.05))
                elif r < 0.80:
                    angle = float(self.rng.choice([0.0, np.pi]) + self.rng.uniform(-0.25, 0.25))
                    mag = float(self.rng.uniform(3.0, 9.5))
                    dur = int(self.rng.integers(2, 4))
                    z_off = float(self.rng.uniform(-0.02, 0.05))
                else:
                    angle = float(self.rng.uniform(0.0, 2.0 * np.pi))
                    mag = float(self.rng.uniform(2.5, 7.5))
                    dur = int(self.rng.integers(2, 4))
                    z_off = float(self.rng.uniform(-0.02, 0.05))
                self.apply_push(np.cos(angle) * mag, np.sin(angle) * mag, duration_steps=dur, z_offset=z_off)

        # Read IMU observation & ground-truth physics state for reward
        roll_obs, pitch_obs, gyro_obs = self.act_sim.read_imu_obs(self.data, self.rng, self.dt, self.domain_randomization)
        imu_vec = np.array([roll_obs * 2.0, pitch_obs * 2.0, gyro_obs[0] * 0.25, gyro_obs[1] * 0.25, gyro_obs[2] * 0.25], dtype=np.float32)
        self.imu_hist.append(imu_vec)
        self.act_hist.append(raw_action.copy())

        true_roll, true_pitch = self.act_sim.read_true_imu_angles(self.data)
        true_tilt_sq = true_roll * true_roll + true_pitch * true_pitch
        true_gyro = self.data.sensordata[self.gyro_adr : self.gyro_adr + 3]
        true_gyro_sq = float(np.sum(np.square(true_gyro)))
        torso_z = float(self.data.qpos[2])
        root_drift_sq = float(self.data.qpos[0] ** 2 + self.data.qpos[1] ** 2)
        qpos = self.data.qpos[self.qpos_indices]
        qvel = self.data.qvel[self.qvel_indices]

        _, r_foot_tilt_sq, l_foot_tilt_sq = self._compute_body_vel_and_foot_tilt()
        r_con, l_con = self._count_foot_contacts()
        foot_flat = 0.5 * (min(r_con, 4) / 4.0 + min(l_con, 4) / 4.0)

        is_disturbed = (
            pushing_now
            or self.recovery_steps_remaining > 0
            or true_tilt_sq > 0.0012
            or true_gyro_sq > 0.04
        )

        r_upright = 0.65 * float(np.exp(-22.0 * true_tilt_sq)) + 0.35 * float(np.exp(-5.0 * true_tilt_sq))
        r_height = 0.15 * float(np.exp(-35.0 * (torso_z - self.spec_cfg.nominal_torso_z_m) ** 2))
        r_foot = 0.20 * foot_flat - 0.35 * (r_foot_tilt_sq + l_foot_tilt_sq)
        drift_w = -0.4 if self.floor_friction < 0.40 else -1.5
        r_drift = drift_w * root_drift_sq

        q_err_sq = float(np.sum(np.square(qpos - self.spec_cfg.nominal_qpos)))
        if is_disturbed:
            r_posture = 0.0
            r_action = 0.0
            r_sym = 0.0
            r_rate = -0.008 * float(np.sum(np.square(raw_action - prev_action)))
            r_accel = -0.004 * float(np.sum(np.square(raw_action - 2.0 * prev_action + prev2_action)))
        else:
            r_posture = 0.35 * float(np.exp(-12.0 * q_err_sq))
            r_action = -0.045 * float(np.sum(np.square(raw_action)))
            r_sym = -0.03 * float((qpos[0] - qpos[5])**2 + (qpos[1] - qpos[6])**2 + (qpos[2] - qpos[7])**2 + (qpos[3] - qpos[8])**2)
            r_rate = -0.030 * float(np.sum(np.square(raw_action - prev_action)))
            r_accel = -0.012 * float(np.sum(np.square(raw_action - 2.0 * prev_action + prev2_action)))

        r_ang = -0.020 * true_gyro_sq
        r_qvel = -0.0015 * float(np.sum(np.square(qvel)))
        r_alive = 0.30

        reward = float(
            r_upright + r_height + r_foot + r_drift + r_posture + r_action + r_sym
            + r_rate + r_accel + r_ang + r_qvel + r_alive
        )

        terminated = False
        if torso_z < 0.16 or true_tilt_sq > 0.55:
            terminated = True
            reward -= 20.0

        truncated = self.current_step >= self.max_episode_steps
        obs = self._get_obs(imu_vec, is_disturbed=is_disturbed)

        info = {
            "torso_z": torso_z,
            "roll_deg": float(np.degrees(true_roll)),
            "pitch_deg": float(np.degrees(true_pitch)),
            "tilt_deg": float(np.degrees(np.sqrt(true_tilt_sq))),
            "root_drift_m": float(np.sqrt(root_drift_sq)),
            "foot_flatness": float(foot_flat),
            "max_joint_delta_deg": float(np.degrees(np.max(np.abs(raw_action * self.spec_cfg.stand_action_scale)))),
            "is_disturbed": bool(is_disturbed),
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
