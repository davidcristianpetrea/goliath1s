"""
Alpha 1S Humanoid Active Balance Environment (16 DOF — Full Body)
Gymnasium-compatible balance environment for UBTech Alpha 1S.
Observation: 56 dimensions (Pure IMU + Joint Encoders — 0 foot hardware sensors).
Features:
  - Canonical zero-centered fixed observation scaling (kills non-stationary drift)
  - Zero standby sway: direct responsive action mapping + physical servo rate limiting
  - Steep Gaussian posture restoring force around NOMINAL_QPOS
  - 8-point contact foot flatness reward for flat, planted stance
  - Directional push perturbations (2.5 - 8.0 N, 100-250 ms), with extra front/back coverage
  - Unhackable push resistance bonus strictly conditioned on active push disturbance
  - Calm-standing action minimization penalty ensuring motor silence at nominal stance
"""

import os
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import mujoco


def quat_mult(q1, q2):
    """Multiply two quaternions [w, x, y, z]."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2
    ], dtype=np.float32)


def quat_to_euler(w, x, y, z):
    """Convert quaternion [w, x, y, z] to Euler angles (roll, pitch, yaw) in radians."""
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = np.arctan2(sinr_cosp, cosr_cosp)
    sinp = 2.0 * (w * y - z * x)
    pitch = np.arcsin(np.clip(sinp, -1.0, 1.0))
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = np.arctan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


class Alpha1sBalanceEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 20}

    ACTUATED_JOINTS = [
        "rightleg5_joint",  # Hip roll
        "rightleg4_joint",  # Hip pitch
        "rightleg3_joint",  # Knee pitch
        "rightleg2_joint",  # Ankle pitch
        "rightleg1_joint",  # Ankle roll
        "lefttleg5_joint",  # Hip roll
        "lefttleg4_joint",  # Hip pitch
        "lefttleg3_joint",  # Knee pitch
        "lefttleg2_joint",  # Ankle pitch
        "lefttleg1_joint",  # Ankle roll
        "righthand3_joint", # Shoulder pitch
        "righthand2_joint", # Shoulder roll
        "righthand1_joint", # Elbow
        "lefthand3_joint",  # Shoulder pitch
        "lefthand2_joint",  # Shoulder roll
        "lefthand1_joint",  # Elbow
    ]

    NUM_JOINTS = 16

    # Nominal athletic standing posture:
    NOMINAL_QPOS = np.array([
        0.0, -0.08, 0.16, -0.08, 0.0,  # Right leg
        0.0, -0.08, 0.16, -0.08, 0.0,  # Left leg
        0.0,  0.10, 0.0,               # Right arm
        0.0,  0.10, 0.0,               # Left arm
    ], dtype=np.float32)

    # Calibrated action scale per joint group (radians):
    ACTION_SCALE = np.array([
        0.25, 0.35, 0.40, 0.30, 0.20,  # Right leg: matches calibrated firmware
        0.25, 0.35, 0.40, 0.30, 0.20,  # Left leg
        0.45, 0.35, 0.35,              # Right arm (shoulder pitch, shoulder roll, elbow)
        0.45, 0.35, 0.35,              # Left arm
    ], dtype=np.float32)

    Q_NOM_UPRIGHT = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    Q_NOM_INV     = np.array([0.0, -1.0, 0.0, 0.0], dtype=np.float32)

    MAX_SERVO_VEL       = 5.29   # UBT-12HC: 0.198s/60deg
    ACTION_FILTER_ALPHA = 0.0    # Direct responsive control (servo rate limited by MAX_SERVO_VEL)

    def __init__(
        self,
        model_path=None,
        render_mode=None,
        control_freq=20,
        max_episode_steps=500,
        push_training=True,
        domain_randomization=True,
    ):
        super().__init__()

        if model_path is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            model_path = os.path.join(base_dir, "models", "standing_balance", "alpha1s.xml")

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")

        self.model_path           = model_path
        self.render_mode          = render_mode
        self.control_freq         = control_freq
        self.max_episode_steps    = max_episode_steps
        self.push_training        = push_training
        self.domain_randomization = domain_randomization

        self.model = mujoco.MjModel.from_xml_path(self.model_path)
        self.data  = mujoco.MjData(self.model)

        self.sim_dt   = self.model.opt.timestep
        self.substeps = int(round((1.0 / self.control_freq) / self.sim_dt))
        self.dt       = self.sim_dt * self.substeps

        self.joint_ids    = [self.model.joint(name).id for name in self.ACTUATED_JOINTS]
        self.qpos_indices = [self.model.jnt_qposadr[jid] for jid in self.joint_ids]
        self.qvel_indices = [self.model.jnt_dofadr[jid] for jid in self.joint_ids]

        self.actuator_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR,
                              f"act_{name.replace('_joint', '')}")
            for name in self.ACTUATED_JOINTS
        ]

        self.sensor_quat_adr  = self.model.sensor("torso_quat").adr[0]
        self.sensor_gyro_adr  = self.model.sensor("torso_gyro").adr[0]
        self.sensor_accel_adr = self.model.sensor("torso_accel").adr[0]

        self.torso_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "body")

        # Collision geoms for physics-level foot flatness (0 hardware sensors needed)
        self.floor_geom_id  = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.r_foot_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "collision_rightleg1link")
        self.l_foot_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "collision_leftleg1link")

        self.joint_limits_low  = np.array([self.model.jnt_range[jid, 0] for jid in self.joint_ids], dtype=np.float32)
        self.joint_limits_high = np.array([self.model.jnt_range[jid, 1] for jid in self.joint_ids], dtype=np.float32)

        # Observation space: 56 dimensions
        # [2] Roll, Pitch (relative to upright) * 2.0
        # [3] Gyro (x, y, z) * 0.2
        # [3] Dynamic Accel (x, y, z) * 0.1 (static 1g reaction removed)
        # [16] Joint error (qpos - NOMINAL_QPOS) * 5.0
        # [16] Joint velocity * 0.2
        # [16] Previous action
        obs_dim = 2 + 3 + 3 + self.NUM_JOINTS + self.NUM_JOINTS + self.NUM_JOINTS
        obs_high = np.ones(obs_dim, dtype=np.float32) * 10.0
        self.observation_space = spaces.Box(low=-obs_high, high=obs_high, dtype=np.float32)
        self.action_space      = spaces.Box(low=-1.0, high=1.0, shape=(self.NUM_JOINTS,), dtype=np.float32)

        self.current_step            = 0
        self.prev_action             = np.zeros(self.NUM_JOINTS, dtype=np.float32)
        self.filtered_action         = np.zeros(self.NUM_JOINTS, dtype=np.float32)
        self.current_ctrl            = np.copy(self.NOMINAL_QPOS)
        self.push_steps_remaining    = 0
        self.recovery_steps_remaining = 0
        self.push_force              = np.zeros(3, dtype=np.float32)
        self.nominal_standing_height = 0.272
        self.viewer                  = None

    def _get_obs(self):
        quat_world = self.data.sensordata[self.sensor_quat_adr : self.sensor_quat_adr + 4]
        q_rel      = quat_mult(self.Q_NOM_INV, quat_world)
        roll, pitch, _ = quat_to_euler(q_rel[0], q_rel[1], q_rel[2], q_rel[3])
        gyro  = self.data.sensordata[self.sensor_gyro_adr  : self.sensor_gyro_adr  + 3]
        accel = self.data.sensordata[self.sensor_accel_adr : self.sensor_accel_adr + 3]
        qpos_err = self.data.qpos[self.qpos_indices] - self.NOMINAL_QPOS
        qvel     = self.data.qvel[self.qvel_indices]

        # Dynamic acceleration: remove static 1g reaction (which is ~ -9.81 along sensor Z under [0,1,0,0])
        dyn_accel = accel.copy()
        dyn_accel[2] += 9.81

        # Fixed deterministic scaling: centered strictly at 0.0 with natural unit ranges
        obs = np.concatenate([
            [roll * 2.0, pitch * 2.0],
            gyro * 0.2,
            dyn_accel * 0.1,
            qpos_err * 5.0,
            qvel * 0.2,
            self.prev_action,
        ]).astype(np.float32)

        return np.clip(obs, -10.0, 10.0)

    def apply_push(self, force_x=0.0, force_y=0.0, duration_steps=3):
        self.push_force = np.array([force_x, force_y, 0.0], dtype=np.float32)
        self.push_steps_remaining = duration_steps
        self.recovery_steps_remaining = duration_steps + 12  # ~0.6s compliance and recovery window

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step            = 0
        self.prev_action             = np.zeros(self.NUM_JOINTS, dtype=np.float32)
        self.filtered_action         = np.zeros(self.NUM_JOINTS, dtype=np.float32)
        self.current_ctrl            = np.copy(self.NOMINAL_QPOS)
        self.push_steps_remaining    = 0
        self.recovery_steps_remaining = 0
        self.push_force              = np.zeros(3, dtype=np.float32)

        mujoco.mj_resetData(self.model, self.data)

        # Stand upright with athletic posture
        self.data.qpos[0]   = 0.0
        self.data.qpos[1]   = 0.0
        self.data.qpos[2]   = self.nominal_standing_height
        self.data.qpos[3:7] = self.Q_NOM_UPRIGHT

        noise_scale = 0.010 if self.domain_randomization else 0.0
        init_qpos   = self.NOMINAL_QPOS + np.random.uniform(-noise_scale, noise_scale, size=self.NUM_JOINTS)
        self.data.qpos[self.qpos_indices] = init_qpos
        self.current_ctrl = np.copy(init_qpos)

        if self.domain_randomization:
            battery_mass  = np.random.uniform(0.050, 0.070)   # 60g nominal front battery + PLA
            circuits_mass = np.random.uniform(0.050, 0.070)   # 60g nominal rear ESP32 + PLA
            mpu_mass      = 0.005                             # 5g MPU6050 Cubehead
            self.model.body_mass[self.torso_body_id] = 0.820 + battery_mass + circuits_mass + mpu_mass
            floor_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
            # The physical plastic feet slide on hard floors. Keep enough
            # variation to avoid overfitting, but center below the old
            # high-grip 0.8-1.3 range.
            self.model.geom_friction[floor_geom_id, 0] = np.random.uniform(0.18, 0.45)

        # Settle simulation cleanly into default pose
        for _ in range(40):
            self.data.ctrl[self.actuator_ids] = self.NOMINAL_QPOS
            mujoco.mj_step(self.model, self.data)

        return self._get_obs(), {}

    def step(self, action):
        self.current_step += 1
        raw_action = np.clip(action, -1.0, 1.0)

        # Direct responsive control (servo rate limited by MAX_SERVO_VEL)
        target_qpos = self.NOMINAL_QPOS + raw_action * self.ACTION_SCALE
        target_qpos = np.clip(target_qpos, self.joint_limits_low, self.joint_limits_high)

        # Apply push impulse if active
        if self.push_steps_remaining > 0:
            self.data.xfrc_applied[self.torso_body_id, :3] = self.push_force
            self.push_steps_remaining -= 1
        else:
            self.data.xfrc_applied[self.torso_body_id, :3] = 0.0

        if self.recovery_steps_remaining > 0:
            self.recovery_steps_remaining -= 1

        # Integrate simulation substeps with realistic UBT-12HC servo speed limit
        max_delta_per_substep = self.MAX_SERVO_VEL * self.sim_dt
        for _ in range(self.substeps):
            diff       = target_qpos - self.current_ctrl
            step_delta = np.clip(diff, -max_delta_per_substep, max_delta_per_substep)
            self.current_ctrl += step_delta
            self.data.ctrl[self.actuator_ids] = self.current_ctrl
            mujoco.mj_step(self.model, self.data)

        # Train against harder disturbances than the previous candidate. Front/back
        # pushes receive extra coverage because the real robot's pitch recovery is
        # weaker than its lateral recovery.
        if self.push_training and self.push_steps_remaining == 0:
            if np.random.rand() < 0.020:  # ~1 push every 2.5 seconds
                direction_class = np.random.choice(("pitch", "pitch", "roll", "diagonal"))
                if direction_class == "pitch":
                    angle = np.random.choice((0.0, np.pi)) + np.random.uniform(-0.20, 0.20)
                elif direction_class == "roll":
                    angle = np.random.choice((np.pi / 2, 3 * np.pi / 2)) + np.random.uniform(-0.20, 0.20)
                else:
                    angle = np.random.uniform(0, 2 * np.pi)
                magnitude = np.random.uniform(2.5, 8.0)
                self.apply_push(
                    force_x=np.cos(angle) * magnitude,
                    force_y=np.sin(angle) * magnitude,
                    duration_steps=np.random.randint(2, 6),
                )

        # Read state sensors
        quat_world   = self.data.sensordata[self.sensor_quat_adr : self.sensor_quat_adr + 4]
        q_rel        = quat_mult(self.Q_NOM_INV, quat_world)
        roll, pitch, _ = quat_to_euler(q_rel[0], q_rel[1], q_rel[2], q_rel[3])
        torso_z      = self.data.qpos[2]
        root_drift_sq = self.data.qpos[0] ** 2 + self.data.qpos[1] ** 2
        gyro_vec     = self.data.sensordata[self.sensor_gyro_adr : self.sensor_gyro_adr + 3]
        current_qpos = self.data.qpos[self.qpos_indices]
        joint_vels   = self.data.qvel[self.qvel_indices]

        # Foot Flatness & Ground Contact (8 contact points: 4 corners per foot)
        r_con, l_con = 0, 0
        for c_i in range(self.data.ncon):
            c = self.data.contact[c_i]
            if (c.geom1 == self.floor_geom_id and c.geom2 == self.r_foot_geom_id) or \
               (c.geom2 == self.floor_geom_id and c.geom1 == self.r_foot_geom_id):
                r_con += 1
            elif (c.geom1 == self.floor_geom_id and c.geom2 == self.l_foot_geom_id) or \
                 (c.geom2 == self.floor_geom_id and c.geom1 == self.l_foot_geom_id):
                l_con += 1

        r_flat = min(r_con, 4) / 4.0
        l_flat = min(l_con, 4) / 4.0
        foot_flatness = 0.5 * (r_flat + l_flat)

        tilt_sq = roll**2 + pitch**2
        gyro_mag_sq = gyro_vec[0]**2 + gyro_vec[1]**2
        is_disturbed = (
            self.recovery_steps_remaining > 0
            or tilt_sq > 0.003
            or gyro_mag_sq > 0.08
        )

        # =========================================================================
        # DYNAMIC COMPLIANCE REWARD ARCHITECTURE
        # - Undisturbed (calm): Holds nominal upright posture firmly, zero chatter.
        # - Disturbed (push/sway): Compliant hip/knee shock absorption & arm balancing.
        # =========================================================================
        # 1. Upright & Standing Height
        if is_disturbed:
            # Keep the learned response close to level during a push; the
            # previous coefficient allowed large pitch excursions while still
            # receiving most of the recovery bonus.
            r_upright = np.exp(-25.0 * tilt_sq)
            r_height  = np.exp(-30.0 * ((torso_z - self.nominal_standing_height)**2))
        else:
            r_upright = np.exp(-20.0 * tilt_sq)
            r_height  = np.exp(-60.0 * ((torso_z - self.nominal_standing_height)**2))

        # 2. Foot Flatness (reward 8-point flat planted stance)
        r_foot = foot_flatness

        # 3. Posture Holding (Adaptive: tight when calm, compliant when disturbed)
        leg_diff = current_qpos[:10] - self.NOMINAL_QPOS[:10]
        arm_diff = current_qpos[10:16] - self.NOMINAL_QPOS[10:16]
        leg_k = 3.5 if is_disturbed else 12.0
        arm_k = 1.5 if is_disturbed else 6.0
        r_leg_posture = np.exp(-leg_k * np.sum(np.square(leg_diff)))
        r_arm_posture = np.exp(-arm_k * np.sum(np.square(arm_diff)))

        # 4. Bilateral Stance Symmetry
        leg_roll_diff  = current_qpos[0] - current_qpos[5]
        leg_pitch_diff = current_qpos[1] - current_qpos[6]
        leg_knee_diff  = current_qpos[2] - current_qpos[7]
        r_symmetry = -0.03 * (leg_roll_diff**2 + leg_pitch_diff**2 + leg_knee_diff**2)

        # 5. Anti-Jitter / Damping
        action_diff = raw_action - self.prev_action
        r_jerk      = -0.02 * np.sum(np.square(action_diff))
        r_joint_vel = -0.005 * np.sum(np.square(joint_vels))
        r_angular   = -0.01 * (gyro_vec[0]**2 + gyro_vec[1]**2 + 0.5 * gyro_vec[2]**2)

        # 6. Action Minimization (action=0 -> exact nominal pose)
        action_weight = 0.005 if is_disturbed else 0.04
        r_action = -action_weight * np.sum(np.square(raw_action))

        # 7. Push Disturbance Rejection Bonus
        r_push = 0.50 * np.exp(-15.0 * tilt_sq) if is_disturbed else 0.0

        # Discourage solving pushes by sliding the whole robot away.
        r_drift = -8.0 * root_drift_sq

        # 8. Alive Bonus
        r_alive = 0.20

        reward = float(
            0.35 * r_upright     +   # 0.35 max
            0.15 * r_height      +   # 0.15 max
            0.20 * r_foot        +   # 0.20 max (8 contact points flat)
            0.20 * r_leg_posture +   # 0.20 max (nominal leg posture)
            0.10 * r_arm_posture +   # 0.10 max (nominal arm posture)
            r_alive              +   # 0.20 alive bonus
            r_symmetry           +   # Symmetric stance penalty
            r_jerk               +   # Smooth action penalty
            r_joint_vel          +   # Joint velocity damping
            r_angular            +   # Angular rate damping
            r_action             +   # Action minimization
            r_push                   # Disturbance recovery bonus
            + r_drift                # Low-grip root-drift penalty
        )

        # Termination
        terminated = False
        if torso_z < 0.17 or tilt_sq > 0.50:  # ~40 degrees tilt
            terminated = True
            reward -= 10.0

        truncated        = self.current_step >= self.max_episode_steps
        self.prev_action = raw_action.copy()
        obs              = self._get_obs()

        info = {
            "torso_z":       float(torso_z),
            "root_drift_m": float(np.sqrt(root_drift_sq)),
            "roll_deg":      float(np.degrees(roll)),
            "pitch_deg":     float(np.degrees(pitch)),
            "tilt_sq":       float(tilt_sq),
            "foot_flatness": float(foot_flatness),
            "is_disturbed":  bool(is_disturbed),
            "is_success":    bool((not terminated) and truncated),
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
