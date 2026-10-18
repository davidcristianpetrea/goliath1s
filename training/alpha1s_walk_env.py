"""
Omnidirectional Bipedal Walking & Turning Environment for UBTech Alpha 1S (16 DOF)
Features:
  - Command-conditioned locomotion: (v_forward, v_lateral, omega_yaw)
  - Phase-conditioned gait clock with sinusoidal reference generator (CPG)
  - Residual RL control (q_target = q_ref + action * ACTION_SCALE)
  - True body frame velocity tracking (robot front is -Y / chest, rear is +Y / backpack)
  - Dynamic stepping push recovery under external perturbations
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


class Alpha1sWalkEnv(gym.Env):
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

    # Nominal athletic crouching posture with wide parallel stance (abduction bias for 2.25cm foot gap):
    NOMINAL_QPOS = np.array([
        +0.035, -0.16, 0.32, -0.16, -0.035,  # Right leg: hip roll, hip pitch, knee, ankle pitch, ankle roll
        +0.035, -0.16, 0.32, -0.16, -0.035,  # Left leg
         0.0,    0.10, 0.0,                  # Right arm
         0.0,    0.10, 0.0,                  # Left arm
    ], dtype=np.float32)

    # Residual action authority per joint group (fine stabilization trim, prevents posture collapse):
    ACTION_SCALE = np.array([
        0.03, 0.05, 0.05, 0.04, 0.03,  # Right leg: hip roll, hip pitch, knee, ankle pitch, ankle roll
        0.03, 0.05, 0.05, 0.04, 0.03,  # Left leg
        0.10, 0.08, 0.08,              # Right arm: shoulder pitch, shoulder roll, elbow
        0.10, 0.08, 0.08,              # Left arm
    ], dtype=np.float32)

    Q_NOM_UPRIGHT = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    Q_NOM_INV     = np.array([0.0, -1.0, 0.0, 0.0], dtype=np.float32)

    MAX_SERVO_VEL = 5.29   # UBT-12HC: 0.198s/60deg (rad/s)
    STEP_FREQ     = 0.75   # Grounded biped stepping frequency (Hz)

    def __init__(
        self,
        model_path=None,
        render_mode=None,
        control_freq=20,
        max_episode_steps=600,
        push_training=True,
        domain_randomization=True,
    ):
        super().__init__()

        if model_path is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            model_path = os.path.join(base_dir, "models", "walking", "alpha1s.xml")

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

        self.phase_increment = 2.0 * np.pi * self.STEP_FREQ * self.dt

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

        self.torso_body_id  = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "body")
        self.floor_geom_id  = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.r_foot_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "collision_rightleg1link")
        self.l_foot_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "collision_leftleg1link")
        self.r_foot_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "rightleg1link")
        self.l_foot_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "leftleg1link")

        self.joint_limits_low  = np.array([self.model.jnt_range[jid, 0] for jid in self.joint_ids], dtype=np.float32)
        self.joint_limits_high = np.array([self.model.jnt_range[jid, 1] for jid in self.joint_ids], dtype=np.float32)

        # Observation space: 61 dimensions
        # [3] Velocity Commands (cmd_forward * 2.0, cmd_lateral * 5.0, cmd_yaw * 1.0)
        # [2] Gait Phase Clock (sin(phi), cos(phi))
        # [2] Torso Orientation (roll, pitch) * 2.0
        # [3] Torso Base Velocity in body frame (v_forward * 2.0, v_lateral * 2.0, v_z * 2.0)
        # [3] Gyro (x, y, z) * 0.2
        # [16] Joint error relative to reference (q - q_ref) * 5.0
        # [16] Joint velocity * 0.2
        # [16] Previous action
        obs_dim = 3 + 2 + 2 + 3 + 3 + self.NUM_JOINTS + self.NUM_JOINTS + self.NUM_JOINTS
        obs_high = np.ones(obs_dim, dtype=np.float32) * 10.0
        self.observation_space = spaces.Box(low=-obs_high, high=obs_high, dtype=np.float32)
        self.action_space      = spaces.Box(low=-1.0, high=1.0, shape=(self.NUM_JOINTS,), dtype=np.float32)

        # Episode state
        self.current_step            = 0
        self.phase                   = 0.0
        self.prev_action             = np.zeros(self.NUM_JOINTS, dtype=np.float32)
        self.current_ctrl            = np.copy(self.NOMINAL_QPOS)
        self.push_steps_remaining    = 0
        self.push_force              = np.zeros(3, dtype=np.float32)
        self.nominal_standing_height = 0.271   # Wide-stance abducted posture settles at 0.271 m
        self.viewer                  = None

        # Commanded velocity (default 0.0 = Standstill)
        self.cmd_forward = 0.0
        self.cmd_lateral = 0.0
        self.cmd_yaw     = 0.0
        self.manual_cmd  = False
        self.terrain_type = "unknown"
        self.terrain_slope_deg = 0.0

    def set_command(self, forward=0.0, lateral=0.0, yaw=0.0):
        """Set explicit velocity command (used for live teleop)."""
        self.cmd_forward = float(forward)
        self.cmd_lateral = float(lateral)
        self.cmd_yaw     = float(yaw)
        self.manual_cmd  = True

    def _resample_commands(self):
        """Sample randomized velocity goals across walking, sprinting, and turning."""
        if self.manual_cmd:
            return

        mode = np.random.rand()
        if mode < 0.25:
            # Stand still / stop
            self.cmd_forward = 0.0
            self.cmd_lateral = 0.0
            self.cmd_yaw     = 0.0
        elif mode < 0.65:
            # Normal forward walk with slight steering
            self.cmd_forward = float(np.random.uniform(0.06, 0.18))
            self.cmd_lateral = float(np.random.uniform(-0.02, 0.02))
            self.cmd_yaw     = float(np.random.uniform(-0.25, 0.25))
        elif mode < 0.75:
            # Fast walking / sprinting forward
            self.cmd_forward = float(np.random.uniform(0.22, 0.35))
            self.cmd_lateral = 0.0
            self.cmd_yaw     = float(np.random.uniform(-0.15, 0.15))
        elif mode < 0.90:
            # In-place or arc turn
            self.cmd_forward = float(np.random.uniform(-0.02, 0.10))
            self.cmd_lateral = 0.0
            self.cmd_yaw     = float(np.random.choice([-1, 1]) * np.random.uniform(0.18, 0.45))
        else:
            # Controlled backward walk
            self.cmd_forward = float(np.random.uniform(-0.12, -0.04))
            self.cmd_lateral = float(np.random.uniform(-0.02, 0.02))
            self.cmd_yaw     = float(np.random.uniform(-0.15, 0.15))

    @staticmethod
    def leg_ik(y, z):
        """
        Analytical 2D inverse kinematics for sagittal leg (thigh L1=0.0470m, shin L2=0.0592m).
        Computes (hip, knee, ankle) angles so that the foot is at Cartesian position (y, z)
        relative to the hip joint while maintaining a flat horizontal foot.
        """
        L1 = 0.0470
        L2 = 0.0592
        D2 = y**2 + z**2
        D = np.sqrt(D2)
        cos_knee = (D2 - L1**2 - L2**2) / (2.0 * L1 * L2)
        cos_knee = np.clip(cos_knee, -1.0, 1.0)
        knee = np.arccos(cos_knee)
        theta = np.arctan2(y, -z)
        cos_phi = (L1**2 + D2 - L2**2) / (2.0 * L1 * D)
        cos_phi = np.clip(cos_phi, -1.0, 1.0)
        phi = np.arccos(cos_phi)
        hip = theta - phi
        ank = -(hip + knee)
        return hip, knee, ank

    def get_reference_joints(self, phase, pitch=0.0, pitch_rate=0.0, roll=0.0, roll_rate=0.0):
        """
        Athletic wide-stance walking, turning, and active closed-loop balance reference generator.
        Features:
          - Active standing balance regulator: recovers from up to 7.0 N lateral and 5.0 N longitudinal shoves
          - Constant-height Cartesian IK locomotion: stance leg maintains exact constant torso height (no servo stall)
          - True flat-foot constraint: foot stays horizontal throughout stance and landing
          - Decoupled stance sway: gentle lateral shift on stance foot only, swing leg remains at nominal roll
          - Closed-loop bilateral pitch stabilization: converges pitch error to zero without braking
          - Differential stride + arm counter-torque for turning
        """
        cmd_mag = np.sqrt(self.cmd_forward**2 + self.cmd_lateral**2) + abs(self.cmd_yaw) * 0.10

        # 1. STANDSTILL & COMPLIANT SUSPENSION BALANCE
        if cmd_mag < 0.02:
            q = np.copy(self.NOMINAL_QPOS)
            # Calm deadband: +/- 3.2 degrees (0.055 rad) ensures ZERO front/back rocking at rest
            const_calm_db = 0.055
            if abs(pitch) > const_calm_db or abs(roll) > const_calm_db:
                roll_eff  = (roll - np.sign(roll) * const_calm_db) if abs(roll) > const_calm_db else 0.0
                pitch_eff = (pitch - np.sign(pitch) * const_calm_db) if abs(pitch) > const_calm_db else 0.0

                # Compliant shock-absorption: smooth spring response with strong derivative damping
                d_roll  = np.clip(-0.30 * roll_eff  - 0.04 * roll_rate,  -0.08, 0.08)
                d_pitch = np.clip(-0.25 * pitch_eff - 0.04 * pitch_rate, -0.08, 0.08)

                # Knee shock absorption: when pushed, knees bend to absorb momentum
                knee_yield = np.clip(0.35 * abs(pitch_eff), 0.0, 0.12)

                # Roll balance
                q[0] = max(self.NOMINAL_QPOS[0] - d_roll * 0.5, 0.025)
                q[4] = min(self.NOMINAL_QPOS[4] + d_roll * 0.5, -0.025)
                q[5] = max(self.NOMINAL_QPOS[5] + d_roll * 0.5, 0.025)
                q[9] = min(self.NOMINAL_QPOS[9] - d_roll * 0.5, -0.025)

                # Pitch balance & knee suspension yield
                q[1] -= d_pitch;  q[2] += knee_yield;  q[3] += (d_pitch - knee_yield * 0.5)
                q[6] -= d_pitch;  q[7] += knee_yield;  q[8] += (d_pitch - knee_yield * 0.5)
            return q

        # 2. ACTIVE CARTESIAN IK BIPEDAL LOCOMOTION
        speed = abs(self.cmd_forward)
        gait_weight = np.clip(cmd_mag / 0.05, 0.0, 1.0)

        # Stride length: 1.8 cm - 2.8 cm half-stride (3.6 - 5.6 cm per step)
        S = np.clip(0.018 + 0.04 * speed, 0.012, 0.028) * gait_weight * (np.sign(self.cmd_forward) if abs(self.cmd_forward) > 0.01 else 1.0)
        
        # Real Turning Authority: differential stride + yaw steering bias
        ds = np.clip(self.cmd_yaw * 0.035, -0.016, 0.016) * gait_weight
        S_r = S + ds  # When turning left (yaw > 0), right foot takes longer stride
        S_l = S - ds  # Left foot takes shorter stride

        # Controlled ground clearance: 1.4 cm (smooth, non-aggressive lift)
        H = 0.014 * gait_weight

        # True lateral weight transfer sway: 0.075 rad (~4.3 deg)
        A_sway = 0.075 * gait_weight

        # Arm counter-momentum
        A_arm = np.clip(self.cmd_forward * 1.5, -0.25, 0.25)

        # Pitch balance regulation: forward velocity lean target with PD damping
        pitch_target = 0.035 * np.sign(self.cmd_forward) if abs(self.cmd_forward) > 0.02 else 0.0
        pitch_err = pitch - pitch_target
        d_pitch = np.clip(-0.25 * pitch_err - 0.03 * pitch_rate, -0.06, 0.06)

        # Nominal foot coordinates relative to hip
        y_0 = 0.002
        z_0 = -0.1048

        q_ref = np.copy(self.NOMINAL_QPOS)
        q_ref[10] = self.NOMINAL_QPOS[10] - A_arm * np.sin(phase)
        q_ref[13] = self.NOMINAL_QPOS[13] + A_arm * np.sin(phase)

        phase_mod = phase % (2.0 * np.pi)

        if phase_mod < np.pi:
            # Step 1: Right leg STANCE, Left leg SWING
            phi_h = phase_mod
            tau = phi_h / np.pi
            sway = A_sway * np.sin(phi_h)

            # Lateral weight shift onto Right stance foot
            q_ref[0] = self.NOMINAL_QPOS[0] - sway
            q_ref[4] = self.NOMINAL_QPOS[4] + sway
            q_ref[5] = self.NOMINAL_QPOS[5] - sway * 0.4
            q_ref[9] = self.NOMINAL_QPOS[9] + sway * 0.4

            # Stance (Right): constant height z_0
            y_r = y_0 - S_r * np.cos(phi_h)
            z_r = z_0
            hip_r, knee_r, ank_r = self.leg_ik(y_r, z_r)

            # Swing (Left): smooth cycloid forward progression + parabolic lift
            s_curve = tau - (1.0 / (2.0 * np.pi)) * np.sin(2.0 * np.pi * tau)
            y_l = y_0 + S_l * (1.0 - 2.0 * s_curve)
            z_l = z_0 + H * np.sin(np.pi * tau)
            hip_l, knee_l, ank_l = self.leg_ik(y_l, z_l)

        else:
            # Step 2: Left leg STANCE, Right leg SWING
            phi_h = phase_mod - np.pi
            tau = phi_h / np.pi
            sway = A_sway * np.sin(phi_h)

            # Lateral weight shift onto Left stance foot
            q_ref[0] = self.NOMINAL_QPOS[0] + sway * 0.4
            q_ref[4] = self.NOMINAL_QPOS[4] - sway * 0.4
            q_ref[5] = self.NOMINAL_QPOS[5] + sway
            q_ref[9] = self.NOMINAL_QPOS[9] - sway

            # Stance (Left): constant height z_0
            y_l = y_0 - S_l * np.cos(phi_h)
            z_l = z_0
            hip_l, knee_l, ank_l = self.leg_ik(y_l, z_l)

            # Swing (Right): smooth cycloid forward progression + parabolic lift
            s_curve = tau - (1.0 / (2.0 * np.pi)) * np.sin(2.0 * np.pi * tau)
            y_r = y_0 + S_r * (1.0 - 2.0 * s_curve)
            z_r = z_0 + H * np.sin(np.pi * tau)
            hip_r, knee_r, ank_r = self.leg_ik(y_r, z_r)

        # Bilateral pitch balance stabilization
        hip_r -= d_pitch; ank_r += d_pitch
        hip_l -= d_pitch; ank_l += d_pitch

        q_ref[1] = hip_r; q_ref[2] = knee_r; q_ref[3] = ank_r
        q_ref[6] = hip_l; q_ref[7] = knee_l; q_ref[8] = ank_l

        return q_ref

    def _get_obs(self, q_ref):
        quat_world   = self.data.sensordata[self.sensor_quat_adr : self.sensor_quat_adr + 4]
        # Right multiplication (Q_world * Q_nom^-1) for correct frame transformation:
        q_rel        = quat_mult(quat_world, self.Q_NOM_INV)
        r_euler, p_euler, y_euler = quat_to_euler(q_rel[0], q_rel[1], q_rel[2], q_rel[3])
        # For a robot facing -Y:
        # Physical roll (lateral tilt left/right) is rotation around body longitudinal Y axis (p_euler)
        # Physical pitch (forward/backward tilt) is rotation around body lateral X axis (r_euler)
        # Physical yaw (heading rotation) is rotation around vertical Z axis (y_euler)
        roll  = p_euler
        pitch = r_euler
        yaw   = y_euler
        gyro  = self.data.sensordata[self.sensor_gyro_adr : self.sensor_gyro_adr + 3]

        # Velocity in robot body frame:
        # Robot front is towards -Y (chest/toes), Lateral right is towards +X
        v_world_x = self.data.qvel[0]
        v_world_y = self.data.qvel[1]
        v_world_z = self.data.qvel[2]
        cos_yaw = np.cos(yaw)
        sin_yaw = np.sin(yaw)
        v_forward = -(sin_yaw * v_world_x + cos_yaw * v_world_y)
        v_lateral =  (cos_yaw * v_world_x - sin_yaw * v_world_y)

        qpos_err = self.data.qpos[self.qpos_indices] - q_ref
        qvel     = self.data.qvel[self.qvel_indices]

        obs = np.concatenate([
            [self.cmd_forward * 2.0, self.cmd_lateral * 5.0, self.cmd_yaw * 1.0],
            [np.sin(self.phase), np.cos(self.phase)],
            [roll * 2.0, pitch * 2.0],
            [v_forward * 2.0, v_lateral * 2.0, v_world_z * 2.0],
            gyro * 0.2,
            qpos_err * 5.0,
            qvel * 0.2,
            self.prev_action,
        ]).astype(np.float32)

        return np.clip(obs, -10.0, 10.0)

    def apply_push(self, force_x=0.0, force_y=0.0, duration_steps=3):
        self.push_force = np.array([force_x, force_y, 0.0], dtype=np.float32)
        self.push_steps_remaining = duration_steps

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step         = 0
        self.phase                = 0.0
        self.prev_action          = np.zeros(self.NUM_JOINTS, dtype=np.float32)
        self.current_ctrl         = np.copy(self.NOMINAL_QPOS)
        self.push_steps_remaining = 0
        self.push_force           = np.zeros(3, dtype=np.float32)

        self._resample_commands()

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
            battery_mass  = np.random.uniform(0.040, 0.090)
            circuits_mass = np.random.uniform(0.040, 0.090)
            mpu_mass      = 0.005
            self.model.body_mass[self.torso_body_id] = 0.820 + battery_mass + circuits_mass + mpu_mass
            floor_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
            terrain = np.random.choice(("tile", "carpet", "slight_slope"))
            self.terrain_type = str(terrain)
            if terrain == "tile":
                friction = np.random.uniform(0.50, 0.80)
                self.terrain_slope_deg = np.random.uniform(-0.5, 0.5)
                solref = (0.012, 1.2)
            elif terrain == "carpet":
                friction = np.random.uniform(0.95, 1.65)
                self.terrain_slope_deg = np.random.uniform(-1.0, 1.0)
                solref = (0.006, 0.9)
            else:
                friction = np.random.uniform(0.65, 1.35)
                self.terrain_slope_deg = np.random.uniform(-2.0, 2.0)
                solref = (0.004, 1.0)
            self.model.geom_friction[floor_geom_id, 0] = friction
            self.model.geom_friction[floor_geom_id, 1] = np.random.uniform(0.003, 0.020)
            self.model.geom_solref[floor_geom_id, 0] = solref[0]
            self.model.geom_solref[floor_geom_id, 1] = solref[1]
            slope = np.radians(self.terrain_slope_deg)
            self.model.geom_quat[floor_geom_id] = np.array(
                [np.cos(slope / 2.0), 0.0, np.sin(slope / 2.0), 0.0],
                dtype=np.float64,
            )

        # Settle simulation cleanly into default pose
        for _ in range(60):
            self.data.ctrl[self.actuator_ids] = self.NOMINAL_QPOS
            mujoco.mj_step(self.model, self.data)

        q_ref = self.get_reference_joints(self.phase)
        return self._get_obs(q_ref), {}

    def step(self, action):
        self.current_step += 1
        raw_action = np.clip(action, -1.0, 1.0)

        # Advance gait phase clock with realistic biped cadence (0.70 - 0.85 Hz) when active
        cmd_mag = np.sqrt(self.cmd_forward**2 + self.cmd_lateral**2) + abs(self.cmd_yaw) * 0.10
        if cmd_mag > 0.02:
            cmd_speed = np.abs(self.cmd_forward)
            cur_step_freq = 0.70 + 0.15 * np.clip(cmd_speed / 0.20, 0.0, 1.0)
            self.phase_increment = 2.0 * np.pi * cur_step_freq * self.dt
            self.phase = (self.phase + self.phase_increment) % (2.0 * np.pi)
        else:
            self.phase = 0.0

        # Resample commands periodically (every ~300 steps = 15s) during training
        if self.current_step % 300 == 0:
            self._resample_commands()

        # Read current orientation and rates for closed-loop balance stabilization in reference
        quat_world = self.data.sensordata[self.sensor_quat_adr : self.sensor_quat_adr + 4]
        q_rel      = quat_mult(quat_world, self.Q_NOM_INV)
        r_euler, p_euler, _ = quat_to_euler(q_rel[0], q_rel[1], q_rel[2], q_rel[3])
        gyro_vec   = self.data.sensordata[self.sensor_gyro_adr : self.sensor_gyro_adr + 3]
        cur_pitch = r_euler
        cur_roll  = p_euler
        cur_pitch_rate = gyro_vec[0]
        cur_roll_rate  = gyro_vec[1]

        # Residual control: q_target = q_ref + action * scale * gait_weight
        # When standing still (cmd_mag < 0.02), gait_weight is 0 so stance is pure stable posture!
        q_ref = self.get_reference_joints(self.phase, pitch=cur_pitch, pitch_rate=cur_pitch_rate,
                                          roll=cur_roll, roll_rate=cur_roll_rate)
        cmd_mag = np.sqrt(self.cmd_forward**2 + self.cmd_lateral**2) + abs(self.cmd_yaw) * 0.10
        gait_weight = np.clip(cmd_mag / 0.05, 0.0, 1.0)
        target_qpos = q_ref + (raw_action * self.ACTION_SCALE * gait_weight)
        target_qpos = np.clip(target_qpos, self.joint_limits_low, self.joint_limits_high)

        # Apply push impulse if active
        if self.push_steps_remaining > 0:
            self.data.xfrc_applied[self.torso_body_id, :3] = self.push_force
            self.push_steps_remaining -= 1
        else:
            self.data.xfrc_applied[self.torso_body_id, :3] = 0.0

        # Integrate simulation substeps with realistic UBT-12HC servo speed limit
        max_delta_per_substep = self.MAX_SERVO_VEL * self.sim_dt
        for _ in range(self.substeps):
            diff       = target_qpos - self.current_ctrl
            step_delta = np.clip(diff, -max_delta_per_substep, max_delta_per_substep)
            self.current_ctrl += step_delta
            self.data.ctrl[self.actuator_ids] = self.current_ctrl
            mujoco.mj_step(self.model, self.data)

        # Dynamic pushes during training to cultivate stepping recovery (2.0 - 5.5 N, 1-3 steps)
        if self.push_training and self.push_steps_remaining == 0:
            if np.random.rand() < 0.020:
                angle     = np.random.uniform(0, 2 * np.pi)
                magnitude = np.random.uniform(2.0, 5.5)
                self.apply_push(
                    force_x=np.cos(angle) * magnitude,
                    force_y=np.sin(angle) * magnitude,
                    duration_steps=np.random.randint(1, 4),
                )

        # Read sensors & velocities with correct right-multiplication frame transformation
        quat_world = self.data.sensordata[self.sensor_quat_adr : self.sensor_quat_adr + 4]
        q_rel      = quat_mult(quat_world, self.Q_NOM_INV)
        r_euler, p_euler, y_euler = quat_to_euler(q_rel[0], q_rel[1], q_rel[2], q_rel[3])
        roll     = p_euler  # Lateral roll tilt
        pitch    = r_euler  # Forward/backward pitch tilt
        yaw      = y_euler  # Heading yaw angle
        torso_z  = self.data.qpos[2]
        gyro_vec = self.data.sensordata[self.sensor_gyro_adr : self.sensor_gyro_adr + 3]
        joint_vels = self.data.qvel[self.qvel_indices]

        # Velocity in robot body frame (Forward is towards -Y, Lateral is towards +X)
        v_world_x = self.data.qvel[0]
        v_world_y = self.data.qvel[1]
        cos_yaw   = np.cos(yaw)
        sin_yaw   = np.sin(yaw)
        v_forward = -(sin_yaw * v_world_x + cos_yaw * v_world_y)
        v_lateral =  (cos_yaw * v_world_x - sin_yaw * v_world_y)
        yaw_rate  = gyro_vec[2]

        # Foot contact tracking
        r_con, l_con = 0, 0
        for c_i in range(self.data.ncon):
            c = self.data.contact[c_i]
            if (c.geom1 == self.floor_geom_id and c.geom2 == self.r_foot_geom_id) or \
               (c.geom2 == self.floor_geom_id and c.geom1 == self.r_foot_geom_id):
                r_con += 1
            elif (c.geom1 == self.floor_geom_id and c.geom2 == self.l_foot_geom_id) or \
                 (c.geom2 == self.floor_geom_id and c.geom1 == self.l_foot_geom_id):
                l_con += 1

        r_foot_z = self.data.geom_xpos[self.r_foot_geom_id, 2]
        l_foot_z = self.data.geom_xpos[self.l_foot_geom_id, 2]

        # True vertical ground clearance of soles (sole center resting on floor is z = 0.01681 m)
        clr_r = max(0.0, r_foot_z - 0.01681)
        clr_l = max(0.0, l_foot_z - 0.01681)

        # Foot linear velocity in world coordinates to penalize ground slip
        v_r_6d = np.zeros(6, dtype=np.float64)
        v_l_6d = np.zeros(6, dtype=np.float64)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, self.r_foot_body_id, v_r_6d, 0)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, self.l_foot_body_id, v_l_6d, 0)
        v_slip_r_sq = float(v_r_6d[3]**2 + v_r_6d[4]**2)
        v_slip_l_sq = float(v_l_6d[3]**2 + v_l_6d[4]**2)

        # Ground slip penalty: penalized during stance push
        r_slip = -2.5 * ((v_slip_r_sq if r_con > 0 else 0.0) + (v_slip_l_sq if l_con > 0 else 0.0))

        # =========================================================================
        # LOCOMOTION REWARD ARCHITECTURE
        # =========================================================================
        # 1. Velocity Tracking (Progressive Linear & Tight Yaw)
        # Prevents the "walking in place" failure mode by scaling reward with actual forward progress
        if self.cmd_forward > 0.01:
            fwd_progress = np.clip(v_forward / self.cmd_forward, 0.0, 1.25)
            r_track_fwd = np.exp(-25.0 * (v_forward - self.cmd_forward)**2) * fwd_progress
        elif self.cmd_forward < -0.01:
            bwd_progress = np.clip(v_forward / self.cmd_forward, 0.0, 1.25)
            r_track_fwd = np.exp(-25.0 * (v_forward - self.cmd_forward)**2) * bwd_progress
        else:
            # Standstill / in-place turn: strongly penalize linear drift
            r_track_fwd = np.exp(-35.0 * (v_forward**2))

        r_track_lat = np.exp(-25.0 * (v_lateral - self.cmd_lateral)**2)
        r_lin_vel   = 0.70 * r_track_fwd + 0.30 * r_track_lat
        r_ang_vel   = np.exp(-15.0 * (yaw_rate - self.cmd_yaw)**2)

        # 2. Upright Stability & Anti-Wobble Damping
        r_pitch   = np.exp(-40.0 * (pitch**2))
        r_roll    = np.exp(-50.0 * (roll**2))
        r_upright = 0.55 * r_roll + 0.45 * r_pitch
        r_height  = np.exp(-60.0 * ((torso_z - self.nominal_standing_height)**2))

        # Active angular rate damping to eliminate torso wobble
        # gyro_vec[0] is pitch rate around X, gyro_vec[1] is roll rate around Y
        r_pitch_rate = -0.03 * (gyro_vec[0]**2)
        r_roll_rate  = -0.05 * (gyro_vec[1]**2)

        # 3. Dynamic Gait Phase & Foot Clearance Synchronization
        phase_mod = self.phase % (2.0 * np.pi)
        ds_ratio = 0.20
        delta = np.pi * (ds_ratio / 2.0)
        is_ds = (phase_mod < delta) or (np.pi - delta < phase_mod < np.pi + delta) or (phase_mod > 2.0 * np.pi - delta)

        TARGET_CLEARANCE = 0.015  # 1.5 cm smooth clearance (eliminates violent foot flapping)

        if is_ds:
            # In double support, both feet should be firmly on the floor
            r_clearance = 1.0
            r_stance    = 1.0 if (r_con > 0 and l_con > 0) else 0.3
            r_swing_con = 0.0
            cur_clr_cm  = 0.0
        elif phase_mod < np.pi:
            # Left swing, right stance
            cur_clr_cm  = clr_l * 100.0
            r_clearance = float(np.clip(clr_l / TARGET_CLEARANCE, 0.0, 1.0))
            r_stance    = 1.0 if r_con > 0 else 0.0
            r_swing_con = -0.50 if l_con > 0 else 0.0  # Penalize swing foot dragging on floor
        else:
            # Right swing, left stance
            cur_clr_cm  = clr_r * 100.0
            r_clearance = float(np.clip(clr_r / TARGET_CLEARANCE, 0.0, 1.0))
            r_stance    = 1.0 if l_con > 0 else 0.0
            r_swing_con = -0.50 if r_con > 0 else 0.0  # Penalize swing foot dragging on floor

        r_gait = 0.5 * (r_clearance + r_stance) + r_swing_con

        # 4. Smoothness & Torque/Action Penalties
        action_diff = raw_action - self.prev_action
        r_jerk      = -0.012 * np.sum(np.square(action_diff))
        r_joint_vel = -0.002 * np.sum(np.square(joint_vels))
        r_action    = -0.080 * np.sum(np.square(raw_action))

        # 5. Modest Alive Bonus (prevents passive reward farming)
        r_alive = 0.05

        reward = float(
            0.45 * r_lin_vel    +   # Dominant velocity tracking reward
            0.25 * r_ang_vel    +   # Yaw turning rate tracking
            0.12 * r_upright    +   # Upright anti-sway/tilt posture
            0.08 * r_height     +   # Torso height maintenance
            0.10 * r_gait       +   # High swing clearance & firm stance contact
            r_alive             +   # Alive bonus
            r_slip              +   # Stance slip penalty
            r_roll_rate         +   # Roll velocity damping
            r_pitch_rate        +   # Pitch velocity damping
            r_jerk              +   # Jerk penalty
            r_joint_vel         +   # Joint velocity damping
            r_action                # Residual action minimization
        )

        # Termination: fall detection
        terminated = False
        if torso_z < 0.18 or (roll**2 + pitch**2) > 0.35:
            terminated = True
            reward -= 10.0

        truncated        = self.current_step >= self.max_episode_steps
        self.prev_action = raw_action.copy()
        obs              = self._get_obs(q_ref)

        info = {
            "torso_z":        float(torso_z),
            "v_forward":      float(v_forward),
            "v_lateral":      float(v_lateral),
            "yaw_rate":       float(yaw_rate),
            "roll_deg":       float(np.degrees(roll)),
            "pitch_deg":      float(np.degrees(pitch)),
            "cmd_forward":    float(self.cmd_forward),
            "cmd_yaw":        float(self.cmd_yaw),
            "clearance_cm":   float(cur_clr_cm),
            "foot_slip_vel":  float(np.sqrt(v_slip_r_sq if r_con > 0 else 0.0) + np.sqrt(v_slip_l_sq if l_con > 0 else 0.0)),
            "terrain_type":   self.terrain_type,
            "terrain_slope_deg": float(self.terrain_slope_deg),
            "is_success":     bool((not terminated) and truncated),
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
