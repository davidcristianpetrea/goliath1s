"""Realistic UBT-12HC actuator dynamics + SOTA full Domain Randomization + matched FLU IMU simulator."""

from __future__ import annotations

from collections import deque
import numpy as np
import mujoco

from sim.robot_config import RobotSpec


class ActuatorAndImuSim:
    """Simulates UBT-12HC quantization, latency/jitter, ramp interpolation, backlash,
    horn calibration offsets, full body mass/inertia/COM/frictionloss DR, voltage sag,
    and MPU-6050 FLU complementary filter noise.
    """

    def __init__(
        self,
        spec: RobotSpec,
        model: mujoco.MjModel,
        actuator_ids: list[int],
        joint_ids: list[int],
        imu_site_id: int,
        gyro_adr: int,
        sim_dt: float,
        v5_realism: bool = False,
    ):
        self.spec = spec
        self.model = model
        self.actuator_ids = np.array(actuator_ids, dtype=np.int32)
        self.joint_ids = np.array(joint_ids, dtype=np.int32)
        self.qpos_adr = np.array(model.jnt_qposadr[self.joint_ids], dtype=np.int32)
        self.dof_adr = np.array(model.jnt_dofadr[self.joint_ids], dtype=np.int32)
        self.torso_body_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "body"))
        self.imu_site_id = int(imu_site_id)
        self.gyro_adr = int(gyro_adr)
        self.sim_dt = float(sim_dt)
        self.n = spec.num_joints
        self.v5_realism = bool(v5_realism)

        # Baseline XML physics & actuator parameters
        self.base_kp = model.actuator_gainprm[self.actuator_ids, 0].copy()
        self.base_bias = model.actuator_biasprm[self.actuator_ids, 1:3].copy()
        self.base_forcerange = model.actuator_forcerange[self.actuator_ids].copy()
        self.base_damping = model.dof_damping[self.dof_adr].copy()
        self.base_armature = model.dof_armature[self.dof_adr].copy()
        self.base_frictionloss = model.dof_frictionloss[self.dof_adr].copy()
        self.base_body_mass = model.body_mass.copy()
        self.base_body_ipos = model.body_ipos.copy()
        self.base_body_inertia = model.body_inertia.copy()

        # Runtime episode parameters
        self.delay_substeps = 12
        self.interp_time_s = spec.servo_interp_ms / 1000.0
        self.max_servo_vel = 4.8
        self.half_backlash = np.full(self.n, 0.008, dtype=np.float32)
        self.freeplay_half = np.zeros(self.n, dtype=np.float32)
        self.joint_bias = np.zeros(self.n, dtype=np.float32)

        # DR summary fields (in body FLU coords: torso R_x(pi) maps dx->left, dy->fwd, -dz->up)
        self.dr_mass_scale = 1.0
        self.dr_payload_kg = 0.0
        self.dr_com_offset = np.zeros(3, dtype=np.float32)  # [fwd, left, up]
        self.dr_kp_scale = 1.0
        self.dr_torque_lim = float(np.mean(self.base_forcerange[:, 1]))
        self.imu_alpha = 0.96

        # Backlash + interpolation + delay buffers
        self._cmd_queue: deque[np.ndarray] = deque()
        self._ramp_start = np.copy(spec.nominal_qpos)
        self._ramp_end = np.copy(spec.nominal_qpos)
        self._ramp_elapsed = 0.0
        self._current_ctrl = np.copy(spec.nominal_qpos)
        self._last_delayed_cmd = np.copy(spec.nominal_qpos)
        self._pending_cmd = np.copy(spec.nominal_qpos)
        self._backlash_offset = np.zeros(self.n, dtype=np.float32)

        # IMU state / DR
        self.imu_roll_offset = 0.0
        self.imu_pitch_offset = 0.0
        self.gyro_bias = np.zeros(3, dtype=np.float32)
        self.gyro_noise_std = 0.0
        self.angle_noise_std = 0.0
        self._filt_roll = 0.0
        self._filt_pitch = 0.0

    def reset(
        self,
        rng: np.random.Generator,
        domain_randomization: bool,
        init_qpos: np.ndarray,
        data: mujoco.MjData,
        dr_level: float = 1.0,
    ) -> None:
        if domain_randomization and self.v5_realism:
            s = float(np.clip(dr_level, 0.0, 1.0))

            mass_scales = rng.uniform(1.0 - 0.22 * s, 1.0 + 0.22 * s, size=self.model.nbody - 1)
            self.model.body_mass[1:] = self.base_body_mass[1:] * mass_scales
            payload_kg = float(rng.uniform(-0.15 * s, 0.25 * s))
            self.model.body_mass[self.torso_body_id] = max(
                0.35, float(self.model.body_mass[self.torso_body_id]) + payload_kg
            )
            self.dr_mass_scale = float(np.mean(mass_scales))
            self.dr_payload_kg = payload_kg

            limb_ipos_off = rng.uniform(-0.004 * s, 0.004 * s, size=(self.model.nbody - 1, 3))
            self.model.body_ipos[1:] = self.base_body_ipos[1:] + limb_ipos_off
            t_off = rng.uniform(-0.015 * s, 0.015 * s, size=3).astype(np.float32)
            self.model.body_ipos[self.torso_body_id] = self.base_body_ipos[self.torso_body_id] + t_off
            self.dr_com_offset = np.array([t_off[1], t_off[0], -t_off[2]], dtype=np.float32)

            inertia_scales = rng.uniform(1.0 - 0.25 * s, 1.0 + 0.30 * s, size=(self.model.nbody - 1, 3))
            self.model.body_inertia[1:] = self.base_body_inertia[1:] * inertia_scales

            max_delay = 8 + int(round(14 * s))
            self.delay_substeps = int(rng.integers(8, max(9, max_delay + 1)))
            self.interp_time_s = float(rng.uniform(0.032, 0.032 + 0.022 * s))
            self.max_servo_vel = float(rng.uniform(4.5 - 1.5 * s, 4.5 + 0.7 * s))
            self.half_backlash = rng.uniform(0.004, 0.004 + 0.014 * s, size=self.n).astype(np.float32)
            self.freeplay_half = np.concatenate([
                rng.uniform(0.005, 0.005 + 0.030 * s, size=10),
                rng.uniform(0.005, 0.005 + 0.020 * s, size=6),
            ]).astype(np.float32)
            self.joint_bias = rng.uniform(-0.044 * s, 0.044 * s, size=self.n).astype(np.float32)

            global_kp = float(rng.uniform(1.0 - 0.35 * s, 1.0 + 0.40 * s))
            global_kv = float(rng.uniform(1.0 - 0.65 * s, 1.0 + 0.30 * s))
            per_joint_kp = rng.uniform(1.0 - 0.15 * s, 1.0 + 0.15 * s, size=self.n)
            per_joint_kv = rng.uniform(1.0 - 0.15 * s, 1.0 + 0.15 * s, size=self.n)
            kp_new = self.base_kp * global_kp * per_joint_kp
            kv_new = -self.base_bias[:, 1] * global_kv * per_joint_kv
            self.model.actuator_gainprm[self.actuator_ids, 0] = kp_new
            self.model.actuator_biasprm[self.actuator_ids, 1] = -kp_new
            self.model.actuator_biasprm[self.actuator_ids, 2] = -kv_new
            self.dr_kp_scale = global_kp

            trq_scale = float(rng.uniform(1.0 - 0.32 * s, 1.0 + 0.18 * s))
            self.model.actuator_forcerange[self.actuator_ids] = self.base_forcerange * trq_scale
            self.dr_torque_lim = float(np.mean(self.base_forcerange[:, 1])) * trq_scale

            damp_scale = rng.uniform(1.0 / (1.0 + 2.5 * s), 1.0 + s, size=self.n)
            arm_scale = rng.uniform(1.0 / (1.0 + s), 1.0 + s, size=self.n)
            self.model.dof_damping[self.dof_adr] = self.base_damping * damp_scale
            self.model.dof_armature[self.dof_adr] = self.base_armature * arm_scale
            self.model.dof_frictionloss[self.dof_adr] = rng.uniform(0.02, 0.02 + 0.10 * s, size=self.n)

            self.imu_roll_offset = float(rng.uniform(-0.044 * s, 0.044 * s))
            self.imu_pitch_offset = float(rng.uniform(-0.044 * s, 0.044 * s))
            self.gyro_bias = rng.uniform(-0.04 * s, 0.04 * s, size=3).astype(np.float32)
            self.gyro_noise_std = float(rng.uniform(0.01, 0.01 + 0.06 * s))
            self.angle_noise_std = float(rng.uniform(0.003, 0.003 + 0.009 * s))
            self.imu_alpha = float(rng.uniform(0.98 - 0.04 * s, 0.99))
        elif domain_randomization:
            s = float(np.clip(dr_level, 0.0, 1.0))

            # 1. Rigid-body inertia, limb masses, payload & COM offsets
            mass_scales = rng.uniform(1.0 - 0.20 * s, 1.0 + 0.25 * s, size=self.model.nbody - 1)
            self.model.body_mass[1:] = self.base_body_mass[1:] * mass_scales
            payload_kg = float(rng.uniform(-0.15 * s, 0.25 * s))
            self.model.body_mass[self.torso_body_id] = max(
                0.35, float(self.model.body_mass[self.torso_body_id]) + payload_kg
            )
            self.dr_mass_scale = float(np.mean(mass_scales))
            self.dr_payload_kg = payload_kg

            limb_ipos_off = rng.uniform(-0.004 * s, 0.004 * s, size=(self.model.nbody - 1, 3))
            self.model.body_ipos[1:] = self.base_body_ipos[1:] + limb_ipos_off
            t_off = rng.uniform(-0.015 * s, 0.015 * s, size=3).astype(np.float32)
            self.model.body_ipos[self.torso_body_id] = self.base_body_ipos[self.torso_body_id] + t_off
            # Body frame at upright q_nom=[0,1,0,0]: +X=left, +Y=fwd, -Z=up
            self.dr_com_offset = np.array([t_off[1], t_off[0], -t_off[2]], dtype=np.float32)

            inertia_scales = rng.uniform(1.0 - 0.25 * s, 1.0 + 0.30 * s, size=(self.model.nbody - 1, 3))
            self.model.body_inertia[1:] = self.base_body_inertia[1:] * inertia_scales

            # 2. Delay (16-60 ms), ramp (30-70 ms), speed limit, backlash, horn calibration error
            max_delay = 8 + int(round(22 * s))
            self.delay_substeps = int(rng.integers(8, max(9, max_delay + 1)))
            self.interp_time_s = float(rng.uniform(0.030, 0.030 + 0.040 * s))
            self.max_servo_vel = float(rng.uniform(5.2 - 2.2 * s, 5.2 + 0.6 * s))
            self.half_backlash = rng.uniform(0.004, 0.004 + 0.024 * s, size=self.n).astype(np.float32)
            self.joint_bias = rng.uniform(-0.044 * s, 0.044 * s, size=self.n).astype(np.float32)

            # 3. Actuator Kp/Kv (+/-35% around kp=15/7), battery torque sag, damping, armature, dry frictionloss
            global_kp = float(rng.uniform(1.0 - 0.35 * s, 1.0 + 0.35 * s))
            global_kv = float(rng.uniform(1.0 - 0.35 * s, 1.0 + 0.35 * s))
            per_joint_kp = rng.uniform(1.0 - 0.15 * s, 1.0 + 0.15 * s, size=self.n)
            per_joint_kv = rng.uniform(1.0 - 0.15 * s, 1.0 + 0.15 * s, size=self.n)
            kp_new = self.base_kp * global_kp * per_joint_kp
            kv_new = -self.base_bias[:, 1] * global_kv * per_joint_kv
            self.model.actuator_gainprm[self.actuator_ids, 0] = kp_new
            self.model.actuator_biasprm[self.actuator_ids, 1] = -kp_new
            self.model.actuator_biasprm[self.actuator_ids, 2] = -kv_new
            self.dr_kp_scale = global_kp

            torque_limit = float(rng.uniform(1.18 - 0.48 * s, 1.18 + 0.17 * s))
            self.model.actuator_forcerange[self.actuator_ids, 0] = -torque_limit
            self.model.actuator_forcerange[self.actuator_ids, 1] = torque_limit
            self.dr_torque_lim = torque_limit

            damp_scale = rng.uniform(1.0 / (1.0 + s), 1.0 + s, size=self.n)
            arm_scale = rng.uniform(1.0 / (1.0 + s), 1.0 + s, size=self.n)
            self.model.dof_damping[self.dof_adr] = self.base_damping * damp_scale
            self.model.dof_armature[self.dof_adr] = self.base_armature * arm_scale
            self.model.dof_frictionloss[self.dof_adr] = rng.uniform(0.0, 0.08 * s, size=self.n)

            # 4. IMU mounting / tare error + gyro drift + vibration noise
            self.imu_roll_offset = float(rng.uniform(-0.052 * s, 0.052 * s))
            self.imu_pitch_offset = float(rng.uniform(-0.052 * s, 0.052 * s))
            self.gyro_bias = rng.uniform(-0.04 * s, 0.04 * s, size=3).astype(np.float32)
            self.gyro_noise_std = float(rng.uniform(0.01, 0.01 + 0.07 * s))
            self.angle_noise_std = float(rng.uniform(0.003, 0.003 + 0.012 * s))
            self.imu_alpha = float(rng.uniform(0.98 - 0.05 * s, 0.99))
        else:
            self.model.body_mass[:] = self.base_body_mass
            self.model.body_ipos[:] = self.base_body_ipos
            self.model.body_inertia[:] = self.base_body_inertia
            self.dr_mass_scale = 1.0
            self.dr_payload_kg = 0.0
            self.dr_com_offset[:] = 0.0
            self.dr_kp_scale = 1.0
            self.dr_torque_lim = float(np.mean(self.base_forcerange[:, 1]))

            self.delay_substeps = 12
            self.interp_time_s = self.spec.servo_interp_ms / 1000.0
            self.max_servo_vel = 4.2 if self.v5_realism else 4.8
            self.half_backlash = np.full(self.n, 0.008, dtype=np.float32)
            self.freeplay_half = (
                np.concatenate([np.full(10, 0.012), np.full(6, 0.008)]).astype(np.float32)
                if self.v5_realism
                else np.zeros(self.n, dtype=np.float32)
            )
            self.joint_bias = np.zeros(self.n, dtype=np.float32)

            self.model.actuator_gainprm[self.actuator_ids, 0] = self.base_kp
            self.model.actuator_biasprm[self.actuator_ids, 1:3] = self.base_bias
            self.model.actuator_forcerange[self.actuator_ids] = self.base_forcerange
            self.model.dof_damping[self.dof_adr] = self.base_damping
            self.model.dof_armature[self.dof_adr] = self.base_armature
            self.model.dof_frictionloss[self.dof_adr] = self.base_frictionloss

            self.imu_roll_offset = 0.0
            self.imu_pitch_offset = 0.0
            self.gyro_bias = np.zeros(3, dtype=np.float32)
            self.gyro_noise_std = 0.0
            self.angle_noise_std = 0.0
            self.imu_alpha = 0.96

        self._current_ctrl = np.copy(init_qpos).astype(np.float32)
        self._last_delayed_cmd = np.copy(init_qpos).astype(np.float32)
        self._pending_cmd = np.copy(init_qpos).astype(np.float32)
        self._ramp_start = np.copy(init_qpos).astype(np.float32)
        self._ramp_end = np.copy(init_qpos).astype(np.float32)
        self._ramp_elapsed = self.interp_time_s
        self._backlash_offset = np.zeros(self.n, dtype=np.float32)

        self._cmd_queue.clear()
        for _ in range(self.delay_substeps + 1):
            self._cmd_queue.append(np.copy(init_qpos).astype(np.float32))

        roll, pitch = self.read_true_imu_angles(data)
        self._filt_roll = roll + self.imu_roll_offset
        self._filt_pitch = pitch + self.imu_pitch_offset

    def dr_summary(self) -> np.ndarray:
        """Return 8-float privileged DR summary vector [mass, payload, com_fwd, com_left, kp, trq, delay, backlash]."""
        return np.array([
            self.dr_mass_scale,
            self.dr_payload_kg * 4.0,
            float(self.dr_com_offset[0]) * 50.0,
            float(self.dr_com_offset[1]) * 50.0,
            self.dr_kp_scale,
            self.dr_torque_lim,
            self.delay_substeps / 32.0,
            float(np.mean(self.half_backlash)) * 33.0,
        ], dtype=np.float32)

    def start_command(self, target_qpos_rad: np.ndarray) -> np.ndarray:
        """Quantize target to 1-degree safe servo bounds and enqueue for substeps."""
        quantized = self.spec.quantize_rad(target_qpos_rad)
        self._pending_cmd = quantized
        return quantized

    def step_substep(self, data: mujoco.MjData, apply_quantized: bool = True) -> None:
        """Advance delay buffer, linear servo ramp, speed limit, and backlash by one sim_dt."""
        cmd_to_push = self._pending_cmd if apply_quantized else self._current_ctrl
        self._cmd_queue.append(cmd_to_push)
        delayed_cmd = self._cmd_queue.popleft()

        if not np.allclose(delayed_cmd, self._last_delayed_cmd, atol=1e-6):
            self._ramp_start = np.copy(self._current_ctrl)
            self._ramp_end = np.copy(delayed_cmd)
            self._ramp_elapsed = 0.0
            self._last_delayed_cmd = np.copy(delayed_cmd)

        self._ramp_elapsed += self.sim_dt
        frac = min(1.0, self._ramp_elapsed / max(self.interp_time_s, self.sim_dt))
        interp_target = self._ramp_start + frac * (self._ramp_end - self._ramp_start)

        max_delta = self.max_servo_vel * self.sim_dt
        step_delta = np.clip(interp_target - self._current_ctrl, -max_delta, max_delta)
        self._current_ctrl = self._current_ctrl + step_delta

        desired_ctrl = self._current_ctrl + self.joint_bias
        self._backlash_offset = np.clip(
            self._backlash_offset - step_delta,
            -self.half_backlash,
            self.half_backlash,
        )
        target_ctrl = desired_ctrl + self._backlash_offset
        if self.v5_realism:
            q_cur = data.qpos[self.qpos_adr]
            err = target_ctrl - q_cur
            eff_err = np.sign(err) * np.maximum(0.0, np.abs(err) - self.freeplay_half)
            data.ctrl[self.actuator_ids] = q_cur + eff_err
        else:
            data.ctrl[self.actuator_ids] = target_ctrl

    def read_true_imu_angles(self, data: mujoco.MjData) -> tuple[float, float]:
        """Exact FLU accelerometer-style roll/pitch matching ESP32 MPU-6050 formulas."""
        mat = data.site_xmat[self.imu_site_id].reshape(3, 3)
        gx, gy, gz = float(mat[2, 0]), float(mat[2, 1]), float(mat[2, 2])
        roll = float(np.arctan2(gy, gz))
        pitch = float(np.arctan2(-gx, np.hypot(gy, gz)))
        return roll, pitch

    def read_imu_obs(
        self,
        data: mujoco.MjData,
        rng: np.random.Generator,
        dt: float,
        domain_randomization: bool,
    ) -> tuple[float, float, np.ndarray]:
        """Return (roll, pitch, gyro_3d) in FLU frame with realistic complementary filter & noise."""
        true_roll, true_pitch = self.read_true_imu_angles(data)
        gyro_true = data.sensordata[self.gyro_adr : self.gyro_adr + 3].astype(np.float32)

        if domain_randomization:
            gyro_meas = gyro_true + self.gyro_bias + rng.normal(0.0, self.gyro_noise_std, size=3).astype(np.float32)
            acc_roll = true_roll + self.imu_roll_offset + float(rng.normal(0.0, self.angle_noise_std))
            acc_pitch = true_pitch + self.imu_pitch_offset + float(rng.normal(0.0, self.angle_noise_std))
            a = self.imu_alpha
            self._filt_roll = a * (self._filt_roll + float(gyro_meas[0]) * dt) + (1.0 - a) * acc_roll
            self._filt_pitch = a * (self._filt_pitch + float(gyro_meas[1]) * dt) + (1.0 - a) * acc_pitch
            return self._filt_roll, self._filt_pitch, gyro_meas
        else:
            return true_roll, true_pitch, gyro_true
