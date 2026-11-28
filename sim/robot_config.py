"""Single-source-of-truth robot specification loader and rad<->deg conversions."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
SPEC_PATH = ROOT_DIR / "config" / "robot_spec.json"
DEFAULT_XML_PATH = ROOT_DIR / "models" / "alpha1s.xml"

RAD2DEG = 180.0 / np.pi
DEG2RAD = np.pi / 180.0


@dataclass(frozen=True)
class RobotSpec:
    raw: dict
    num_joints: int
    control_freq_hz: int
    control_dt_s: float
    servo_interp_ms: int
    action_lpf_alpha: float
    stand_action_lpf: float
    stand_imu_dz_rad: float
    stand_gyro_lpf: float
    walk_action_lpf: float
    walk_imu_dz_rad: float
    walk_gyro_lpf: float
    nominal_torso_z_m: float
    foot_rest_z_m: float
    q_nom_upright: np.ndarray
    imu_site_quat: np.ndarray
    joint_names: list[str]
    joint_labels: list[str]
    servo_ids: np.ndarray
    factory_stand_deg: np.ndarray
    factory_tpose_deg: np.ndarray
    sim_to_servo_sign: np.ndarray
    safe_deg_min: np.ndarray
    safe_deg_max: np.ndarray
    nominal_qpos: np.ndarray
    stand_action_scale: np.ndarray
    walk_action_scale: np.ndarray
    safe_rad_low: np.ndarray
    safe_rad_high: np.ndarray

    def rad_to_clamped_deg(self, q_rad: np.ndarray) -> np.ndarray:
        """Convert MuJoCo joint positions (rad) -> clamped integer servo degrees (action order)."""
        delta_deg = (q_rad - self.nominal_qpos) * RAD2DEG * self.sim_to_servo_sign
        raw_deg = self.factory_stand_deg + delta_deg
        clamped = np.clip(raw_deg, self.safe_deg_min, self.safe_deg_max)
        return np.round(clamped).astype(np.float32)

    def deg_to_rad(self, servo_deg: np.ndarray) -> np.ndarray:
        """Convert integer/float servo degrees (action order) -> MuJoCo joint positions (rad)."""
        delta_deg = (servo_deg - self.factory_stand_deg) * self.sim_to_servo_sign
        return (self.nominal_qpos + delta_deg * DEG2RAD).astype(np.float32)

    def quantize_rad(self, q_rad: np.ndarray) -> np.ndarray:
        """Apply exact hardware clamp + 1-degree quantization in MuJoCo radians."""
        return self.deg_to_rad(self.rad_to_clamped_deg(q_rad))


def load_robot_spec(path: Path | str = SPEC_PATH) -> RobotSpec:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    joints = sorted(data["joints"], key=lambda j: j["action_idx"])
    assert [j["action_idx"] for j in joints] == list(range(len(joints))), "action_idx must be 0..N-1"

    nom = np.array([j["nominal_qpos"] for j in joints], dtype=np.float32)
    stand_deg = np.array([j["factory_stand_deg"] for j in joints], dtype=np.float32)
    tpose_deg = np.array([j["factory_tpose_deg"] for j in joints], dtype=np.float32)
    signs = np.array([j["sim_to_servo_sign"] for j in joints], dtype=np.float32)
    dmin = np.array([j["safe_deg_min"] for j in joints], dtype=np.float32)
    dmax = np.array([j["safe_deg_max"] for j in joints], dtype=np.float32)

    # Compute exact safe MuJoCo rad bounds corresponding to [safe_deg_min, safe_deg_max]
    r1 = nom + (dmin - stand_deg) * signs * DEG2RAD
    r2 = nom + (dmax - stand_deg) * signs * DEG2RAD
    safe_rad_low = np.minimum(r1, r2).astype(np.float32)
    safe_rad_high = np.maximum(r1, r2).astype(np.float32)

    return RobotSpec(
        raw=data,
        num_joints=len(joints),
        control_freq_hz=int(data["control_freq_hz"]),
        control_dt_s=float(data["control_dt_s"]),
        servo_interp_ms=int(data["servo_interp_ms"]),
        action_lpf_alpha=float(data["action_lpf_alpha"]),
        stand_action_lpf=float(data.get("stand_action_lpf", 0.40)),
        stand_imu_dz_rad=float(data.get("stand_imu_dz_deg", 2.5)) * DEG2RAD,
        stand_gyro_lpf=float(data.get("stand_gyro_lpf", 0.55)),
        walk_action_lpf=float(data.get("walk_action_lpf", 0.15)),
        walk_imu_dz_rad=float(data.get("walk_imu_dz_deg", 1.5)) * DEG2RAD,
        walk_gyro_lpf=float(data.get("walk_gyro_lpf", 0.45)),
        nominal_torso_z_m=float(data["nominal_torso_z_m"]),
        foot_rest_z_m=float(data["foot_rest_z_m"]),
        q_nom_upright=np.array(data["q_nom_upright"], dtype=np.float32),
        imu_site_quat=np.array(data["imu_site_quat"], dtype=np.float32),
        joint_names=[j["name"] for j in joints],
        joint_labels=[j["label"] for j in joints],
        servo_ids=np.array([j["servo_id"] for j in joints], dtype=np.int32),
        factory_stand_deg=stand_deg,
        factory_tpose_deg=tpose_deg,
        sim_to_servo_sign=signs,
        safe_deg_min=dmin,
        safe_deg_max=dmax,
        nominal_qpos=nom,
        stand_action_scale=np.array([j["stand_action_scale"] for j in joints], dtype=np.float32),
        walk_action_scale=np.array([j["walk_action_scale"] for j in joints], dtype=np.float32),
        safe_rad_low=safe_rad_low,
        safe_rad_high=safe_rad_high,
    )
