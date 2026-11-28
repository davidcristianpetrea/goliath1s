"""Export robot_contract.h, policy_standing.h, and policy_walking.h for ESP32-WROOM-32."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from sim.robot_config import load_robot_spec
from sim.env_v5 import compute_v5_base_qpos, V5_ACTION_SCALE


def format_1d(name: str, arr: np.ndarray, ctype: str = "float") -> str:
    if ctype == "float":
        vals = ", ".join(f"{float(v):.8e}f" for v in arr.reshape(-1))
    else:
        vals = ", ".join(f"{int(v)}" for v in arr.reshape(-1))
    return f"static const {ctype} {name}[{arr.size}] = {{{vals}}};\n"


def format_2d(name: str, arr: np.ndarray) -> str:
    r, c = arr.shape
    lines = [f"static const float {name}[{r}][{c}] = {{\n"]
    for i in range(r):
        row = ", ".join(f"{float(v):.8e}f" for v in arr[i])
        lines.append(f"  {{{row}}},\n")
    lines.append("};\n")
    return "".join(lines)


def export_contract_header(out_path: Path) -> None:
    spec = load_robot_spec()
    v5_base_qpos = compute_v5_base_qpos(spec.nominal_qpos)
    # Indexed by servo ID 1..16 (index 0 unused)
    stand_17 = np.zeros(17, dtype=np.int32)
    tpose_17 = np.zeros(17, dtype=np.int32)
    min_17 = np.zeros(17, dtype=np.int32)
    max_17 = np.zeros(17, dtype=np.int32)
    for i, sid in enumerate(spec.servo_ids):
        stand_17[sid] = int(spec.factory_stand_deg[i])
        tpose_17[sid] = int(spec.factory_tpose_deg[i])
        min_17[sid] = int(spec.safe_deg_min[i])
        max_17[sid] = int(spec.safe_deg_max[i])

    txt = [
        "#pragma once\n",
        "// Auto-generated from config/robot_spec.json by training/export_esp32.py (V5)\n\n",
        f"#define GOLIATH_CONTROL_FREQ_HZ {spec.control_freq_hz}\n",
        f"#define GOLIATH_CONTROL_PERIOD_MS {int(round(spec.control_dt_s * 1000))}\n",
        f"#define GOLIATH_SERVO_INTERP_MS {spec.servo_interp_ms}\n",
        f"#define GOLIATH_NUM_JOINTS {spec.num_joints}\n",
        f"#define GOLIATH_STAND_ACTION_LPF {spec.stand_action_lpf:.6f}f\n",
        f"#define GOLIATH_STAND_IMU_DZ_RAD {spec.stand_imu_dz_rad:.8e}f\n",
        f"#define GOLIATH_STAND_GYRO_LPF {spec.stand_gyro_lpf:.6f}f\n",
        f"#define GOLIATH_WALK_ACTION_LPF {spec.walk_action_lpf:.6f}f\n",
        f"#define GOLIATH_WALK_IMU_DZ_RAD {spec.walk_imu_dz_rad:.8e}f\n",
        f"#define GOLIATH_WALK_GYRO_LPF {spec.walk_gyro_lpf:.6f}f\n\n",
        format_1d("ACTION_TO_SERVO_ID", spec.servo_ids, "uint8_t"),
        format_1d("SIM_TO_SERVO_SIGN", spec.sim_to_servo_sign, "float"),
        format_1d("NOMINAL_QPOS", spec.nominal_qpos, "float"),
        format_1d("V5_BASE_QPOS", v5_base_qpos, "float"),
        format_1d("V5_ACTION_SCALE", V5_ACTION_SCALE, "float"),
        format_1d("STAND_ACTION_SCALE", spec.stand_action_scale, "float"),
        format_1d("WALK_ACTION_SCALE", spec.walk_action_scale, "float"),
        format_1d("FACTORY_STAND_DEG", stand_17, "uint8_t"),
        format_1d("FACTORY_TPOSE_DEG", tpose_17, "uint8_t"),
        format_1d("SAFE_SERVO_MIN_DEG", min_17, "uint8_t"),
        format_1d("SAFE_SERVO_MAX_DEG", max_17, "uint8_t"),
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("".join(txt), encoding="utf-8")
    print(f"[EXPORT] Wrote {out_path}")


def export_policy_header(ckpt_path: Path, out_path: Path, prefix: str) -> None:
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    w1 = state["actor_mean.0.weight"].cpu().numpy()
    b1 = state["actor_mean.0.bias"].cpu().numpy()
    w2 = state["actor_mean.2.weight"].cpu().numpy()
    b2 = state["actor_mean.2.bias"].cpu().numpy()
    w3 = state["actor_mean.4.weight"].cpu().numpy()
    b3 = state["actor_mean.4.bias"].cpu().numpy()

    h1_dim, in_dim = w1.shape
    h2_dim = w2.shape[0]
    out_dim = w3.shape[0]
    parts = [
        "#pragma once\n",
        f"// Auto-generated from {ckpt_path.name} ({in_dim}->{h1_dim}->{h2_dim}->{out_dim})\n\n",
        f"#define {prefix}_INPUT_DIM {in_dim}\n",
        f"#define {prefix}_H1_DIM {h1_dim}\n",
        f"#define {prefix}_H2_DIM {h2_dim}\n",
        f"#define {prefix}_OUTPUT_DIM {out_dim}\n\n",
        format_2d(f"{prefix}_W1", w1),
        format_1d(f"{prefix}_B1", b1),
        format_2d(f"{prefix}_W2", w2),
        format_1d(f"{prefix}_B2", b2),
        format_2d(f"{prefix}_W3", w3),
        format_1d(f"{prefix}_B3", b3),
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("".join(parts), encoding="utf-8")
    print(f"[EXPORT] Wrote {out_path} ({in_dim}->{h1_dim}->{h2_dim}->{out_dim})")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stand-ckpt", type=Path, default=ROOT_DIR / "checkpoints" / "stand_v5" / "model_best.pt")
    ap.add_argument("--walk-ckpt", type=Path, default=ROOT_DIR / "checkpoints" / "walk_v5" / "model_best.pt")
    ap.add_argument("--out-dir", type=Path, default=ROOT_DIR / "firmware" / "goliath1s_esp32" / "src")
    args = ap.parse_args()

    export_contract_header(args.out_dir / "robot_contract.h")
    if args.stand_ckpt.is_file():
        export_policy_header(args.stand_ckpt, args.out_dir / "policy_standing.h", "STAND")
    else:
        print(f"[WARN] Standing checkpoint not found: {args.stand_ckpt}")
    if args.walk_ckpt.is_file():
        export_policy_header(args.walk_ckpt, args.out_dir / "policy_walking.h", "WALK")
    else:
        print(f"[WARN] Walking checkpoint not found: {args.walk_ckpt}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
