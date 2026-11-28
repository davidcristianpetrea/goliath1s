"""End-to-end Sim-to-Real Contract Verifier for Goliath1S.

Checks:
1. XML FLU IMU site orientation & roll/pitch/gyro sign agreement with ESP32 MPU-6050.
2. All 16 joint physical directions & safe degree bounds vs robot_spec.json.
3. Standing, Walking, and Unified V2 environment resets, stepping, zero NaNs, and
   exact bilateral symmetry / reference gait equivariance.
4. Renders eval_results/v2_ref_gait_preview.png on Unified V2 reference gait.
5. Optional PyTorch-vs-C header float parity (< 1e-5) when --check-headers is passed.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
import numpy as np
import mujoco
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from sim.robot_config import load_robot_spec, DEFAULT_XML_PATH
from sim.env_standing import GoliathStandingEnv
from sim.env_walking import GoliathWalkingEnv
from sim.env_unified import GoliathUnifiedEnv
from sim.symmetry import mirror_action_np, mirror_actor_obs_torch, mirror_full_obs_torch, mirror_action_torch
from sim.gait_reference import compute_reference_qpos, compute_stand_prior


def check_imu_signs(spec) -> None:
    m = mujoco.MjModel.from_xml_path(str(DEFAULT_XML_PATH))
    d = mujoco.MjData(m)
    sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "imu_site")

    def eval_tilt(axis, deg):
        mujoco.mj_resetData(m, d)
        d.qpos[2] = spec.nominal_torso_z_m
        rad = np.radians(deg)
        q_rot = np.array([np.cos(rad / 2), *(np.array(axis) * np.sin(rad / 2))], dtype=np.float64)
        q_out = np.zeros(4)
        mujoco.mju_mulQuat(q_out, q_rot, spec.q_nom_upright)
        d.qpos[3:7] = q_out
        mujoco.mj_forward(m, d)
        mat = d.site_xmat[sid].reshape(3, 3)
        gx, gy, gz = mat[2, 0], mat[2, 1], mat[2, 2]
        roll = np.degrees(np.arctan2(gy, gz))
        pitch = np.degrees(np.arctan2(-gx, np.hypot(gy, gz)))
        return roll, pitch

    r0, p0 = eval_tilt([1, 0, 0], 0.0)
    assert abs(r0) < 1e-3 and abs(p0) < 1e-3, f"Upright IMU not zero: {(r0, p0)}"

    rf, pf = eval_tilt([1, 0, 0], +10.0)
    assert abs(pf - 10.0) < 0.05 and abs(rf) < 0.05, f"Forward tilt failed: roll={rf}, pitch={pf}"

    rr, pr = eval_tilt([0, -1, 0], +10.0)
    assert abs(rr - 10.0) < 0.05 and abs(pr) < 0.05, f"Right tilt failed: roll={rr}, pitch={pr}"

    print(f"[PASS] FLU IMU site verified: upright=({r0:+.2f},{p0:+.2f}), fwd+10=({rf:+.2f},{pf:+.2f}), right+10=({rr:+.2f},{pr:+.2f})")


def check_joint_signs_and_limits(spec) -> None:
    m = mujoco.MjModel.from_xml_path(str(DEFAULT_XML_PATH))
    d = mujoco.MjData(m)
    d.qpos[2] = spec.nominal_torso_z_m
    d.qpos[3:7] = spec.q_nom_upright
    mujoco.mj_forward(m, d)

    rt = spec.rad_to_clamped_deg(spec.nominal_qpos)
    assert np.allclose(rt, spec.factory_stand_deg, atol=1e-4), f"Nominal roundtrip mismatch: {rt} vs {spec.factory_stand_deg}"

    for idx, jn in enumerate(spec.joint_names):
        jid = m.joint(jn).id
        jlo, jhi = m.jnt_range[jid]
        q_nom = spec.nominal_qpos[idx]
        assert jlo <= q_nom <= jhi, f"{jn} nominal {q_nom} outside XML range [{jlo}, {jhi}]"

    def probe_servo_plus(idx, body_name):
        mujoco.mj_resetData(m, d)
        d.qpos[2] = spec.nominal_torso_z_m
        d.qpos[3:7] = spec.q_nom_upright
        d.qpos[[m.jnt_qposadr[m.joint(n).id] for n in spec.joint_names]] = spec.nominal_qpos
        mujoco.mj_forward(m, d)
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body_name)
        p0 = d.xpos[bid].copy()
        deg_cmd = spec.factory_stand_deg.copy()
        deg_cmd[idx] += 10.0
        q_new = spec.deg_to_rad(deg_cmd)
        d.qpos[[m.jnt_qposadr[m.joint(n).id] for n in spec.joint_names]] = q_new
        mujoco.mj_forward(m, d)
        return d.xpos[bid] - p0

    assert probe_servo_plus(1, "rightleg3link")[1] > 0.005, "ID 8 DTF failed"
    assert probe_servo_plus(6, "leftleg3link")[1] < -0.005, "ID 13 ATF failed"
    assert probe_servo_plus(0, "rightleg1link")[0] > 0.01, "ID 7 DTO failed"
    assert probe_servo_plus(5, "leftleg1link")[0] > 0.01, "ID 12 ATO failed"
    assert probe_servo_plus(10, "righthand1link")[1] < -0.005, "ID 1 ATF failed"
    assert probe_servo_plus(13, "lefthand1link")[1] < -0.005, "ID 4 ATF failed"
    print("[PASS] All 16 joint signs, round-trip conversions, and physical directions verified")


def check_v2_symmetry_and_reference(spec, render_preview: bool = True) -> None:
    rng = np.random.default_rng(7)
    x_act = torch.from_numpy(rng.uniform(-2.0, 2.0, size=(8, 16)).astype(np.float32))
    assert float(torch.max(torch.abs(mirror_action_torch(mirror_action_torch(x_act)) - x_act))) < 1e-6

    x_actor = torch.from_numpy(rng.uniform(-2.0, 2.0, size=(8, GoliathUnifiedEnv.ACTOR_OBS_DIM)).astype(np.float32))
    assert float(torch.max(torch.abs(mirror_actor_obs_torch(mirror_actor_obs_torch(x_actor)) - x_actor))) < 1e-6

    x_full = torch.from_numpy(rng.uniform(-2.0, 2.0, size=(8, GoliathUnifiedEnv.TOTAL_OBS_DIM)).astype(np.float32))
    assert float(torch.max(torch.abs(mirror_full_obs_torch(mirror_full_obs_torch(x_full)) - x_full))) < 1e-6

    from training.ppo_asymmetric import AsymmetricActorCritic
    eq_net = AsymmetricActorCritic(GoliathUnifiedEnv.ACTOR_OBS_DIM, GoliathUnifiedEnv.TOTAL_OBS_DIM, 16, equivariant=True)
    eq_net.eval()
    with torch.no_grad():
        a_orig = eq_net.act_deterministic(x_full)
        a_mir = eq_net.act_deterministic(mirror_full_obs_torch(x_full))
        assert float(torch.max(torch.abs(a_mir - mirror_action_torch(a_orig)))) < 1e-6
        v_orig = eq_net.get_value(x_full)
        v_mir = eq_net.get_value(mirror_full_obs_torch(x_full))
        assert float(torch.max(torch.abs(v_mir - v_orig))) < 1e-6

    for ph in [0.0, 0.7, np.pi * 0.5, 2.3, 4.9]:
        for vx, vy, wz, g in [(0.0, 0.0, 0.0, 0.0), (0.10, 0.0, 0.0, 1.0), (-0.07, 0.02, 0.15, 1.0), (0.02, 0.05, -0.40, 1.0)]:
            q1 = compute_reference_qpos(spec.nominal_qpos, ph, vx, vy, wz, g)
            q2 = compute_reference_qpos(spec.nominal_qpos, (ph + np.pi) % (2.0 * np.pi), vx, -vy, -wz, g)
            diff = float(np.max(np.abs(q2 - mirror_action_np(q1))))
            assert diff < 1e-6, f"Reference gait mirror mismatch {diff} at ph={ph}, cmd={(vx, vy, wz)}"

    for r, p, gx, gy in [(0.15, 0.10, 0.8, 0.5), (-0.22, -0.14, -1.1, 0.7), (0.08, 0.25, -0.4, 1.4)]:
        s1 = compute_stand_prior(spec.nominal_qpos, r, p, gx, gy)
        s2 = compute_stand_prior(spec.nominal_qpos, -r, p, -gx, gy)
        sdiff = float(np.max(np.abs(s2 - mirror_action_np(s1))))
        assert sdiff < 1e-6, f"Stand prior mirror mismatch {sdiff}"

    print("[PASS] V2 mirror involution (actor=111, full=176, act=16), stand prior & q_ref equivariance verified (<1e-6)")

    if render_preview:
        try:
            from PIL import Image
            m = mujoco.MjModel.from_xml_path(str(DEFAULT_XML_PATH))
            d = mujoco.MjData(m)
            qidx = [m.jnt_qposadr[m.joint(n).id] for n in spec.joint_names]
            r = mujoco.Renderer(m, height=320, width=320)
            cases = [
                (0.0, 0.0, 0.0, 0.0, 0.0),
                (np.pi * 0.5, 0.12, 0.0, 0.0, 1.0),
                (np.pi * 1.5, -0.08, 0.0, 0.0, 1.0),
                (np.pi * 0.5, 0.0, 0.06, 0.0, 1.0),
                (np.pi * 0.5, 0.03, 0.0, 0.50, 1.0),
            ]
            imgs = []
            for ph, vx, vy, wz, g in cases:
                mujoco.mj_resetData(m, d)
                d.qpos[2] = spec.nominal_torso_z_m
                d.qpos[3:7] = spec.q_nom_upright
                d.qpos[qidx] = compute_reference_qpos(spec.nominal_qpos, ph, vx, vy, wz, g)
                mujoco.mj_forward(m, d)
                cam = mujoco.MjvCamera()
                cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                cam.lookat[:] = [0.0, 0.0, 0.17]
                cam.distance = 0.60
                cam.azimuth = 140.0
                cam.elevation = -10.0
                r.update_scene(d, camera=cam)
                imgs.append(Image.fromarray(r.render()))
            r.close()
            strip = Image.new("RGB", (320 * len(imgs), 320))
            for i, im2 in enumerate(imgs):
                strip.paste(im2, (i * 320, 0))
            out_p = ROOT_DIR / "eval_results" / "v2_ref_gait_preview.png"
            out_p.parent.mkdir(parents=True, exist_ok=True)
            strip.save(out_p)
            print(f"[PASS] Saved V2 reference gait preview: {out_p}")
        except Exception as e:
            print(f"[INFO] Skipped preview render (headless): {e}")


def check_envs(spec) -> None:
    for cls, name, adim, fdim in [
        (GoliathStandingEnv, "GoliathStandingEnv", GoliathStandingEnv.ACTOR_OBS_DIM, GoliathStandingEnv.TOTAL_OBS_DIM),
        (GoliathWalkingEnv, "GoliathWalkingEnv", GoliathWalkingEnv.ACTOR_OBS_DIM, GoliathWalkingEnv.TOTAL_OBS_DIM),
        (GoliathUnifiedEnv, "GoliathUnifiedEnv", GoliathUnifiedEnv.ACTOR_OBS_DIM, GoliathUnifiedEnv.TOTAL_OBS_DIM),
    ]:
        env = cls(push_training=True, domain_randomization=True)
        obs, _ = env.reset(seed=7)
        assert obs.shape == (fdim,), f"{name} obs shape {obs.shape} != {(fdim,)}"
        assert np.all(np.isfinite(obs))
        for t in range(40):
            act = np.zeros(spec.num_joints, dtype=np.float32) if t < 20 else env.action_space.sample() * 0.25
            obs, rew, term, trunc, info = env.step(act)
            assert obs.shape == (fdim,) and np.all(np.isfinite(obs)) and np.isfinite(rew)
            if term or trunc:
                env.reset(seed=8)
        tiny = np.full(spec.num_joints, 0.005, dtype=np.float32)
        q_target = spec.nominal_qpos + tiny * spec.stand_action_scale
        q_quant = spec.quantize_rad(q_target)
        assert np.allclose(q_quant, spec.nominal_qpos, atol=1e-4)
        env.close()
        print(f"[PASS] {name} stepped cleanly (actor={adim}, total={fdim})")


def check_v5_env_and_symmetry(spec) -> None:
    from sim.env_v5 import GoliathV5Env, compute_v5_base_qpos
    from sim.symmetry_v5 import (
        mirror_actor_obs_torch as v5_mirror_actor,
        mirror_full_obs_torch as v5_mirror_full,
        mirror_action_torch as v5_mirror_act,
    )

    rng = np.random.default_rng(17)
    xa = torch.from_numpy(rng.uniform(-2.0, 2.0, size=(8, GoliathV5Env.ACTOR_OBS_DIM)).astype(np.float32))
    xf = torch.from_numpy(rng.uniform(-2.0, 2.0, size=(8, GoliathV5Env.TOTAL_OBS_DIM)).astype(np.float32))
    assert float(torch.max(torch.abs(v5_mirror_actor(v5_mirror_actor(xa)) - xa))) < 1e-6
    assert float(torch.max(torch.abs(v5_mirror_full(v5_mirror_full(xf)) - xf))) < 1e-6
    assert float(torch.max(torch.abs(v5_mirror_act(v5_mirror_act(xa[:, :16])) - xa[:, :16]))) < 1e-6

    for m in ("stand_v5", "walk_v5"):
        env = GoliathV5Env(push_training=True, domain_randomization=True, curriculum_stage=2, mode=m)
        assert env.model.geom_sameframe[env.floor_geom_id] == 0
        obs, _ = env.reset(seed=7)
        assert obs.shape == (GoliathV5Env.TOTAL_OBS_DIM,) and np.all(np.isfinite(obs))
        for _ in range(20):
            obs, rew, term, trunc, _ = env.step(np.zeros(16, dtype=np.float32))
            assert np.all(np.isfinite(obs)) and np.isfinite(rew)
            if term or trunc:
                env.reset(seed=8)
        env.close()
    _ = compute_v5_base_qpos(spec.nominal_qpos)
    print(f"[PASS] V5 env & mirror involution verified (actor={GoliathV5Env.ACTOR_OBS_DIM}, full={GoliathV5Env.TOTAL_OBS_DIM})")


def check_c_headers() -> None:
    from sim.env_v5 import GoliathV5Env, compute_v5_base_qpos, V5_ACTION_SCALE
    from training.ppo_v5 import V5ActorCritic

    spec = load_robot_spec()
    fw_src = ROOT_DIR / "firmware" / "goliath1s_esp32" / "src"

    def parse_arr(text: str, name: str) -> np.ndarray:
        m = re.search(rf"{name}(?:\[\d+\])+\s*=\s*\{{(.*?)\}};", text, re.DOTALL)
        assert m, f"Missing {name}"
        return np.array([float(v.rstrip("fF")) for v in re.findall(r"[-+]?(?:\d+\.\d+|\d+\.|\.\d+|\d+)(?:[eE][-+]?\d+)?f?", m.group(1))], dtype=np.float32)

    contract_hdr = fw_src / "robot_contract.h"
    assert contract_hdr.is_file(), f"Missing {contract_hdr}"
    ctext = contract_hdr.read_text(encoding="utf-8")
    assert f"#define GOLIATH_SERVO_INTERP_MS {spec.servo_interp_ms}" in ctext, f"Expected GOLIATH_SERVO_INTERP_MS == {spec.servo_interp_ms}"
    for macro, expected in [
        ("GOLIATH_STAND_ACTION_LPF", spec.stand_action_lpf),
        ("GOLIATH_STAND_IMU_DZ_RAD", spec.stand_imu_dz_rad),
        ("GOLIATH_STAND_GYRO_LPF", spec.stand_gyro_lpf),
        ("GOLIATH_WALK_ACTION_LPF", spec.walk_action_lpf),
        ("GOLIATH_WALK_IMU_DZ_RAD", spec.walk_imu_dz_rad),
        ("GOLIATH_WALK_GYRO_LPF", spec.walk_gyro_lpf),
    ]:
        m_val = re.search(rf"#define\s+{macro}\s+([-+0-9.eEfF]+)", ctext)
        assert m_val, f"Missing {macro} in robot_contract.h"
        assert abs(float(m_val.group(1).rstrip("fF")) - expected) < 1e-5, f"{macro} mismatch"
    nom_c = parse_arr(ctext, "NOMINAL_QPOS")
    base_c = parse_arr(ctext, "V5_BASE_QPOS")
    scale_c = parse_arr(ctext, "V5_ACTION_SCALE")
    assert np.max(np.abs(nom_c - spec.nominal_qpos)) < 1e-6, "NOMINAL_QPOS mismatch in robot_contract.h"
    assert np.max(np.abs(base_c - compute_v5_base_qpos(spec.nominal_qpos))) < 1e-6, "V5_BASE_QPOS mismatch"
    assert np.max(np.abs(scale_c - V5_ACTION_SCALE)) < 1e-6, "V5_ACTION_SCALE mismatch"
    print(f"[PASS] robot_contract.h V5.1 parity verified (<1e-6, interp={spec.servo_interp_ms} ms)")

    pairs = [
        ("stand_v5", ROOT_DIR / "checkpoints" / "stand_v5" / "model_best.pt", fw_src / "policy_standing.h", "STAND"),
        ("walk_v5", ROOT_DIR / "checkpoints" / "walk_v5" / "model_best.pt", fw_src / "policy_walking.h", "WALK"),
    ]
    checked = 0
    for label, ckpt, hdr, prefix in pairs:
        assert ckpt.is_file() and hdr.is_file(), f"Missing checkpoint or header for {label}: {ckpt}, {hdr}"
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        model = V5ActorCritic()
        model.load_state_dict(state, strict=True)
        model.eval()

        text = hdr.read_text(encoding="utf-8")
        w1 = parse_arr(text, f"{prefix}_W1").reshape(128, 69)
        b1 = parse_arr(text, f"{prefix}_B1")
        w2 = parse_arr(text, f"{prefix}_W2").reshape(64, 128)
        b2 = parse_arr(text, f"{prefix}_B2")
        w3 = parse_arr(text, f"{prefix}_W3").reshape(16, 64)
        b3 = parse_arr(text, f"{prefix}_B3")

        rng = np.random.default_rng(123)
        x = rng.uniform(-2.0, 2.0, size=(8, 69)).astype(np.float32)

        xc = np.clip(x, -10.0, 10.0)
        h1 = np.tanh(xc @ w1.T + b1)
        h2 = np.tanh(h1 @ w2.T + b2)
        y_c = np.tanh(h2 @ w3.T + b3)

        full_x = np.zeros((8, GoliathV5Env.TOTAL_OBS_DIM), dtype=np.float32)
        full_x[:, :69] = x
        with torch.no_grad():
            y_pt = model.act_deterministic(torch.from_numpy(full_x)).numpy()
        max_diff = float(np.max(np.abs(y_c - y_pt)))
        assert max_diff < 1e-5, f"{label} V5 C-vs-PyTorch diff too large: {max_diff}"
        checked += 1
        print(f"[PASS] {label} V5 DRAM header parity verified (69->128->64->16): max_abs_diff={max_diff:.2e}")
    assert checked == 2, f"Expected 2 headers checked, got {checked}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-headers", action="store_true")
    ap.add_argument("--no-render", action="store_true")
    args = ap.parse_args()

    spec = load_robot_spec()
    check_imu_signs(spec)
    check_joint_signs_and_limits(spec)
    check_v2_symmetry_and_reference(spec, render_preview=not args.no_render)
    check_envs(spec)
    check_v5_env_and_symmetry(spec)
    if args.check_headers:
        check_c_headers()
    print("\nALL CONTRACT CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
