"""V5 Deterministic Evaluation, Closed-Loop IMU Reactivity Probe, Stress Tests & Strip Rendering."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
import numpy as np
import torch
import mujoco
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from sim.env_v5 import GoliathV5Env
from training.ppo_v5 import V5ActorCritic


def load_v5_policy(ckpt_path: str) -> V5ActorCritic:
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model = V5ActorCritic()
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def save_gif_and_strip(frames: list[np.ndarray], gif_path: Path | None, strip_path: Path | None, fps: int = 10) -> None:
    if not frames:
        return
    imgs = [Image.fromarray(f) for f in frames]
    if gif_path is not None:
        gif_path.parent.mkdir(parents=True, exist_ok=True)
        imgs[0].save(gif_path, save_all=True, append_images=imgs[1:], duration=int(1000 / fps), loop=0)
        print(f"  [VIDEO] Saved {gif_path} ({len(frames)} frames)")
    if strip_path is not None:
        strip_path.parent.mkdir(parents=True, exist_ok=True)
        n = len(imgs)
        idxs = [min(n - 1, int(round(k * (n - 1) / 5.0))) for k in range(6)]
        w, h = imgs[0].size
        strip = Image.new("RGB", (w * len(idxs), h))
        for i, idx in enumerate(idxs):
            strip.paste(imgs[idx], (i * w, 0))
        strip.save(strip_path)
        print(f"  [STRIP] Saved {strip_path}")


def make_camera(lookat, distance=0.60, azimuth=145.0, elevation=-12.0) -> mujoco.MjvCamera:
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = lookat
    cam.distance = distance
    cam.azimuth = azimuth
    cam.elevation = elevation
    return cam


def probe_imu_reactivity(policy: V5ActorCritic, env: GoliathV5Env) -> None:
    def mk_obs(r_deg, p_deg, gx=0.0, gy=0.0):
        obs = np.zeros(env.ACTOR_OBS_DIM, dtype=np.float32)
        r, p = np.radians(r_deg), np.radians(p_deg)
        for k in range(3):
            obs[6 + k * 5 : 6 + (k + 1) * 5] = [r * 2.0, p * 2.0, gx * 0.25, gy * 0.25, 0.0]
        return obs

    with torch.no_grad():
        a0 = policy.act_deterministic(torch.from_numpy(mk_obs(0.0, 0.0)).unsqueeze(0))[0].numpy()
        d0 = np.degrees(a0 * env.v5_action_scale)
        print("\n=== V5 CLOSED-LOOP IMU REACTIVITY PROBE ===")
        for label, r, p, gx, gy in [
            ("slow tip fwd +10deg", 0.0, 10.0, 0.0, 0.0),
            ("slow tip back -10deg", 0.0, -10.0, 0.0, 0.0),
            ("slow tip right +10deg", 10.0, 0.0, 0.0, 0.0),
            ("fast push fwd +10deg gy=2", 0.0, 10.0, 0.0, 2.0),
            ("fast push right +10deg gx=2", 10.0, 0.0, 2.0, 0.0),
        ]:
            a = policy.act_deterministic(torch.from_numpy(mk_obs(r, p, gx, gy)).unsqueeze(0))[0].numpy()
            dd = np.degrees(a * env.v5_action_scale) - d0
            print(f"  {label:28s} | max_react={np.max(np.abs(dd)):5.1f}deg (legs={np.max(np.abs(dd[:10])):5.1f}deg) | R-leg={np.round(dd[:5], 1).tolist()}")


def eval_stand_v5(ckpt: str, render_gif: bool = False, stress_episodes: int = 100) -> dict:
    env = GoliathV5Env(push_training=False, domain_randomization=False, max_episode_steps=300, curriculum_stage=2, mode="stand_v5")
    policy = load_v5_policy(ckpt)
    renderer = mujoco.Renderer(env.model, height=360, width=480) if render_gif else None

    tests = [
        ("calm_plastic", "plastic_low", "none", None),
        ("calm_mousepad", "flat_good", "none", None),
        ("tiltboard_fwd_8deg", "flat_good", "tilt", (8.0, 0.0)),
        ("tiltboard_lat_8deg", "flat_good", "tilt", (0.0, 8.0)),
        ("handtip_fwd_1.8N_1s", "flat_good", "push", (0.0, -1.8, 20, 0.05)),
        ("handtip_back_1.8N_1s", "flat_good", "push", (0.0, +1.8, 20, 0.05)),
        ("handtip_left_2.4N_1s", "flat_good", "push", (+2.4, 0.0, 20, 0.05)),
        ("handtip_right_2.4N_1s", "flat_good", "push", (-2.4, 0.0, 20, 0.05)),
        ("front_4.5N_plastic", "plastic_low", "push", (0.0, +4.5, 3, 0.02)),
        ("back_4N_plastic", "plastic_low", "push", (0.0, -4.0, 3, 0.02)),
        ("left_6N_plastic", "plastic_low", "push", (+6.0, 0.0, 3, 0.02)),
        ("front_5N_mp", "flat_good", "push", (0.0, +5.0, 3, 0.02)),
        ("back_4.5N_mp", "flat_good", "push", (0.0, -4.5, 3, 0.02)),
        ("left_7.5N_mp", "flat_good", "push", (+7.5, 0.0, 3, 0.02)),
        ("slap_8N_50ms_mp", "flat_good", "push", (0.0, +8.0, 1, 0.04)),
        ("kick_038_fwd", "flat_good", "kick", (0.0, -0.38, 0.0)),
    ]
    strip_map = {
        "calm_mousepad": "v5_stand_calm",
        "tiltboard_fwd_8deg": "v5_stand_tiltboard",
        "handtip_fwd_1.8N_1s": "v5_stand_handtip",
        "front_5N_mp": "v5_stand_push_fwd",
        "left_7.5N_mp": "v5_stand_push_lat",
    }

    print("=== V5 PURE-RL STANDING & PUSH RECOVERY ===")
    results = []
    for name, terr, kind, dist in tests:
        obs, _ = env.reset(seed=42, options={"terrain": terr})
        tilts, react_deltas, calm_jits = [], [], []
        prev_deg, max_clr = None, 0.0
        fell, frames = False, []
        cam = make_camera([0.0, 0.0, 0.17])
        q_base_deg = env.spec_cfg.rad_to_clamped_deg(env.v5_base_qpos)
        for t in range(240):
            if kind == "tilt" and t >= 30:
                f = min(1.0, (t - 30) / 30.0)
                env.set_floor_tilt(dist[0] * f, dist[1] * f)
            elif dist is not None and t == 40:
                if kind == "push":
                    env.apply_push(*dist)
                elif kind == "kick":
                    env.apply_velocity_kick(*dist)
            with torch.no_grad():
                act = policy.act_deterministic(torch.from_numpy(obs).unsqueeze(0))[0].numpy()
            obs, _, term, trunc, info = env.step(act)
            tilts.append(info["tilt_deg"])
            cur_deg = env.spec_cfg.rad_to_clamped_deg(env.v5_base_qpos + act * env.v5_action_scale)
            react_deltas.append(float(np.max(np.abs(cur_deg - q_base_deg))))
            if prev_deg is not None and t < 35:
                calm_jits.append(float(np.max(np.abs(cur_deg - prev_deg))))
            prev_deg = cur_deg
            if dist is not None and 40 <= t <= 110:
                max_clr = max(max_clr, info["clearance_cm"])
            if renderer is not None and name in strip_map and (t % 2 == 0):
                frames.append(renderer.render() if False else (renderer.update_scene(env.data, camera=cam) or renderer.render()))
            if term:
                fell = True; break
            if trunc:
                break

        if frames:
            tag = strip_map[name]
            save_gif_and_strip(frames, ROOT_DIR / "eval_results" / f"{tag}.gif", ROOT_DIR / "eval_results" / f"{tag}_strip.png", fps=10)

        pk = float(np.max(tilts))
        end_t = float(np.mean(tilts[-20:])) if not fell else 90.0
        calm_d = float(np.mean(react_deltas[:35]))
        calm_j = float(np.mean(calm_jits)) if calm_jits else 0.0
        push_d = float(np.max(react_deltas[40:100])) if len(react_deltas) > 45 else float(np.max(react_deltas))
        ok = (not fell) and (pk <= 30.0) and (end_t <= 8.0)
        res = dict(
            name=name, terrain=terr, fell=fell, steps=len(tilts),
            peak_tilt_deg=round(pk, 2), end_tilt_deg=round(end_t, 2),
            calm_delta_deg=round(calm_d, 2), calm_jit_deg=round(calm_j, 2),
            push_react_deg=round(push_d, 2), max_clr_cm=round(max_clr, 2),
        )
        results.append(res)
        print(f"[{'PASS' if ok else 'FAIL'}] {name:22s} | pk={pk:5.1f} end={end_t:4.1f} | calm={calm_d:4.2f} jit={calm_j:4.2f} | react={push_d:4.1f}deg step_clr={max_clr:4.2f}cm")

    probe_imu_reactivity(policy, env)

    if renderer is not None:
        renderer.close()
    env.close()

    stress_out = {}
    if stress_episodes > 0:
        print(f"\n=== V5 REAL-ALPHA-1S DR STRESS ({stress_episodes} eps each) ===")
        s_env = GoliathV5Env(push_training=False, domain_randomization=True, max_episode_steps=300, curriculum_stage=2, mode="stand_v5")
        for mode_lbl, do_push in [("NO-PUSH", False), ("REALISTIC-PUSHES", True)]:
            rng = np.random.default_rng(77 if do_push else 55)
            surv, pks, reacts = 0, [], []
            for ep in range(stress_episodes):
                obs, _ = s_env.reset(seed=(3000 if do_push else 2000) + ep)
                fell, pk, mr = False, 0.0, 0.0
                q_base_deg = s_env.spec_cfg.rad_to_clamped_deg(s_env.v5_base_qpos)
                for t in range(300):
                    if do_push and t in (50, 140, 220):
                        ang = float(rng.uniform(0, 2 * np.pi))
                        if rng.random() < 0.5:
                            mag = float(rng.uniform(1.8, 3.2))
                            s_env.apply_push(np.cos(ang) * mag, np.sin(ang) * mag, duration_steps=int(rng.integers(10, 20)), z_offset=float(rng.uniform(0.02, 0.07)))
                        else:
                            s_env.apply_push(np.cos(ang) * float(rng.uniform(3.5, 6.5)), np.sin(ang) * float(rng.uniform(2.5, 4.0)), duration_steps=int(rng.integers(2, 4)), z_offset=float(rng.uniform(0.0, 0.05)))
                    with torch.no_grad():
                        act = policy.act_deterministic(torch.from_numpy(obs).unsqueeze(0))[0].numpy()
                    obs, _, term, trunc, info = s_env.step(act)
                    pk = max(pk, info["tilt_deg"])
                    if do_push and 50 <= t <= 90:
                        cur_deg = s_env.spec_cfg.rad_to_clamped_deg(s_env.v5_base_qpos + act * s_env.v5_action_scale)
                        mr = max(mr, float(np.max(np.abs(cur_deg - q_base_deg))))
                    if term:
                        fell = True; break
                surv += int(not fell); pks.append(pk)
                if do_push: reacts.append(mr)
            stress_out[mode_lbl] = {"survived": surv, "total": stress_episodes, "mean_pk": round(float(np.mean(pks)), 2)}
            extra = f" | mean_react={np.mean(reacts):.1f}deg" if do_push else ""
            print(f"  [{mode_lbl:16s}] {surv}/{stress_episodes} ({100.0*surv/stress_episodes:.1f}%) | mean_pk={np.mean(pks):.1f}deg{extra}")
        s_env.close()

    out_json = ROOT_DIR / "eval_results" / "v5_stand_eval.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({"tests": results, "stress": stress_out}, indent=2), encoding="utf-8")
    return {"tests": results, "stress": stress_out}


def eval_walk_v5(ckpt: str, render_gif: bool = False, stress_episodes: int = 100) -> dict:
    env = GoliathV5Env(push_training=False, domain_randomization=False, max_episode_steps=300, curriculum_stage=2, mode="walk_v5")
    policy = load_v5_policy(ckpt)
    renderer = mujoco.Renderer(env.model, height=360, width=480) if render_gif else None

    tests = [
        ("standstill_flat", "flat_good", (0.0, 0.0, 0.0), None),
        ("fwd_flat", "flat_good", (0.10, 0.0, 0.0), None),
        ("fwd_fast_flat", "flat_good", (0.14, 0.0, 0.0), None),
        ("fwd_plastic", "plastic_low", (0.10, 0.0, 0.0), None),
        ("fwd_tile", "tile_low", (0.10, 0.0, 0.0), None),
        ("fwd_carpet", "carpet", (0.10, 0.0, 0.0), None),
        ("fwd_slope_up", "slope_fwd_p2", (0.10, 0.0, 0.0), None),
        ("fwd_slope_lat", "slope_lat_p2", (0.10, 0.0, 0.0), None),
        ("bwd_flat", "flat_good", (-0.07, 0.0, 0.0), None),
        ("lat_left", "flat_good", (0.0, 0.05, 0.0), None),
        ("turn_left", "flat_good", (0.03, 0.0, 0.25), None),
        ("fwd_push_4N", "flat_good", (0.10, 0.0, 0.0), [(80, (4.0, 0.0, 3, 0.02)), (160, (-3.5, 0.0, 3, 0.02))]),
    ]
    strip_map = {
        "fwd_flat": "v5_walk_fwd",
        "bwd_flat": "v5_walk_bwd",
        "lat_left": "v5_walk_lat",
        "turn_left": "v5_walk_turn",
        "fwd_push_4N": "v5_walk_push",
    }

    print("=== V5 PURE-RL OMNIDIRECTIONAL WALKING ===")
    results = []
    for name, terr, cmd, pushes in tests:
        obs, _ = env.reset(seed=42, options={"terrain": terr})
        env.set_command(*cmd)
        vfs, vys, wzs, clrs, tilts, frames = [], [], [], [], [], []
        fell = False
        push_map = dict(pushes) if pushes else {}
        for t in range(240):
            if t in push_map:
                env.apply_push(*push_map[t])
            with torch.no_grad():
                act = policy.act_deterministic(torch.from_numpy(obs).unsqueeze(0))[0].numpy()
            obs, _, term, trunc, info = env.step(act)
            if t >= 40:
                vfs.append(info["v_forward"]); vys.append(info["v_lateral"]); wzs.append(info["yaw_rate"])
                clrs.append(info["clearance_cm"]); tilts.append(info["tilt_deg"])
            if renderer is not None and name in strip_map and (t % 2 == 0):
                cam = make_camera([float(env.data.qpos[0]), float(env.data.qpos[1]), 0.17], distance=0.72)
                renderer.update_scene(env.data, camera=cam)
                frames.append(renderer.render())
            if term:
                fell = True; break
            if trunc:
                break
        if frames:
            tag = strip_map[name]
            save_gif_and_strip(frames, ROOT_DIR / "eval_results" / f"{tag}.gif", ROOT_DIR / "eval_results" / f"{tag}_strip.png", fps=10)

        vf_m = float(np.mean(vfs or [0.0]))
        vy_m = float(np.mean(vys or [0.0]))
        wz_m = float(np.mean(wzs or [0.0]))
        clr_pk = float(np.max(clrs or [0.0]))
        pk_t = float(np.max(tilts or [90.0]))
        ok = not fell
        res = dict(
            name=name, terrain=terr, fell=fell, steps=t + 1,
            vf=round(vf_m, 3), vy=round(vy_m, 3), wz=round(wz_m, 3),
            max_clr_cm=round(clr_pk, 2), peak_tilt_deg=round(pk_t, 2),
        )
        results.append(res)
        print(f"[{'PASS' if ok else 'FAIL'}] {name:16s} | st={t+1:3d} | vf={vf_m:+.3f} vy={vy_m:+.3f} wz={wz_m:+.3f} | clr={clr_pk:4.2f}cm pk_t={pk_t:4.1f}deg")

    print("\n=== V5 MID-WALK CLOSED-LOOP IMU REACTIVITY PROBE (4-phase avg, cmd=(0.10,0,0)) ===")
    def mk_walk_obs(ph, r_deg, p_deg, gx=0.0, gy=0.0):
        obs = np.zeros(env.ACTOR_OBS_DIM, dtype=np.float32)
        obs[0] = 0.10 * 6.0
        obs[3:6] = [np.sin(ph), np.cos(ph), 1.0]
        r, p = np.radians(r_deg), np.radians(p_deg)
        for k in range(3):
            obs[6 + k * 5 : 6 + (k + 1) * 5] = [r * 2.0, p * 2.0, gx * 0.25, gy * 0.25, 0.0]
        return obs
    with torch.no_grad():
        for label, r, p, gx, gy in [
            ("slow tilt fwd +10deg", 0.0, 10.0, 0.0, 0.0),
            ("slow tilt back -10deg", 0.0, -10.0, 0.0, 0.0),
            ("slow tilt right +10deg", 10.0, 0.0, 0.0, 0.0),
            ("fast push fwd +10deg gy=2", 0.0, 10.0, 0.0, 2.0),
            ("fast push right +10deg gx=2", 10.0, 0.0, 2.0, 0.0),
        ]:
            tot_r, leg_r = [], []
            for ph in [0.0, 0.5 * np.pi, np.pi, 1.5 * np.pi]:
                a0 = policy.act_deterministic(torch.from_numpy(mk_walk_obs(ph, 0.0, 0.0)).unsqueeze(0))[0].numpy()
                a1 = policy.act_deterministic(torch.from_numpy(mk_walk_obs(ph, r, p, gx, gy)).unsqueeze(0))[0].numpy()
                dd = np.degrees((a1 - a0) * env.v5_action_scale)
                tot_r.append(float(np.max(np.abs(dd))))
                leg_r.append(float(np.max(np.abs(dd[:10]))))
            print(f"  {label:28s} | max_react={np.mean(tot_r):5.1f}deg (legs={np.mean(leg_r):5.1f}deg)")

    if renderer is not None:
        renderer.close()
    env.close()

    stress_out = {}
    if stress_episodes > 0:
        print(f"\n=== V5 WALK REAL-ALPHA-1S DR STRESS ({stress_episodes} eps each) ===")
        s_env = GoliathV5Env(push_training=False, domain_randomization=True, max_episode_steps=300, curriculum_stage=2, mode="walk_v5")
        cmds = [(0.10, 0.0, 0.0), (-0.07, 0.0, 0.0), (0.0, 0.05, 0.0), (0.03, 0.0, 0.25), (0.0, 0.0, 0.0)]
        for mode_lbl, do_push in [("NO-PUSH", False), ("MID-WALK-PUSHES", True)]:
            rng = np.random.default_rng(177 if do_push else 155)
            surv, pks = 0, []
            for ep in range(stress_episodes):
                obs, _ = s_env.reset(seed=(5000 if do_push else 4000) + ep)
                s_env.set_command(*cmds[ep % len(cmds)])
                fell, pk = False, 0.0
                for t in range(300):
                    if do_push and t in (80, 180):
                        ang = float(rng.uniform(0, 2 * np.pi))
                        mag = float(rng.uniform(2.0, 4.5))
                        s_env.apply_push(np.cos(ang) * mag, np.sin(ang) * mag, duration_steps=int(rng.integers(2, 5)), z_offset=float(rng.uniform(0.0, 0.05)))
                    with torch.no_grad():
                        act = policy.act_deterministic(torch.from_numpy(obs).unsqueeze(0))[0].numpy()
                    obs, _, term, trunc, info = s_env.step(act)
                    pk = max(pk, info["tilt_deg"])
                    if term:
                        fell = True; break
                surv += int(not fell); pks.append(pk)
            stress_out[mode_lbl] = {"survived": surv, "total": stress_episodes, "mean_pk": round(float(np.mean(pks)), 2)}
            print(f"  [{mode_lbl:16s}] {surv}/{stress_episodes} ({100.0*surv/stress_episodes:.1f}%) | mean_pk={np.mean(pks):.1f}deg")
        s_env.close()

    out_json = ROOT_DIR / "eval_results" / "v5_walk_eval.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({"tests": results, "stress": stress_out}, indent=2), encoding="utf-8")
    return {"tests": results, "stress": stress_out}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["stand_v5", "walk_v5"], required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--gif", action="store_true")
    ap.add_argument("--stress", type=int, default=100)
    args = ap.parse_args()
    if args.task == "stand_v5":
        eval_stand_v5(args.checkpoint, render_gif=args.gif, stress_episodes=args.stress)
    elif args.task == "walk_v5":
        eval_walk_v5(args.checkpoint, render_gif=args.gif, stress_episodes=args.stress)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
