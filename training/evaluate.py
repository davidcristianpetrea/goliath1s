"""Deterministic multi-scenario evaluation, PNG contact-strip & GIF rendering for Goliath1S."""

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

from sim.env_standing import GoliathStandingEnv
from sim.env_walking import GoliathWalkingEnv, TERRAIN_PRESETS
from sim.env_unified import GoliathUnifiedEnv, TERRAIN_PRESETS as UNIFIED_TERRAIN_PRESETS
from training.ppo_asymmetric import AsymmetricActorCritic


def load_policy(ckpt_path: str, actor_dim: int, full_dim: int, equivariant: bool = False) -> AsymmetricActorCritic:
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model = AsymmetricActorCritic(actor_dim, full_dim, 16, equivariant=equivariant)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def save_gif_and_strip(
    frames: list[np.ndarray],
    gif_path: Path | None,
    strip_path: Path | None,
    fps: int = 10,
) -> None:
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


def render_frame(renderer: mujoco.Renderer, data: mujoco.MjData, cam: mujoco.MjvCamera) -> np.ndarray:
    renderer.update_scene(data, camera=cam)
    return renderer.render()


def make_camera(lookat, distance=0.65, azimuth=135.0, elevation=-15.0) -> mujoco.MjvCamera:
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = lookat
    cam.distance = distance
    cam.azimuth = azimuth
    cam.elevation = elevation
    return cam


def eval_standing(ckpt: str, render_gif: bool = False) -> dict:
    env = GoliathStandingEnv(push_training=False, domain_randomization=False, max_episode_steps=300)
    policy = load_policy(ckpt, env.ACTOR_OBS_DIM, env.TOTAL_OBS_DIM)

    tests = [
        ("calm_plastic", 0.28, None),
        ("calm_mousepad", 0.85, None),
        ("front_5N_plastic", 0.28, (0.0, 5.0, 3, 0.02)),
        ("back_5N_plastic", 0.28, (0.0, -5.0, 3, 0.02)),
        ("left_6N_plastic", 0.28, (6.0, 0.0, 3, 0.02)),
        ("right_6N_plastic", 0.28, (-6.0, 0.0, 3, 0.02)),
        ("front_6N_mousepad", 0.85, (0.0, 6.0, 3, 0.02)),
        ("back_6N_mousepad", 0.85, (0.0, -6.0, 3, 0.02)),
        ("front_7N_mousepad", 0.85, (0.0, 7.0, 3, 0.02)),
        ("back_7N_mousepad", 0.85, (0.0, -7.0, 3, 0.02)),
        ("left_8N_mousepad", 0.85, (8.0, 0.0, 3, 0.02)),
        ("right_8N_mousepad", 0.85, (-8.0, 0.0, 3, 0.02)),
        ("head_6N_100ms_mp", 0.85, (0.0, 6.0, 2, 0.06)),
        ("slap_9N_50ms_mp", 0.85, (0.0, 9.0, 1, 0.03)),
    ]

    renderer = mujoco.Renderer(env.model, height=360, width=480) if render_gif else None
    results = []
    for name, mu, push in tests:
        obs, _ = env.reset(seed=42, options={"friction": mu})
        tilts, deltas, drifts = [], [], []
        fell = False
        frames = []
        cam = make_camera([0.0, 0.0, 0.18], distance=0.60, azimuth=145.0, elevation=-12.0)
        for t in range(240):
            if push is not None and t == 40:
                env.apply_push(*push)
            with torch.no_grad():
                act = policy.act_deterministic(torch.from_numpy(obs).unsqueeze(0))[0].numpy()
            obs, _, term, trunc, info = env.step(act)
            tilts.append(info["tilt_deg"])
            deltas.append(info["max_joint_delta_deg"])
            drifts.append(info["root_drift_m"])
            if renderer is not None and name in ("front_7N_mousepad", "left_8N_mousepad") and (t % 2 == 0):
                frames.append(render_frame(renderer, env.data, cam))
            if term:
                fell = True
                break
            if trunc:
                break

        if frames:
            save_gif_and_strip(frames, ROOT_DIR / "eval_results" / f"stand_{name}.gif", None, fps=10)

        pre_tilt = float(np.mean(tilts[:35]))
        peak_tilt = float(np.max(tilts))
        end_tilt = float(np.mean(tilts[-20:])) if not fell else 90.0
        post_delta = float(np.max(deltas[40:70])) if len(deltas) > 45 else float(np.max(deltas))
        calm_delta = float(np.mean(deltas[:35]))
        drift_cm = float(np.max(drifts) * 100.0)
        res = dict(
            name=name, mu=mu, fell=fell, steps=len(tilts),
            pre_tilt_deg=round(pre_tilt, 2), peak_tilt_deg=round(peak_tilt, 2),
            end_tilt_deg=round(end_tilt, 2), calm_delta_deg=round(calm_delta, 2),
            push_delta_deg=round(post_delta, 2), max_drift_cm=round(drift_cm, 2),
        )
        results.append(res)
        status = "FAIL" if fell or peak_tilt > 25.0 else "PASS"
        print(f"[{status}] {name:20s} mu={mu:.2f} | peak={peak_tilt:5.1f}deg end={end_tilt:4.1f}deg | delta(calm={calm_delta:4.2f}, push={post_delta:4.1f}deg) | drift={drift_cm:4.1f}cm")

    if renderer is not None:
        renderer.close()
    env.close()
    out_json = ROOT_DIR / "eval_results" / "standing_eval.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return {"results": results, "json": str(out_json)}


def eval_walking(ckpt: str, matrix: str = "quick", render_gif: bool = False) -> dict:
    env = GoliathWalkingEnv(push_training=False, domain_randomization=False, max_episode_steps=500)
    policy = load_policy(ckpt, env.ACTOR_OBS_DIM, env.TOTAL_OBS_DIM)

    scenarios = [
        ("standstill", (0.0, 0.0, 0.0), None, 250),
        ("fwd_slow", (0.06, 0.0, 0.0), None, 350),
        ("fwd_normal", (0.10, 0.0, 0.0), None, 350),
        ("fwd_fast", (0.14, 0.0, 0.0), None, 350),
        ("backward", (-0.07, 0.0, 0.0), None, 350),
        ("lateral_left", (0.0, 0.05, 0.0), None, 350),
        ("lateral_right", (0.0, -0.05, 0.0), None, 350),
        ("turn_left", (0.03, 0.0, 0.40), None, 350),
        ("turn_right", (0.03, 0.0, -0.40), None, 350),
        ("push_walk_fwd", (0.10, 0.0, 0.0), (0.0, 3.5, 3, 0.03), 350),
    ]
    terrains = ["flat_good"] if matrix == "quick" else list(TERRAIN_PRESETS.keys())
    if matrix == "quick":
        extra = [("tile_low", "fwd_normal"), ("carpet", "fwd_normal"), ("slope_fwd_p2", "fwd_normal"), ("slope_lat_p2", "fwd_normal")]
        pairs = [("flat_good", s) for s in scenarios] + [(t, next(x for x in scenarios if x[0] == sn)) for t, sn in extra]
    else:
        pairs = [(t, s) for t in terrains for s in scenarios]

    renderer = mujoco.Renderer(env.model, height=360, width=480) if render_gif else None
    results = []
    for terrain, (sname, cmd, push, horizon) in pairs:
        obs, _ = env.reset(seed=42, options={"terrain": terrain})
        env.set_command(*cmd)
        fell = False
        vfs, vys, wzs, tilts, clrs, drags, slips = [], [], [], [], [], [], []
        frames = []
        for t in range(horizon):
            if push is not None and t == 120:
                env.apply_push(*push)
            with torch.no_grad():
                act = policy.act_deterministic(torch.from_numpy(obs).unsqueeze(0))[0].numpy()
            obs, _, term, trunc, info = env.step(act)
            if t >= 40:
                vfs.append(info["v_forward"])
                vys.append(info["v_lateral"])
                wzs.append(info["yaw_rate"])
                tilts.append(info["tilt_deg"])
                slips.append(info["foot_slip"])
                if not info["is_ds"]:
                    drags.append(float(info["drag_now"]))
                    if not info["drag_now"]:
                        clrs.append(info["clearance_cm"])
            if renderer is not None and terrain == "flat_good" and sname in ("fwd_normal", "turn_left") and (t % 2 == 0):
                cam = make_camera([info["torso_x"], info["torso_y"], 0.18], distance=0.65, azimuth=135.0, elevation=-12.0)
                frames.append(render_frame(renderer, env.data, cam))
            if term:
                fell = True
                break
            if trunc:
                break

        if frames:
            save_gif_and_strip(frames, ROOT_DIR / "eval_results" / f"walk_{sname}.gif", None, fps=10)

        vf_m = float(np.mean(vfs)) if vfs else 0.0
        vy_m = float(np.mean(vys)) if vys else 0.0
        wz_m = float(np.mean(wzs)) if wzs else 0.0
        tilt_pk = float(np.max(tilts)) if tilts else 90.0
        clr_p50 = float(np.median(clrs)) if clrs else 0.0
        drag_f = float(np.mean(drags)) if drags else 1.0
        slip_m = float(np.mean(slips)) if slips else 0.0

        res = dict(
            terrain=terrain, scenario=sname, cmd=cmd, fell=fell, steps=t + 1,
            v_fwd=round(vf_m, 3), v_lat=round(vy_m, 3), yaw_rate=round(wz_m, 3),
            tilt_peak=round(tilt_pk, 1), clr_p50_cm=round(clr_p50, 2),
            drag_frac=round(drag_f, 2), slip_mean=round(slip_m, 3),
        )
        results.append(res)
        ok = (not fell) and (tilt_pk < 18.0)
        if abs(cmd[0]) > 0.01:
            ok = ok and abs(vf_m - cmd[0]) <= max(0.035, 0.40 * abs(cmd[0]))
        if abs(cmd[1]) > 0.01:
            ok = ok and abs(vy_m - cmd[1]) <= max(0.025, 0.45 * abs(cmd[1]))
        if abs(cmd[2]) > 0.05:
            ok = ok and abs(wz_m - cmd[2]) <= max(0.12, 0.40 * abs(cmd[2]))
        tag = "PASS" if ok else "FAIL"
        print(f"[{tag}] {sname:15s}@{terrain:12s} | vf={vf_m:+.3f}({cmd[0]:+.2f}) vy={vy_m:+.3f}({cmd[1]:+.2f}) wz={wz_m:+.2f}({cmd[2]:+.2f}) | tilt={tilt_pk:4.1f} clr={clr_p50:4.2f}cm drag={drag_f:.2f} slip={slip_m:.3f}")

    if renderer is not None:
        renderer.close()
    env.close()
    out_json = ROOT_DIR / "eval_results" / "walking_eval.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return {"results": results, "json": str(out_json)}


def eval_unified(
    ckpt: str,
    matrix: str = "quick",
    render_gif: bool = False,
    stress_episodes: int = 0,
    run_stand: bool = True,
    run_walk: bool = True,
    stress_mode: str = "unified",
) -> dict:
    env_mode = "stand_only" if (run_stand and not run_walk) else ("walk_only" if (run_walk and not run_stand) else "unified")
    strip_pfx = "v4" if env_mode != "unified" else "v3"
    env = GoliathUnifiedEnv(push_training=False, domain_randomization=False, max_episode_steps=500, curriculum_stage=2, mode=env_mode)
    policy = load_policy(ckpt, env.ACTOR_OBS_DIM, env.TOTAL_OBS_DIM, equivariant=True)
    renderer = mujoco.Renderer(env.model, height=360, width=480) if render_gif else None

    stand_results = []
    if run_stand:
        # --- Part A: Standing & Push Recovery Suite ---
        stand_tests = [
            ("calm_plastic", "plastic_low", "push", None),
            ("calm_mousepad", "flat_good", "push", None),
            ("front_5N_plastic", "plastic_low", "push", (0.0, 5.0, 3, 0.02)),
            ("back_4N_plastic", "plastic_low", "push", (0.0, -4.0, 3, 0.02)),
            ("left_6N_plastic", "plastic_low", "push", (6.0, 0.0, 3, 0.02)),
            ("right_6N_plastic", "plastic_low", "push", (-6.0, 0.0, 3, 0.02)),
            ("front_5.5N_mp", "flat_good", "push", (0.0, 5.5, 3, 0.02)),
            ("back_4.5N_mp", "flat_good", "push", (0.0, -4.5, 3, 0.02)),
            ("back_5N_mp", "flat_good", "push", (0.0, -5.0, 3, 0.02)),
            ("left_8N_mp", "flat_good", "push", (8.0, 0.0, 3, 0.02)),
            ("right_8N_mp", "flat_good", "push", (-8.0, 0.0, 3, 0.02)),
            ("head_6N_100ms_mp", "flat_good", "push", (0.0, 6.0, 2, 0.06)),
            ("slap_9N_50ms_mp", "flat_good", "push", (0.0, 9.0, 1, 0.03)),
            ("kick_035_fwd", "flat_good", "kick", (0.0, -0.35, 0.0)),
            ("kick_035_back", "flat_good", "kick", (0.0, +0.35, 0.0)),
            ("kick_035_left", "flat_good", "kick", (+0.35, 0.0, 0.0)),
        ]
        stand_strip_map = {
            "calm_mousepad": f"{strip_pfx}_stand_calm",
            "front_5.5N_mp": f"{strip_pfx}_stand_front_55N",
            "back_4.5N_mp": f"{strip_pfx}_stand_back_45N",
            "left_8N_mp": f"{strip_pfx}_stand_left_8N",
        }

        print(f"=== {strip_pfx.upper()} ({env_mode}): STANDING & PUSH RECOVERY ===")
        for name, terr, kind, dist in stand_tests:
            obs, _ = env.reset(seed=42, options={"terrain": terr})
            env.set_command(0.0, 0.0, 0.0)
            tilts, deltas, drifts = [], [], []
            fell = False
            frames = []
            cam = make_camera([0.0, 0.0, 0.17], distance=0.60, azimuth=145.0, elevation=-12.0)
            for t in range(220):
                if dist is not None and t == 40:
                    if kind == "push":
                        env.apply_push(*dist)
                    else:
                        env.apply_velocity_kick(*dist)
                with torch.no_grad():
                    act = policy.act_deterministic(torch.from_numpy(obs).unsqueeze(0))[0].numpy()
                obs, _, term, trunc, info = env.step(act)
                tilts.append(info["tilt_deg"])
                deltas.append(info["max_joint_delta_deg"])
                drifts.append(info["root_drift_m"])
                if renderer is not None and name in stand_strip_map and (t % 2 == 0):
                    frames.append(render_frame(renderer, env.data, cam))
                if term:
                    fell = True
                    break
                if trunc:
                    break

            if frames:
                tag_f = stand_strip_map[name]
                save_gif_and_strip(
                    frames,
                    ROOT_DIR / "eval_results" / f"{tag_f}.gif",
                    ROOT_DIR / "eval_results" / f"{tag_f}_strip.png",
                    fps=10,
                )

            peak_tilt = float(np.max(tilts))
            end_tilt = float(np.mean(tilts[-20:])) if not fell else 90.0
            calm_delta = float(np.mean(deltas[:35]))
            post_delta = float(np.max(deltas[40:75])) if len(deltas) > 45 else float(np.max(deltas))
            drift_cm = float(np.max(drifts) * 100.0)
            res = dict(
                name=name, terrain=terr, fell=fell, steps=len(tilts),
                peak_tilt_deg=round(peak_tilt, 2), end_tilt_deg=round(end_tilt, 2),
                calm_delta_deg=round(calm_delta, 2), push_delta_deg=round(post_delta, 2),
                max_drift_cm=round(drift_cm, 2),
            )
            stand_results.append(res)
            ok = (not fell) and (peak_tilt <= 28.0) and (end_tilt <= 8.0)
            print(f"[{'PASS' if ok else 'FAIL'}] {name:20s} | peak={peak_tilt:5.1f}deg end={end_tilt:4.1f}deg | delta(calm={calm_delta:4.2f}, push={post_delta:4.1f}deg) | drift={drift_cm:4.1f}cm")

    walk_results = []
    if run_walk:
        # --- Part B: Omnidirectional Walking Suite ---
        walk_scenarios = [
            ("standstill", (0.0, 0.0, 0.0), None, 220),
            ("fwd_slow", (0.06, 0.0, 0.0), None, 320),
            ("fwd_normal", (0.10, 0.0, 0.0), None, 320),
            ("fwd_fast", (0.14, 0.0, 0.0), None, 320),
            ("backward", (-0.07, 0.0, 0.0), None, 320),
            ("lateral_left", (0.0, 0.05, 0.0), None, 320),
            ("lateral_right", (0.0, -0.05, 0.0), None, 320),
            ("turn_left", (0.03, 0.0, 0.25), None, 320),
            ("turn_right", (0.03, 0.0, -0.25), None, 320),
            ("push_walk_fwd", (0.10, 0.0, 0.0), (0.0, 3.5, 3, 0.03), 320),
        ]
        if matrix == "quick":
            extra = [("tile_low", "fwd_normal"), ("carpet", "fwd_normal"), ("slope_fwd_p2", "fwd_normal"), ("slope_lat_p2", "fwd_normal")]
            pairs = [("flat_good", s) for s in walk_scenarios] + [(t, next(x for x in walk_scenarios if x[0] == sn)) for t, sn in extra]
        else:
            pairs = [(t, s) for t in UNIFIED_TERRAIN_PRESETS.keys() for s in walk_scenarios]

        walk_strip_map = {
            "fwd_normal": f"{strip_pfx}_walk_fwd",
            "backward": f"{strip_pfx}_walk_bwd",
            "lateral_left": f"{strip_pfx}_walk_lat",
            "turn_left": f"{strip_pfx}_walk_turn",
        }

        print(f"\n=== {strip_pfx.upper()} ({env_mode}): OMNIDIRECTIONAL WALKING ===")
        for terrain, (sname, cmd, push, horizon) in pairs:
            obs, _ = env.reset(seed=42, options={"terrain": terrain})
            env.set_command(*cmd)
            fell = False
            vfs, vys, wzs, tilts, clrs, drags, slips = [], [], [], [], [], [], []
            frames = []
            for t in range(horizon):
                if push is not None and t == 120:
                    env.apply_push(*push)
                with torch.no_grad():
                    act = policy.act_deterministic(torch.from_numpy(obs).unsqueeze(0))[0].numpy()
                obs, _, term, trunc, info = env.step(act)
                if t >= 40:
                    vfs.append(info["v_forward"])
                    vys.append(info["v_lateral"])
                    wzs.append(info["yaw_rate"])
                    tilts.append(info["tilt_deg"])
                    slips.append(info["foot_slip"])
                    if not info["is_ds"]:
                        drags.append(float(info["drag_now"]))
                        if not info["drag_now"]:
                            clrs.append(info["clearance_cm"])
                if renderer is not None and terrain == "flat_good" and sname in walk_strip_map and (t % 2 == 0):
                    cam = make_camera([info["torso_x"], info["torso_y"], 0.17], distance=0.65, azimuth=135.0, elevation=-12.0)
                    frames.append(render_frame(renderer, env.data, cam))
                if term:
                    fell = True
                    break
                if trunc:
                    break

            if frames:
                tag_f = walk_strip_map[sname]
                save_gif_and_strip(
                    frames,
                    ROOT_DIR / "eval_results" / f"{tag_f}.gif",
                    ROOT_DIR / "eval_results" / f"{tag_f}_strip.png",
                    fps=10,
                )

            vf_m = float(np.mean(vfs)) if vfs else 0.0
            vy_m = float(np.mean(vys)) if vys else 0.0
            wz_m = float(np.mean(wzs)) if wzs else 0.0
            tilt_pk = float(np.max(tilts)) if tilts else 90.0
            clr_p50 = float(np.median(clrs)) if clrs else 0.0
            drag_f = float(np.mean(drags)) if drags else 1.0
            slip_m = float(np.mean(slips)) if slips else 0.0

            res = dict(
                terrain=terrain, scenario=sname, cmd=cmd, fell=fell, steps=t + 1,
                v_fwd=round(vf_m, 3), v_lat=round(vy_m, 3), yaw_rate=round(wz_m, 3),
                tilt_peak=round(tilt_pk, 1), clr_p50_cm=round(clr_p50, 2),
                drag_frac=round(drag_f, 2), slip_mean=round(slip_m, 3),
            )
            walk_results.append(res)
            ok = (not fell) and (tilt_pk < 18.0)
            if abs(cmd[0]) > 0.01:
                ok = ok and abs(vf_m - cmd[0]) <= max(0.035, 0.40 * abs(cmd[0]))
            if abs(cmd[1]) > 0.01:
                ok = ok and abs(vy_m - cmd[1]) <= max(0.025, 0.45 * abs(cmd[1]))
            if abs(cmd[2]) > 0.05:
                ok = ok and abs(wz_m - cmd[2]) <= max(0.10, 0.45 * abs(cmd[2]))
            print(f"[{'PASS' if ok else 'FAIL'}] {sname:15s}@{terrain:12s} | vf={vf_m:+.3f}({cmd[0]:+.2f}) vy={vy_m:+.3f}({cmd[1]:+.2f}) wz={wz_m:+.2f}({cmd[2]:+.2f}) | tilt={tilt_pk:4.1f} clr={clr_p50:4.2f}cm drag={drag_f:.2f}")

    if renderer is not None:
        renderer.close()
    env.close()

    # --- Part C: Randomized Any-Condition Extreme-DR Stress Test ---
    stress_summary = None
    if stress_episodes > 0:
        print(f"\n=== {strip_pfx.upper()} ({stress_mode}): EXTREME-DR STRESS TEST ({stress_episodes} episodes) ===")
        s_env = GoliathUnifiedEnv(push_training=True, domain_randomization=True, max_episode_steps=300, curriculum_stage=2, mode=stress_mode)
        survived = 0
        peak_tilts = []
        for ep in range(stress_episodes):
            obs, _ = s_env.reset(seed=1000 + ep)
            fell = False
            ep_pk = 0.0
            for _ in range(300):
                with torch.no_grad():
                    act = policy.act_deterministic(torch.from_numpy(obs).unsqueeze(0))[0].numpy()
                obs, _, term, trunc, info = s_env.step(act)
                ep_pk = max(ep_pk, info["tilt_deg"])
                if term:
                    fell = True
                    break
                if trunc:
                    break
            survived += int(not fell)
            peak_tilts.append(ep_pk)
        s_env.close()
        stress_summary = {
            "episodes": stress_episodes,
            "survived": survived,
            "survival_rate": round(survived / stress_episodes, 3),
            "mean_peak_tilt_deg": round(float(np.mean(peak_tilts)), 2),
        }
        print(f"[STRESS] Survived {survived}/{stress_episodes} ({100.0*survived/stress_episodes:.1f}%) | mean_peak_tilt={stress_summary['mean_peak_tilt_deg']}deg")

    out_dir = ROOT_DIR / "eval_results"
    out_dir.mkdir(parents=True, exist_ok=True)
    if run_stand:
        (out_dir / f"{strip_pfx}_stand_eval.json").write_text(json.dumps(stand_results, indent=2), encoding="utf-8")
    if run_walk:
        (out_dir / f"{strip_pfx}_walk_eval.json").write_text(json.dumps(walk_results, indent=2), encoding="utf-8")
    return {"stand": stand_results, "walk": walk_results, "stress": stress_summary}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["standing", "walking", "unified", "stand_v4", "walk_v4"], required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--matrix", choices=["quick", "full"], default="quick")
    ap.add_argument("--gif", action="store_true")
    ap.add_argument("--stress", type=int, default=0)
    args = ap.parse_args()

    if args.task == "standing":
        eval_standing(args.checkpoint, render_gif=args.gif)
    elif args.task == "walking":
        eval_walking(args.checkpoint, matrix=args.matrix, render_gif=args.gif)
    elif args.task == "stand_v4":
        eval_unified(args.checkpoint, matrix=args.matrix, render_gif=args.gif, stress_episodes=args.stress, run_stand=True, run_walk=False, stress_mode="stand_only")
    elif args.task == "walk_v4":
        eval_unified(args.checkpoint, matrix=args.matrix, render_gif=args.gif, stress_episodes=args.stress, run_stand=False, run_walk=True, stress_mode="walk_only")
    else:
        eval_unified(args.checkpoint, matrix=args.matrix, render_gif=args.gif, stress_episodes=args.stress)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
