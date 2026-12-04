#!/usr/bin/env python3
"""Sim-to-sim: run an ON-ROBOT BUNDLE (deploy/<name>/pi5_run.py + policy_fp32.onnx + deploy_ref.npz)
inside MuJoCo, through the bundle's own `PlenController` -- the exact code the board runs, with its
NOPOT follower, FOOT_AUTOFAKE, gait clock and clamps. Only the hardware is replaced:

  board IMU read  -> MuJoCo accelerometer/gyro at the env's IMU prims, 44 Hz one-pole low-pass on the
                     accelerometers at 1 kHz (MPU6050 DLPF, as the env), range clips, small noise
  PCA9685 + MG90S -> mg90s_np.ServoChain (transport delay, EMA, dead time, physical servo)

Protocol (as scripts/t4_leg_eval.py): command 0 for 1.5 s, then vx for --walk-s; one episode per
(transport delay, seed). Fall = torso tilt > 45 deg or a non-foot body on the floor (env terminations).

  python sim2sim.py --bundle deploy/plen_t4_noarm_weak_3850 --delays 20,50,70,90 --seeds 4
  python sim2sim.py --bundle ... --delays 65 --video /mnt/windows-d/track4_logs/mujoco/x.mp4
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mg90s_np import ServoChain  # noqa: E402
from plen_mj import CTRL, PlenMj, build  # noqa: E402

ACC_CLIP, GYRO_T, GYRO_F, LP_HZ = 19.613, 4.363, 17.453, 44.0


FALL_MODE = "isaac"


def load_controller(bundle: Path):
    spec = importlib.util.spec_from_file_location(f"pi5_run_{bundle.name}", bundle / "pi5_run.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    ctrl = mod.PlenController(str(bundle / "policy_fp32.onnx"), str(bundle / "deploy_ref.npz"), threads=1)
    return mod, ctrl


IMU_PITCH = float(os.environ.get("SIM2SIM_IMU_PITCH_DEG", "0") or 0)
_c, _s = math.cos(math.radians(IMU_PITCH)), math.sin(math.radians(IMU_PITCH))
IMU_R = np.array([[_c, 0.0, -_s], [0.0, 1.0, 0.0], [_s, 0.0, _c]])   # body-frame vectors seen by a pitched mount
# 2026-11-30 SIM2SIM_IMU_ROLL_DEG: torso-IMU mount roll error (+ = policy thinks it leans LEFT, gravity_b y > 0)
START_PHASE = float(os.environ["SIM2SIM_START_PHASE"]) if os.environ.get("SIM2SIM_START_PHASE") else None
IMU_ROLL = float(os.environ.get("SIM2SIM_IMU_ROLL_DEG", "0") or 0)
_cr, _sr = math.cos(math.radians(IMU_ROLL)), math.sin(math.radians(IMU_ROLL))
IMU_R = np.array([[1.0, 0.0, 0.0], [0.0, _cr, -_sr], [0.0, _sr, _cr]]) @ IMU_R
IMU_PITCH = IMU_PITCH or IMU_ROLL   # truthy flag for the rotation below
TRACE = None  # set to a list (env SIM2SIM_TRACE=<npz path>) to record t, target16, torso gyro, tilt per policy step


def episode(bundle: Path, delay_ms: float, seed: int, vx: float, walk_s: float, args, video=None) -> dict:
    mod, ctrl = load_controller(bundle)
    assert ctrl.ctrl_names == CTRL, "bundle joint order differs from the model's CTRL list"
    rng = np.random.default_rng(seed)
    m = build(friction=args.friction, joint_friction=args.joint_friction,
              solref=(args.solref if args.solref else None)); r = PlenMj(m)
    sc = ServoChain(CTRL, transport_ms=delay_ms, stall_nm=args.stall, pband_rad=args.pband, torque_scale=args.torque_scale)
    sc.reset(ctrl.default16); sc.set_target(ctrl.default16)
    io_from_ctrl = np.array([CTRL.index(n) for n in mod.IO_JOINT_NAMES])
    a_lp = math.exp(-2.0 * math.pi * LP_HZ * m.opt.timestep)
    lp = None
    renderer = None; frames = []
    if video:
        _E = os.environ  # 2026-12-05 README media: camera angle, size and a brighter headlight
        if _E.get('SIM2SIM_HEADLIGHT'):
            m.vis.headlight.ambient[:] = 0.45; m.vis.headlight.diffuse[:] = float(_E['SIM2SIM_HEADLIGHT'])
        m.vis.global_.offheight = max(int(m.vis.global_.offheight), int(_E.get('SIM2SIM_VID_H', 480)))
        m.vis.global_.offwidth = max(int(m.vis.global_.offwidth), int(_E.get('SIM2SIM_VID_W', 640)))
        renderer = mujoco.Renderer(m, int(_E.get('SIM2SIM_VID_H', 480)), int(_E.get('SIM2SIM_VID_W', 640))); cam = mujoco.MjvCamera(); cam.distance = float(getattr(args, 'cam_dist', 0.6)); cam.elevation = float(_E.get('SIM2SIM_CAM_EL', -10)); cam.azimuth = float(_E.get('SIM2SIM_CAM_AZ', 90))
    t_cmd, t0 = float(os.environ.get("SIM2SIM_TCMD", "1.5")), 3.5; t_end = t0 + walk_s   # 2026-12-01 TCMD=0: walk from spawn (Isaac walk envs)
    dec = 10; n_pol = int(round(t_end / (dec * m.opt.timestep)))
    fell = None; air = np.zeros(2); peak = np.zeros(2); prev_c = None; swings = 0; clear = []
    x_start = None; steps_walk = 0; air_steps = np.zeros(2); first_touch = None
    # 2026-11-29: SIM2SIM_PUSH="t,dvx,dvy;..." adds a root-velocity impulse (world frame, m/s) at t.
    HANG = None
    if os.environ.get("SIM2SIM_HANG"):
        HANG = r.d.qpos[0:7].copy(); HANG[2] += 0.03
    pushes = [tuple(float(v) for v in e.split(",")) for e in os.environ.get("SIM2SIM_PUSH", "").split(";") if e]
    for k in range(n_pol):
        t = k * dec * m.opt.timestep
        for pt, pvx, pvy in pushes:
            if pt <= t < pt + dec * m.opt.timestep:
                r.d.qvel[0] += pvx; r.d.qvel[1] += pvy
        cmd = np.array([vx if t >= t_cmd else 0.0, 0.0, 0.0], dtype=np.float32)
        acc = lp if lp is not None else np.stack([r.sensor(f"acc_{n}") for n in ("torso", "l_foot", "r_foot")])
        acc = np.clip(acc, -ACC_CLIP, ACC_CLIP) + rng.normal(0, args.acc_noise, (3, 3))
        gy = [np.clip(r.sensor("gyro_torso"), -GYRO_T, GYRO_T), np.clip(r.sensor("gyro_l_foot"), -GYRO_F, GYRO_F),
              np.clip(r.sensor("gyro_r_foot"), -GYRO_F, GYRO_F)]
        gy = [g + rng.normal(0, args.gyro_noise, 3) for g in gy]
        q, qd = r.q(), r.qd()
        tg = r.projected_gravity(); ta = acc[0]; tw = gy[0]
        if IMU_PITCH:   # 2026-11-30 torso-IMU mount pitch error (+ = policy thinks it leans forward)
            ta = IMU_R @ ta; tw = IMU_R @ tw; tg = IMU_R @ tg
        sensors = {"joint_pos": q[:12][io_from_ctrl].astype(np.float32), "joint_vel": qd[:12][io_from_ctrl].astype(np.float32),
                   "torso_acc": ta.astype(np.float32), "torso_gyro": tw.astype(np.float32),
                   "torso_gravity": tg.astype(np.float32),
                   "l_foot_acc": acc[1].astype(np.float32), "l_foot_gyro": gy[1].astype(np.float32),
                   "r_foot_acc": acc[2].astype(np.float32), "r_foot_gyro": gy[2].astype(np.float32)}
        if START_PHASE is not None and t_cmd <= t < t_cmd + dec * m.opt.timestep * 0.5:   # 2026-12-01 deploy fix candidate:
            ctrl.phase = (START_PHASE - 0.01 / max(ctrl.gait_period, 1e-6)) % 1.0           # phase AFTER this step's advance
        ctrl.step(sensors, cmd)
        tgt = np.array(ctrl.last_target16, dtype=np.float64)
        if os.environ.get("SIM2SIM_HOLD"):   # 2026-11-30 no policy: every servo holds the default pose
            tgt = np.asarray(ctrl.default16, dtype=np.float64).copy()
        if os.environ.get("SIM2SIM_ARM_HOLD"):   # arms held at the default pose (robot without ARMS_ON)
            tgt[12:] = np.asarray(ctrl.default16, dtype=np.float64)[12:]
        sc.set_target(tgt)
        if TRACE is not None:
            TRACE.append(np.concatenate([[t], np.asarray(ctrl.last_target16, dtype=np.float64), gy[0], [r.tilt_deg()], r.projected_gravity(), np.array(r.foot_contact(), dtype=float)]))
        for _ in range(dec):
            r.d.ctrl[:] = sc.torque(r.q(), r.qd())
            if HANG is not None:   # 2026-11-29 SIM2SIM_HANG=1: base pinned in the air (robot hung up)
                r.d.qpos[0:7] = HANG; r.d.qvel[0:6] = 0.0
            mujoco.mj_step(m, r.d)
            raw = np.stack([r.sensor(f"acc_{n}") for n in ("torso", "l_foot", "r_foot")])
            lp = raw if lp is None else a_lp * lp + (1 - a_lp) * raw
        if renderer is not None and k % 3 == 0:
            cam.lookat[:] = r.base_pos(); renderer.update_scene(r.d, cam); frames.append(renderer.render())
        # Isaac (_get_dones): died = tilt > max_tilt_deg (45) OR torso contact. --fall-mode strict also
        # kills on any non-foot body (ankle/shin) touching the floor -- stricter than training.
        touching = r.floor_contact_bodies(); first_touch = first_touch or (sorted(touching)[0] if touching else None)
        bad = ("torso" if "torso" in touching else None) if FALL_MODE == "isaac" else (sorted(touching)[0] if touching else None)
        if r.tilt_deg() > 45.0 or bad:
            fell = dict(t=round(t, 2), dir=('fwd' if r.projected_gravity()[0] > 0 else 'back'), side=('L' if r.projected_gravity()[1] > 0 else 'R'), g=[round(float(x), 2) for x in r.projected_gravity()], feet_down_RL=[bool(x) for x in r.foot_contact()], why=("tilt" if r.tilt_deg() > 45.0 else f"contact:{bad}"), first_touch=first_touch); break
        if t >= t0:
            if x_start is None:
                x_start = r.base_pos()[0]
            c = np.array(r.foot_contact()); fz = r.foot_z(); steps_walk += 1; air_steps += ~c
            peak = np.where(~c, np.maximum(peak, fz - fz[::-1]), peak)
            if prev_c is not None:
                td = ~prev_c & c
                for i in range(2):
                    if td[i] and air[i] >= 0.06:
                        swings += 1; clear.append(peak[i])
                air = np.where(td, 0.0, air); peak = np.where(td, 0.0, peak)
            air = air + (~c) * dec * m.opt.timestep
            prev_c = c
    if TRACE is not None and os.environ.get("SIM2SIM_TRACE"):
        np.savez(os.environ["SIM2SIM_TRACE"].replace(".npz", f"_d{int(delay_ms)}_s{seed}_{time.time_ns() % 10**9:09d}.npz"), trace=np.array(TRACE), ctrl=np.array(CTRL))
        TRACE.clear()
    walked = max(0.0, (k * dec * m.opt.timestep) - t0)
    out = dict(delay_ms=delay_ms, seed=seed, fell=fell, walk_s_survived=round(walked, 2), swings=swings,
               swings_per_20s=round(20.0 * swings / max(walked, 1e-6), 1) if walked > 1 else 0.0,
               clear_mm=round(1000 * float(np.mean(clear)), 1) if clear else 0.0,
               vx_ms=round((r.base_pos()[0] - x_start) / max(walked, 1e-6), 4) if x_start is not None and walked > 1 else 0.0,
               air_frac=round(float(air_steps.sum() / max(1, 2 * steps_walk)), 3), clamp_hits=int(ctrl.clamp_hits.sum()))
    if video and frames:
        Path(video).parent.mkdir(parents=True, exist_ok=True)
        fps = int(round(1 / (3 * dec * m.opt.timestep)))
        try:
            import imageio.v2 as iio
            iio.mimwrite(video, frames, fps=fps)
        except ImportError:  # mj venv has no imageio: pipe raw RGB to an ffmpeg binary (FFMPEG_EXE)
            import subprocess
            exe = os.environ.get("FFMPEG_EXE", "ffmpeg"); h, w = frames[0].shape[:2]
            subprocess.run([exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                            "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", video],
                           input=np.stack(frames).tobytes(), check=True)
        out["video"] = video
    return out


def episode_isaac_protocol(bundle, delay_ms, seed, vx, walk_s, args, video=None, tries=6):
    """Isaac's sweep/eval count NOTHING before t0 = 3.5 s: an env that falls during the spawn
    transient respawns and is measured on a later life (scripts/t4_lat_sweep.py `if t < t0:
    continue` precedes `alive &= ~term`). Same here: restart (new seed) until one life reaches t0,
    and report how many lives the start transient took -- the number Isaac never shows."""
    start_falls = 0; sft = []   # 2026-12-01: start_fall_t splits stand falls (t < 1.5) from first-step falls
    for i in range(tries):
        e = episode(bundle, delay_ms, seed * 100 + i, vx, walk_s, args, video=video)
        if e["fell"] is not None and e["fell"]["t"] < 3.5:
            start_falls += 1; sft.append(round(float(e["fell"]["t"]), 2)); continue
        e["start_falls"] = start_falls; e["start_fall_t"] = sft; return e
    e["start_falls"] = start_falls; e["start_fall_t"] = sft; e["never_started"] = True; return e


def main():
    global TRACE
    if os.environ.get("SIM2SIM_TRACE"):
        TRACE = []
    p = argparse.ArgumentParser()
    p.add_argument("--bundle", required=True); p.add_argument("--delays", default="20,50,70,90,110")
    p.add_argument("--seeds", type=int, default=3); p.add_argument("--vx", type=float, default=0.015)
    p.add_argument("--walk-s", type=float, default=20.0); p.add_argument("--friction", type=float, default=0.65)
    p.add_argument("--stall", type=float, default=0.12); p.add_argument("--pband", type=float, default=0.14)
    p.add_argument("--torque-scale", type=float, default=0.9)
    p.add_argument("--acc-noise", type=float, default=0.05); p.add_argument("--gyro-noise", type=float, default=0.01)
    p.add_argument("--cam-dist", type=float, default=0.6)
    p.add_argument("--video", default=None); p.add_argument("--out", default=None)
    p.add_argument("--fall-mode", choices=("isaac", "strict"), default="isaac")
    p.add_argument("--joint-friction", type=float, default=0.0115)
    p.add_argument("--solref", type=float, nargs=2, default=None)
    p.add_argument("--quiet", action="store_true")
    a = p.parse_args()
    global FALL_MODE
    FALL_MODE = a.fall_mode
    bundle = Path(a.bundle).resolve()
    res = []
    t0 = time.time()
    for dms in [float(x) for x in a.delays.split(",")]:
        eps = [episode_isaac_protocol(bundle, dms, s, a.vx, a.walk_s, a, video=a.video if (s == int(os.environ.get("SIM2SIM_VIDEO_SEED", "0")) and a.video) else None)
               for s in range(a.seeds)]
        res += eps
        surv = np.mean([e["fell"] is None for e in eps]); sw = np.mean([e["swings_per_20s"] for e in eps])
        sf = sum(e["start_falls"] for e in eps); lives = sf + sum(not e.get("never_started") for e in eps)
        print(f"[SIM2SIM] {bundle.name} delay {dms:5.0f} ms  survive {100*surv:5.1f}%  start-fall {100*sf/max(1,sf+len(eps)):4.0f}% ({sf}/{sf+len(eps)})  swings/20s {sw:5.1f}  "
              f"clear {np.mean([e['clear_mm'] for e in eps]):5.1f} mm  vx {np.mean([e['vx_ms'] for e in eps]):+.4f}  "
              f"falls {[e['fell'] for e in eps if e['fell']]}", flush=True)
    out = a.out or f"/mnt/windows-d/track4_logs/mujoco/sim2sim_{bundle.name}" + ("" if a.fall_mode == "isaac" else "_strict") + ".json"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(dict(bundle=str(bundle), args=vars(a), episodes=res), indent=1))
    print(f"[SIM2SIM] wrote {out} in {time.time()-t0:.0f} s")


if __name__ == "__main__":
    main()
