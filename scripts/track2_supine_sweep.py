# Copyright (c) 2026, PLEN_ISAAC project.
# SPDX-License-Identifier: BSD-3-Clause

"""Lying-flat joint sweep in simulation -- the sim half of the T13 robot-vs-sim servo comparison.

The robot half is `deploy/t13_sweep_app` (main repo). BOTH sides read the same timeline from
`deploy/t13_sweep_app/python/sweep_schedule.py`: each leg joint in turn, CH0 -> CH11, runs a sine
about its zero pose -- 2 cycles at 3.0 s, 2 at 1.0 s, 3 at 0.6 s -- at 30 deg, trimmed on whichever
side would cross a T11 mechanical stop. Every other joint holds zero.

The body is pinned in the air, lying on its back (`--pose supine`, face up) so gravity loads the
joints the way it does when the robot is laid on its back with the legs free. `--pose prone` and
`--pose upright` exist for the other two ways the robot can be held.

WHY A VIDEO. The GUI on this machine runs at about 0.18x real time (memory `phase-status-plen`),
so watching the live GUI next to the robot compares a slowed-down sim with a real-speed robot and
always says "the robot is faster". `--video` writes an mp4 at TRUE speed -- one frame every
1/fps of SIMULATED time -- with the schedule label burned in, so it can be played next to the
robot. Start the video when the board's page says 倒數 3; the video has the same 3 s countdown.

It also writes, per sweep segment, what the joint actually did against what it was told:
amplitude ratio (achieved peak-to-peak / commanded), lag (cross-correlation), and peak speed --
plus a CSV of the whole trace and a PNG of all twelve joints.

Model: `PLEN-Track3-Stand-MassFix-v0` by default -- the 800 g robot with the hi-fi MG90S actuator
stack and the measured transport latency, zero default pose. Per-episode randomisation (gains,
friction, torque derate, mass, CoM, pushes) is switched off so this is ONE nominal robot.

Usage (track2 worktree):

  source scripts/isaac_env.sh
  export PYTHONPATH=$PWD/source/PLEN_ISSAC:${PYTHONPATH:-}
  DISPLAY=:0 python -u scripts/track2_supine_sweep.py --gui --enable_cameras --video
  python -u scripts/track2_supine_sweep.py --headless              # numbers only, fastest
  ... --channels 3,9                                               # a subset (board: tick the same boxes)
"""

"""Launch Isaac Sim Simulator first."""

import argparse
import os
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

_REPO = Path(__file__).resolve().parents[4]   # .../PLEN_ISAAC (worktree lives in .claude/worktrees/)
_DEFAULT_SCHED = _REPO / "deploy" / "t13_sweep_app" / "python"

parser = argparse.ArgumentParser(description="T13 lying-flat joint sweep, simulator side.")
parser.add_argument("--task", type=str, default="PLEN-Track3-Stand-MassFix-v0")
parser.add_argument("--pose", choices=("supine", "prone", "upright"), default="supine")
parser.add_argument("--pin_height", type=float, default=0.30, help="base height above the ground [m]")
parser.add_argument("--amp", type=float, default=30.0, help="sweep amplitude [deg], trimmed at stops")
parser.add_argument("--quick", action="store_true", default=False,
                    help="one 1.5 s cycle per joint (25 s for all 12); board: tick 快速")
parser.add_argument("--channels", type=str, default="", help="comma list of CH 0-11; empty = all 12")
parser.add_argument("--schedule_dir", type=str, default=str(_DEFAULT_SCHED))
parser.add_argument("--gui", action="store_true", default=False)
parser.add_argument("--video", action="store_true", default=False, help="write a real-speed mp4")
parser.add_argument("--fps", type=float, default=50.0)
parser.add_argument("--realtime", action="store_true", default=False,
                    help="throttle the live GUI to wall-clock speed (only helps if the sim is faster)")
parser.add_argument("--out", type=str, default="logs/supine_sweep")
parser.add_argument("--seed", type=int, default=0)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = not args_cli.gui
if args_cli.video:
    args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import PLEN_ISSAC.tasks  # noqa: F401,E402
from isaaclab_tasks.utils import load_cfg_from_registry  # noqa: E402

sys.path.insert(0, args_cli.schedule_dir)
import sweep_schedule as sched  # noqa: E402

COUNTDOWN_S = 3.0
SETTLE_S = 1.0

# (w, x, y, z). Supine = rotate -90 deg about world y: body +z (head) -> -x, body +x (front) -> +z.
_POSE_QUAT = {
    "upright": (1.0, 0.0, 0.0, 0.0),
    "supine": (math.cos(-math.pi / 4), 0.0, math.sin(-math.pi / 4), 0.0),
    "prone": (math.cos(math.pi / 4), 0.0, math.sin(math.pi / 4), 0.0),
}


def _segment_metrics(t: np.ndarray, cmd: np.ndarray, pos: np.ndarray, dt: float) -> dict:
    """Amplitude ratio, lag and peak speeds of one joint over one sweep segment (all in deg)."""
    c = cmd - cmd.mean()
    p = pos - pos.mean()
    max_lag = int(round(0.30 / dt))
    best, lag = -1e18, 0
    for k in range(0, max_lag + 1):
        v = float(np.dot(c[: len(c) - k], p[k:])) if k else float(np.dot(c, p))
        if v > best:
            best, lag = v, k
    cmd_p2p = float(cmd.max() - cmd.min())
    pos_p2p = float(pos.max() - pos.min())
    return {
        "cmd_p2p_deg": cmd_p2p,
        "pos_p2p_deg": pos_p2p,
        "gain": pos_p2p / cmd_p2p if cmd_p2p > 1e-6 else float("nan"),
        "lag_ms": lag * dt * 1000.0,
        "cmd_peak_dps": float(np.abs(np.diff(cmd)).max() / dt),
        "pos_peak_dps": float(np.abs(np.diff(pos)).max() / dt),
        "max_err_deg": float(np.abs(cmd - pos).max()),
    }


def main() -> int:
    cfg = load_cfg_from_registry(args_cli.task, "env_cfg_entry_point")
    cfg.scene.num_envs = 1
    cfg.sim.device = args_cli.device
    cfg.seed = args_cli.seed

    # ONE nominal robot: drop every randomisation and the pushes. Reset-time joint/root resets are
    # not EventTerms in this env, so nothing needed for a clean start is lost.
    dropped = []
    for name in list(vars(cfg.events)):
        if getattr(cfg.events, name, None) is not None and not name.startswith("_"):
            setattr(cfg.events, name, None)
            dropped.append(name)
    print(f"[SWEEP] events dropped: {dropped}")

    # A truly fixed base. Teleporting the root back every policy step (the actuator gate's way) lets
    # the body free-fall for the 10 substeps in between, and the GUI shows the whole robot shaking.
    import isaaclab.sim as sim_utils

    w, x, y, z = _POSE_QUAT[args_cli.pose]
    spawn = cfg.robot_cfg.spawn
    if getattr(spawn, "articulation_props", None) is None:
        spawn.articulation_props = sim_utils.ArticulationRootPropertiesCfg(fix_root_link=True)
    else:
        spawn.articulation_props.fix_root_link = True
    cfg.robot_cfg.init_state.pos = (0.0, 0.0, args_cli.pin_height)
    cfg.robot_cfg.init_state.rot = (w, x, y, z)

    chs = [int(x) for x in args_cli.channels.split(",") if x.strip() != ""] or None
    segs = sched.build(amp_deg=args_cli.amp, channels=set(chs) if chs else None, quick=args_cli.quick)
    total = sched.total_s(segs)
    cfg.episode_length_s = total + COUNTDOWN_S + SETTLE_S + 30.0

    if args_cli.gui or args_cli.video:
        h = args_cli.pin_height
        cfg.viewer.eye = (0.10, -0.62, h + 0.30)
        cfg.viewer.lookat = (0.05, 0.0, h)
        cfg.viewer.resolution = (1280, 720)

    env = gym.make(args_cli.task, cfg=cfg, render_mode="rgb_array" if args_cli.video else None).unwrapped
    dev = env.device
    dt = env.step_dt

    # Falling over is the whole state here, so the env's tilt termination would reset every step.
    _zeros = torch.zeros(env.num_envs, dtype=torch.bool, device=dev)
    env._get_dones = lambda: (_zeros, _zeros)

    names = [env.robot.data.joint_names[i] for i in env._ctrl_dof_idx]
    col = {c["ch"]: names.index(c["joint"]) for c in sched.CHANNELS}
    default = env._default_ctrl_joint_pos.clone()            # (1, J)
    scale = env._action_scale_vec                             # (1, J)
    limits = env.robot.data.joint_pos_limits[0, env._ctrl_dof_idx, :].cpu().numpy()
    if float(default[0, :12].abs().max()) > 1e-6:
        print(f"[SWEEP] WARNING: {args_cli.task} has a non-zero default pose; the sweep is about "
              f"that pose, the robot's is about its calibration zero.")

    # schedule vs the sim's own joint limits
    for c in sched.CHANNELS:
        if chs and c["ch"] not in chs:
            continue
        j = col[c["ch"]]
        a_pos = min(args_cli.amp, c["room_pos_deg"])
        a_neg = min(args_cli.amp, c["room_neg_deg"])
        lo, hi = math.degrees(limits[j, 0] - default[0, j].item()), math.degrees(limits[j, 1] - default[0, j].item())
        flag = "" if (hi >= a_pos - 0.5 and -lo >= a_neg - 0.5) else "   <- SIM LIMIT TIGHTER: sim will clip"
        print(f"[SWEEP] CH{c['ch']:<2} {c['joint']:<16} sweep +{a_pos:4.1f}/-{a_neg:4.1f}  "
              f"sim limit {lo:+6.1f}..{hi:+6.1f} deg{flag}")

    pin_pose = torch.zeros(1, 7, device=dev)
    pin_pose[:, :3] = env.scene.env_origins + torch.tensor([0.0, 0.0, args_cli.pin_height], device=dev)
    pin_pose[:, 3:] = torch.tensor([w, x, y, z], device=dev)
    pin_vel = torch.zeros(1, 6, device=dev)

    def pin():
        env.robot.write_root_pose_to_sim(pin_pose)
        env.robot.write_root_velocity_to_sim(pin_vel)

    def drive(target: torch.Tensor):
        env.step((target - default) / scale)
        pin()

    # video
    writer, frame_every = None, 1
    out_dir = Path(args_cli.out) / time.strftime("%Y-%m-%d_%H-%M-%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    if args_cli.video:
        import cv2
        import imageio

        frame_every = max(1, int(round(1.0 / (args_cli.fps * dt))))
        fps = 1.0 / (frame_every * dt)
        writer = imageio.get_writer(str(out_dir / "sweep.mp4"), fps=fps, codec="libx264", quality=8,
                                    macro_block_size=8)
        print(f"[SWEEP] video {out_dir / 'sweep.mp4'} at {fps:.1f} fps (true speed)")

    def frame(text: str, big: str = ""):
        if writer is None:
            return
        img = env.render()
        if img is None:
            return
        img = np.ascontiguousarray(img[..., :3])
        cv2.putText(img, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(img, f"sim  pose={args_cli.pose}  {args_cli.task}", (20, img.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1, cv2.LINE_AA)
        if big:
            cv2.putText(img, big, (img.shape[1] // 2 - 120, img.shape[0] // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 2.5, (80, 220, 255), 5, cv2.LINE_AA)
        writer.append_data(img)

    env.reset()
    pin()
    target = default.clone()

    # settle, then the same 3 s countdown the board shows -- neither is part of the timeline
    n_settle = int(round(SETTLE_S / dt))
    for _ in range(n_settle):
        drive(target)
    n_cd = int(round(COUNTDOWN_S / dt))
    for k in range(n_cd):
        drive(target)
        if k % frame_every == 0:
            frame("countdown", str(int(math.ceil(COUNTDOWN_S - k * dt))))

    n_steps = int(round(total / dt))
    T = np.zeros(n_steps)
    CMD = np.zeros((n_steps, 12))
    POS = np.zeros((n_steps, 12))
    wall0 = time.monotonic()
    last_print = wall0
    for k in range(n_steps):
        t = k * dt
        offs = sched.joint_offsets_deg(segs, t)
        target = default.clone()
        for ch, off in offs.items():
            target[0, col[ch]] += math.radians(off)
        drive(target)
        q = env.robot.data.joint_pos[0, env._ctrl_dof_idx]
        T[k] = t
        for ch in range(12):
            CMD[k, ch] = offs[ch]
            POS[k, ch] = math.degrees(q[col[ch]].item() - default[0, col[ch]].item())
        if k % frame_every == 0:
            frame(sched.label(sched.segment_at(segs, t), t))
        if args_cli.realtime and args_cli.gui:
            ahead = t - (time.monotonic() - wall0)
            if ahead > 0:
                time.sleep(ahead)
        now = time.monotonic()
        if now - last_print > 10.0:
            last_print = now
            print(f"[SWEEP] sim t={t:6.1f}/{total:.1f} s   speed {t / (now - wall0):.2f}x real")
    wall = time.monotonic() - wall0
    if writer is not None:
        writer.close()

    # -------------------------------------------------------------------------- analysis --
    rows = []
    for s in segs:
        if s["kind"] != "sweep":
            continue
        i0, i1 = int(round(s["t0"] / dt)), int(round((s["t0"] + s["dur"]) / dt))
        m = _segment_metrics(T[i0:i1], CMD[i0:i1, s["ch"]], POS[i0:i1, s["ch"]], dt)
        # the other eleven joints: how much did they move while this one swept (coupling)
        others = [c for c in range(12) if c != s["ch"]]
        m["others_max_dev_deg"] = float(np.abs(POS[i0:i1][:, others]).max())
        m.update(ch=s["ch"], joint=s["joint"], period=s["period"], cycles=s["cycles"],
                 amp_pos_deg=s["amp_pos_deg"], amp_neg_deg=s["amp_neg_deg"])
        rows.append(m)

    print()
    print(f"[SWEEP] {args_cli.task}  pose={args_cli.pose}  {total:.1f} s simulated in {wall:.1f} s "
          f"({total / wall:.2f}x real)")
    print(f"{'CH':>3} {'joint':<16} {'T s':>4} {'cmd p2p':>8} {'got p2p':>8} {'gain':>5} "
          f"{'lag ms':>6} {'cmd dps':>7} {'got dps':>7} {'max err':>7} {'others':>6}")
    for r in rows:
        print(f"{r['ch']:>3} {r['joint']:<16} {r['period']:>4.1f} {r['cmd_p2p_deg']:>8.1f} "
              f"{r['pos_p2p_deg']:>8.1f} {r['gain']:>5.2f} {r['lag_ms']:>6.0f} {r['cmd_peak_dps']:>7.0f} "
              f"{r['pos_peak_dps']:>7.0f} {r['max_err_deg']:>7.1f} {r['others_max_dev_deg']:>6.1f}")
    print("  gain = achieved / commanded peak-to-peak; lag = cross-correlation peak; "
          "others = largest drift of any other leg joint during the segment (deg)")

    hdr = "t," + ",".join(f"cmd_ch{c},pos_ch{c}" for c in range(12))
    np.savetxt(out_dir / "trace.csv", np.column_stack([T] + [a for c in range(12) for a in (CMD[:, c], POS[:, c])]),
               delimiter=",", header=hdr, comments="", fmt="%.4f")
    with open(out_dir / "summary.json", "w") as f:
        json.dump({"task": args_cli.task, "pose": args_cli.pose, "pin_height": args_cli.pin_height,
                   "amp": args_cli.amp, "channels": chs, "dt": dt, "segments": rows,
                   "events_dropped": dropped}, f, indent=1)

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(12, 1, figsize=(16, 26), sharex=True)
        for c in range(12):
            ax = axes[c]
            ax.plot(T, CMD[:, c], lw=1.0, label="command")
            ax.plot(T, POS[:, c], lw=1.0, label="sim joint")
            ax.set_ylabel(f"CH{c}\n{sched.CHANNELS[c]['joint']}", rotation=0, ha="right", fontsize=8)
            ax.grid(alpha=0.3)
        axes[0].legend(loc="upper right")
        axes[-1].set_xlabel("schedule time [s]  (same clock as the board page)")
        fig.tight_layout()
        fig.savefig(out_dir / "sweep.png", dpi=80)
    except Exception as exc:  # noqa: BLE001
        print(f"[SWEEP] plot skipped: {exc}")

    print(f"[SWEEP] wrote {out_dir}/  (trace.csv, summary.json, sweep.png{', sweep.mp4' if writer else ''})")
    env.close()
    return 0


if __name__ == "__main__":
    _rc = 1
    try:
        _rc = main()
    except Exception:  # noqa: BLE001
        import traceback

        traceback.print_exc()
    finally:
        simulation_app.close()
    sys.exit(_rc)
