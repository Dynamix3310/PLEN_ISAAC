# Copyright (c) 2026, PLEN_ISAAC project.
# SPDX-License-Identifier: BSD-3-Clause

"""Hand-shake probe: hold the robot upright in the air and shake the torso fore-aft (or sideways).

Every servo is commanded to its zero pose the whole time. The question is the operator's: when you
hold the real robot by the body and shake it, do the legs swing from their own inertia -- i.e. how
stiff is the servo against a load it did not command? On the robot: T13 app, ENABLE, do NOT press
RUN -- every servo then holds zero -- and shake it by hand.

WHY A FORCE, NOT A TELEPORT. Writing the root pose/velocity moves the whole articulation rigidly
(joint velocities are relative coordinates, so the legs get the body's velocity for free) and the
legs would never lag. The torso is instead pulled along the trajectory by a stiff spring-damper --
a "hand" -- recomputed at every 1 ms physics substep, with gravity compensation for the whole
body, plus an attitude spring that keeps it upright. The legs only move with the body if the
joints transmit the force, which is exactly the thing being tested.

Trajectory (per axis): hold 1 s, then 2 s at each of 1 / 2 / 3 / 4 Hz with amplitudes chosen so the
peak torso acceleration climbs 0.16 g -> 0.5 g -> 0.9 g -> 1.3 g (a vigorous hand shake is ~1 g).

Usage (track2 worktree):

  source scripts/isaac_env.sh
  export PYTHONPATH=$PWD/source/PLEN_ISSAC:${PYTHONPATH:-}
  DISPLAY=:0 python -u scripts/track2_shake_probe.py --gui
  ... --axis y            # side to side
  ... --video             # real-speed mp4 (the GUI runs at ~0.17x)
"""

"""Launch Isaac Sim Simulator first."""

import argparse
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Hand-shake probe: zero command, torso shaken.")
parser.add_argument("--task", type=str, default="PLEN-Track3-Stand-MassFix-v0")
parser.add_argument("--axis", choices=("x", "y"), default="x", help="x = fore-aft, y = side to side")
parser.add_argument("--pin_height", type=float, default=0.30)
parser.add_argument("--scale", type=float, default=1.0, help="multiplies every shake amplitude")
parser.add_argument("--variants", type=str, default="0:1,3:1,3:0.25,6:0.25",
                    help="robots side by side, each 'output_play_deg:stiffness_scale'")
parser.add_argument("--hifi", type=str, default="",
                    help="servo-model overrides, e.g. 'phys_output_friction=0.01,phys_motor_friction=0.004'")
parser.add_argument("--gui", action="store_true", default=False)
parser.add_argument("--video", action="store_true", default=False)
parser.add_argument("--fps", type=float, default=50.0)
parser.add_argument("--out", type=str, default="logs/shake_probe")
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
from pathlib import Path  # noqa: E402

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import PLEN_ISSAC.tasks  # noqa: F401,E402
from isaaclab_tasks.utils import load_cfg_from_registry  # noqa: E402

# (freq Hz, amplitude m, seconds)
BLOCKS = ((1.0, 0.040, 2.0), (2.0, 0.030, 2.0), (3.0, 0.025, 2.0), (4.0, 0.020, 2.0))
LEAD_S = 1.0
TAIL_S = 1.0
RAMP_S = 0.25          # cosine fade in/out of each block, so the hand never jerks

# "hand" spring-damper, ~25 Hz for an 0.8 kg body; attitude spring likewise
HAND_HZ = 25.0
HAND_ZETA = 1.0
# A hand gripping the body does not let it twist. A stiffer spring is not explicit-stable (60 Hz went
# NaN, 40 Hz erratic), so the torso is instead given the hand's own mass and inertia (HAND_MASS_KG):
# the legs' reactions can no longer rock it, and the legs' inertial loads -- which depend only on
# how the torso MOVES -- are unchanged. Without it, the torso's yaw coupled with the backdrivable
# hip yaws of the physical servo model into a 4-6 deg wobble at rest (2026-11-05).
HAND_MASS_KG = 20.0
HAND_ROT_HZ = 25.0

LEG_NAMES = ["rb_servo_r_hip", "r_hip_r_thigh", "r_thigh_r_knee", "r_knee_r_shin", "r_shin_r_ankle",
             "r_ankle_r_foot", "lb_servo_l_hip", "l_hip_l_thigh", "l_thigh_l_knee", "l_knee_l_shin",
             "l_shin_l_ankle", "l_ankle_l_foot"]          # CH0..CH11, the board's order


def _timeline():
    segs, t = [], LEAD_S
    for f, a, d in BLOCKS:
        segs.append((t, f, a * args_cli.scale, d))
        t += d + 0.5
    return segs, t - 0.5 + TAIL_S


def _quat_conj(q):
    return torch.cat((q[:1], -q[1:]))


def _quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return torch.stack((w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2))


def hand_offset(t: float, segs) -> tuple[float, float]:
    """Desired displacement and velocity of the torso along the shake axis at time t."""
    def x_at(tt):
        for t0, f, a, d in segs:
            if t0 <= tt < t0 + d:
                u = tt - t0
                w = 1.0
                if u < RAMP_S:
                    w = 0.5 - 0.5 * math.cos(math.pi * u / RAMP_S)
                elif u > d - RAMP_S:
                    w = 0.5 - 0.5 * math.cos(math.pi * (d - u) / RAMP_S)
                return a * w * math.sin(2 * math.pi * f * u)
        return 0.0
    h = 1e-4
    return x_at(t), (x_at(t + h) - x_at(t - h)) / (2 * h)


def main() -> int:
    variants = [tuple(float(x) for x in v.split(":")) for v in args_cli.variants.split(",")]
    nv = len(variants)
    cfg = load_cfg_from_registry(args_cli.task, "env_cfg_entry_point")
    cfg.scene.num_envs = nv
    cfg.scene.env_spacing = 0.40
    cfg.sim.device = args_cli.device
    for name in list(vars(cfg.events)):
        if getattr(cfg.events, name, None) is not None and not name.startswith("_"):
            setattr(cfg.events, name, None)
    if args_cli.hifi:
        import dataclasses

        kv = dict(item.split("=") for item in args_cli.hifi.split(","))
        cfg.hifi = dataclasses.replace(cfg.hifi, **{k: type(getattr(cfg.hifi, k))(v) for k, v in kv.items()})
        print(f"[SHAKE] hifi overrides: {kv}")
    segs, total = _timeline()
    cfg.episode_length_s = total + 30.0
    cfg.robot_cfg.init_state.pos = (0.0, 0.0, args_cli.pin_height)

    env = gym.make(args_cli.task, cfg=cfg, render_mode="rgb_array" if args_cli.video else None).unwrapped
    dev = env.device
    robot = env.robot
    _zeros = torch.zeros(env.num_envs, dtype=torch.bool, device=dev)
    env._get_dones = lambda: (_zeros, _zeros)

    # per-robot settings: output-side play and leg stiffness scale
    legs = robot.actuators["legs"]
    for i, (play_deg, kscale) in enumerate(variants):
        env._output_play[i] = math.radians(play_deg)
        legs.stiffness[i] *= kscale

    names = [robot.data.joint_names[i] for i in env._ctrl_dof_idx]
    cols = [names.index(n) for n in LEG_NAMES]
    default = env._default_ctrl_joint_pos.clone()
    zero_action = torch.zeros_like(default)

    # The hand holds the TORSO. PhysX body order is not URDF order -- body 0 is not the torso, and
    # pushing on it yanked a leg link (first version: the left hip roll swung +-16 deg by itself).
    tid = robot.find_bodies("torso")[0][0]
    view = robot.root_physx_view
    m = view.get_masses().clone()
    inr = view.get_inertias().clone()
    m0 = m[:, tid].clone()
    m[:, tid] = m0 + HAND_MASS_KG
    inr[:, tid] = inr[:, tid] * (m[:, tid] / m0).unsqueeze(-1)
    idx = torch.arange(env.num_envs, device=m.device)
    view.set_masses(m, idx)
    view.set_inertias(inr, idx)
    mass = float(robot.root_physx_view.get_masses()[0].sum())
    inertia = robot.root_physx_view.get_inertias()
    w_n = 2 * math.pi * HAND_HZ
    k_lin, c_lin = mass * w_n ** 2, 2 * HAND_ZETA * mass * w_n
    # attitude gains per axis from the (now hand-weighted) torso's own principal inertias
    i_axis = view.get_inertias()[0, tid, [0, 4, 8]].to(dev)
    w_r = 2 * math.pi * HAND_ROT_HZ
    k_rot, c_rot = i_axis * w_r ** 2, 2 * HAND_ZETA * i_axis * w_r
    print(f"[SHAKE] hand holds {robot.body_names[tid]!r}; body mass {mass * 1000:.0f} g")

    env.reset()
    origin = robot.data.body_pos_w[:, tid].clone()          # (N, 3)
    q0 = robot.data.body_quat_w[:, tid].clone()             # (N, 4)
    # which robot is where, as seen from the default camera (looking along +y at the row)
    order = sorted(range(nv), key=lambda i: (round(float(origin[i, 1]), 2), float(origin[i, 0])))
    for i in range(nv):
        print(f"[SHAKE] robot {i}: output play +-{variants[i][0]:.1f} deg, stiffness x{variants[i][1]:.2f}  "
              f"at x={float(origin[i, 0]):+.2f} y={float(origin[i, 1]):+.2f}")
    if getattr(env, "viewport_camera_controller", None) is not None:
        c = origin.mean(0).tolist()
        span = float((origin[:, 0].max() - origin[:, 0].min()).item()) + float((origin[:, 1].max() - origin[:, 1].min()).item())
        env.viewport_camera_controller.update_view_location(
            eye=(c[0] + 0.1, c[1] - 0.7 - 0.9 * span, c[2] + 0.15), lookat=(c[0], c[1], c[2] - 0.06))
    ax = torch.tensor([1.0, 0.0, 0.0] if args_cli.axis == "x" else [0.0, 1.0, 0.0], device=dev)
    g = torch.tensor([0.0, 0.0, 9.81], device=dev)
    sub = {"k": 0, "t0": None}
    phys_dt = env.physics_dt

    def apply_hand():
        t = -1.0 if sub["t0"] is None else (sub["k"] - sub["t0"]) * phys_dt
        sub["k"] += 1
        x, v = hand_offset(t, segs) if t >= 0 else (0.0, 0.0)
        p = robot.data.body_pos_w[:, tid]
        vel = robot.data.body_lin_vel_w[:, tid]
        f = k_lin * (origin + ax * x - p) + c_lin * (ax * v - vel) + mass * g
        q = robot.data.body_quat_w[:, tid]
        qe = _quat_mul(q0.T, _quat_conj(q.T)).T                # (N, 4)
        e = 2.0 * qe[:, 1:] * torch.sign(qe[:, :1])
        tau = k_rot * e - c_rot * robot.data.body_ang_vel_w[:, tid]
        robot.set_external_force_and_torque(f.unsqueeze(1).contiguous(), tau.unsqueeze(1).contiguous(), body_ids=[tid], is_global=True)

    orig_apply = env._apply_action

    def hooked():
        orig_apply()
        apply_hand()
    env._apply_action = hooked

    out_dir = Path(args_cli.out) / time.strftime("%Y-%m-%d_%H-%M-%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    writer, frame_every = None, 1
    if args_cli.video:
        import cv2
        import imageio

        frame_every = max(1, int(round(1.0 / (args_cli.fps * env.step_dt))))
        writer = imageio.get_writer(str(out_dir / "shake.mp4"), fps=1.0 / (frame_every * env.step_dt),
                                    codec="libx264", quality=8, macro_block_size=8)

    for _ in range(int(round(1.5 / env.step_dt))):   # settle on the hand before t = 0
        env.step(zero_action)
    sub["t0"] = sub["k"]

    n = int(round(total / env.step_dt))
    Q = np.zeros((n, nv, 12))
    wall0 = time.monotonic()
    for k in range(n):
        env.step(zero_action)
        t = (k + 1) * env.step_dt
        qj = (robot.data.joint_pos[:, env._ctrl_dof_idx] - default)[:, cols]
        Q[k] = np.degrees(qj.cpu().numpy())
        if k % 100 == 0:
            print(f"[SHAKE] t={t:5.2f}s  wall {time.monotonic() - wall0:5.0f}s  max |dq| per robot "
                  f"{np.abs(Q[k]).max(1).round(1).tolist()}", flush=True)
        if writer is not None and k % frame_every == 0:
            img = env.render()
            if img is not None:
                img = np.ascontiguousarray(img[..., :3])
                blk = next((b for b in segs if b[0] <= t < b[0] + b[3]), None)
                lab = (f"t={t:5.2f}s  shake {args_cli.axis}  {blk[1]:.0f} Hz  +-{blk[2] * 100:.1f} cm"
                       if blk else f"t={t:5.2f}s  hold")
                cv2.putText(img, lab, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
                writer.append_data(img)
    wall = time.monotonic() - wall0
    if writer is not None:
        writer.close()

    base = Q[: int(round(LEAD_S / env.step_dt))].mean(0)       # (nv, 12)
    print()
    print(f"[SHAKE] axis={args_cli.axis}  {total:.1f} s simulated in {wall:.0f} s  "
          "(all servos commanded to zero the whole time)")
    n_lead = int(round(LEAD_S / env.step_dt))
    print(f"  leg joint swing, peak-to-peak deg, during the hardest block ({segs[-1][1]:.0f} Hz "
          f"+-{segs[-1][2] * 100:.1f} cm); 'rest' = the largest swing in the 1 s BEFORE any shaking")
    print(f"  {'robot':<26} {'rest':>5} | " + " ".join(f"CH{c:<3}" for c in range(12)))
    rows = []
    for i in range(nv):
        per = []
        for t0, f, a, d in segs:
            i0, i1 = int(round(t0 / env.step_dt)), int(round((t0 + d) / env.step_dt))
            seg = Q[i0:i1, i]
            per.append((seg.max(0) - seg.min(0)).tolist())
        rest = float((Q[:n_lead, i].max(0) - Q[:n_lead, i].min(0)).max())
        rows.append({"output_play_deg": variants[i][0], "stiffness_scale": variants[i][1],
                     "rest_p2p_deg": rest, "p2p_deg_per_block": per})
        lab = f"{i}: play +-{variants[i][0]:.0f} deg, k x{variants[i][1]:.2f}"
        print(f"  {lab:<26} {rest:>5.1f} | " + " ".join(f"{v:5.1f}" for v in per[-1]))
    print("  CH: 0 R hip yaw, 1 R hip roll, 2 R hip pitch, 3 R knee, 4 R ankle pitch, 5 R ankle roll,")
    print("      6-11 the same on the left")
    with open(out_dir / "summary.json", "w") as fh:
        json.dump({"task": args_cli.task, "axis": args_cli.axis, "blocks": segs, "robots": rows}, fh, indent=1)
    print(f"[SHAKE] wrote {out_dir}/")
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
