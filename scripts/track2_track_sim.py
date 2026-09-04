#!/usr/bin/env python3
"""Measure command-vs-achieved joint tracking IN SIMULATION, in the board's own output format.

WHY
---
On 2026-09-04 the robot's tracking was finally measured (once the left-knee servo ground wire was
repaired and a GIL stall in the capture tool was fixed). Two independent 40 s captures, hung, agreed
on 9 of 10 tapped joints:

    gain (achieved travel / commanded travel)   median 0.74 and 0.80
    lag  (cross-correlation peak)               about 100 ms

Both were taken with the robot HUNG, i.e. with the legs carrying no load at all -- the actuator's
best case.

The open question that number raises: does the SIMULATION reproduce it? The sim already models
transport delay honestly (`transport_scale` 0.659 = 17.1-27.7 ms, measured on the board), and the
command EMA is only about a 2 ms time constant. What it does NOT obviously model is the servo's
closed-loop BANDWIDTH -- how fast the position loop actually converges -- which is what `stiffness`
(20.0) and `damping` (0.05) set. Stage B's own note in `actuators_hifi.py` left exactly this open:

    the sim already applies the correct stall torque, so its failure to reproduce the robot's
    steady-state shortfall is NOT a wrong torque number. Either the sim never demands enough torque
    to notice (the gate hangs the robot ... the fastest measured traverse is 96 % of no-load speed,
    so the hung bench barely loads the servo), or something other than stall torque limits the real
    machine under load.

Stage B measured TOP SPEED on a single large sweep and found 96 % of no-load. This measures
something different: the ability to FOLLOW a continuously varying trajectory. A servo can have a
high top speed and still a low bandwidth, and only the second one matters for a swing phase that
lasts a few hundred milliseconds.

WHAT IT RECORDS
---------------
Per policy step, for one environment:

    self._target_joint_pos                             what the policy asked for, pre-delay
    robot.data.joint_pos[:, _ctrl_dof_idx]             what the joint did
    robot.data.joint_vel[:, _ctrl_dof_idx]

which are the exact sim analogues of the board's `target` and its potentiometer reading. The output
JSON has the SAME schema as the board's `GET /api/trackrec`, so

    python -u deploy/track3_track_capture.py --analyse-only <this file>

scores it with the identical code. Using one analysis for both sides is the point: a difference in
the numbers then cannot be a difference in how they were computed.

THE COMPARISON IS NOT PERFECTLY LIKE-FOR-LIKE, and the mismatch runs one way
---------------------------------------------------------------------------
The robot was HUNG and excited by the operator rocking the torso. Here the robot stands on the
ground and is excited by the task's own push impulses, so the legs are carrying body weight. A
loaded servo tracks WORSE than an unloaded one. So if the sim -- loaded -- still scores a higher
gain than the robot did unloaded, the gap is real and, if anything, understated.

`--reset-gap` drops the samples around each episode reset: a reset teleports the joints, which is a
step discontinuity the cross-correlation would read as a huge lag.

USAGE
-----
  python -u scripts/track2_track_sim.py \
      --checkpoint logs/rsl_rl/plen_teacher/2026-09-02_11-18-13/model_2499.pt \
      --task PLEN-Track3-Stand-NoPot-v0 --secs 40 --headless
"""

"""Launch Isaac Sim Simulator first."""

import argparse
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--task", type=str, default="PLEN-Track3-Stand-NoPot-v0")
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--secs", type=float, default=40.0)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--env-index", type=int, default=0, help="which env's trace to record")
parser.add_argument("--push-scale", type=float, default=-1.0,
                    help="pinned impulse scale; default = this checkpoint's trained ceiling")
parser.add_argument("--reset-gap", type=int, default=30,
                    help="policy steps to drop after each episode reset")
parser.add_argument("--out", type=str, default="")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import datetime as dt  # noqa: E402
import importlib  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import PLEN_ISSAC.tasks  # noqa: F401,E402
from PLEN_ISSAC.tasks.direct.plen_track2.agents.rsl_rl_ppo_cfg import PPORunnerCfg  # noqa: E402

_PIN_ITERS = 1.0e12

# The ten leg joints that carry a potentiometer tap on the robot. Everything else the board reports
# is an echo of its own command, so the real comparison is restricted to these. Names, not indices:
# the sim's control-joint order is not the board's policy order and never has been.
TAPPED = (
    "l_hip_l_thigh", "r_hip_r_thigh", "l_thigh_l_knee", "r_thigh_r_knee",
    "l_knee_l_shin", "r_knee_r_shin", "l_shin_l_ankle", "r_shin_r_ankle",
    "l_ankle_l_foot", "r_ankle_r_foot",
)
# The board's policy order, so the dumped file is directly comparable row-for-row.
BOARD_ORDER = (
    "lb_servo_l_hip", "rb_servo_r_hip", "l_hip_l_thigh", "r_hip_r_thigh",
    "l_thigh_l_knee", "r_thigh_r_knee", "l_knee_l_shin", "r_knee_r_shin",
    "l_shin_l_ankle", "r_shin_r_ankle", "l_ankle_l_foot", "r_ankle_r_foot",
)


def trained_ceiling(ckpt: Path, cfg) -> tuple[float, int | None]:
    m = re.search(r"model_(\d+)\.pt$", ckpt.name)
    if not m:
        return 1.0, None
    it = int(m.group(1))
    start = float(cfg.push_curriculum_start)
    frac = min(1.0, it / max(1.0, float(cfg.push_curriculum_iters)))
    return start + (1.0 - start) * frac, it


def main() -> int:
    ckpt = Path(args_cli.checkpoint).resolve()
    if not ckpt.is_file():
        print(f"[TRK] no such checkpoint: {ckpt}")
        return 1

    _mod, _cls = gym.spec(args_cli.task).kwargs["env_cfg_entry_point"].split(":")
    cfg = getattr(importlib.import_module(_mod), _cls)()
    ceiling, it = trained_ceiling(ckpt, cfg)
    scale = args_cli.push_scale if args_cli.push_scale >= 0.0 else ceiling
    if scale > ceiling + 1e-9:
        print(f"[TRK] REFUSED: push scale {scale:.4f} above trained ceiling {ceiling:.4f}")
        return 2

    td = tuple(cfg.hifi.transport_delay_range_ms)
    print(f"[TRK] task {args_cli.task}  cfg {type(cfg).__name__}")
    print(f"[TRK] checkpoint {ckpt.name} (iteration {it})")
    print(f"[TRK] transport delay {td[0]:.1f}-{td[1]:.1f} ms   push scale {scale:.4f}")
    print(f"[TRK] stiffness {cfg.hifi.stiffness}  damping {cfg.hifi.damping}  "
          f"velocity_limit {cfg.hifi.velocity_limit}  effort_limit {cfg.hifi.effort_limit}")

    cfg.scene.num_envs = args_cli.num_envs
    cfg.sim.device = args_cli.device
    cfg.seed = args_cli.seed
    cfg.push_curriculum_start = scale
    cfg.push_curriculum_iters = _PIN_ITERS

    agent_cfg = PPORunnerCfg()
    env = gym.make(args_cli.task, cfg=cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=getattr(agent_cfg, "clip_actions", None))
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=args_cli.device)
    runner.load(str(ckpt))
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    u = env.unwrapped
    names = [u.robot.data.joint_names[i] for i in u._ctrl_dof_idx]
    print(f"[TRK] control joints ({len(names)}): {names}")
    missing = [n for n in BOARD_ORDER if n not in names]
    if missing:
        print(f"[TRK] REFUSED: control set does not contain {missing}")
        return 3
    col = [names.index(n) for n in BOARD_ORDER]
    measured = [i for i, n in enumerate(BOARD_ORDER) if n in TAPPED]
    print(f"[TRK] recording env {args_cli.env_index}; tapped-equivalent indices {measured}")

    dt_s = float(u.step_dt)
    n_steps = int(args_cli.secs / dt_s)
    ei = args_cli.env_index
    rows: list[list[float]] = []
    drop_until = args_cli.reset_gap      # the first frames are a reset too
    resets = 0

    obs = env.get_observations()
    prev_count = int(u.episode_length_buf[ei].item())
    for k in range(n_steps):
        with torch.inference_mode():
            obs, _, _, _ = env.step(policy(obs))
        # An episode reset teleports the joints. That step discontinuity is not tracking, and the
        # cross-correlation would happily read it as a several-hundred-millisecond lag.
        cur = int(u.episode_length_buf[ei].item())
        if cur < prev_count:
            resets += 1
            drop_until = k + args_cli.reset_gap
        prev_count = cur
        if k < drop_until:
            continue
        tgt = u._target_joint_pos[ei].detach().float().cpu().tolist()
        pos = u.robot.data.joint_pos[ei, u._ctrl_dof_idx].detach().float().cpu().tolist()
        vel = u.robot.data.joint_vel[ei, u._ctrl_dof_idx].detach().float().cpu().tolist()
        rows.append([round(k * dt_s, 5)]
                    + [round(tgt[c], 5) for c in col]
                    + [round(pos[c], 5) for c in col]
                    + [round(vel[c], 5) for c in col])

    env.close()

    out = args_cli.out or (
        "logs/stages/2026-09-04_track3_cmd_tracking/tracksim_%s_%s.json"
        % (args_cli.task.replace("/", "_"), dt.datetime.now().strftime("%H%M%S")))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    doc = {
        "n": len(rows),
        "secs": round(n_steps * dt_s, 1),
        "hz": round(1.0 / dt_s, 1),
        "active": False,
        "n_leg": len(BOARD_ORDER),
        "measured": measured,
        "names": list(BOARD_ORDER),
        "cols": "t, cmd[0..11], pos[0..11], vel[0..11]",
        "rows": rows,
        "capture": {
            "tag": "SIM",
            "source": "scripts/track2_track_sim.py",
            "task": args_cli.task,
            "checkpoint": str(ckpt),
            "utc": dt.datetime.now().isoformat(timespec="seconds"),
            "push_scale": scale,
            "transport_delay_range_ms": list(td),
            "stiffness": float(cfg.hifi.stiffness),
            "damping": float(cfg.hifi.damping),
            "velocity_limit": float(cfg.hifi.velocity_limit),
            "effort_limit": float(cfg.hifi.effort_limit),
            "episode_resets": resets,
            "dropped_after_reset_steps": args_cli.reset_gap,
            "note": ("loaded (standing), unlike the robot capture which was hung and unloaded. "
                     "A loaded servo tracks worse, so a HIGHER sim gain understates the gap."),
        },
    }
    with open(out, "w") as f:
        json.dump(doc, f)
    print(f"[TRK] {len(rows)} rows kept of {n_steps} ({resets} episode resets) -> {out}")
    print("[TRK] score it with the SAME analysis as the robot:")
    print(f"[TRK]   python -u deploy/track3_track_capture.py --analyse-only {out}")
    return 0


if __name__ == "__main__":
    code = main()
    simulation_app.close()
    raise SystemExit(code)
