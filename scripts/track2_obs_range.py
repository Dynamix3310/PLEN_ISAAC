#!/usr/bin/env python3
"""Per-field distribution of what the POLICY SEES, in the board's own `/api/obsrec` format.

WHY
---
2026-09-04 ruled out the two leading explanations for the robot standing far worse than the sim:

* **actuator tracking** -- measured with one analysis on both sides, the sim's actuator is the more
  pessimistic one (gain 0.501 loaded, against the robot's 0.684 loaded) and the ~100 ms lag matches;
* **the missing flight phase** -- the premise was wrong. Over 1920 robot-seconds the sim's own Stand
  policy lifts a foot a median of **1.2 mm** for 55 ms, and clears 10 mm on only 6.9 % of lift-offs.
  It is not taking visible airborne steps either.

The gap itself is stark and unexplained: the sim survives a 20 s episode 99.3 % of the time **while
being pushed**, and the robot falls in about 6 s with nobody touching it.

The single most common way a sim2real transfer dies is that the real observation distribution sits
somewhere the policy never trained. That has never been checked on this robot. The board grew
`/api/obsrec` for exactly this comparison and it has not once been run against a sim-side reference.

This is that reference. Fields, names, order and summary statistics are deliberately identical to
`ObsRecorder` in the board's `main.py`, so the two JSON files can be diffed field by field with
`scripts/track2_obs_compare.py` rather than by eye.

THE SPECIFIC SUSPECT
--------------------
`torso_grav_*`. Upright on the real robot reads 8-10 degrees of tilt, not 0, because of how the
torso IMU is mounted; `plen_imu_mount.json` is supposed to rotate that out. **Whether what the
policy actually receives is centred on level has never been verified.** A standing policy fed a
permanent 10-degree lean is being asked to catch a fall that is not happening, forever.

WHAT IT RECORDS
---------------
The 45 fields the board records, from the same expressions `_get_observations` builds -- the NOISY,
biased, clipped, low-passed values the policy consumes, not the clean ground truth, because the
board's numbers are noisy too and comparing one against the other would manufacture a difference.

    joint_pos_0..11   the 12 leg joints in the BOARD's policy order, relative to the default pose
    joint_vel_0..11
    torso_grav_xyz
    torso_acc_xyz  torso_gyro_xyz  l_foot_acc_xyz  l_foot_gyro_xyz  r_foot_acc_xyz  r_foot_gyro_xyz

Track 3 (`drop_joint_obs`) does not feed the joint blocks to the network, but they are recorded
anyway: the board reports them too, and a joint channel that disagrees wildly is still evidence
about the hardware even when the policy ignores it.

USAGE
-----
  python -u scripts/track2_obs_range.py \
      --checkpoint logs/rsl_rl/plen_teacher/2026-09-02_11-18-13/model_2499.pt \
      --task PLEN-Track3-Stand-NoPot-v0 --secs 60 --headless

On the robot, the other half is:
  curl -X POST 'http://192.168.0.173:7091/api/obsrec?secs=60'   # then run the policy
  curl 'http://192.168.0.173:7091/api/obsrec' -o real_obsrec.json
"""

"""Launch Isaac Sim Simulator first."""

import argparse
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--task", type=str, default="PLEN-Track3-Stand-NoPot-v0")
parser.add_argument("--num_envs", type=int, default=32)
parser.add_argument("--secs", type=float, default=60.0)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--push-scale", type=float, default=-1.0)
parser.add_argument("--friction", type=float, nargs=2, default=None, metavar=("STATIC", "DYNAMIC"))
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

# The board's policy order. `ObsRecorder.FIELDS` numbers joint_pos_0..11 in exactly this order.
BOARD_ORDER = (
    "lb_servo_l_hip", "rb_servo_r_hip", "l_hip_l_thigh", "r_hip_r_thigh",
    "l_thigh_l_knee", "r_thigh_r_knee", "l_knee_l_shin", "r_knee_r_shin",
    "l_shin_l_ankle", "r_shin_r_ankle", "l_ankle_l_foot", "r_ankle_r_foot",
)
N_LEG = 12

FIELDS = ([f"joint_pos_{i}" for i in range(N_LEG)]
          + [f"joint_vel_{i}" for i in range(N_LEG)]
          + [f"torso_grav_{a}" for a in "xyz"]
          + [f"{s}_{k}_{a}" for s in ("torso", "l_foot", "r_foot")
             for k in ("acc", "gyro") for a in "xyz"])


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
        print(f"[OBS] no such checkpoint: {ckpt}")
        return 1

    _mod, _cls = gym.spec(args_cli.task).kwargs["env_cfg_entry_point"].split(":")
    cfg = getattr(importlib.import_module(_mod), _cls)()
    ceiling, it = trained_ceiling(ckpt, cfg)
    scale = args_cli.push_scale if args_cli.push_scale >= 0.0 else ceiling
    if scale > ceiling + 1e-9:
        print(f"[OBS] REFUSED: push scale {scale:.4f} above trained ceiling {ceiling:.4f}")
        return 2

    cfg.scene.num_envs = args_cli.num_envs
    cfg.sim.device = args_cli.device
    cfg.seed = args_cli.seed
    cfg.push_curriculum_start = scale
    cfg.push_curriculum_iters = _PIN_ITERS
    if args_cli.friction is not None:
        st, dy = float(args_cli.friction[0]), float(args_cli.friction[1])
        cfg.events.physics_material.params["static_friction_range"] = (st, st)
        cfg.events.physics_material.params["dynamic_friction_range"] = (dy, dy)
        print(f"[OBS] friction pinned static {st} dynamic {dy}")

    print(f"[OBS] task {args_cli.task}  checkpoint {ckpt.name} (it {it})  push scale {scale:.4f}")

    agent_cfg = PPORunnerCfg()
    env = gym.make(args_cli.task, cfg=cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=getattr(agent_cfg, "clip_actions", None))
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=args_cli.device)
    runner.load(str(ckpt))
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    u = env.unwrapped
    names = [u.robot.data.joint_names[i] for i in u._ctrl_dof_idx]
    missing = [n for n in BOARD_ORDER if n not in names]
    if missing:
        print(f"[OBS] REFUSED: control set lacks {missing}")
        return 3
    col = torch.tensor([names.index(n) for n in BOARD_ORDER], device=u.device)

    dt_s = float(u.step_dt)
    n_steps = int(args_cli.secs / dt_s)
    chunks: list[torch.Tensor] = []

    obs = env.get_observations()
    for _k in range(n_steps):
        with torch.inference_mode():
            obs, _, _, _ = env.step(policy(obs))
            # Rebuild the recorded quantities the same way _get_observations does. Reading them
            # back off the sensors here (rather than slicing the obs vector) keeps this working for
            # Track 3, whose obs vector has no joint block at all.
            jp = (u.robot.data.joint_pos[:, u._ctrl_dof_idx]
                  - u._default_ctrl_joint_pos)[:, col]
            jv = u.robot.data.joint_vel[:, u._ctrl_dof_idx][:, col]
            lp = u._imu_accel_lp
            if u.cfg.imu_accel_clip > 0.0:
                lp = torch.clamp(lp, min=-u.cfg.imu_accel_clip, max=u.cfg.imu_accel_clip)
            grav = u.imu_torso.data.projected_gravity_b
            row = torch.cat((
                jp, jv, grav,
                lp[:, 0, :], torch.clamp(u.imu_torso.data.ang_vel_b,
                                         -u.cfg.imu_gyro_clip_torso, u.cfg.imu_gyro_clip_torso),
                lp[:, 1, :], torch.clamp(u.imu_l_foot.data.ang_vel_b,
                                         -u.cfg.imu_gyro_clip_foot, u.cfg.imu_gyro_clip_foot),
                lp[:, 2, :], torch.clamp(u.imu_r_foot.data.ang_vel_b,
                                         -u.cfg.imu_gyro_clip_foot, u.cfg.imu_gyro_clip_foot),
            ), dim=-1)
            chunks.append(row.detach().float().cpu())

    env.close()

    data = torch.cat(chunks, dim=0)          # (n_steps * num_envs, 45)
    n = data.shape[0]
    assert data.shape[1] == len(FIELDS), (data.shape, len(FIELDS))

    qs = torch.tensor([0.0, 0.001, 0.01, 0.5, 0.99, 0.999, 1.0])
    out_fields = {}
    for j, nm in enumerate(FIELDS):
        col_j = data[:, j]
        v = torch.quantile(col_j.double(), qs.double()).tolist()
        out_fields[nm] = {"min": v[0], "p001": v[1], "p01": v[2], "p50": v[3],
                          "p99": v[4], "p999": v[5], "max": v[6]}

    out = args_cli.out or (
        "logs/stages/2026-09-04_track3_cmd_tracking/obsrange_sim_%s.json"
        % dt.datetime.now().strftime("%H%M%S"))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump({"n": n, "secs": round(n_steps * dt_s, 1), "hz": round(1.0 / dt_s, 1),
                   "source": "sim", "task": args_cli.task, "checkpoint": str(ckpt),
                   "num_envs": args_cli.num_envs, "push_scale": scale,
                   "friction": args_cli.friction,
                   "utc": dt.datetime.now().isoformat(timespec="seconds"),
                   "fields": out_fields}, f)

    print(f"\n[OBS] {n} samples ({args_cli.num_envs} envs x {n_steps} steps)")
    print("%-16s %9s %9s %9s %9s %9s" % ("field", "p001", "p01", "p50", "p99", "p999"))
    for nm in FIELDS:
        d = out_fields[nm]
        print("%-16s %9.3f %9.3f %9.3f %9.3f %9.3f"
              % (nm, d["p001"], d["p01"], d["p50"], d["p99"], d["p999"]))
    print(f"\n[OBS] -> {out}")
    return 0


if __name__ == "__main__":
    code = main()
    simulation_app.close()
    raise SystemExit(code)
