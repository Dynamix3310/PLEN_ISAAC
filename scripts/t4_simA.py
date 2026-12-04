#!/usr/bin/env python3
"""Sim reference for Track 4 "plan A": the same numbers deploy/t4_realA_capture.py records on the robot.

Runs a Track 4 policy in simulation under a FIXED walking command (the one the robot used), no
pushes, and writes ONE json with the robot capture's schema:

  trackrec   commanded target vs achieved joint angle, 12 leg joints in the BOARD's policy order,
             one env, policy rate (same columns as GET /api/trackrec)
  obsrec     per-field quantiles over ALL envs for torso gravity / gyro (same keys as
             GET /api/obsrec), from the IMU's projected gravity WITHOUT noise
  extra      per-joint applied-torque saturation fraction over all envs (only sim can see torque)

so scripts/t4_compareA.py scores both sides with identical code.

USAGE
-----
  python -u scripts/t4_simA.py --headless --task PLEN-Track4-Walk-Slow32-v0 \
      --checkpoint logs/rsl_rl/plen_t4_teacher/<run>/model_XXXX.pt --vx 0.01 --secs 60
"""

import argparse
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--task", type=str, default="PLEN-Track4-Walk-Slow32-v0")
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--secs", type=float, default=60.0)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--vx", type=float, default=0.01)
parser.add_argument("--vy", type=float, default=0.0)
parser.add_argument("--wz", type=float, default=0.0)
parser.add_argument("--env-index", type=int, default=0)
parser.add_argument("--reset-gap", type=int, default=30)
parser.add_argument("--out", type=str, default="")
parser.add_argument("--pband", type=float, default=-1.0, help="override physical-servo proportional band (rad)")
parser.add_argument("--stall", type=float, default=-1.0, help="override stall torque (Nm); <0 = task default")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import datetime as dt  # noqa: E402
import importlib  # noqa: E402
import json  # noqa: E402

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils import load_cfg_from_registry  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import PLEN_ISSAC.tasks  # noqa: F401,E402

BOARD_ORDER = (
    "lb_servo_l_hip", "rb_servo_r_hip", "l_hip_l_thigh", "r_hip_r_thigh",
    "l_thigh_l_knee", "r_thigh_r_knee", "l_knee_l_shin", "r_knee_r_shin",
    "l_shin_l_ankle", "r_shin_r_ankle", "l_ankle_l_foot", "r_ankle_r_foot",
)
TAPPED = set(BOARD_ORDER[2:])


def quant(x: torch.Tensor) -> dict:
    x = x.flatten().float().cpu().sort().values
    n = x.numel()
    q = lambda f: float(x[min(n - 1, max(0, int(f * (n - 1))))])  # noqa: E731
    return {"min": float(x[0]), "p001": q(0.001), "p01": q(0.01), "p50": q(0.5),
            "p99": q(0.99), "p999": q(0.999), "max": float(x[-1])}


def main() -> int:
    ckpt = Path(args_cli.checkpoint).resolve()
    _mod, _cls = gym.spec(args_cli.task).kwargs["env_cfg_entry_point"].split(":")
    cfg = getattr(importlib.import_module(_mod), _cls)()
    cfg.scene.num_envs = args_cli.num_envs
    cfg.sim.device = args_cli.device
    cfg.seed = args_cli.seed
    cfg.push_curriculum_start = 0.0          # the robot is not being shoved
    cfg.push_curriculum_iters = 1.0e12
    if args_cli.stall > 0:
        import dataclasses
        cfg.stall_torque_nm = args_cli.stall
        cfg.hifi = dataclasses.replace(cfg.hifi, saturation_effort=args_cli.stall)
    if args_cli.pband > 0:
        import dataclasses
        cfg.hifi = dataclasses.replace(cfg.hifi, phys_pband_rad=args_cli.pband)
    print(f"[SIMA] servo_model {cfg.hifi.servo_model} stall {cfg.hifi.saturation_effort} pband {cfg.hifi.phys_pband_rad}")
    agent_cfg = load_cfg_from_registry(args_cli.task, "rsl_rl_cfg_entry_point")

    env = gym.make(args_cli.task, cfg=cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=getattr(agent_cfg, "clip_actions", None))
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=args_cli.device)
    runner.load(str(ckpt))
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    u = env.unwrapped
    names = [u.robot.data.joint_names[i] for i in u._ctrl_dof_idx]
    col = [names.index(n) for n in BOARD_ORDER]
    measured = [i for i, n in enumerate(BOARD_ORDER) if n in TAPPED]
    cmd = torch.tensor([args_cli.vx, args_cli.vy, args_cli.wz], device=u.device)
    stand = bool(torch.all(cmd.abs() < 1e-9))
    eff = None
    try:
        eff = float(cfg.stall_torque_nm)
    except AttributeError:
        pass
    print(f"[SIMA] {args_cli.task} {ckpt.name} cmd {cmd.tolist()} stand={stand} stall {eff}")

    def pin():
        u._commands[:] = cmd
        u._stand_env[:] = stand

    dt_s = float(u.step_dt)
    n_steps = int(args_cli.secs / dt_s)
    ei = args_cli.env_index
    rows, grav, gyro, tau = [], [], [], []
    drop_until, resets = args_cli.reset_gap, 0
    pin()
    obs = env.get_observations()
    prev = int(u.episode_length_buf[ei])
    alive = torch.ones(u.num_envs, dtype=torch.bool, device=u.device)
    for k in range(n_steps):
        pin()
        with torch.inference_mode():
            obs, _, dones, _ = env.step(policy(obs))
        cur = int(u.episode_length_buf[ei])
        if cur < prev:
            resets += 1
            drop_until = k + args_cli.reset_gap
        prev = cur
        if k >= args_cli.reset_gap:
            ok = u.episode_length_buf > args_cli.reset_gap
            grav.append(u.imu_torso.data.projected_gravity_b[ok].clone())
            gyro.append(u.imu_torso.data.ang_vel_b[ok].clone())
            tau.append(u.robot.data.applied_torque[ok][:, u._ctrl_dof_idx][:, col].abs().clone())
        if k < drop_until:
            continue
        tgt = u._target_joint_pos[ei].float().cpu().tolist()
        pos = u.robot.data.joint_pos[ei, u._ctrl_dof_idx].float().cpu().tolist()
        vel = u.robot.data.joint_vel[ei, u._ctrl_dof_idx].float().cpu().tolist()
        rows.append([round(k * dt_s, 5)] + [round(tgt[c], 5) for c in col]
                    + [round(pos[c], 5) for c in col] + [round(vel[c], 5) for c in col])
    n_falls = resets
    env.close()

    G = torch.cat(grav)
    W = torch.cat(gyro)
    T = torch.cat(tau)
    fields = {f"torso_grav_{a}": quant(G[:, i]) for i, a in enumerate("xyz")}
    fields.update({f"torso_gyro_{a}": quant(W[:, i]) for i, a in enumerate("xyz")})
    lim = eff if eff else float(T.max())
    sat = {n: round(float((T[:, j] > 0.95 * lim).float().mean()), 4) for j, n in enumerate(BOARD_ORDER)}
    p99 = {n: round(float(T[:, j].quantile(0.99)), 4) for j, n in enumerate(BOARD_ORDER)}

    out = args_cli.out or (f"logs/t4/realA/sim_{ckpt.parent.name[-20:]}_{ckpt.stem}_"
                           f"{dt.datetime.now():%m%d_%H%M%S}.json")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    doc = {
        "trackrec": {"n": len(rows), "hz": round(1 / dt_s, 1), "n_leg": 12, "measured": measured,
                     "names": list(BOARD_ORDER), "cols": "t, cmd[0..11], pos[0..11], vel[0..11]",
                     "rows": rows},
        "obsrec": {"n": int(G.shape[0]), "fields": fields},
        "extra": {"torque_sat_frac_95pct_of_stall": sat, "torque_abs_p99_nm": p99,
                  "stall_torque_nm": eff},
        "capture": {"tag": "SIM", "source": "scripts/t4_simA.py", "task": args_cli.task,
                    "checkpoint": str(ckpt), "cmd": cmd.tolist(), "push_scale": 0.0,
                    "env_index": ei, "env0_resets": n_falls,
                    "local_time": dt.datetime.now().isoformat(timespec="seconds")},
    }
    with open(out, "w") as f:
        json.dump(doc, f)
    print(f"[SIMA] {len(rows)} track rows, {G.shape[0]} gravity samples, env0 resets {n_falls} -> {out}")
    return 0


if __name__ == "__main__":
    code = main()
    simulation_app.close()
    raise SystemExit(code)
