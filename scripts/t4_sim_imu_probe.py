#!/usr/bin/env python3
"""Sim twin of scripts/t4_imu_rec.py: does the SIM robot's IMU shake the way the real one does?

2026-11-23 floor runs (vx 0.015, hands off): both model_6800 and LCP model_15250 hit the foot
gyros' +-1000 deg/s rail within a second of the walking command and fell in ~3-4.5 s (6800
backwards). Standing (vx 0) was calm for 22 s. This probe measures the SAME quantities in sim:

  * every env starts from a fresh reset, command 0 for the first --cmd-delay s (the board's
    start ramp + the operator's 1.5 s before /api/cmd), then the walking command
  * clean IMU angular velocity (no obs noise) for torso / l_foot / r_foot, clipped to the real
    sensor ranges (torso +-250 deg/s = 4.363 rad/s, feet +-1000 deg/s = 17.453 rad/s)
  * per sample after the command: max-abs foot gyro > 5 rad/s, at rail; torso gyro > 2 rad/s
  * falls (terminations, not time-outs): time from reset to first fall, falls per env-minute

  python -u scripts/t4_sim_imu_probe.py --headless --task PLEN-Track4-Walk-Slow32Weak-v0 \
      --checkpoint <model.pt> --vx 0.015 --secs 30 --num_envs 64 --tag lcp15250
"""

import argparse
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--task", type=str, default="PLEN-Track4-Walk-Slow32Weak-v0")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--secs", type=float, default=30.0)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--vx", type=float, default=0.015)
parser.add_argument("--cmd-delay", type=float, default=1.5)
parser.add_argument("--tag", type=str, default="run")
parser.add_argument("--set", action="append", default=[], help="cfg override name=value (float), repeatable")
parser.add_argument("--inject", default="none", choices=["none", "still", "replay", "noise"],
                    help="replace the POLICY's foot-IMU obs after the walking command: still = flat+still feet, "
                         "replay = real robot foot IMU (logs/t4/realA/foot_imu_replay_pool.json) x --inject-scale, "
                         "noise = white uniform +-(15 m/s^2, 15 rad/s) x --inject-scale (training's max level)")
parser.add_argument("--inject-scale", type=float, default=1.0)
parser.add_argument("--inject-feet", default="lr", help="which feet to inject: l, r or lr")
parser.add_argument("--hifi", action="append", default=[], help="cfg.hifi override name=value (float), repeatable")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import importlib  # noqa: E402
import json  # noqa: E402

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils import load_cfg_from_registry  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import PLEN_ISSAC.tasks  # noqa: F401,E402

TORSO_RAIL, FOOT_RAIL = 4.363, 17.453


def main() -> int:
    _mod, _cls = gym.spec(args_cli.task).kwargs["env_cfg_entry_point"].split(":")
    cfg = getattr(importlib.import_module(_mod), _cls)()
    cfg.scene.num_envs = args_cli.num_envs
    cfg.sim.device = args_cli.device
    cfg.seed = args_cli.seed
    cfg.push_curriculum_start = 0.0
    cfg.push_curriculum_iters = 1.0e12
    for kv in args_cli.set:
        k, v = kv.split("=")
        setattr(cfg, k, type(getattr(cfg, k))(float(v)) if not isinstance(getattr(cfg, k), tuple) else eval(v))
        print(f"[PROBE] cfg.{k} = {getattr(cfg, k)}")
    if args_cli.hifi:
        import dataclasses
        kw = {}
        for kv in args_cli.hifi:
            k, v = kv.split("=")
            cur = getattr(cfg.hifi, k)
            kw[k] = eval(v) if isinstance(cur, tuple) else type(cur)(float(v))
        cfg.hifi = dataclasses.replace(cfg.hifi, **kw)
        if "saturation_effort" in kw:
            cfg.stall_torque_nm = kw["saturation_effort"]
        print(f"[PROBE] hifi overrides {kw}")
    agent_cfg = load_cfg_from_registry(args_cli.task, "rsl_rl_cfg_entry_point")
    env = gym.make(args_cli.task, cfg=cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=getattr(agent_cfg, "clip_actions", None))
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=args_cli.device)
    runner.load(str(Path(args_cli.checkpoint).resolve()))
    policy = runner.get_inference_policy(device=env.unwrapped.device)
    u = env.unwrapped
    dev = u.device
    total_mass = float(u.robot.root_physx_view.get_masses()[0].sum())
    print(f"[PROBE] robot mass {total_mass:.3f} kg, stall {getattr(cfg, 'stall_torque_nm', None)}, pband {cfg.hifi.phys_pband_rad}")
    dt_s = float(u.step_dt)
    N = u.num_envs
    walk = torch.tensor([args_cli.vx, 0.0, 0.0], device=dev)

    FOOT = slice(28, 40)   # l_acc, l_gyro, r_acc, r_gyro in the 42-wide actor obs (deploy_contract order)
    pool = None
    if args_cli.inject == "replay":
        pool = torch.tensor(json.load(open("logs/t4/realA/foot_imu_replay_pool.json")), device=dev)
        print(f"[PROBE] replay pool {pool.shape[0]} samples")
    ptr = torch.randint(0, 10**6, (N,), device=dev)
    rail = torch.tensor([19.613] * 3 + [17.453] * 3, device=dev).repeat(2)
    still = torch.tensor([0, 0, 9.81, 0, 0, 0] * 2, dtype=torch.float32, device=dev)
    keep = torch.ones(12, dtype=torch.bool, device=dev)
    if "l" in args_cli.inject_feet:
        keep[:6] = False
    if "r" in args_cli.inject_feet:
        keep[6:] = False

    def inject(o, on):
        if args_cli.inject == "none":
            return o
        x = o["policy"]
        assert x.shape[1] == 42, x.shape
        if args_cli.inject == "still":
            new = still.expand(N, 12) + 0.05 * torch.randn(N, 12, device=dev)
        elif args_cli.inject == "replay":
            new = pool[ptr % pool.shape[0]] * args_cli.inject_scale
        else:
            amp = torch.tensor([15.0] * 6, device=dev).repeat(2) * args_cli.inject_scale
            new = still.expand(N, 12) + (torch.rand(N, 12, device=dev) * 2 - 1) * amp
        new = torch.maximum(torch.minimum(new, rail), -rail)
        cur = x[:, FOOT]
        new = torch.where(keep.unsqueeze(0), cur, new)
        x[:, FOOT] = torch.where(on.unsqueeze(1), new, cur)
        return o

    # force a fresh start for every env
    u.episode_length_buf[:] = u.max_episode_length
    obs = env.get_observations()
    t_since = torch.zeros(N, device=dev)
    first_fall = torch.full((N,), float("nan"), device=dev)
    n_term, n_steps = 0, int(args_cli.secs / dt_s)
    cnt = {"n": 0, "lf5": 0, "lfsat": 0, "rf5": 0, "rfsat": 0, "to2": 0, "tosat": 0}
    env_time_after_cmd = 0.0
    started = False
    for k in range(n_steps):
        on = t_since >= args_cli.cmd_delay
        u._commands[:] = torch.where(on.unsqueeze(1), walk.expand(N, 3), torch.zeros(N, 3, device=dev))
        u._stand_env[:] = ~on if args_cli.vx != 0.0 else True
        with torch.inference_mode():
            obs = inject(obs, on)
            obs, _, dones, _ = env.step(policy(obs))
        ptr += 1
        if not started:            # the first step resets every env (forced above)
            started = True
            t_since.zero_()
            continue
        term = u.reset_terminated.clone()
        t_since += dt_s
        win = on & (t_since >= args_cli.cmd_delay + 0.5) & ~dones.bool()
        if win.any():
            gt = u.imu_torso.data.ang_vel_b[win].abs().clamp(max=TORSO_RAIL).amax(1)
            gl = u.imu_l_foot.data.ang_vel_b[win].abs().clamp(max=FOOT_RAIL).amax(1)
            gr = u.imu_r_foot.data.ang_vel_b[win].abs().clamp(max=FOOT_RAIL).amax(1)
            cnt["n"] += int(win.sum())
            cnt["lf5"] += int((gl > 5).sum()); cnt["lfsat"] += int((gl >= FOOT_RAIL - 1e-3).sum())
            cnt["rf5"] += int((gr > 5).sum()); cnt["rfsat"] += int((gr >= FOOT_RAIL - 1e-3).sum())
            cnt["to2"] += int((gt > 2).sum()); cnt["tosat"] += int((gt >= TORSO_RAIL - 1e-3).sum())
        env_time_after_cmd += float(on.sum()) * dt_s
        if term.any():
            n_term += int(term.sum())
            ff = term & torch.isnan(first_fall)
            first_fall[ff] = t_since[ff] - args_cli.cmd_delay
        t_since[dones.bool()] = 0.0
    env.close()
    n = max(1, cnt["n"])
    ff = first_fall[~torch.isnan(first_fall)]
    res = {
        "tag": args_cli.tag, "task": args_cli.task, "checkpoint": args_cli.checkpoint, "vx": args_cli.vx,
        "overrides": args_cli.set + args_cli.hifi, "inject": args_cli.inject, "inject_scale": args_cli.inject_scale, "inject_feet": args_cli.inject_feet, "mass_kg": total_mass, "samples": cnt["n"],
        "lfoot_gt5": cnt["lf5"] / n, "lfoot_rail": cnt["lfsat"] / n,
        "rfoot_gt5": cnt["rf5"] / n, "rfoot_rail": cnt["rfsat"] / n,
        "torso_gt2": cnt["to2"] / n, "torso_rail": cnt["tosat"] / n,
        "falls_per_env_min": n_term / max(1e-9, env_time_after_cmd / 60.0),
        "envs_fell": int(ff.numel()), "envs": N,
        "first_fall_s_p50": float(ff.median()) if ff.numel() else None,
        "first_fall_within_5s": float((ff < 5).float().sum() / N),
    }
    out = Path(f"logs/t4/realA/simprobe_{args_cli.tag}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print("[PROBE] " + json.dumps(res))
    return 0


if __name__ == "__main__":
    code = main()
    simulation_app.close()
    raise SystemExit(code)
