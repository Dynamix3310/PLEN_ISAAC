#!/usr/bin/env python3
"""Track 4 (2026-11-17): the no-push probe found ~1/3 of first episodes dying at ~0.5 s. Which
spawn conditions kill? Records every env's reset draw (gait phase, stand/walk, command, torso COM
offset, total mass, torque derate, transport delay) and whether its first episode fell within
`--window` seconds, then prints the fall rate by bin of each variable.

  python -u scripts/t4_spawn_diag.py --headless --device cuda --task PLEN-Track4-Walk-Smooth-v0 --checkpoint <ckpt>
"""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--task", default="PLEN-Track4-Walk-StudentFT-v0")
parser.add_argument("--num_envs", type=int, default=2048)
parser.add_argument("--steps", type=int, default=400)
parser.add_argument("--window", type=float, default=2.0)
parser.add_argument("--slew", type=float, default=0.0)
parser.add_argument("--phase0", type=float, default=-1.0, help=">=0: force every env's start phase (robot boots at 0)")
parser.add_argument("--seed", type=int, default=11)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
app = AppLauncher(args_cli).app

import importlib  # noqa: E402

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import PLEN_ISSAC.tasks  # noqa: F401,E402

torch.backends.cudnn.allow_tf32 = False


def binned(name, x, fell, edges=None, q=5, fmt="{:+.3f}"):
    x = x.float()
    if edges is None:
        qs = torch.linspace(0, 1, q + 1, device=x.device)
        edges = torch.quantile(x, qs)
    cells = []
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        m = (x >= lo) & ((x < hi) if i < len(edges) - 2 else (x <= hi))
        if int(m.sum()) == 0:
            continue
        cells.append(f"[{fmt.format(float(lo))},{fmt.format(float(hi))}] {100 * float(fell[m].float().mean()):4.0f}% (n={int(m.sum())})")
    print(f"[SPAWN] {name:18s} " + "  ".join(cells), flush=True)


def main():
    torch.manual_seed(args_cli.seed)
    mod, cls = gym.spec(args_cli.task).kwargs["env_cfg_entry_point"].split(":")
    cfg = getattr(importlib.import_module(mod), cls)()
    N = args_cli.num_envs
    cfg.scene.num_envs = N
    cfg.sim.device = args_cli.device
    cfg.seed = args_cli.seed
    cfg.push_curriculum_start = 0.0
    cfg.push_curriculum_iters = 10**9
    if args_cli.slew > 0.0:
        cfg.target_slew_rad = float(args_cli.slew)
    agent_cfg = load_cfg_from_registry(args_cli.task, "rsl_rl_cfg_entry_point")
    env = RslRlVecEnvWrapper(gym.make(args_cli.task, cfg=cfg), clip_actions=getattr(agent_cfg, "clip_actions", None))
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=args_cli.device)
    runner.load(args_cli.checkpoint)
    policy = runner.get_inference_policy(device=env.unwrapped.device)
    u = env.unwrapped
    dev = u.device

    with torch.inference_mode():
        env.reset()
        if args_cli.phase0 >= 0.0:
            u._gait_phase[:] = float(args_cli.phase0)
        obs = env.get_observations()

    phase0 = u._gait_phase.clone()
    stand = u._stand_env.clone()
    cmd = u._commands.clone()
    delay = u._delay_steps.clone().float()
    view = u.robot.root_physx_view
    coms = view.get_coms().to(dev)                      # (N, bodies, 7)
    masses = view.get_masses().to(dev)                  # (N, bodies)
    body_names = u.robot.data.body_names
    # The event displaces `torso` + `battery` together (43.1 % of the mass, both frames world-aligned),
    # so the whole-body shift is the mass-weighted sum of the two bodies' own COM offsets.
    ti = body_names.index("torso")
    bi = body_names.index("battery")
    mass = masses.sum(dim=1)
    wb_x = torch.zeros(N, device=dev)
    wb_y = torch.zeros(N, device=dev)
    for b in (ti, bi):
        wb_x += masses[:, b] * (coms[:, b, 0] - coms[:, b, 0].median())
        wb_y += masses[:, b] * (coms[:, b, 1] - coms[:, b, 1].median())
    wb_x = wb_x / mass
    com_y = wb_y / mass
    derate = torch.ones(N, device=dev)
    k = 0
    acc = torch.zeros(N, device=dev)
    for _, act in u.robot.actuators.items():
        nom = getattr(act, "_t2_nominal_effort_limit", None)
        if nom is None:
            continue
        r = (act.effort_limit / nom).to(dev)
        acc += r.mean(dim=1)
        k += 1
    if k:
        derate = acc / k

    fell = torch.zeros(N, dtype=torch.bool, device=dev)
    done = torch.zeros(N, dtype=torch.bool, device=dev)
    t_fall = torch.full((N,), float("nan"), device=dev)
    gy_at = torch.zeros(N, device=dev)
    gx_at = torch.zeros(N, device=dev)
    for t in range(args_cli.steps):
        with torch.inference_mode():
            g_before = u.robot.data.projected_gravity_b.clone()
            a = policy(obs)
            obs, _, dones, extras = env.step(a)
            term = u.reset_terminated.clone()
            new = term & ~done
            fell |= new
            t_fall = torch.where(new, torch.full_like(t_fall, (t + 1) * u.step_dt), t_fall)
            gx_at = torch.where(new, g_before[:, 0], gx_at)
            gy_at = torch.where(new, g_before[:, 1], gy_at)
            done |= term | u.reset_time_outs
    early = fell & (t_fall <= args_cli.window)
    print(f"[SPAWN] task {args_cli.task} envs {N}  fell within {args_cli.window:.1f}s: {100 * float(early.float().mean()):.1f}%   "
          f"fell within {args_cli.steps * u.step_dt:.0f}s: {100 * float(fell.float().mean()):.1f}%   "
          f"median t_fall {float(t_fall[fell].median()) if fell.any() else float('nan'):.2f}s   "
          f"total mass {float(mass.mean()):.3f} kg  torso+battery mass frac {float(((masses[:, ti] + masses[:, bi]) / mass).mean()):.3f}", flush=True)
    if early.any():
        gx, gy = gx_at[early], gy_at[early]
        fwd = float((gx.abs() > gy.abs()).float().mean())
        print(f"[SPAWN] early-fall direction: fore/aft-dominant {100 * fwd:.0f}%  "
              f"(forward {100 * float(((gx.abs() > gy.abs()) & (gx > 0)).float().mean()):.0f}%, "
              f"backward {100 * float(((gx.abs() > gy.abs()) & (gx < 0)).float().mean()):.0f}%)  "
              f"lateral-dominant {100 * (1 - fwd):.0f}%", flush=True)
    binned("gait phase", phase0, early, edges=torch.linspace(0, 1, 11, device=dev), fmt="{:.1f}")
    binned("stand(1)/walk(0)", stand.float(), early, edges=torch.tensor([0.0, 0.5, 1.0], device=dev), fmt="{:.1f}")
    binned("cmd vx", cmd[:, 0], early)
    binned("whole-body COM x mm", wb_x * 1000.0, early, edges=torch.tensor([-40.0, -21, -18, -15, -12, -9, -6, -3, 0, 3, 6, 9, 12, 15, 18, 21, 40], device=dev), fmt="{:+.0f}")
    binned("whole-body COM y mm", com_y * 1000.0, early, q=4, fmt="{:+.1f}")
    binned("total mass kg", mass, early, q=4)
    binned("torque derate", derate, early, q=4, fmt="{:.2f}")
    binned("delay ms", delay, early, q=4, fmt="{:.0f}")
    print("[SPAWN] DONE", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    app.close()
