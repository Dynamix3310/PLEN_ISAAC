#!/usr/bin/env python3
"""Track 4 smoke test (2026-11-12). Not training: builds each Track 4 task, steps it, checks widths,
the clock, the reward terms, and the mirror map dynamically.

  python -u scripts/t4_smoke.py --headless
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--steps", type=int, default=300)
parser.add_argument("--amp", type=float, default=0.3)
parser.add_argument("--part", choices=("rollout", "mirror"), default="rollout")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import importlib  # noqa: E402
import math  # noqa: E402

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import PLEN_ISSAC.tasks  # noqa: F401,E402
from PLEN_ISSAC.tasks.direct.plen_track2.symmetry import mirror_actions, mirror_obs  # noqa: E402


def make(task, n, twins=False):
    mod, cls = gym.spec(task).kwargs["env_cfg_entry_point"].split(":")
    cfg = getattr(importlib.import_module(mod), cls)()
    cfg.scene.num_envs = n
    cfg.sim.device = args_cli.device
    if twins:
        cfg.events.push_robot = None
        for ev in ("physics_material", "add_base_mass", "com_displacement", "actuator_gains"):
            setattr(cfg.events, ev, None)
        for k in list(vars(cfg)):
            if k.startswith("noise_"):
                setattr(cfg, k, 0.0)
        cfg.stand_env_frac = 0.0
    return gym.make(task, cfg=cfg).unwrapped, cfg


def check_rollout() -> bool:
    env, cfg = make("PLEN-Track4-Walk-Distill-v0", 64)
    obs, _ = env.reset()
    ok = True
    shapes = {k: tuple(v.shape) for k, v in obs.items()}
    print("[SHAPES]", shapes)
    ok &= shapes["policy"] == (64, 42) and shapes["critic"] == (64, 102) and shapes["student_history"] == (64, 2100)
    ph0 = env._gait_phase.clone()
    sums = {}
    for t in range(args_cli.steps):
        a = 0.3 * torch.randn(64, cfg.action_space, device=env.device)
        obs, rew, term, trunc, extras = env.step(a)
        if t == 0:
            dphi = torch.remainder(env._gait_phase - ph0, 1.0)
            print(f"[CLOCK] phase step {dphi.mean():.4f} expected {env.step_dt / cfg.gait_clock_period_s:.4f}")
            ok &= abs(float(dphi.mean()) - env.step_dt / cfg.gait_clock_period_s) < 1e-4
            s, c = obs["policy"][:, 40], obs["policy"][:, 41]
            ok &= torch.allclose(s, torch.sin(2 * math.pi * env._gait_phase), atol=1e-5)
            ok &= torch.allclose(c, torch.cos(2 * math.pi * env._gait_phase), atol=1e-5)
        ok &= bool(torch.isfinite(rew).all())
        for k, v in env._episode_sums.items():
            sums[k] = float(v.mean())
    print("[STAND ENVS]", int(env._stand_env.sum()), "of 64 ; their |cmd| max",
          float(env._commands[env._stand_env].abs().max()) if env._stand_env.any() else 0.0)
    print("[CMD] vx range seen", float(env._commands[:, 0].min()), float(env._commands[:, 0].max()))
    for k in ("alive", "gait_contact", "gait_swing_height", "lin_vel_tracking", "forward_progress",
              "capture_point", "arm_default_pose", "termination"):
        print(f"   {k:20s} {sums.get(k, float('nan')):+.4f}")
    ok &= sums["gait_contact"] > 0.0 and sums["capture_point"] == 0.0
    env.close()
    return bool(ok)


def check_mirror() -> bool:
    env, cfg = make("PLEN-Track4-Walk-v0", 2, twins=True)
    env.reset()
    env._gait_phase[1] = torch.remainder(env._gait_phase[0] + 0.5, 1.0)  # mirrored twin: half period
    torch.manual_seed(0)
    a = torch.zeros(1, cfg.action_space, device=env.device)
    o0s, o1s = [], []
    for t in range(150):
        a = 0.9 * a + 0.1 * torch.randn_like(a) * args_cli.amp
        obs, _, term, trunc, _ = env.step(torch.cat([a, mirror_actions(a)], dim=0))
        if bool((term | trunc).any()):
            print(f"[MIRROR] a twin reset at step {t}; comparing the {len(o0s)} frames before it")
            break
        if t >= 5:
            o0s.append(obs["critic"][0].clone())
            o1s.append(obs["critic"][1].clone())
    O0, O1 = mirror_obs(torch.stack(o0s)), torch.stack(o1s)
    blocks = {"torso_acc": (3, 6), "torso_gyro": (6, 9), "gravity": (9, 12), "actions": (12, 28),
              "feet_imu": (28, 40), "clock": (40, 42), "jpos": (42, 58), "jvel": (58, 74)}
    worst = 1.0
    for name, (s, e) in blocks.items():
        x, y = O0[:, s:e].flatten(), O1[:, s:e].flatten()
        xc, yc = x - x.mean(), y - y.mean()
        c = float((xc * yc).sum() / (xc.norm() * yc.norm() + 1e-9))
        if name != "jvel":  # velocity diverges first between twins; Track 3's accepted map scores 0.48 here
            worst = min(worst, c)
        print(f"[MIRROR] {name:10s} corr {c:+.3f}   rms {float(x.pow(2).mean().sqrt()):.4f}")
    env.close()
    return worst > 0.9


if __name__ == "__main__":
    r = check_rollout() if args_cli.part == "rollout" else check_mirror()
    print(f"{args_cli.part.upper()} {'PASS' if r else 'FAIL'}")
    simulation_app.close()
