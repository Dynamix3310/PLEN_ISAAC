#!/usr/bin/env python3
"""Track 4 smooth smoke (2026-11-16): action clip, zero clock for stand envs, widths, finite reward."""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
app = AppLauncher(args_cli).app

import importlib  # noqa: E402

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import PLEN_ISSAC.tasks  # noqa: F401,E402

task = "PLEN-Track4-Walk-Smooth-Distill-v0"
mod, cls = gym.spec(task).kwargs["env_cfg_entry_point"].split(":")
cfg = getattr(importlib.import_module(mod), cls)()
cfg.scene.num_envs = 64
cfg.sim.device = args_cli.device
env = gym.make(task, cfg=cfg).unwrapped
obs, _ = env.reset()
ok = True
print("[SHAPES]", {k: tuple(v.shape) for k, v in obs.items()})
ok &= tuple(obs["policy"].shape) == (64, 42) and tuple(obs["critic"].shape) == (64, 102)
for t in range(200):
    a = 10.0 * torch.randn(64, cfg.action_space, device=env.device)
    obs, rew, term, trunc, _ = env.step(a)
    ok &= bool(env._actions.abs().max() <= cfg.action_clip + 1e-6)
    st = env._stand_env
    clk = obs["policy"][:, 40:42]
    ok &= bool((clk[st] == 0).all()) and bool((clk[~st].norm(dim=-1) > 0.99).all())
    ok &= bool((obs["critic"][:, 40:42] == clk).all())
    ok &= bool(torch.isfinite(rew).all())
print("[STAND]", int(env._stand_env.sum()), "of 64, max|a|", float(env._actions.abs().max()))
print("[ACTION_RATE]", float(env._episode_sums["action_rate"].mean()), "[ALIVE]", float(env._episode_sums["alive"].mean()))
print("[SMOOTH SMOKE]", "PASS" if ok else "FAIL")
env.close()
app.close()
