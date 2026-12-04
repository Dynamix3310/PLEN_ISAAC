#!/usr/bin/env python3
"""Pre-flight checks for the 24-frame history warm start (2026-11-27). Needs the GPU (one small env).

  python -u scripts/t4_hist_check.py --headless --src nar/model_7849.pt --ckpt surgered.pt [--task ...]

1. layout   the env's actor obs == a numpy replica of the deploy runner's window
            (window[:-1] = window[1:]; window[-1] = obs; zero on reset), for every env and step;
            and its newest 42 columns == obs["proprio_now"].
2. surgery  the surgered policy's mean action == the SOURCE single-frame actor run on proprio_now,
            max |diff| < 1e-5 over every step (function preservation, normaliser included).
3. mirror   mirroring the stacked obs == stacking the mirrored frames; mirror twice == identity
            (actor and critic widths).
Prints PASS/FAIL per check; exit code 1 on any failure.
"""
import argparse
import sys
from pathlib import Path
from isaaclab.app import AppLauncher
p = argparse.ArgumentParser()
p.add_argument("--src", required=True); p.add_argument("--ckpt", required=True)
p.add_argument("--task", default="PLEN-Track4-Walk-Slow32Weak-LCP-Hist-NoArm-v0")
p.add_argument("--num_envs", type=int, default=16); p.add_argument("--steps", type=int, default=300)
AppLauncher.add_app_launcher_args(p); a = p.parse_args()
app = AppLauncher(a).app
import importlib  # noqa: E402
import gymnasium as gym, numpy as np, torch  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils import load_cfg_from_registry  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402
import PLEN_ISSAC.tasks  # noqa: F401,E402
from PLEN_ISSAC.tasks.direct.plen_track2 import symmetry  # noqa: E402


def old_actor(sd, dev):
    layers = []
    for i in (0, 2, 4, 6):
        lin = torch.nn.Linear(*sd[f"actor.{i}.weight"].shape[::-1])
        lin.weight.data = sd[f"actor.{i}.weight"].clone(); lin.bias.data = sd[f"actor.{i}.bias"].clone()
        layers += [lin] + ([torch.nn.ELU()] if i < 6 else [])
    net = torch.nn.Sequential(*layers).to(dev)
    mu = sd["actor_obs_normalizer._mean"].to(dev); sd_ = sd["actor_obs_normalizer._std"].to(dev)
    return lambda x: net((x - mu) / (sd_ + 1e-2))


def main():
    ok = True
    m, c = gym.spec(a.task).kwargs["env_cfg_entry_point"].split(":")
    cfg = getattr(importlib.import_module(m), c)()
    cfg.scene.num_envs = a.num_envs; cfg.sim.device = a.device; cfg.seed = 0
    agent = load_cfg_from_registry(a.task, "rsl_rl_cfg_entry_point")
    env = RslRlVecEnvWrapper(gym.make(a.task, cfg=cfg), clip_actions=getattr(agent, "clip_actions", None))
    runner = OnPolicyRunner(env, agent.to_dict(), log_dir=None, device=a.device)
    runner.load(str(Path(a.ckpt).resolve())); pol = runner.get_inference_policy(device=env.unwrapped.device)
    u = env.unwrapped; dev = u.device; N = u.num_envs
    H = int(cfg.actor_history_len); F = 42
    src = torch.load(a.src, map_location="cpu", weights_only=False)["model_state_dict"]
    ref = old_actor(src, dev)

    win = np.zeros((N, H, F), dtype=np.float32)
    max_layout = 0.0; max_now = 0.0; max_act = 0.0; n_reset = 0
    obs = env.get_observations()
    for step in range(a.steps):
        pobs = obs["policy"]; now = obs["proprio_now"]
        win[:, :-1] = win[:, 1:].copy(); win[:, -1] = now.cpu().numpy()
        stacked = pobs[:, :H * F]
        max_layout = max(max_layout, float(np.abs(stacked.cpu().numpy() - win.reshape(N, -1)).max()))
        max_now = max(max_now, float((stacked[:, -F:] - now).abs().max()))
        with torch.inference_mode():
            act = pol(obs)
            act_ref = ref(now)
        max_act = max(max_act, float((act - act_ref).abs().max()))
        with torch.inference_mode():
            obs, _, dones, _ = env.step(act)
        d = dones.bool().cpu().numpy()
        if d.any():
            win[d] = 0.0; n_reset += int(d.sum())
        if step == a.steps // 2:     # force some resets mid-run so the zero-fill path is exercised
            u.episode_length_buf[: N // 2] = u.max_episode_length
    r1 = max_layout < 1e-6 and max_now < 1e-6
    print(f"[CHECK] layout  {'PASS' if r1 else 'FAIL'}  max|env - deploy replica| {max_layout:.2e}  newest-vs-proprio_now {max_now:.2e}  resets {n_reset}")
    r2 = max_act < 1e-5
    print(f"[CHECK] surgery {'PASS' if r2 else 'FAIL'}  max|new policy - source actor| {max_act:.2e}")
    # mirror
    x = obs["policy"]; cr = obs["critic"]
    mx = symmetry.mirror_obs(x)
    per_frame = symmetry.mirror_obs(x[:, :H * F].reshape(N, H, F).reshape(-1, F)).reshape(N, H * F)
    e_stack = float((mx[:, :H * F] - per_frame).abs().max())
    e_inv_a = float((symmetry.mirror_obs(mx) - x).abs().max())
    e_inv_c = float((symmetry.mirror_obs(symmetry.mirror_obs(cr)) - cr).abs().max())
    r3 = e_stack < 1e-6 and e_inv_a < 1e-6 and e_inv_c < 1e-6
    print(f"[CHECK] mirror  {'PASS' if r3 else 'FAIL'}  stacked-vs-per-frame {e_stack:.2e}  involution actor {e_inv_a:.2e} critic {e_inv_c:.2e}  widths actor {x.shape[-1]} critic {cr.shape[-1]}")
    ok = r1 and r2 and r3
    env.close()
    return ok


if __name__ == "__main__":
    good = main(); app.close(); sys.exit(0 if good else 1)
