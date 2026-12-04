#!/usr/bin/env python3
"""Sim twin of scripts/t4_track_stats.py: per-joint lag / gain / amplitude ratio of the ACTUAL joint angle
against the COMMANDED target (clipped to the joint limits, as the board's CLIP_RAD does), walking on the
ground at --vx after --cmd-delay s. Compare with the robot's 2026-11-24 numbers (ground, held: hip roll
lag 106-150 ms, amp 0.87-0.93; ankle pitch 102 ms, 0.87).
  python -u scripts/t4_sim_track.py --headless --checkpoint X [--hifi transport_delay_range_ms=(60,80) ...]"""
import argparse
from pathlib import Path
from isaaclab.app import AppLauncher
p = argparse.ArgumentParser()
p.add_argument("--checkpoint", required=True); p.add_argument("--task", default="PLEN-Track4-Walk-Slow32Weak-v0")
p.add_argument("--num_envs", type=int, default=32); p.add_argument("--secs", type=float, default=20.0)
p.add_argument("--vx", type=float, default=0.015); p.add_argument("--cmd-delay", type=float, default=1.5)
p.add_argument("--tag", default="run"); p.add_argument("--set", action="append", default=[]); p.add_argument("--hifi", action="append", default=[])
AppLauncher.add_app_launcher_args(p); a = p.parse_args()
app = AppLauncher(a).app
import importlib, json, dataclasses  # noqa: E402
import gymnasium as gym, torch, numpy as np  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils import load_cfg_from_registry  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402
import PLEN_ISSAC.tasks  # noqa: F401,E402
NAMES = ["R hip yaw", "R hip roll", "R hip pitch", "R knee", "R ank pitch", "R ank roll",
         "L hip yaw", "L hip roll", "L hip pitch", "L knee", "L ank pitch", "L ank roll"]

def main():
    m, c = gym.spec(a.task).kwargs["env_cfg_entry_point"].split(":")
    cfg = getattr(importlib.import_module(m), c)()
    cfg.scene.num_envs = a.num_envs; cfg.sim.device = a.device; cfg.seed = 0
    cfg.push_curriculum_start = 0.0; cfg.push_curriculum_iters = 1.0e12
    for kv in a.set:
        k, v = kv.split("="); cur = getattr(cfg, k)
        setattr(cfg, k, eval(v) if isinstance(cur, tuple) else type(cur)(float(v)))
    if a.hifi:
        kw = {}
        for kv in a.hifi:
            k, v = kv.split("="); cur = getattr(cfg.hifi, k)
            kw[k] = eval(v) if isinstance(cur, tuple) else type(cur)(float(v))
        cfg.hifi = dataclasses.replace(cfg.hifi, **kw)
    agent = load_cfg_from_registry(a.task, "rsl_rl_cfg_entry_point")
    env = RslRlVecEnvWrapper(gym.make(a.task, cfg=cfg), clip_actions=getattr(agent, "clip_actions", None))
    runner = OnPolicyRunner(env, agent.to_dict(), log_dir=None, device=a.device)
    runner.load(str(Path(a.checkpoint).resolve())); pol = runner.get_inference_policy(device=env.unwrapped.device)
    u = env.unwrapped; N = u.num_envs; dev = u.device; dt = float(u.step_dt)
    idx = u._ctrl_dof_idx[:12]
    lim = u.robot.data.soft_joint_pos_limits[:, idx]
    walk = torch.tensor([a.vx, 0.0, 0.0], device=dev)
    u.episode_length_buf[:] = u.max_episode_length
    obs = env.get_observations(); tsince = 0.0; T, C, P, alive = [], [], [], torch.ones(N, dtype=torch.bool, device=dev)
    started = False
    for k in range(int(a.secs / dt)):
        on = tsince >= a.cmd_delay
        u._commands[:] = walk if on else 0.0
        u._stand_env[:] = not on if a.vx != 0 else True
        with torch.inference_mode():
            obs, _, dones, _ = env.step(pol(obs))
        if not started:
            started = True; continue
        tsince += dt
        alive &= ~dones.bool()
        tgt = torch.clamp(u._target_joint_pos[:, :12], lim[..., 0], lim[..., 1])
        if on:
            T.append(tsince); C.append(tgt.cpu().numpy()); P.append(u.robot.data.joint_pos[:, idx].cpu().numpy())
    env.close()
    T = np.array(T); C = np.stack(C); P = np.stack(P); ok = alive.cpu().numpy()
    print(f"[TRACK] {a.tag}: {ok.sum()}/{N} envs never reset, {len(T)} steps")
    keep = T >= a.cmd_delay + 2.0
    g = np.arange(T[keep][0], T[keep][-1], 0.001); res = {}
    for j in range(12):
        if "yaw" in NAMES[j]:
            continue
        ls, gs, am, co, sd = [], [], [], [], []
        for e in np.where(ok)[0]:
            c = np.interp(g, T[keep], C[keep, e, j]); q = np.interp(g, T[keep], P[keep, e, j])
            cz, qz = c - c.mean(), q - q.mean()
            if cz.std() < 1e-4:
                continue
            cc = [np.dot(cz[:len(cz) - L], qz[L:]) / (len(cz) - L) for L in range(0, 400, 2)]
            L = 2 * int(np.argmax(cc)); cs, qs = cz[:len(cz) - L], qz[L:]
            ls.append(L); gs.append(np.dot(cs, qs) / np.dot(cs, cs)); am.append(qz.std() / cz.std())
            co.append(np.corrcoef(cs, qs)[0, 1]); sd.append(np.degrees(cz.std()))
        res[NAMES[j]] = dict(lag_ms=float(np.median(ls)), gain=float(np.median(gs)), amp=float(np.median(am)),
                             corr=float(np.median(co)), cmd_std_deg=float(np.median(sd)))
        r = res[NAMES[j]]
        print(f"[TRACK] {NAMES[j]:12s} lag {r['lag_ms']:5.0f} ms  gain {r['gain']:.2f}  amp {r['amp']:.2f}  corr {r['corr']:.2f}  cmd_std {r['cmd_std_deg']:.1f} deg")
    Path(f"logs/t4/realA/simtrack_{a.tag}.json").write_text(json.dumps(dict(tag=a.tag, overrides=a.set + a.hifi, envs_ok=int(ok.sum()), joints=res), indent=1))

if __name__ == "__main__":
    main(); app.close()
