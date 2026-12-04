#!/usr/bin/env python3
"""Isaac reference for the MuJoCo sim2sim: what the robot does from the spawn pose with NO policy
(action 0 = hold the default pose through the full servo chain), and the delay pinned.

  python -u scripts/mujoco/isaac_passive_ref.py --headless [--task T] [--delay-ms 65] [--num_envs 64]

Prints, per 0.1 s for 3 s: torso tilt p10/p50/p90 [deg], base x p50 [mm], fraction terminated so
far; and the same at the end as JSON into /mnt/windows-d/track4_logs/mujoco/isaac_passive_<delay>.json.
Compare with MuJoCo: scripts/mujoco/passive_mj.py (same protocol, joint-friction variants).
"""
import argparse
import json
import math
from pathlib import Path

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument("--task", default="PLEN-Track4-Walk-Slow32Weak-LCP-LatRamp-NoArm-v0")
p.add_argument("--num_envs", type=int, default=64); p.add_argument("--delay-ms", type=float, default=65.0)
p.add_argument("--secs", type=float, default=3.0)
p.add_argument("--crouch", type=float, default=0.0, help="knees-bent spawn+hold pose: hip c, knee 2c, ankle c (rad, t4_leg_model.crouch_q signs)")
AppLauncher.add_app_launcher_args(p); a = p.parse_args()
app = AppLauncher(a).app
import importlib  # noqa: E402
import gymnasium as gym, torch  # noqa: E402
import PLEN_ISSAC.tasks  # noqa: F401,E402


def main():
    m, c = gym.spec(a.task).kwargs["env_cfg_entry_point"].split(":")
    cfg = getattr(importlib.import_module(m), c)()
    cfg.scene.num_envs = a.num_envs; cfg.sim.device = a.device; cfg.seed = 0
    cfg.push_curriculum_start = 0.0; cfg.push_curriculum_iters = 1.0e12; cfg.episode_length_s = 100.0
    if hasattr(cfg, "lat_curriculum_iters"):
        cfg.lat_curriculum_iters = 0.0
    import dataclasses
    mx = int(math.ceil(a.delay_ms)) + 5
    cfg.system_delay_max_steps = max(cfg.system_delay_max_steps, mx)
    cfg.hifi = dataclasses.replace(cfg.hifi, system_delay_max_steps=max(cfg.hifi.system_delay_max_steps, mx))
    env = gym.make(a.task, cfg=cfg); u = env.unwrapped
    dev = u.device; N = u.num_envs; pin = int(round(a.delay_ms * 1e-3 / u.physics_dt))
    if a.crouch:
        c = a.crouch
        off = {"l_thigh_l_knee": -c, "l_knee_l_shin": 2 * c, "l_shin_l_ankle": c,
               "r_thigh_r_knee": c, "r_knee_r_shin": -2 * c, "r_shin_r_ankle": -c}
        names = u.robot.joint_names
        for n, v in off.items():
            u.robot.data.default_joint_pos[:, names.index(n)] += v
        u._default_ctrl_joint_pos[:] = u.robot.data.default_joint_pos[:, u._ctrl_dof_idx]
        print("[PASSIVE] crouch", c, {n: round(float(u.robot.data.default_joint_pos[0, names.index(n)]), 3) for n in off}, flush=True)
    env.reset()
    u._delay_steps[:] = pin
    act = torch.zeros(N, u.cfg.action_space if isinstance(u.cfg.action_space, int) else 16, device=dev)
    dead = torch.zeros(N, dtype=torch.bool, device=dev); rows = []
    x0 = u.robot.data.root_pos_w[:, 0].clone()
    steps = int(round(a.secs / u.step_dt))
    for k in range(steps):
        u._commands[:] = 0.0; u._stand_env[:] = True; u._delay_steps[:] = pin
        with torch.inference_mode():
            env.step(act)
        dead |= u.reset_terminated
        g = u.robot.data.projected_gravity_b
        tilt = torch.rad2deg(torch.acos(torch.clamp(-g[:, 2], -1, 1)))
        tilt = torch.where(dead, torch.full_like(tilt, 90.0), tilt)
        if (k + 1) % 10 == 0:
            q = torch.quantile(tilt, torch.tensor([0.1, 0.5, 0.9], device=dev)).tolist()
            dx = 1000 * float((u.robot.data.root_pos_w[:, 0] - x0)[~dead].median()) if (~dead).any() else float("nan")
            r = dict(t=round((k + 1) * u.step_dt, 2), tilt_p10=round(q[0], 2), tilt_p50=round(q[1], 2),
                     tilt_p90=round(q[2], 2), base_dx_mm=round(dx, 1), dead_frac=round(float(dead.float().mean()), 3))
            rows.append(r); print("[PASSIVE]", r, flush=True)
    out = Path(f"/mnt/windows-d/track4_logs/mujoco/isaac_passive_{int(a.delay_ms)}{('_crouch%g' % a.crouch) if a.crouch else ''}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(task=a.task, delay_ms=a.delay_ms, num_envs=N, rows=rows), indent=1))
    names = u.robot.joint_names
    print("[PASSIVE] knee q env0", {n: round(float(u.robot.data.joint_pos[0, names.index(n)]), 3) for n in ("l_knee_l_shin", "r_knee_r_shin")})
    print("[PASSIVE] wrote", out)
    env.close()


if __name__ == "__main__":
    main(); app.close()
