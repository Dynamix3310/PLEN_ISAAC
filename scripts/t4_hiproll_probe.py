#!/usr/bin/env python3
"""Single-support hip-roll load probe (2026-11-25). The simplified model (scripts/t4_leg_model.py) says
that with an upright torso the STANCE hip roll needs 0.145-0.16 Nm in single support -- above the weak
servo's 0.12 Nm stall -- unless the torso leans >= 10 deg toward the stance foot. This measures it on a
trained policy: walk at vx for WALK_S s (no pushes), and over every env-step with EXACTLY ONE foot loaded:

  hip_sat_frac   fraction of single-support samples whose stance hip-roll |torque| >= 0.95 x 0.12 Nm (weak stall)
  hip_ratio      mean stance hip-roll |torque| / stall   (and p90)
  ankle_*        same for the stance ankle roll
  lean_deg       torso roll toward the stance foot (+ = toward it), mean
  ds_hip_ratio   double-support baseline of hip_ratio
  ss_frac        fraction of samples in single support

  python -u scripts/t4_hiproll_probe.py --headless --task T --checkpoint X --tag Y"""
import argparse
from pathlib import Path
from isaaclab.app import AppLauncher
p = argparse.ArgumentParser()
p.add_argument("--checkpoint", required=True); p.add_argument("--task", required=True)
p.add_argument("--num_envs", type=int, default=128); p.add_argument("--walk-s", type=float, default=20.0)
p.add_argument("--vx", type=float, default=0.015); p.add_argument("--tag", default="run")
AppLauncher.add_app_launcher_args(p); a = p.parse_args()
app = AppLauncher(a).app
import importlib, json, math  # noqa: E402
import gymnasium as gym, torch  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils import load_cfg_from_registry  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402
import PLEN_ISSAC.tasks  # noqa: F401,E402


def main():
    m, c = gym.spec(a.task).kwargs["env_cfg_entry_point"].split(":")
    cfg = getattr(importlib.import_module(m), c)()
    cfg.scene.num_envs = a.num_envs; cfg.sim.device = a.device; cfg.seed = 0
    cfg.push_curriculum_start = 0.0; cfg.push_curriculum_iters = 1.0e12; cfg.episode_length_s = 1000.0
    agent = load_cfg_from_registry(a.task, "rsl_rl_cfg_entry_point")
    env = RslRlVecEnvWrapper(gym.make(a.task, cfg=cfg), clip_actions=getattr(agent, "clip_actions", None))
    runner = OnPolicyRunner(env, agent.to_dict(), log_dir=None, device=a.device)
    runner.load(str(Path(a.checkpoint).resolve())); pol = runner.get_inference_policy(device=env.unwrapped.device)
    u = env.unwrapped; N = u.num_envs; dev = u.device; dt = float(u.step_dt)
    fid_c = u._feet_body_ids                     # contact-sensor order, same order as fid_r
    feet = [u.robot.body_names[i] for i in u._feet_body_ids_robot]
    side = ["r" if n.startswith("r") else "l" for n in feet]
    ctrl = [u.robot.joint_names[i] for i in u._ctrl_dof_idx]
    hip = [ctrl.index(f"{s}_hip_{s}_thigh") for s in side]
    ank = [ctrl.index(f"{s}_ankle_{s}_foot") for s in side]
    print(f"[PROBE] feet {feet} hip-roll ctrl idx {hip} ankle-roll ctrl idx {ank}")
    # ratios are against a FIXED 0.12 Nm (the calibrated weak stall), so every task reads on one scale;
    # `_phys_stall` is created lazily in the first physics step and carries per-env derate DR.
    REF_NM = 0.12
    walk = torch.tensor([a.vx, 0.0, 0.0], device=dev)
    u.episode_length_buf[:] = u.max_episode_length
    obs = env.get_observations()
    with torch.inference_mode():
        obs, _, _, _ = env.step(pol(obs))
    t = 0.0; t_cmd = 1.5; t0 = t_cmd + 2.0; t_end = t0 + a.walk_s
    alive = torch.ones(N, dtype=torch.bool, device=dev)
    ss_hip, ss_ank, ss_lean, ds_hip = [], [], [], []
    n_all = 0; n_ss = 0
    while t < t_end:
        on = t >= t_cmd
        u._commands[:] = walk if on else 0.0
        u._stand_env[:] = not on
        with torch.inference_mode():
            obs, _, dones, _ = env.step(pol(obs))
        t += dt
        if on:
            alive &= ~dones.bool()
        if t < t0:
            continue
        contact = u.contact_sensor.data.net_forces_w[:, fid_c, 2] > 0.1          # [N, 2]
        tq = u.robot.data.applied_torque[:, u._ctrl_dof_idx].abs()
        st = torch.full_like(tq, REF_NM)
        g = u.robot.data.projected_gravity_b                                     # roll: +y gravity = leaning toward +y (left)
        roll_left = torch.atan2(g[:, 1], -g[:, 2])                                # >0: torso leans toward robot's left
        m_ = alive.clone(); n_all += int(m_.sum())
        for k in range(2):
            sel = m_ & contact[:, k] & ~contact[:, 1 - k]
            if sel.any():
                ss_hip.append((tq[sel, hip[k]] / st[sel, hip[k]]).cpu())
                ss_ank.append((tq[sel, ank[k]] / st[sel, ank[k]]).cpu())
                sgn = 1.0 if side[k] == "l" else -1.0
                ss_lean.append((roll_left[sel] * sgn).cpu())
                n_ss += int(sel.sum())
        both = m_ & contact[:, 0] & contact[:, 1]
        if both.any():
            ds_hip.append(torch.cat([(tq[both, hip[k]] / st[both, hip[k]]) for k in range(2)]).cpu())
    H = torch.cat(ss_hip) if ss_hip else torch.zeros(1); A = torch.cat(ss_ank) if ss_ank else torch.zeros(1)
    L = torch.cat(ss_lean) if ss_lean else torch.zeros(1); D = torch.cat(ds_hip) if ds_hip else torch.zeros(1)
    res = dict(tag=a.tag, task=a.task, checkpoint=a.checkpoint, ss_frac=n_ss / max(n_all, 1), n_ss=n_ss,
               hip_sat_frac=float((H >= 0.95).float().mean()), hip_ratio=float(H.mean()), hip_p90=float(H.quantile(0.9)),
               ankle_sat_frac=float((A >= 0.95).float().mean()), ankle_ratio=float(A.mean()),
               lean_deg=math.degrees(float(L.mean())), lean_p10_deg=math.degrees(float(L.quantile(0.1))),
               lean_p90_deg=math.degrees(float(L.quantile(0.9))),
               ds_hip_ratio=float(D.mean()), ref_nm=REF_NM,
               hip_nm_mean=float(H.mean()) * REF_NM, hip_nm_p90=float(H.quantile(0.9)) * REF_NM)
    print("[HIPROLL] " + json.dumps(res))
    Path("logs/t4/legs").mkdir(parents=True, exist_ok=True)
    json.dump(res, open(f"logs/t4/legs/hiproll_{a.tag}.json", "w"), indent=1)
    env.close()


if __name__ == "__main__":
    main()
    app.close()
