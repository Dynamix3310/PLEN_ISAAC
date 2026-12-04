#!/usr/bin/env python3
"""Walk + shove evaluation for the longer-leg study (2026-11-24). Per env, from a fresh reset:
command 0 for 1.5 s, then vx; metrics over WALK_S s of walking (from 2 s after the command):
  falls_per_env_min  terminations while walking (spawn transients before the command excluded)
  air_frac           fraction of time a foot is OFF the ground (0 = shuffling / sliding)
  clear_mm           mean over swings (>= 60 ms airborne) of the swing foot's peak height above the stance foot
  stride_mm          mean |forward displacement| of a foot from lift-off to touch-down (heading frame)
  slide_mm_s         mean horizontal speed of a foot while it is loaded (skating)
  vx_ms              mean forward base speed
Then every surviving env gets one velocity impulse --dv in one of 4 directions (+x, -x, +y, -y by env
index) and is watched for 3 s: survival per direction, touchdowns in the first 1.5 s, and the mean
displacement of those touchdowns along the shove (a catch-step puts the foot INTO the shove).
Actuator saturation over the walk window (alive envs, every policy step; 2026-11-27, third memo 6(c)):
  sat_torque_frac    |output torque| >= 0.9 x that joint's stall torque (servo stalled pushing)
  sat_duty_frac      |frame-held drive| >= 1 (error beyond the proportional band: servo flat out)
  sat_*_by_joint     the same per joint; > 0.10-0.15 on a joint = the gait leans on a torque it barely has
  python -u scripts/t4_leg_eval.py --headless --task T --checkpoint X --tag Y [--hifi ...] [--set ...]"""
import argparse
from pathlib import Path
from isaaclab.app import AppLauncher
p = argparse.ArgumentParser()
p.add_argument("--checkpoint", required=True); p.add_argument("--task", required=True)
p.add_argument("--num_envs", type=int, default=128); p.add_argument("--walk-s", type=float, default=20.0)
p.add_argument("--vx", type=float, default=0.015); p.add_argument("--dv", type=float, default=0.2)
p.add_argument("--tag", default="run"); p.add_argument("--set", action="append", default=[]); p.add_argument("--hifi", action="append", default=[])
p.add_argument("--count-from-cmd", action="store_true", help="2026-12-01: count falls from the walk command (first step), not 2 s later")
p.add_argument("--com-x-mm", type=float, default=None, help="2026-12-01: FIXED whole-body CoM x shift (mm, + = forward), absolute (no accumulation)")
AppLauncher.add_app_launcher_args(p); a = p.parse_args()
app = AppLauncher(a).app
import importlib, json, dataclasses, math  # noqa: E402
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
    for kv in a.set:
        k, v = kv.split("="); cur = getattr(cfg, k)
        setattr(cfg, k, eval(v) if isinstance(cur, tuple) else type(cur)(float(v)))
    if a.hifi:
        kw = {}
        for kv in a.hifi:
            k, v = kv.split("="); cur = getattr(cfg.hifi, k)
            kw[k] = eval(v) if isinstance(cur, tuple) else type(cur)(float(v))
        cfg.hifi = dataclasses.replace(cfg.hifi, **kw)
    if a.com_x_mm is not None:
        from PLEN_ISSAC.tasks.direct.plen_track2 import mdp as plen_mdp
        tx = a.com_x_mm * 1e-3 / 0.431   # whole-body mm -> torso offset (see com_range_x comment)
        cfg.events.com_displacement.func = plen_mdp.randomize_com_absolute_and_track
        cfg.events.com_displacement.params["com_range"] = {"x": (tx, tx), "y": (0.0, 0.0), "z": (0.0, 0.0)}
    agent = load_cfg_from_registry(a.task, "rsl_rl_cfg_entry_point")
    env = RslRlVecEnvWrapper(gym.make(a.task, cfg=cfg), clip_actions=getattr(agent, "clip_actions", None))
    runner = OnPolicyRunner(env, agent.to_dict(), log_dir=None, device=a.device)
    runner.load(str(Path(a.checkpoint).resolve())); pol = runner.get_inference_policy(device=env.unwrapped.device)
    u = env.unwrapped; N = u.num_envs; dev = u.device; dt = float(u.step_dt)
    fid_r = u._feet_body_ids_robot; fid_c = u._feet_body_ids
    walk = torch.tensor([a.vx, 0.0, 0.0], device=dev)
    u.episode_length_buf[:] = u.max_episode_length
    obs = env.get_observations()
    with torch.inference_mode():
        obs, _, _, _ = env.step(pol(obs))      # forced reset of every env
    t = 0.0; t_cmd = 1.5; t0 = t_cmd + (0.05 if a.count_from_cmd else 2.0); t_push = t0 + a.walk_s; t_end = t_push + 3.0
    alive = torch.ones(N, dtype=torch.bool, device=dev)          # never fell since the command
    falls = 0; walk_env_s = 0.0
    air_steps = torch.zeros(N, 2, device=dev); n_steps = 0
    air_t = torch.zeros(N, 2, device=dev); peak = torch.zeros(N, 2, device=dev); lift_x = torch.zeros(N, 2, device=dev)
    sw_n = 0; sw_clear = 0.0; sw_stride = 0.0
    slide_sum = 0.0; slide_n = 0; vx_sum = 0.0; vx_n = 0
    pushed = False; push_dir = None; push_ok = None; td_n = torch.zeros(N, device=dev); td_disp = torch.zeros(N, device=dev)
    pre_foot = None
    dirs = torch.tensor([[1, 0], [-1, 0], [0, 1], [0, -1]], dtype=torch.float32, device=dev)
    prev_contact = None
    jn = [u.robot.joint_names[j] for j in (u._ctrl_dof_idx.tolist() if torch.is_tensor(u._ctrl_dof_idx) else list(u._ctrl_dof_idx))]
    sat_t = torch.zeros(len(jn), device=dev); sat_d = torch.zeros(len(jn), device=dev); sat_n = 0; sat_err = None
    while t < t_end:
        on = t >= t_cmd
        u._commands[:] = walk if on else 0.0
        u._stand_env[:] = (not on) if a.vx != 0 else True
        with torch.inference_mode():
            obs, _, dones, _ = env.step(pol(obs))
        t += dt
        term = u.reset_terminated.clone(); d = dones.bool()
        if on and t >= t_cmd:
            falls += int((term & alive).sum()) if t < t_push else 0
            alive &= ~d
        if t < t0:
            continue
        fz = u.robot.data.body_pos_w[:, fid_r, 2]; fx = u.robot.data.body_pos_w[:, fid_r, 0]
        fxy = u.robot.data.body_pos_w[:, fid_r, :2]
        contact = u.contact_sensor.data.net_forces_w[:, fid_c, 2] > 0.1
        if t < t_push:
            walk_env_s += float(alive.sum()) * dt
            m_ = alive.unsqueeze(1).expand(N, 2)
            air_steps += (~contact & m_).float(); n_steps += 1
            other = fz.flip(1)
            peak = torch.where(~contact, torch.maximum(peak, fz - other), peak)
            if prev_contact is not None:
                lo = prev_contact & ~contact; td = ~prev_contact & contact
                lift_x = torch.where(lo, fx, lift_x)
                done_sw = td & (air_t >= 0.06) & m_
                if done_sw.any():
                    sw_n += int(done_sw.sum()); sw_clear += float(peak[done_sw].sum())
                    sw_stride += float((fx - lift_x)[done_sw].abs().sum())
                air_t = torch.where(td, torch.zeros_like(air_t), air_t)
                peak = torch.where(td, torch.zeros_like(peak), peak)
            air_t = air_t + (~contact).float() * dt
            v = u.robot.data.body_lin_vel_w[:, fid_r, :2].norm(dim=-1)
            ld = contact & m_
            slide_sum += float(v[ld].sum()); slide_n += int(ld.sum())
            vx_sum += float(u.robot.data.root_lin_vel_b[alive, 0].sum()); vx_n += int(alive.sum())
            if sat_err is None:
                try:
                    tau = u.robot.data.applied_torque[:, u._ctrl_dof_idx]
                    stall = u._phys_stall if hasattr(u, "_phys_stall") else u.robot.data.joint_effort_limits[:, u._ctrl_dof_idx]
                    sat_t += ((tau.abs() >= 0.9 * stall) & alive.unsqueeze(1)).float().sum(0)
                    if hasattr(u, "_m_duty"):
                        sat_d += ((u._m_duty.abs() >= 1.0) & alive.unsqueeze(1)).float().sum(0)
                    sat_n += int(alive.sum())
                except Exception as e:      # a metric must never cost the eval
                    sat_err = repr(e)
        else:
            if not pushed:
                pushed = True
                push_dir = torch.arange(N, device=dev) % 4
                push_ok = alive.clone()
                vel = u.robot.data.root_vel_w.clone()
                yaw = torch.atan2(2 * (u.robot.data.root_quat_w[:, 0] * u.robot.data.root_quat_w[:, 3] + u.robot.data.root_quat_w[:, 1] * u.robot.data.root_quat_w[:, 2]),
                                  1 - 2 * (u.robot.data.root_quat_w[:, 2] ** 2 + u.robot.data.root_quat_w[:, 3] ** 2))
                db = dirs[push_dir]
                dw = torch.stack((db[:, 0] * torch.cos(yaw) - db[:, 1] * torch.sin(yaw), db[:, 0] * torch.sin(yaw) + db[:, 1] * torch.cos(yaw)), 1)
                push_w = dw
                vel[:, :2] += a.dv * dw
                u.robot.write_root_velocity_to_sim(vel)
                pre_foot = fxy.clone()
                t_p = t
            push_ok &= ~d
            if prev_contact is not None and t - t_p <= 1.5:
                td = ~prev_contact & contact
                disp = ((fxy - pre_foot) * push_w.unsqueeze(1)).sum(-1)
                td_n += td.float().sum(1); td_disp += (disp * td.float()).sum(1)
        prev_contact = contact
    env.close()
    res = dict(tag=a.tag, task=a.task, checkpoint=a.checkpoint, overrides=a.set + a.hifi, dv=a.dv,
               falls_per_env_min=falls / max(1e-9, walk_env_s / 60.0), envs_alive_walk=int(alive.sum()) if False else None,
               air_frac=float(air_steps.sum() / max(1, n_steps * N * 2)), swings=sw_n,
               clear_mm=1000 * sw_clear / max(1, sw_n), stride_mm=1000 * sw_stride / max(1, sw_n),
               slide_mm_s=1000 * slide_sum / max(1, slide_n), vx_ms=vx_sum / max(1, vx_n))
    if sat_err is None and sat_n > 0:
        ft = (sat_t / sat_n).tolist(); fd = (sat_d / sat_n).tolist()
        res["sat_torque_frac"] = sum(ft) / len(ft); res["sat_duty_frac"] = sum(fd) / len(fd)
        res["sat_torque_max"] = [jn[max(range(len(ft)), key=ft.__getitem__)], max(ft)]
        res["sat_duty_max"] = [jn[max(range(len(fd)), key=fd.__getitem__)], max(fd)]
        res["sat_torque_by_joint"] = {n: round(v, 4) for n, v in zip(jn, ft)}
        res["sat_duty_by_joint"] = {n: round(v, 4) for n, v in zip(jn, fd)}
    else:
        res["sat_error"] = sat_err
    names = ["+x", "-x", "+y", "-y"]
    for k in range(4):
        g = (push_dir == k)
        base = int(g.sum())
        res[f"push{names[k]}_surv"] = float(push_ok[g].float().mean())
        res[f"push{names[k]}_steps"] = float(td_n[g].mean())
        res[f"push{names[k]}_step_into_mm"] = float(1000 * (td_disp[g] / td_n[g].clamp(min=1)).mean())
    Path(f"logs/t4/legs/eval_{a.tag}.json").parent.mkdir(parents=True, exist_ok=True)
    Path(f"logs/t4/legs/eval_{a.tag}.json").write_text(json.dumps(res, indent=1))
    print("[LEGEVAL] " + json.dumps(res))

if __name__ == "__main__":
    main(); app.close()
