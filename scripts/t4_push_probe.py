#!/usr/bin/env python3
"""Standing push probe with catch-step counting (2026-11-29). Works for any Track 4 checkpoint the
registry runner can load (single-frame AND the 24-frame history actor -- track2_survival_probe.py
hard-codes the old PPORunnerCfg and cannot load the history actor).

Every env stands (zero command, both-feet-down schedule), transport pinned to --delay-ms, the task's
own random pushes switched off. Each env owns ONE push bucket = (|dv|, direction in the body yaw
frame); every --period-s the probe adds that dv to the root linear velocity. Per bucket:
  surv      fraction of push events not followed by a fall within --window-s
  step      fraction of push events followed by >= 1 completed swing (>= 60 ms airborne) within 1 s
  steps     mean completed swings per push event within 1 s
And once, before the first push: quiet_swings = swings per env-second while nobody pushes.

  python -u scripts/t4_push_probe.py --headless --task T --checkpoint X --tag Y
"""
import argparse
from pathlib import Path
from isaaclab.app import AppLauncher
p = argparse.ArgumentParser()
p.add_argument("--checkpoint", required=True); p.add_argument("--task", required=True)
p.add_argument("--tag", default="run"); p.add_argument("--per-bucket", type=int, default=24)
p.add_argument("--dv", default="0.1,0.2,0.3,0.4,0.5"); p.add_argument("--delay-ms", type=float, default=40.0)
p.add_argument("--pushes", type=int, default=8); p.add_argument("--period-s", type=float, default=4.0)
p.add_argument("--window-s", type=float, default=2.0)
AppLauncher.add_app_launcher_args(p); a = p.parse_args()
app = AppLauncher(a).app
import importlib, json, math, dataclasses  # noqa: E402
import gymnasium as gym, torch  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils import load_cfg_from_registry  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402
import PLEN_ISSAC.tasks  # noqa: F401,E402

DIRS = {"fwd": 0.0, "left": math.pi / 2, "back": math.pi, "right": -math.pi / 2}


def main():
    dvs = [float(x) for x in a.dv.split(",")]; names = list(DIRS)
    buckets = [(d, n) for d in dvs for n in names]
    B = len(buckets); K = a.per_bucket; N = B * K
    m, c = gym.spec(a.task).kwargs["env_cfg_entry_point"].split(":")
    cfg = getattr(importlib.import_module(m), c)()
    cfg.scene.num_envs = N; cfg.sim.device = a.device; cfg.seed = 0
    cfg.push_curriculum_start = 0.0; cfg.push_curriculum_iters = 1.0e12; cfg.episode_length_s = 1000.0
    if hasattr(cfg, "lat_curriculum_iters"):
        cfg.lat_curriculum_iters = 0.0
    ms = int(a.delay_ms) + 5
    cfg.system_delay_max_steps = max(int(cfg.system_delay_max_steps), ms)
    cfg.hifi = dataclasses.replace(cfg.hifi, system_delay_max_steps=max(cfg.hifi.system_delay_max_steps, ms))
    agent = load_cfg_from_registry(a.task, "rsl_rl_cfg_entry_point")
    env = RslRlVecEnvWrapper(gym.make(a.task, cfg=cfg), clip_actions=getattr(agent, "clip_actions", None))
    runner = OnPolicyRunner(env, agent.to_dict(), log_dir=None, device=a.device)
    runner.load(str(Path(a.checkpoint).resolve())); pol = runner.get_inference_policy(device=env.unwrapped.device)
    u = env.unwrapped; dev = u.device; dt = float(u.step_dt)
    pin = int(round(a.delay_ms * 1e-3 / float(u.physics_dt)))
    bucket = torch.arange(N, device=dev) // K
    dv_mag = torch.tensor([b[0] for b in buckets], device=dev)[bucket]
    dv_ang = torch.tensor([DIRS[b[1]] for b in buckets], device=dev)[bucket]
    fid_c = u._feet_body_ids; ids = torch.arange(N, device=dev)

    u.episode_length_buf[:] = u.max_episode_length
    obs = env.get_observations(); u._delay_steps[:] = pin
    with torch.inference_mode():
        obs, _, _, _ = env.step(pol(obs))
    t_first = 3.0; t_end = t_first + a.pushes * a.period_s
    n_steps = int(round(t_end / dt)); push_every = int(round(a.period_s / dt)); first = int(round(t_first / dt))
    win = int(round(a.window_s / dt)); step_win = int(round(1.0 / dt))
    ev_n = torch.zeros(N, device=dev); ev_surv = torch.zeros(N, device=dev)
    ev_step = torch.zeros(N, device=dev); ev_steps = torch.zeros(N, device=dev)
    since = torch.full((N,), 10 ** 9, device=dev, dtype=torch.long)     # steps since this env's last push
    fell = torch.zeros(N, dtype=torch.bool, device=dev); sw_in = torch.zeros(N, device=dev)
    air = torch.zeros(N, 2, device=dev); prev = None
    quiet_sw = torch.zeros(N, device=dev); quiet_t = 0.0; age = torch.zeros(N, device=dev)

    def close(mask):
        ev_n.add_(mask.float()); ev_surv.add_((mask & ~fell).float())
        ev_step.add_((mask & (sw_in > 0)).float()); ev_steps.add_(torch.where(mask, sw_in, 0.0))

    for s in range(n_steps):
        u._commands[:] = 0.0; u._stand_env[:] = True; u._delay_steps[:] = pin
        if s >= first and (s - first) % push_every == 0:
            close(since < 10 ** 9)                     # previous event closes at the next push
            ok = age > 1.5                             # only push envs that have settled since a reset
            q = u.robot.data.root_quat_w; yaw = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]),
                                                            1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
            vel = u.robot.data.root_vel_w.clone(); ang = yaw + dv_ang
            vel[:, 0] += torch.where(ok, dv_mag * torch.cos(ang), 0.0)
            vel[:, 1] += torch.where(ok, dv_mag * torch.sin(ang), 0.0)
            u.robot.write_root_velocity_to_sim(vel, ids)
            since = torch.where(ok, torch.zeros_like(since), torch.full_like(since, 10 ** 9))
            fell[:] = False; sw_in[:] = 0.0
        with torch.inference_mode():
            obs, _, _, _ = env.step(pol(obs))
        term = u.reset_terminated.clone()
        contact = u.contact_sensor.data.net_forces_w[:, fid_c, 2] > 0.1
        sw = torch.zeros(N, device=dev)
        if prev is not None:
            td = ~prev & contact
            sw = (td & (air >= 0.06)).float().sum(1)
            air = torch.where(td, torch.zeros_like(air), air)
        air = air + (~contact).float() * dt; prev = contact
        if s < first and s * dt > 1.5:
            quiet_sw += sw; quiet_t += dt
        live = since < 10 ** 9
        fell |= live & (since < win) & term
        sw_in += torch.where(live & (since < step_win), sw, 0.0)
        since = torch.where(live, since + 1, since)
        age = torch.where(term, torch.zeros_like(age), age + dt)
        air = torch.where(term.unsqueeze(1), torch.zeros_like(air), air)
    close(since < 10 ** 9)
    env.close()

    rows = []
    for bi, (d, n) in enumerate(buckets):
        g = bucket == bi; ne = float(ev_n[g].sum()) or 1.0
        rows.append(dict(dv=d, dir=n, events=int(ev_n[g].sum()), surv=float(ev_surv[g].sum()) / ne,
                         step=float(ev_step[g].sum()) / ne, steps=float(ev_steps[g].sum()) / ne))
    res = dict(tag=a.tag, task=a.task, checkpoint=a.checkpoint, delay_ms=a.delay_ms,
               quiet_swings_per_s=float(quiet_sw.mean()) / max(quiet_t, 1e-6), rows=rows)
    out = Path(f"logs/t4/push/push_{a.tag}.json"); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(f"[PUSH] {a.tag} delay {a.delay_ms} ms  quiet swings/s {res['quiet_swings_per_s']:.3f}")
    print("[PUSH] dv    " + "  ".join(f"{n:>17s}" for n in names) + "      (surv / step-frac / steps)")
    for d in dvs:
        cells = [r for r in rows if r["dv"] == d]
        print(f"[PUSH] {d:.2f}  " + "  ".join(f"{r['surv']:5.2f} {r['step']:5.2f} {r['steps']:4.1f}" for r in cells))


if __name__ == "__main__":
    main(); app.close()
