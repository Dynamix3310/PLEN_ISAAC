#!/usr/bin/env python3
"""Fixed-latency sweep (2026-11-27, P0 of the third research memo). One checkpoint, every env pinned
to ONE transport delay for the whole run: the envs are split into buckets over --delays-ms (default
20, 30, ..., 150 ms), the delay is re-pinned before every step (so resets after a fall cannot
re-sample it), and each bucket walks at --vx for --walk-s seconds after a 1.5 s stand + 2 s settle.

Per bucket:
  surv          fraction of envs that never fell during the walk window
  swings_env    completed swings (>= 60 ms airborne) per env over the window, from envs while alive
  clear_mm      mean swing peak height above the stance foot; clear_p10_mm its 10th percentile
  vx_ms         mean forward base speed (alive envs)
  falls_min     terminations per env-minute (fallen envs respawn and keep counting)
Then D50 / D90 = the delay at which survival drops through 50 % / 90 % (linear interpolation).

  python -u scripts/t4_lat_sweep.py --headless --task T --checkpoint X --tag Y [--per-bucket 32]
"""
import argparse
from pathlib import Path
from isaaclab.app import AppLauncher
p = argparse.ArgumentParser()
p.add_argument("--checkpoint", required=True); p.add_argument("--task", required=True)
p.add_argument("--per-bucket", type=int, default=32); p.add_argument("--walk-s", type=float, default=20.0)
p.add_argument("--vx", type=float, default=0.015); p.add_argument("--tag", default="run")
p.add_argument("--delays-ms", default=",".join(str(d) for d in range(20, 151, 10)))
p.add_argument("--set", action="append", default=[])
AppLauncher.add_app_launcher_args(p); a = p.parse_args()
app = AppLauncher(a).app
import importlib, json, dataclasses  # noqa: E402
import gymnasium as gym, torch  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils import load_cfg_from_registry  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402
import PLEN_ISSAC.tasks  # noqa: F401,E402


def crossing(xs, ys, level):
    """First delay where survival falls below `level` (linear interpolation); None if it never does."""
    if ys[0] < level:
        return xs[0]
    for i in range(1, len(xs)):
        if ys[i] < level <= ys[i - 1]:
            f = (ys[i - 1] - level) / max(1e-9, ys[i - 1] - ys[i])
            return xs[i - 1] + f * (xs[i] - xs[i - 1])
    return None


def main():
    delays = [float(x) for x in a.delays_ms.split(",")]
    B = len(delays); K = a.per_bucket; N = B * K
    m, c = gym.spec(a.task).kwargs["env_cfg_entry_point"].split(":")
    cfg = getattr(importlib.import_module(m), c)()
    cfg.scene.num_envs = N; cfg.sim.device = a.device; cfg.seed = 0
    cfg.push_curriculum_start = 0.0; cfg.push_curriculum_iters = 1.0e12; cfg.episode_length_s = 1000.0
    if hasattr(cfg, "lat_curriculum_iters"):
        cfg.lat_curriculum_iters = 0.0
    max_steps = int(max(delays)) + 5                     # 1 substep = 1 ms
    cfg.system_delay_max_steps = max(int(cfg.system_delay_max_steps), max_steps)
    cfg.hifi = dataclasses.replace(cfg.hifi, system_delay_max_steps=max(cfg.hifi.system_delay_max_steps, max_steps))
    for kv in a.set:
        k, v = kv.split("="); cur = getattr(cfg, k)
        setattr(cfg, k, eval(v) if isinstance(cur, tuple) else type(cur)(float(v)))
    agent = load_cfg_from_registry(a.task, "rsl_rl_cfg_entry_point")
    env = RslRlVecEnvWrapper(gym.make(a.task, cfg=cfg), clip_actions=getattr(agent, "clip_actions", None))
    runner = OnPolicyRunner(env, agent.to_dict(), log_dir=None, device=a.device)
    runner.load(str(Path(a.checkpoint).resolve())); pol = runner.get_inference_policy(device=env.unwrapped.device)
    u = env.unwrapped; dev = u.device; dt = float(u.step_dt)
    sub_dt = float(u.physics_dt)
    bucket = torch.arange(N, device=dev) // K
    pin = torch.tensor([int(round(d * 1e-3 / sub_dt)) for d in delays], device=dev, dtype=torch.long)[bucket]
    fid_r = u._feet_body_ids_robot; fid_c = u._feet_body_ids
    walk = torch.tensor([a.vx, 0.0, 0.0], device=dev)

    u.episode_length_buf[:] = u.max_episode_length
    obs = env.get_observations()
    u._delay_steps[:] = pin
    with torch.inference_mode():
        obs, _, _, _ = env.step(pol(obs))      # forced reset of every env
    t = 0.0; t_cmd = 1.5; t0 = t_cmd + 2.0; t_end = t0 + a.walk_s
    alive = torch.ones(N, dtype=torch.bool, device=dev)
    falls = torch.zeros(N, device=dev); vx_sum = torch.zeros(N, device=dev); vx_n = torch.zeros(N, device=dev)
    air_t = torch.zeros(N, 2, device=dev); peak = torch.zeros(N, 2, device=dev)
    sw_n = torch.zeros(N, device=dev); clears = [[] for _ in range(B)]
    # 2026-11-27 (MuJoCo sim2sim finding): falls before t0 were invisible -- the env respawns and is
    # measured on a later life. Count them: first-life start falls and all lives lost before t0.
    first_life = torch.ones(N, dtype=torch.bool, device=dev)
    start_fall_first = torch.zeros(N, device=dev); start_falls = torch.zeros(N, device=dev)
    prev_contact = None
    while t < t_end:
        on = t >= t_cmd
        u._commands[:] = walk if on else 0.0
        u._stand_env[:] = not on
        u._delay_steps[:] = pin
        with torch.inference_mode():
            obs, _, dones, _ = env.step(pol(obs))
        t += dt
        term = u.reset_terminated.clone()
        if t < t0:
            start_falls += term.float()
            start_fall_first += (term & first_life).float()
            first_life &= ~term
            prev_contact = None
            continue
        falls += term.float()
        alive &= ~term
        fz = u.robot.data.body_pos_w[:, fid_r, 2]
        contact = u.contact_sensor.data.net_forces_w[:, fid_c, 2] > 0.1
        m_ = alive.unsqueeze(1).expand(N, 2)
        peak = torch.where(~contact, torch.maximum(peak, fz - fz.flip(1)), peak)
        if prev_contact is not None:
            td = ~prev_contact & contact
            done_sw = td & (air_t >= 0.06) & m_
            if done_sw.any():
                sw_n += done_sw.float().sum(1)
                e, k = done_sw.nonzero(as_tuple=True)
                for bi, pk in zip(bucket[e].tolist(), peak[e, k].tolist()):
                    clears[bi].append(pk)
            air_t = torch.where(td, torch.zeros_like(air_t), air_t)
            peak = torch.where(td, torch.zeros_like(peak), peak)
        air_t = air_t + (~contact).float() * dt
        vx_sum += torch.where(alive, u.robot.data.root_lin_vel_b[:, 0], 0.0); vx_n += alive.float()
        prev_contact = contact
    env.close()

    rows = []
    for b in range(B):
        g = bucket == b
        cl = torch.tensor(clears[b]) if clears[b] else torch.zeros(1)
        rows.append(dict(
            delay_ms=delays[b], surv=float(alive[g].float().mean()),
            swings_env=float(sw_n[g].mean()),
            clear_mm=1000 * float(cl.mean()), clear_p10_mm=1000 * float(cl.quantile(0.1)),
            vx_ms=float(vx_sum[g].sum() / vx_n[g].sum().clamp(min=1)),
            falls_min=float(falls[g].sum()) / (K * a.walk_s / 60.0),
            start_fall_frac=float(start_fall_first[g].mean()),     # first life ended before t0
            start_falls_env=float(start_falls[g].mean()),          # lives lost before t0, per env
        ))
    xs = [r["delay_ms"] for r in rows]; ys = [r["surv"] for r in rows]
    res = dict(tag=a.tag, task=a.task, checkpoint=a.checkpoint, per_bucket=K, walk_s=a.walk_s, vx=a.vx,
               overrides=a.set, D90_ms=crossing(xs, ys, 0.9), D50_ms=crossing(xs, ys, 0.5), rows=rows)
    out = Path(f"logs/t4/latsweep/sweep_{a.tag}.json"); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(f"[LATSWEEP] {a.tag} D90={res['D90_ms']} D50={res['D50_ms']}")
    for r in rows:
        print("[LATSWEEP] " + " ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items()))


if __name__ == "__main__":
    main(); app.close()
