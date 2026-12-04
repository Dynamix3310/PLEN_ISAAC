#!/usr/bin/env python3
"""Track 4 (2026-11-17): which sim-vs-robot gap makes the SIM robot fall the way the REAL one did?

On hardware (2026-11-16) the stage-2 student fell in ~5 / 14 / 14 s with nobody pushing it. In sim
the same policy survives FULL pushes for ~35 s between falls. So some difference between the two
worlds is worth more than a full-strength shove, and nobody has measured which.

This probe turns the pushes OFF (the robot was not pushed) and adds, one block of envs at a time,
the discrepancies the robot is known or suspected to have. Every block shares one process, one
policy and one command distribution, so the blocks differ ONLY in the injected gap:

  as trained        arms free (the sim the policy was trained in)
  arms locked       the MCU parks the four arm servos at the default pose -- TRUE on the robot today
  speed x0.7        motor no-load speed (gate 2026-11-17: sim small-step speed is +40..90 % on 4 joints)
  stall x0.7        stall torque, on top of the per-episode 0.8-1.0 battery derate
  sag x0.8          speed AND torque together: what a 19 % rail sag does to a DC motor
  delay +15 / -10   transport latency [ms] (gate: sim total lag is 12-17 ms LONGER on 5 joints)
  IMU +5 / -5 deg   torso IMU pitch misalignment (robot standing still reads 7-12 deg; run median +4.7)
  zero +-3 deg      per-joint servo zero error, fixed per env (horn spline + hand-set default_deg)
  combo             moderate everything at once

All blocks except the first have the arms locked, because that is the deployed condition.

  python -u scripts/t4_gap_probe.py --headless --device cuda --task PLEN-Track4-Walk-Smooth-v0 \
      --checkpoint <ckpt> [--slew 0.1] [--push 1.0]
"""
import argparse
import math

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--task", default="PLEN-Track4-Walk-StudentFT-v0")
parser.add_argument("--per_group", type=int, default=96)
parser.add_argument("--steps", type=int, default=3000)
parser.add_argument("--slew", type=float, default=0.0, help="target slew limit [rad/step], 0 = off")
parser.add_argument("--push", type=float, default=0.0, help="push curriculum scale, 0 = no pushes")
parser.add_argument("--com_x_mm", type=str, default="", help="lo,hi: restrict the WHOLE-BODY fore-aft COM draw [mm]")
parser.add_argument("--seed", type=int, default=7)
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
import PLEN_ISSAC.tasks.direct.plen_track2.plen_track2_env as envmod  # noqa: E402

torch.backends.cudnn.allow_tf32 = False

FRAME = 42  # proprio frame width; torso accel / gyro / gravity triplets start at 3 / 6 / 9

# name, arms locked, speed scale, stall scale, delay add [ms], imu pitch [deg] (None = random sign of
# the magnitude in imu_mag), imu_mag, zero offset half-width [deg]
GROUPS = [
    dict(name="as trained (arms free)", lock=False),
    dict(name="arms locked  [deploy base]"),
    dict(name="base + motor speed x0.7", speed=0.7),
    dict(name="base + stall torque x0.7", stall=0.7),
    dict(name="base + rail sag (both x0.8)", speed=0.8, stall=0.8),
    dict(name="base + delay +15 ms", delay=15),
    dict(name="base + delay -10 ms", delay=-10),
    dict(name="base + IMU pitch +5 deg", imu=5.0),
    dict(name="base + IMU pitch -5 deg", imu=-5.0),
    dict(name="base + joint zero +-3 deg", zero=3.0),
    dict(name="base + combo (x0.85, +10ms, IMU+-3, zero+-2)", speed=0.85, stall=0.85, delay=10, imu_rand=3.0, zero=2.0),
]


def main():
    torch.manual_seed(args_cli.seed)
    mod, cls = gym.spec(args_cli.task).kwargs["env_cfg_entry_point"].split(":")
    cfg = getattr(importlib.import_module(mod), cls)()
    G = len(GROUPS)
    n = args_cli.per_group
    N = G * n
    cfg.scene.num_envs = N
    cfg.sim.device = args_cli.device
    cfg.seed = args_cli.seed
    if args_cli.push > 0.0:
        cfg.push_curriculum_start = float(args_cli.push)
    else:
        cfg.push_curriculum_start = 0.0
        cfg.push_curriculum_iters = 10**9
    if args_cli.slew > 0.0:
        cfg.target_slew_rad = float(args_cli.slew)
    if args_cli.com_x_mm:
        # 0.431 mm of whole-body COM per mm of range (torso + battery carry 43.1 % of the mass)
        lo, hi = (float(v) for v in args_cli.com_x_mm.split(","))
        cfg.events.com_displacement.params["com_range"]["x"] = (lo * 1e-3 / 0.431, hi * 1e-3 / 0.431)
        print(f"[GAP] whole-body COM x draw restricted to {lo:+.0f}..{hi:+.0f} mm", flush=True)
    agent_cfg = load_cfg_from_registry(args_cli.task, "rsl_rl_cfg_entry_point")
    env = RslRlVecEnvWrapper(gym.make(args_cli.task, cfg=cfg), clip_actions=getattr(agent_cfg, "clip_actions", None))
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=args_cli.device)
    runner.load(args_cli.checkpoint)
    policy = runner.get_inference_policy(device=env.unwrapped.device)
    u = env.unwrapped
    dev = u.device
    assert u._phys, "this probe scales the physical servo model; the task does not use it"

    gid = torch.arange(N, device=dev) // n
    names = [u.robot.data.joint_names[i] for i in u._ctrl_dof_idx]
    arm_idx = torch.tensor([k for k, nm in enumerate(names) if "shoulder" in nm], device=dev)
    leg_idx = torch.tensor([k for k, nm in enumerate(names) if "shoulder" not in nm], device=dev)
    assert len(arm_idx) == 4 and len(leg_idx) == 12, names

    lock = torch.zeros(N, dtype=torch.bool, device=dev)
    s_speed = torch.ones(N, 1, device=dev)
    s_stall = torch.ones(N, 1, device=dev)
    d_add = torch.zeros(N, dtype=torch.long, device=dev)
    imu = torch.zeros(N, device=dev)
    zero = torch.zeros(N, len(names), device=dev)
    for g, spec in enumerate(GROUPS):
        m = gid == g
        lock[m] = spec.get("lock", True)
        s_speed[m] = spec.get("speed", 1.0)
        s_stall[m] = spec.get("stall", 1.0)
        d_add[m] = int(round(spec.get("delay", 0) * 1e-3 / u.physics_dt))
        if "imu" in spec:
            imu[m] = math.radians(spec["imu"])
        if "imu_rand" in spec:
            sign = torch.where(torch.rand(int(m.sum()), device=dev) < 0.5, -1.0, 1.0)
            imu[m] = math.radians(spec["imu_rand"]) * sign
        if "zero" in spec:
            w = math.radians(spec["zero"])
            z = (torch.rand(int(m.sum()), len(leg_idx), device=dev) * 2.0 - 1.0) * w
            zz = torch.zeros(int(m.sum()), len(names), device=dev)
            zz[:, leg_idx] = z
            zero[m] = zz
    lock_ids = torch.nonzero(lock).squeeze(-1)

    # -- servo: scale stall torque and no-load speed per env, at the model's own call site --
    orig_phys = envmod.mg90s_physical_step

    def phys(q, qd, cmd, theta_m, omega_m, duty, latch, *, stall, omega0, **kw):
        return orig_phys(q, qd, cmd, theta_m, omega_m, duty, latch,
                         stall=stall * s_stall, omega0=omega0 * s_speed, **kw)

    envmod.mg90s_physical_step = phys

    # -- arms: the env's own arm-lock semantics (override the TARGET, leave the action alone) --
    orig_pre = u._pre_physics_step

    def pre(actions):
        orig_pre(actions)
        u._target_joint_pos[lock_ids.unsqueeze(1), arm_idx.unsqueeze(0)] = \
            u._default_ctrl_joint_pos[lock_ids.unsqueeze(1), arm_idx.unsqueeze(0)]

    u._pre_physics_step = pre

    # -- transport delay: shift the per-episode draw --
    orig_reset = u._reset_idx
    max_delay = int(u.cfg.system_delay_max_steps)

    def reset_idx(env_ids):
        orig_reset(env_ids)
        ids = torch.arange(N, device=dev) if env_ids is None else env_ids
        u._delay_steps[ids] = torch.clamp(u._delay_steps[ids] + d_add[ids], 0, max_delay)

    u._reset_idx = reset_idx

    # -- servo zero error: the target is default + scale * action, so shift the default --
    u._default_ctrl_joint_pos = u._default_ctrl_joint_pos.clone() + zero

    # -- torso IMU pitch misalignment: rotate the three torso triplets the policy reads --
    c_imu, s_imu = torch.cos(imu), torch.sin(imu)

    def rot(fr, c, s):
        for a in (3, 6, 9):
            x = fr[..., a].clone()
            z = fr[..., a + 2].clone()
            fr[..., a] = c * x - s * z
            fr[..., a + 2] = s * x + c * z

    def bias_obs(obs):
        out = obs.clone()
        for k in list(out.keys()):
            t = out[k]
            D = t.shape[-1]
            if D >= FRAME and D <= 102:
                fr = t[:, :FRAME].clone()
                rot(fr, c_imu, s_imu)
                t[:, :FRAME] = fr
            elif D % FRAME == 0:
                v = t.reshape(N, -1, FRAME).clone()
                rot(v, c_imu.unsqueeze(1), s_imu.unsqueeze(1))
                t[:] = v.reshape(N, -1)
            out[k] = t
        return out

    feet = u._feet_body_ids
    with torch.inference_mode():
        env.reset()
        obs = bias_obs(env.get_observations())
    print(f"[GAP] task {args_cli.task}  envs {N} = {G} blocks x {n}  steps {args_cli.steps}  "
          f"push {args_cli.push}  slew {args_cli.slew}  delay draw now "
          f"{int(u._delay_steps.min())}-{int(u._delay_steps.max())} ms  obs keys "
          f"{ {k: tuple(obs[k].shape) for k in obs.keys()} }", flush=True)

    falls = torch.zeros(G, device=dev)
    first_done = torch.zeros(N, dtype=torch.bool, device=dev)
    first_fell = torch.zeros(N, dtype=torch.bool, device=dev)
    first_len = torch.zeros(N, device=dev)
    tilt_sum = torch.zeros(G, device=dev)
    gx_sum = torch.zeros(G, device=dev)
    ss_walk = torch.zeros(G, device=dev)
    ss_stand = torch.zeros(G, device=dev)
    n_walk = torch.zeros(G, device=dev)
    n_stand = torch.zeros(G, device=dev)
    vx_sum = torch.zeros(G, device=dev)
    cmd_sum = torch.zeros(G, device=dev)
    drift_stand = torch.zeros(G, device=dev)
    cnt = 0
    onehot = torch.nn.functional.one_hot(gid, G).float()          # (N, G)

    for t in range(args_cli.steps):
        with torch.inference_mode():
            a = policy(obs)
            ep_len_before = u.episode_length_buf.clone()
            obs, _, dones, extras = env.step(a)
            obs = bias_obs(obs)
            term = u.reset_terminated.clone()
            tout = u.reset_time_outs.clone()
            falls += onehot.T @ term.float()
            ended = (term | tout) & ~first_done
            first_fell |= ended & term
            first_len = torch.where(ended, (ep_len_before + 1).float() * u.step_dt, first_len)
            first_done |= ended
            if t >= 100:
                g = u.robot.data.projected_gravity_b
                tilt = torch.atan2(g[:, :2].norm(dim=-1), -g[:, 2])
                tilt_sum += onehot.T @ tilt
                gx_sum += onehot.T @ g[:, 0]
                inc = (u.contact_sensor.data.current_contact_time[:, feet] > 0.0).float().sum(1)
                st = u._stand_env.float()
                wk = 1.0 - st
                ss = (inc == 1).float()
                ss_walk += onehot.T @ (ss * wk)
                ss_stand += onehot.T @ (ss * st)
                n_walk += onehot.T @ wk
                n_stand += onehot.T @ st
                vb = u.robot.data.root_lin_vel_b
                vx_sum += onehot.T @ (vb[:, 0] * wk)
                cmd_sum += onehot.T @ (u._commands[:, 0] * wk)
                drift_stand += onehot.T @ (vb[:, :2].norm(dim=-1) * st)
                cnt += 1

    env_min = n * args_cli.steps * u.step_dt / 60.0
    print(f"[GAP] {'block':46s} {'falls/min':>9s} {'1st ep fell':>11s} {'median t':>8s} {'tilt':>6s} "
          f"{'g_x':>7s} {'walk vx/cmd':>15s} {'1-foot walk':>11s} {'1-foot stand':>12s} {'stand drift':>11s}")
    for gi, spec in enumerate(GROUPS):
        m = gid == gi
        fell = first_fell[m]
        done = first_done[m]
        frac = float(fell.float().mean())
        lens = first_len[m][fell]
        med = float(lens.median()) if lens.numel() else float("nan")
        nw = max(float(n_walk[gi]), 1.0)
        ns = max(float(n_stand[gi]), 1.0)
        print(f"[GAP] {spec['name']:46s} {float(falls[gi]) / env_min:9.2f} {100 * frac:10.0f}% {med:7.1f}s "
              f"{math.degrees(float(tilt_sum[gi]) / (cnt * n)):5.1f}d {float(gx_sum[gi]) / (cnt * n):+7.3f} "
              f"{float(vx_sum[gi]) / nw:+.3f}/{float(cmd_sum[gi]) / nw:+.3f} "
              f"{100 * float(ss_walk[gi]) / nw:10.1f}% {100 * float(ss_stand[gi]) / ns:11.1f}% "
              f"{float(drift_stand[gi]) / ns:10.3f}", flush=True)
    print("[GAP] DONE", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    app.close()
