"""Servo backlash / speed sweep on the CURRENT Track 4 policy (2026-11-20).

Replaces track1/scripts/rsl_rl/backlash_sweep.py for the portfolio claim. That sweep ran the Track 1
champion on the old proxy (scalar deadband + slew cap), one pass per cell. This one runs a Track 4
checkpoint on the `servo_model="physical"` MG90S model, where

    gear lash half-width = _deadband_rad * phys_play_scale     (_deadband_rad = bench backlash)
    no-load speed        = phys_no_load_speed * (_servo_speed / _bench_speed)

so scaling `_deadband_rad` and `_servo_speed` by a factor k scales every joint's lash / speed by k
around its OWN bench value. Training draws each joint +-BENCH_SPREAD around that value; here the
spread is switched off and every joint sits exactly at bench x k, so a row is "the whole robot's
servos are k times the measured ones". No retraining.

Everything else (pushes, delay, friction, COM, IMU noise...) stays at the training distribution.
Metric per (cell, seed): reset all envs, run one full episode length, and count the envs whose
FIRST episode ended by termination (tilt / torso contact) rather than time-out.

    python scripts/rsl_rl/t4_servo_sweep.py --task PLEN-Track4-Walk-Slow-v0 \
        --checkpoint /abs/model_19999.pt --num_envs 2048 --seeds 0,1,2 --headless \
        env.push_curriculum_start=1.0
"""

import argparse
import json
import sys

from isaaclab.app import AppLauncher

import cli_args  # isort: skip

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="PLEN-Track4-Walk-Slow-v0")
parser.add_argument("--agent", type=str, default="rsl_rl_cfg_entry_point")
parser.add_argument("--num_envs", type=int, default=2048)
parser.add_argument("--backlash_scales", type=str, default="0.5,1.0,1.5,2.0,3.0")
parser.add_argument("--speed_scales", type=str, default="1.25,0.75,0.5,0.35")
parser.add_argument("--delays_ms", type=str, default="",
                    help="fixed transport delay [ms] per cell (training draws 17.1-27.7 per episode); empty = skip")
parser.add_argument("--seeds", type=str, default="0,1,2")
parser.add_argument("--cmd_frac", type=float, default=0.89,
                    help="forward command as a fraction of command_lin_vel_x_range[1]")
parser.add_argument("--out_json", type=str, default=None)
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch

from isaaclab.envs import DirectRLEnvCfg
from isaaclab.utils.assets import retrieve_file_path
from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg, RslRlVecEnvWrapper
from isaaclab_tasks.utils.hydra import hydra_task_config
from rsl_rl.runners import OnPolicyRunner
import PLEN_ISSAC.tasks  # noqa: F401


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: DirectRLEnvCfg, agent_cfg: RslRlBaseRunnerCfg):
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    cmd_max = env_cfg.command_lin_vel_x_range[1]
    target = args_cli.cmd_frac * cmd_max
    env_cfg.command_lin_vel_x_range = (target, target)
    env_cfg.command_lin_vel_y_range = (0.0, 0.0)
    env_cfg.command_ang_vel_z_range = (0.0, 0.0)
    env_cfg.cmd_curriculum_frozen = True
    env_cfg.cmd_curriculum_init = 1.0

    if args_cli.delays_ms:
        # the delay ring buffer is sized at construction; widen it so the longest cell fits
        need = int(round(max(float(x) for x in args_cli.delays_ms.split(","))))
        env_cfg.system_delay_max_steps = max(need, env_cfg.system_delay_max_steps)

    env = gym.make(args_cli.task, cfg=env_cfg)
    u = env.unwrapped
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    assert u.cfg.mg90s_hifi and u.cfg.hifi.servo_model == "physical", "expects the physical servo model"

    resume_path = retrieve_file_path(args_cli.checkpoint)
    print(f"[sweep] checkpoint: {resume_path}", flush=True)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(resume_path)
    policy = runner.get_inference_policy(device=u.device)
    policy_nn = runner.alg.policy

    # -- override: after the env's own per-episode draw, pin lash / speed to bench x k --
    scale = {"db": 1.0, "sp": 1.0, "delay_steps": None}
    orig_reset_idx = u._reset_idx

    def _reset_idx(env_ids):
        orig_reset_idx(env_ids)
        ids = env_ids if env_ids is not None else slice(None)
        u._deadband_rad[ids] = u._bench_backlash * scale["db"]
        u._servo_speed[ids] = u._bench_speed * scale["sp"]
        if scale["delay_steps"] is not None:
            u._delay_steps[ids] = scale["delay_steps"]

    u._reset_idx = _reset_idx

    horizon = int(u.max_episode_length)
    med_bl = float(u._bench_backlash.median())
    med_sp = float(u._bench_speed.median())
    print(f"[sweep] cmd {target:.4f} m/s, {args_cli.num_envs} envs, horizon {horizon} steps "
          f"({horizon * u.step_dt:.1f} s), push scale {u._push_curriculum_scale:.2f}", flush=True)
    print(f"[sweep] bench median backlash {med_bl:.4f} rad, adopted speed median {med_sp:.2f} rad/s",
          flush=True)

    _f = lambda a: [float(x) for x in a.split(",")] if a else []
    cells = [("backlash", k, 1.0, None) for k in _f(args_cli.backlash_scales)]
    cells += [("speed", 1.0, k, None) for k in _f(args_cli.speed_scales)]
    cells += [("delay", 1.0, 1.0, d) for d in _f(args_cli.delays_ms)]
    seeds = [int(s) for s in args_cli.seeds.split(",")]
    results = []

    with torch.inference_mode():
        for axis, kdb, ksp, dms in cells:
            for seed in seeds:
                scale["db"], scale["sp"] = kdb, ksp
                scale["delay_steps"] = None if dms is None else int(round(dms * 1e-3 / u.physics_dt))
                torch.manual_seed(seed)
                obs, _ = env.reset()
                policy_nn.reset(torch.ones(u.num_envs, dtype=torch.bool, device=u.device))
                n = u.num_envs
                done_once = torch.zeros(n, dtype=torch.bool, device=u.device)
                fell = torch.zeros(n, dtype=torch.bool, device=u.device)
                surv_steps = torch.zeros(n, device=u.device)
                vel_sum = torch.zeros(n, device=u.device)
                for _ in range(horizon):
                    actions = policy(obs)
                    obs, _, dones, extras = env.step(actions)
                    policy_nn.reset(dones)
                    d = dones.bool()
                    to = extras.get("time_outs", torch.zeros_like(d)).bool()
                    live = ~done_once
                    surv_steps += live.float()
                    vel_sum += torch.where(live & ~d, u.robot.data.root_lin_vel_b[:, 0], 0.0)
                    fell |= live & d & ~to
                    done_once |= d
                fall_pct = 100.0 * fell.float().mean().item()
                surv_s = (surv_steps * u.step_dt).mean().item()
                vx = (vel_sum.sum() / surv_steps.sum().clamp(min=1)).item()
                row = dict(axis=axis, backlash_scale=kdb, speed_scale=ksp, seed=seed,
                           backlash_median_rad=med_bl * kdb, speed_median_rad_s=med_sp * ksp,
                           transport_delay_ms=dms, fall_pct=fall_pct, mean_survival_s=surv_s, mean_vx=vx, n_envs=n)
                results.append(row)
                print(f"[sweep] {axis:8s} db x{kdb:<4} sp x{ksp:<4} delay {dms} ms seed {seed}  "
                      f"fall {fall_pct:6.2f}%  survive {surv_s:5.2f} s  vx {vx:+.4f} m/s", flush=True)

    if args_cli.out_json:
        with open(args_cli.out_json, "w") as f:
            json.dump(dict(checkpoint=resume_path, cmd_m_s=target, horizon_steps=horizon,
                           results=results), f, indent=1)
        print(f"[sweep] wrote {args_cli.out_json}", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
