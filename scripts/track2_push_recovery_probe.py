"""D15 / plan A1 acceptance probe: does the robot CATCH-STEP after a shove, or just lean?

A1 is explicit that reward curves are not evidence for D15. The acceptance test is kinematic:

    after a lateral velocity impulse, the next foot placement must move OUTWARD in the push
    direction within ~1 s. Torso tilt with an unchanged stride = still leaning = D15 failed.

So this script applies a *controlled* lateral impulse (not the random DR one) at a fixed time and
measures, per env:

  * `lateral_step_m`  -- signed lateral displacement of the next touchdown foot, measured in the
    base frame along the push direction, relative to that same foot's pre-push lateral position.
    POSITIVE = the foot moved outward into the push, i.e. a catch-step.
  * `torso_lean_deg`  -- peak torso roll toward the push over the recovery window. Large lean with
    ~zero step is the documented failure mode.
  * `survived`        -- did the env stay up for the whole window.
  * `settle_s`        -- time until |lateral base velocity| falls back under a threshold.

2026-07-28: every D15 number this probe ever produced is VOID. The push curriculum divided by the
wrong constant (83x too slow), so all four D15 runs were graded at a dv 2-3x larger than the one
they were ever trained on -- do NOT compare against survival 0.828 / 0.719 / 0.625 or
`lateral_step_m` 0.0094-0.0120. The Stage D acceptance bar is absolute: `lateral_step_m` >= 0.024 m
at dv 0.2 (the capture point dv/omega), and the acceptance dv must never exceed the trained dv.

Usage (from the worktree, PYTHONPATH set):
  python -u scripts/track2_push_recovery_probe.py --checkpoint <abs.pt> \
      [--dv 0.2] [--num_envs 64] [--device cuda]
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--dv", type=float, default=0.2, help="lateral impulse [m/s], +y in base frame")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--settle_steps", type=int, default=150, help="control steps to watch after the push")
parser.add_argument("--warmup_steps", type=int, default=250, help="steps of walking before the push")
parser.add_argument("--cmd_vx", type=float, default=0.04)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--gui", action="store_true")
parser.add_argument(
    "--hip_roll_limit",
    type=float,
    default=-1.0,
    help="if >=0, override BOTH hip-roll position limits to (-x, +x) rad for this run only "
    "(TRACK2_SIM2REAL.md 1e; spec 0.55). Default -1 = keep the USD's one-sided 0.15 rad abduction "
    "stop. Abduction is the whole motion of a lateral catch-step, so this directly bounds "
    "lateral_step_m.",
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = not args_cli.gui

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch  # noqa: E402
import math  # noqa: E402
import gymnasium as gym  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import PLEN_ISSAC.tasks  # noqa: F401,E402
from PLEN_ISSAC.tasks.direct.plen_track2 import plen_track2_env_cfg as t2cfg  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from PLEN_ISSAC.tasks.direct.plen_track2.agents.rsl_rl_ppo_cfg import PPORunnerCfg  # noqa: E402


def main():
    cfg = t2cfg.PlenTrack2EnvCfg()
    cfg.scene.num_envs = args_cli.num_envs
    cfg.sim.device = args_cli.device
    cfg.seed = args_cli.seed
    # steady forward walk, no stand fraction -- the shove must land on a walking robot
    cfg.command_lin_vel_x_range = (args_cli.cmd_vx, args_cli.cmd_vx)
    cfg.command_lin_vel_y_range = (0.0, 0.0)
    cfg.command_ang_vel_z_range = (0.0, 0.0)
    cfg.cmd_curriculum_init = 1.0
    cfg.cmd_curriculum_min = 1.0
    cfg.cmd_curriculum_frozen = True
    # the DR push must be OFF: this probe applies its own controlled impulse
    cfg.events.push_robot = None

    if args_cli.hip_roll_limit >= 0.0:
        cfg.hip_roll_limit_override = args_cli.hip_roll_limit

    env = gym.make("PLEN-Track2-Flat-v0", cfg=cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=None)

    agent_cfg = PPORunnerCfg()
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=args_cli.device)
    runner.load(args_cli.checkpoint)
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    plen = env.unwrapped
    dev = plen.device
    n = args_cli.num_envs
    dt = plen.step_dt

    def base_frame_lateral(pos_w):
        """Lateral (+y) component of a world position, expressed in the base yaw frame."""
        qw, qx, qy, qz = plen.robot.data.root_quat_w.unbind(-1)
        yaw = torch.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        left = torch.stack((-torch.sin(yaw), torch.cos(yaw)), dim=1)  # (N,2) base +y in world
        rel = pos_w[:, :2] - plen.robot.data.root_pos_w[:, :2]
        return torch.sum(rel * left, dim=1)

    obs, _ = env.reset()
    for _ in range(args_cli.warmup_steps):
        with torch.inference_mode():
            obs, _, _, _ = env.step(policy(obs))

    alive = torch.ones(n, dtype=torch.bool, device=dev)
    # pre-push lateral position of each foot in the base frame
    feet_w = plen.robot.data.body_pos_w[:, plen._feet_body_ids_robot, :]
    pre_lat = torch.stack([base_frame_lateral(feet_w[:, 0]), base_frame_lateral(feet_w[:, 1])], dim=1)

    # -- the controlled shove: +y (left) in the base frame, same magnitude for every env
    qw, qx, qy, qz = plen.robot.data.root_quat_w.unbind(-1)
    yaw = torch.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
    push_dir_w = torch.stack((-torch.sin(yaw), torch.cos(yaw)), dim=1)  # (N,2)
    root_vel = plen.robot.data.root_vel_w.clone()
    root_vel[:, :2] += push_dir_w * args_cli.dv
    plen.robot.write_root_velocity_to_sim(root_vel)

    max_lat_step = torch.full((n,), -1e9, device=dev)
    max_lean = torch.zeros(n, device=dev)
    settle_step = torch.full((n,), float("nan"), device=dev)

    for t in range(args_cli.settle_steps):
        with torch.inference_mode():
            obs, _, dones, _ = env.step(policy(obs))
        alive &= ~dones.to(dev).bool()

        # torso roll toward the push: projected gravity's y component in the base frame
        lean = torch.rad2deg(torch.asin(torch.clamp(plen.robot.data.projected_gravity_b[:, 1], -1.0, 1.0)))
        max_lean = torch.where(alive, torch.maximum(max_lean, lean.abs()), max_lean)

        # outward movement of whichever foot is currently placed furthest into the push direction
        feet_w = plen.robot.data.body_pos_w[:, plen._feet_body_ids_robot, :]
        cur_lat = torch.stack([base_frame_lateral(feet_w[:, 0]), base_frame_lateral(feet_w[:, 1])], dim=1)
        step_out = (cur_lat - pre_lat).max(dim=1).values  # +y = into the push
        max_lat_step = torch.where(alive, torch.maximum(max_lat_step, step_out), max_lat_step)

        lat_vel = torch.sum(plen.robot.data.root_lin_vel_w[:, :2] * push_dir_w, dim=1)
        settled = (lat_vel.abs() < 0.02) & torch.isnan(settle_step) & alive
        settle_step = torch.where(settled, torch.full_like(settle_step, float(t)), settle_step)

    surv = alive.float().mean().item()
    if alive.any():
        lat = max_lat_step[alive].mean().item()
        lean = max_lean[alive].mean().item()
        st = settle_step[alive]
        settle = (st[~torch.isnan(st)] * dt).mean().item() if (~torch.isnan(st)).any() else float("nan")
    else:
        lat = lean = settle = float("nan")

    print(
        f"[PUSH_PROBE] ckpt={args_cli.checkpoint.split('/')[-1]} dv={args_cli.dv} n={n} "
        f"| survival={surv:.3f} lateral_step_m={lat:.4f} torso_lean_deg={lean:.2f} settle_s={settle:.2f}"
    )
    print("[PUSH_PROBE] PASS = lateral_step_m >= 0.024 m at dv 0.2 (capture point), lean not merely "
          "larger, and the GUI verdict agrees. The old D15 baselines are VOID -- see the docstring.")

    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
