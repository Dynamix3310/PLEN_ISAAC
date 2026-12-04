"""Policy rollout probe: survival, forward travel, and the per-joint command/response table.

HISTORY, so the filename is not misleading: this was the residual A/B probe. Its --mode A/B paths
(reference-only and policy-only playback) and --arm_amp knob were DELETED on 2026-07-28 together
with the residual action space itself (TRACK2_PLAN.md v2, Stage A2) -- there is no reference gait
to zero out any more, so the A/B question no longer has a meaning. What survives is the part that
was always about measuring the ROBOT rather than the residual split: --joint_stats, --pin_air and
--hip_roll_limit.

`--joint_stats` is the tool Stage B's actuator-network gate is read with: it prints per-joint
command span, position span, pos/cmd, mean/max torque and saturation fraction, in the same fields
and order as the main line's play.py --joint_stats, so sim and robot tables can be laid side by
side. The Stage B target is mean pos/cmd = 1.19 +- 0.10 against today's 0.77.

TRAP (TRACK2_PLAN.md Stage B): --pin_air 0.16 is NOT hung up -- 0.16 m is standing height and the
feet stay on the floor. Use --pin_air 0.30.

One run per process (one Isaac sim context per process, same rule as track2_smoke.py). Forces every
env to a fixed forward command. Push DR is left on the training default; pass --no_push to isolate
from disturbances.

Usage (from the worktree, PYTHONPATH set):
  python -u scripts/track2_residual_ab_probe.py --checkpoint <abs.pt> \
      [--num_envs 64] [--steps 600] [--cmd_vx 0.04] [--no_push] [--pin_air 0.30] \
      [--joint_stats 2500] [--device cuda]
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", type=str, required=True, help="absolute path to model_*.pt")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--steps", type=int, default=600, help="control steps (100 Hz), 600 = 6 s")
parser.add_argument("--cmd_vx", type=float, default=0.04, help="forced forward command [m/s]")
parser.add_argument("--no_push", action="store_true", help="disable push_robot DR during the probe")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--gui", action="store_true", help="show the viewer (default headless)")
parser.add_argument(
    "--pin_air",
    type=float,
    default=0.0,
    help="if >0, hold every robot's base pinned at this height [m] each step, so joint motion can be "
    "inspected without the robot falling (kills the falling artifact). Use 0.30 for a genuinely "
    "hung-up robot -- 0.16 is standing height and the feet stay on the floor.",
)
parser.add_argument(
    "--hip_roll_limit",
    type=float,
    default=-1.0,
    help="if >=0, override BOTH hip-roll position limits to (-x, +x) rad for this run only "
    "(TRACK2_SIM2REAL.md 1e; spec value 0.55). Default -1 = leave the USD's own limits in place, "
    "which since 2026-07-27 are ALREADY the symmetric +-0.55 rad ones. Changes checkpoint "
    "semantics -- see the cfg field's comment.",
)
parser.add_argument(
    "--joint_stats",
    type=int,
    default=0,
    help="if >0, accumulate per-joint stats on env 0 over this many policy steps, print them, and "
    "exit early. Same fields and semantics as the main line's play.py --joint_stats so the numbers "
    "are directly comparable to TRACK2_SIM2REAL.md section 6.1 -- but over 16 joints, not 12.",
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = not args_cli.gui

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch  # noqa: E402
import gymnasium as gym  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import PLEN_ISSAC.tasks  # noqa: F401,E402
from PLEN_ISSAC.tasks.direct.plen_track2 import plen_track2_env_cfg as t2cfg  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from PLEN_ISSAC.tasks.direct.plen_track2.agents.rsl_rl_ppo_cfg import (  # noqa: E402
    PPORunnerCfg,
)


def main():
    cfg = t2cfg.PlenTrack2EnvCfg()
    cfg.scene.num_envs = args_cli.num_envs
    cfg.sim.device = args_cli.device
    cfg.seed = args_cli.seed

    # Force every env to a fixed forward walk: freeze the command curriculum at full and pin the
    # sampled range to a single vx, so every env is measured under the same command.
    cfg.command_lin_vel_x_range = (args_cli.cmd_vx, args_cli.cmd_vx)
    cfg.command_lin_vel_y_range = (0.0, 0.0)
    cfg.command_ang_vel_z_range = (0.0, 0.0)
    cfg.cmd_curriculum_init = 1.0
    cfg.cmd_curriculum_min = 1.0
    cfg.cmd_curriculum_frozen = True

    if args_cli.no_push:
        cfg.events.push_robot = None

    if args_cli.hip_roll_limit >= 0.0:
        cfg.hip_roll_limit_override = args_cli.hip_roll_limit

    if args_cli.gui:
        # IsaacLab's default viewer eye is (7.5, 7.5, 7.5) looking at the origin. PLEN is 0.16 m
        # tall, so at that distance it is a few pixels of grey and the window reads as empty. Frame
        # env 0 from the FRONT (+x, robot walks toward -x... it walks +x, so sit ahead of it and
        # slightly above) close enough that hip roll -- a lateral motion -- is actually legible.
        cfg.viewer.eye = (0.55, -0.55, 0.45)
        cfg.viewer.lookat = (0.0, 0.0, max(0.10, args_cli.pin_air * 0.7))

    env = gym.make("PLEN-Track2-Flat-v0", cfg=cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=None)

    agent_cfg = PPORunnerCfg()
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=args_cli.device)
    runner.load(args_cli.checkpoint)
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    plen = env.unwrapped
    dev = plen.device
    n = args_cli.num_envs

    # Air-pin target pose: env origin + [0,0,pin_air], identity quat, zero velocity. Written every
    # step so the base never falls -- lets the reference-driven joints be judged on their own.
    pin_pose = None
    pin_vel = None
    if args_cli.pin_air > 0.0:
        origins = plen.scene.env_origins  # (N,3)
        pin_pose = torch.zeros(n, 7, device=dev)
        pin_pose[:, :3] = origins + torch.tensor([0.0, 0.0, args_cli.pin_air], device=dev)
        pin_pose[:, 3] = 1.0  # w=1 identity quat
        pin_vel = torch.zeros(n, 6, device=dev)

    obs, _ = env.reset()
    start_x = plen.robot.data.root_pos_w[:, 0].clone()
    ever_terminated = torch.zeros(n, dtype=torch.bool, device=dev)
    # forward travel accumulated only while an env is still on its FIRST life (before any reset),
    # so a mid-probe respawn can't inflate distance.
    alive = torch.ones(n, dtype=torch.bool, device=dev)
    travel = torch.zeros(n, device=dev)
    prev_x = start_x.clone()

    # --joint_stats accumulators (env 0 only, matching the main line's play.py so the two tables
    # can be read side by side). All indexed by _ctrl_dof_idx = the 16 controlled joints.
    st_n = 0
    st_cmd_lo = st_cmd_hi = st_pos_lo = st_pos_hi = None
    st_tau_sum = st_tau_max = st_sat = None
    idx = plen._ctrl_dof_idx

    for _ in range(args_cli.steps):
        with torch.inference_mode():
            act = policy(obs)
        obs, _, dones, _ = env.step(act)
        if pin_pose is not None:
            plen.robot.write_root_pose_to_sim(pin_pose)
            plen.robot.write_root_velocity_to_sim(pin_vel)

        if args_cli.joint_stats > 0:
            _tgt = plen._target_joint_pos[0].detach().cpu().clone()
            _act = plen.robot.data.joint_pos[0, idx].detach().cpu().clone()
            _tau = plen.robot.data.applied_torque[0, idx].detach().cpu().abs()
            _elim = plen.robot.data.joint_effort_limits[0, idx].detach().cpu().abs()
            if st_cmd_lo is None:
                st_cmd_lo, st_cmd_hi = _tgt.clone(), _tgt.clone()
                st_pos_lo, st_pos_hi = _act.clone(), _act.clone()
                st_tau_sum = torch.zeros_like(_tau)
                st_tau_max = torch.zeros_like(_tau)
                st_sat = torch.zeros_like(_tau)
            st_cmd_lo = torch.minimum(st_cmd_lo, _tgt)
            st_cmd_hi = torch.maximum(st_cmd_hi, _tgt)
            st_pos_lo = torch.minimum(st_pos_lo, _act)
            st_pos_hi = torch.maximum(st_pos_hi, _act)
            st_tau_sum += _tau
            st_tau_max = torch.maximum(st_tau_max, _tau)
            st_sat += (_tau >= 0.99 * _elim).float()
            st_n += 1
            if st_n >= args_cli.joint_stats:
                cs = (st_cmd_hi - st_cmd_lo)
                ps = (st_pos_hi - st_pos_lo)
                _lim = plen.robot.data.joint_pos_limits[0, idx, :].detach().cpu()
                # Print the ORDER. find_joints(preserve_order=True) is supposed to hand back
                # CTRL_JOINT_NAMES, but a silently permuted column is the single easiest way to
                # compare a knee against a hip and conclude the sim is broken.
                _names = [plen.robot.data.joint_names[i] for i in idx]
                _f = lambda t: " ".join("%.3f" % v for v in t.tolist())  # noqa: E731
                print("[JOINT_STATS] %d steps = %.1f s of policy time, pin_air=%s hip_roll_limit=%s"
                      % (st_n, st_n * plen.step_dt, args_cli.pin_air,
                         "usd" if args_cli.hip_roll_limit < 0 else "%.3f" % args_cli.hip_roll_limit))
                print("[JOINT_STATS] order:   " + " ".join(_names))
                print("[JOINT_STATS] lim lo:  " + _f(_lim[:, 0]))
                print("[JOINT_STATS] lim hi:  " + _f(_lim[:, 1]))
                print("[JOINT_STATS] cmd lo:  " + _f(st_cmd_lo))
                print("[JOINT_STATS] cmd hi:  " + _f(st_cmd_hi))
                print("[JOINT_STATS] pos lo:  " + _f(st_pos_lo))
                print("[JOINT_STATS] pos hi:  " + _f(st_pos_hi))
                print("[JOINT_STATS] cmd span:" + _f(cs))
                print("[JOINT_STATS] pos span:" + _f(ps))
                print("[JOINT_STATS] pos/cmd: " + _f(ps / cs.clamp_min(1e-6)))
                print("[JOINT_STATS] |tau|mean " + " ".join("%.4f" % v for v in st_tau_sum.div(st_n).tolist()))
                print("[JOINT_STATS] |tau| max " + " ".join("%.4f" % v for v in st_tau_max.tolist()))
                print("[JOINT_STATS] sat frac: " + " ".join("%.2f" % v for v in st_sat.div(st_n).tolist())
                      + "   (fraction of steps at >=99% of the effort limit)")
                break
        dones = dones.to(dev).bool()
        cur_x = plen.robot.data.root_pos_w[:, 0]
        travel = torch.where(alive, travel + (cur_x - prev_x), travel)
        prev_x = cur_x.clone()
        ever_terminated |= dones
        alive &= ~dones

    survived = (~ever_terminated)
    surv_rate = survived.float().mean().item()
    # forward travel of the envs that never fell (the meaningful walkers)
    if survived.any():
        surv_travel = travel[survived].mean().item()
    else:
        surv_travel = float("nan")
    all_travel = travel.mean().item()

    print(
        f"[PROBE] ckpt={args_cli.checkpoint.split('/')[-1]} "
        f"n={n} steps={args_cli.steps} cmd_vx={args_cli.cmd_vx} push={'off' if args_cli.no_push else 'on'} "
        f"| survival={surv_rate:.3f} survivor_fwd_travel_m={surv_travel:.4f} all_fwd_travel_m={all_travel:.4f}"
    )

    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
