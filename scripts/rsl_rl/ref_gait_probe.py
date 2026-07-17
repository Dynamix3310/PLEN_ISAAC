"""Diagnostic: drive PLEN with the PURE imitation reference gait (full amplitude) and show/measure
whether the base translates FORWARD or BACKWARD. If backward, the imitation target itself is a
backward-propelling gait and no forward reward can win.

Replaces the policy with  action = ref[phase] / action_scale  (== a perfect-imitation policy at
full command). Runs with the GUI so it can be eyeballed; also prints mean body-forward velocity
each gait cycle. Launch WITHOUT --headless (needs DISPLAY=:0).
"""

import argparse
import sys

from isaaclab.app import AppLauncher

import cli_args  # isort: skip

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--task", type=str, default="PLEN-Flat-Direct-v0")
parser.add_argument("--agent", type=str, default="rsl_rl_cfg_entry_point")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--reverse", action="store_true", help="time-reverse the reference gait")
parser.add_argument("--hang", action="store_true",
                    help="fix the torso in the air (no falling) and measure the gait's INTENDED "
                         "forward velocity from the stance (lower) foot's backward sweep")
parser.add_argument("--freebase", action="store_true",
                    help="free base, untouched dynamics: measure the reference's true forward "
                         "propulsion as mean body-fwd velocity sampled only while near-upright "
                         "(filters the falling artifact that corrupts the naive open-loop measure)")
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch
import gymnasium as gym

from isaaclab.envs import DirectRLEnvCfg
from isaaclab_tasks.utils.hydra import hydra_task_config
import PLEN_ISSAC.tasks  # noqa: F401


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: DirectRLEnvCfg, agent_cfg):
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = args_cli.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
    env_cfg.rsi_probability = 0.0  # every reset starts clean at default pose / phase 0
    if args_cli.hang:
        # pin the torso in the air: removes balance/falling so the measured foot motion is pure
        # gait kinematics. Raise spawn height so the dangling feet clear the ground.
        env_cfg.robot_cfg.spawn.articulation_props.fix_root_link = True
        env_cfg.robot_cfg.init_state.pos = (0.0, 0.0, 0.30)

    env = gym.make(args_cli.task, cfg=env_cfg)
    u = env.unwrapped
    dt = u.step_dt
    action_scale = u.cfg.action_scale
    cyc_t = u.cfg.gait_cycle_time_s
    spc = max(int(round(cyc_t / dt)), 1)
    n_samples = u._gait_ref_table.shape[0]
    print(f"[probe] dt={dt:.4f} action_scale={action_scale} gait_cycle_s={cyc_t} "
          f"steps/cycle={spc} ref_samples={n_samples}", flush=True)
    print("[probe] driving PURE reference gait (full amplitude). Watch: do the robots translate?",
          flush=True)

    env.reset()
    u._commands[:] = 0.0
    u._commands[:, 0] = 0.15  # forward command context (does not affect direct joint driving)

    vwin = torch.zeros(u.num_envs, device=u.device)
    nwin = 0
    cyc = 0
    # --freebase decisive accumulators: mean body-forward velocity sampled ONLY while the torso is
    # near-upright (projected_gravity_z < -0.95, i.e. tilt < ~18deg). This filters the falling
    # artifact that corrupted the naive open-loop measure (a robot toppling forward/backward reads a
    # large spurious body-fwd velocity that has nothing to do with the gait propelling it). Over many
    # envs and steps this samples the reference's true free-base propulsion during clean execution.
    fb_vsum = 0.0
    fb_n = 0
    with torch.inference_mode():
        while simulation_app.is_running():
            phase = u._gait_phase.clone()
            if args_cli.reverse:
                phase = (1.0 - phase) % 1.0  # time-reverse the gait
            idx = phase * n_samples
            i0 = idx.long().clamp(max=n_samples - 1)
            i1 = (i0 + 1) % n_samples
            frac = (idx - i0.float()).unsqueeze(-1)
            ref = u._gait_ref_table[i0] * (1.0 - frac) + u._gait_ref_table[i1] * frac
            _, _, terminated, truncated, _ = env.step(ref / action_scale)
            dones = terminated | truncated

            if args_cli.hang:
                # gait's INTENDED forward velocity = -(stance foot's forward sweep). Torso is fixed,
                # so a foot's world velocity == its velocity relative to the body. The lower foot is
                # the stance foot; if it sweeps backward, a free base would translate forward.
                fpos = u.robot.data.body_pos_w[:, u._feet_body_ids_robot, :]      # (N,2,3)
                fvel = u.robot.data.body_lin_vel_w[:, u._feet_body_ids_robot, :]  # (N,2,3)
                lower = torch.argmin(fpos[:, :, 2], dim=1)                        # (N,) stance = lower foot
                rows = torch.arange(u.num_envs, device=u.device)
                stance_vx = fvel[rows, lower, 0]
                vwin += -stance_vx
            elif args_cli.freebase:
                # free base, dynamics untouched: measure body-fwd velocity only where near-upright.
                upright = u.robot.data.projected_gravity_b[:, 2] < -0.95
                vx = u.robot.data.root_lin_vel_b[:, 0]
                fb_vsum += float((vx * upright.float()).sum().item())
                fb_n += int(upright.sum().item())
                vwin += vx * upright.float()
            else:
                live = (~dones).float() if torch.is_tensor(dones) else 1.0
                vwin += u.robot.data.root_lin_vel_b[:, 0] * live
            nwin += 1
            if nwin >= spc:
                vmean = (vwin / nwin).mean().item()
                cyc += 1
                tag = ("FORWARD" if vmean > 0.01 else
                       "BACKWARD" if vmean < -0.01 else "~in-place")
                lbl = ("gait intended fwd vel" if args_cli.hang else
                       "upright body-fwd vel" if args_cli.freebase else "mean body-fwd vel")
                extra = ""
                if args_cli.freebase and fb_n > 0:
                    extra = f"   [cumulative upright mean {fb_vsum / fb_n:+.4f} m/s over {fb_n} samples]"
                print(f"[probe] cycle {cyc:3d}  {lbl} = {vmean:+.4f} m/s  -> {tag}{extra}", flush=True)
                vwin.zero_(); nwin = 0

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
