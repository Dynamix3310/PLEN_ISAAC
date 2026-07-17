"""Kinematic foot-trajectory logger for the imitation reference gait.

Fixed-base (fix_root_link=True) so there is NO falling -- pure forward kinematics, which is
trustworthy for geometry (the falling artifact that corrupts free-base velocity probes does not
exist here). Drives the PURE reference gait and reports, across one stride cycle, each foot's
fore-aft (x) and vertical (z) position RELATIVE TO THE BASE, sampled at evenly spaced phase bins.

Purpose: decide whether the current reference's SWING foot travels FORWARD (+x) and plants AHEAD
of the stance foot (a forward-stepping gait) or backward -- so a forward-propulsion edit adds the
right sign. Read the printed table: for each foot, during the half-cycle it is lifted (z high),
does x increase (foot swings forward) and where does it plant vs the other foot?
"""

import argparse
import sys

from isaaclab.app import AppLauncher

import cli_args  # isort: skip

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--task", type=str, default="PLEN-Flat-Direct-v0")
parser.add_argument("--agent", type=str, default="rsl_rl_cfg_entry_point")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--bins", type=int, default=16, help="phase bins to report across one cycle")
parser.add_argument("--settle", type=int, default=8, help="sim steps to settle the PD at each bin")
parser.add_argument("--loop", action="store_true",
                    help="GUI mode: continuously animate the reference gait (fixed base) until the "
                         "window closes, instead of the measure-and-exit pass. Run WITHOUT --headless.")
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
    env_cfg.rsi_probability = 0.0
    # this script drives PURE action semantics (action = ref/action_scale => target = default+ref);
    # under cfg residual_mode=True (Path B, 2026-07-16) the env would ADD its own feedforward on
    # top (target = default + 2*ref) and corrupt every measurement -- force pure mode here.
    env_cfg.residual_mode = False
    # pin the torso in the air: no balance/falling, so measured foot motion is pure gait kinematics.
    env_cfg.robot_cfg.spawn.articulation_props.fix_root_link = True
    env_cfg.robot_cfg.init_state.pos = (0.0, 0.0, 0.30)

    env = gym.make(args_cli.task, cfg=env_cfg)
    u = env.unwrapped
    action_scale = u.cfg.action_scale
    n_samples = u._gait_ref_table.shape[0]

    env.reset()
    u._commands[:] = 0.0
    u._commands[:, 0] = 0.15

    def drive_to(phase_val, steps):
        """Hold the reference at a fixed phase for `steps` sim steps so the PD settles there."""
        idx = phase_val * n_samples
        i0 = int(idx) % n_samples
        i1 = (i0 + 1) % n_samples
        frac = idx - int(idx)
        ref = u._gait_ref_table[i0] * (1.0 - frac) + u._gait_ref_table[i1] * frac  # (12,)
        act = (ref / action_scale).unsqueeze(0).repeat(u.num_envs, 1)
        for _ in range(steps):
            env.step(act)

    if args_cli.loop:
        # GUI animation: smoothly advance the gait phase at real gait speed and render each step,
        # so the pinned robot cycles the reference walk on screen until the window is closed.
        print("[fk] GUI loop: animating the reference gait (fixed base). Close the window to stop.",
              flush=True)
        dt = u.step_dt
        cyc = float(u.cfg.gait_cycle_time_s)
        phase = 0.0
        with torch.inference_mode():
            while simulation_app.is_running():
                phase = (phase + dt / cyc) % 1.0
                drive_to(phase, 1)
        env.close()
        return

    print(f"[fk] fixed-base reference foot trajectory, {args_cli.bins} phase bins, "
          f"ref_samples={n_samples}", flush=True)
    print("[fk] target_contact: left in STANCE for phase<0.5, right in STANCE for phase>=0.5", flush=True)
    print("[fk] phase   Lfoot_x   Lfoot_z   Rfoot_x   Rfoot_z   (all relative to base, metres)", flush=True)

    rows = []
    with torch.inference_mode():
        for b in range(args_cli.bins):
            ph = b / args_cli.bins
            drive_to(ph, args_cli.settle)
            base = u.robot.data.root_pos_w[0]                                   # (3,)
            fpos = u.robot.data.body_pos_w[0, u._feet_body_ids_robot, :]        # (2,3) [l,r]
            lx, lz = (fpos[0, 0] - base[0]).item(), (fpos[0, 2] - base[2]).item()
            rx, rz = (fpos[1, 0] - base[0]).item(), (fpos[1, 2] - base[2]).item()
            rows.append((ph, lx, lz, rx, rz))
            print(f"[fk] {ph:5.3f}  {lx:+8.4f}  {lz:+8.4f}  {rx:+8.4f}  {rz:+8.4f}", flush=True)

    # summary: stride range and swing-forward direction per foot
    import statistics as st
    lx_all = [r[1] for r in rows]; rx_all = [r[3] for r in rows]
    print("\n[fk] ===== SUMMARY =====", flush=True)
    print(f"[fk] Lfoot x range {min(lx_all):+.4f}..{max(lx_all):+.4f}  (stride {max(lx_all)-min(lx_all):.4f} m)", flush=True)
    print(f"[fk] Rfoot x range {min(rx_all):+.4f}..{max(rx_all):+.4f}  (stride {max(rx_all)-min(rx_all):.4f} m)", flush=True)
    # during left swing (phase 0.5..1.0) does the left foot move forward (x increasing)?
    lsw = [r for r in rows if r[0] >= 0.5]
    if len(lsw) >= 2:
        print(f"[fk] Left  foot x at swing start(ph~0.5)={lsw[0][1]:+.4f} -> swing end(ph~1.0)={lsw[-1][1]:+.4f} "
              f"(dx={lsw[-1][1]-lsw[0][1]:+.4f}; +=plants forward)", flush=True)
    rsw = [r for r in rows if r[0] < 0.5]
    if len(rsw) >= 2:
        print(f"[fk] Right foot x at swing start(ph~0.0)={rsw[0][3]:+.4f} -> swing end(ph~0.5)={rsw[-1][3]:+.4f} "
              f"(dx={rsw[-1][3]-rsw[0][3]:+.4f}; +=plants forward)", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
