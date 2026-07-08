# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Interactive/console robot inspection tool.

Loads the ground plane + PLEN_CFG robot and sweeps each of the 12 leg joints, one at a time,
through a safe sine-wave range, so you can confirm: (a) the scene and robot load without error,
(b) every leg joint responds to a position command and moves through its expected range.

Prints a status line to the console every ~0.5s regardless of whether a GUI is available, so this
is useful for verification even without a working renderer.

Usage (from repo root, inside the WSL2 Isaac Lab venv):

    # Windowed / GUI (requires the nvidia-smi symlink fix -- see NOTES_INSTALL.md):
    python scripts/tools/inspect_robot.py --device cpu

    # Headless / console-only (always works):
    python scripts/tools/inspect_robot.py --headless --device cpu

    # Sweep just one joint (by name, e.g. one of the LEG_JOINT_NAMES) instead of cycling all 12:
    python scripts/tools/inspect_robot.py --device cpu --joint l_hip_l_thigh

Press Ctrl+C to stop (or close the window, if one opened).
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Inspect the PLEN robot: scene load + per-joint sweep test.")
parser.add_argument("--joint", type=str, default=None, help="Sweep only this joint name (default: cycle all 12).")
parser.add_argument("--hold-seconds", type=float, default=3.0, help="Seconds to sweep each joint before moving on.")
parser.add_argument(
    "--sweep-fraction", type=float, default=0.6,
    help="Fraction of each joint's [lower,upper] limit range to sweep through (0-1, centered).",
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import math  # noqa: E402

import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import Articulation  # noqa: E402
from isaaclab.sim import SimulationContext  # noqa: E402

from PLEN_ISSAC.tasks.direct.plen_issac.assets import PLEN_CFG  # noqa: E402
from PLEN_ISSAC.tasks.direct.plen_issac.plen_issac_env_cfg import LEG_JOINT_NAMES  # noqa: E402


def main():
    sim_cfg = sim_utils.SimulationCfg(device=args_cli.device, dt=1 / 1000)
    sim = SimulationContext(sim_cfg)
    sim.set_camera_view([0.6, 0.6, 0.5], [0.0, 0.0, 0.15])

    ground_cfg = sim_utils.GroundPlaneCfg()
    ground_cfg.func("/World/defaultGroundPlane", ground_cfg)
    light_cfg = sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75))
    light_cfg.func("/World/Light", light_cfg)

    cfg = PLEN_CFG.copy()
    cfg.prim_path = "/World/Robot"
    robot = Articulation(cfg=cfg)

    sim.reset()

    print("=" * 80)
    print(f"SCENE LOADED OK. num_bodies={robot.num_bodies} num_joints={robot.num_joints}")
    print(f"Body names: {robot.body_names}")
    print(f"Joint names: {robot.joint_names}")
    print("=" * 80)

    sweep_joints = [args_cli.joint] if args_cli.joint else LEG_JOINT_NAMES
    for jn in sweep_joints:
        if jn not in robot.joint_names:
            raise ValueError(f"Joint '{jn}' not found. Available: {robot.joint_names}")

    # NOTE: Articulation.find_joints(name_list) defaults to preserve_order=False -- it returns
    # indices sorted by the articulation's own internal joint order, NOT the input list's order.
    # An earlier version of this script assumed positional correspondence between LEG_JOINT_NAMES
    # and the result of a single bulk find_joints(LEG_JOINT_NAMES) call, which silently mislabeled
    # which joint was actually being swept (caught by a smoke test: the printed [lower,upper]
    # limits for one joint name matched a *different* joint's known URDF limits). Fixed by looking
    # up each joint's index individually (unambiguous for a single name) instead.
    leg_dof_idx, _ = robot.find_joints(LEG_JOINT_NAMES)
    name_to_idx = {name: robot.find_joints(name)[0][0] for name in LEG_JOINT_NAMES}
    default_leg_pos = robot.data.default_joint_pos[:, leg_dof_idx].clone()
    joint_limits_all = robot.data.joint_pos_limits[0]  # (num_joints, 2) [lower, upper], full articulation

    sim_dt = sim.get_physics_dt()
    steps_per_joint = int(args_cli.hold_seconds / sim_dt)
    print_every = max(1, int(0.5 / sim_dt))  # print roughly every 0.5s

    step_count = 0
    joint_cycle_idx = 0
    step_in_joint = 0

    print(f"\nSweeping {len(sweep_joints)} joint(s), {args_cli.hold_seconds}s each. Ctrl+C to stop.\n")

    while simulation_app.is_running():
        current_joint_name = sweep_joints[joint_cycle_idx % len(sweep_joints)]
        global_idx = name_to_idx[current_joint_name]  # index into the FULL articulation (0..17)
        local_idx = leg_dof_idx.index(global_idx)  # index into the 12-wide leg-only tensors below

        lower, upper = joint_limits_all[global_idx, 0].item(), joint_limits_all[global_idx, 1].item()
        center = (lower + upper) / 2.0
        half_range = (upper - lower) / 2.0 * args_cli.sweep_fraction
        phase = 2 * math.pi * (step_in_joint * sim_dt) / max(args_cli.hold_seconds, 0.1)
        target_angle = center + half_range * math.sin(phase)

        target = default_leg_pos.clone()
        target[:, local_idx] = target_angle
        robot.set_joint_position_target(target, joint_ids=leg_dof_idx)
        robot.write_data_to_sim()
        sim.step()
        robot.update(sim_dt)

        if step_count % print_every == 0:
            actual = robot.data.joint_pos[0, global_idx].item()
            print(
                f"[{current_joint_name:20s}] target={target_angle:+.3f} rad  actual={actual:+.3f} rad  "
                f"error={abs(target_angle - actual):.3f} rad  limits=[{lower:+.3f}, {upper:+.3f}]"
            )

        step_count += 1
        step_in_joint += 1
        if step_in_joint >= steps_per_joint:
            step_in_joint = 0
            joint_cycle_idx += 1
            print(f"\n--- moving to next joint: {sweep_joints[joint_cycle_idx % len(sweep_joints)]} ---\n")


if __name__ == "__main__":
    main()
    simulation_app.close()
