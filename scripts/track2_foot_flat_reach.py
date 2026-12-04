"""Can this robot put BOTH soles flat on the ground at the stance width it actually stands at?

Two reward attempts to cure the mincing failed on 2026-09-06, and the second one
(`rew_foot_flat`) made the sole tilt WORSE monotonically with dose. Before trying a third, settle
whether a flat-footed stance is reachable at all: the operator says the PHYSICAL robot's feet do sit
flat, so if the description cannot, the defect is in the model rather than in the policy.

Why it is not obvious. The hip rolls are PARALLEL in this URDF, not mirrored -- `l_hip_l_thigh` and
`r_hip_r_thigh` at the same positive angle both move their foot to the robot's LEFT -- so widening
the stance needs OPPOSITE-sign hip rolls, and each ankle roll then has to cancel its own hip's tilt.
Whether the ankle's travel is enough to do that at a useful stance width is a joint-limit question,
and nobody has asked it.

Method: pin the base level and off the ground so nothing touches, sweep (hip roll, ankle roll) with
one grid point per environment, and read the sole corners straight out of the same
`capture_point.sole_corners_w` the reward uses. No policy, no contact, no physics to argue with.

  tilt        = highest sole corner - lowest, per foot. 0 = that sole is horizontal.
  stance      = lateral distance between the two sole centres.

Run:
  python -u scripts/track2_foot_flat_reach.py --task PLEN-Track3-Stand-MassFix-v0 --headless
"""

"""Launch Isaac Sim Simulator first."""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", type=str, default="PLEN-Track3-Stand-MassFix-v0")
parser.add_argument("--hip_deg", type=float, nargs=3, default=[-20.0, 20.0, 21.0],
                    metavar=("LO", "HI", "N"), help="hip-roll sweep, degrees (opposite sign per leg)")
parser.add_argument("--ankle_deg", type=float, nargs=3, default=[-25.0, 25.0, 26.0],
                    metavar=("LO", "HI", "N"), help="ankle-roll sweep, degrees (opposite sign per leg)")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--checkpoint", type=str, default="",
                    help="if given, ALSO run this policy briefly and report how far its hip/ankle "
                         "rolls sit from the flat-foot condition the sweep finds.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import importlib  # noqa: E402
import math  # noqa: E402

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import PLEN_ISSAC.tasks  # noqa: F401,E402
from PLEN_ISSAC.tasks.direct.plen_track2 import capture_point  # noqa: E402

HIP_ROLL = ("r_hip_r_thigh", "l_hip_l_thigh")
ANKLE_ROLL = ("r_ankle_r_foot", "l_ankle_l_foot")


def main() -> int:
    _mod, _cls = gym.spec(args_cli.task).kwargs["env_cfg_entry_point"].split(":")
    cfg = getattr(importlib.import_module(_mod), _cls)()

    h_lo, h_hi, h_n = args_cli.hip_deg[0], args_cli.hip_deg[1], int(args_cli.hip_deg[2])
    a_lo, a_hi, a_n = args_cli.ankle_deg[0], args_cli.ankle_deg[1], int(args_cli.ankle_deg[2])
    n_envs = h_n * a_n
    cfg.scene.num_envs = n_envs
    cfg.sim.device = args_cli.device
    cfg.seed = args_cli.seed

    env = gym.make(args_cli.task, cfg=cfg).unwrapped
    dev = env.device
    robot = env.robot

    hip_ids = [robot.find_joints(n)[0][0] for n in HIP_ROLL]
    ank_ids = [robot.find_joints(n)[0][0] for n in ANKLE_ROLL]
    lim = robot.data.joint_pos_limits[0]
    print(f"\n[REACH] task {args_cli.task}   grid {h_n} hip x {a_n} ankle = {n_envs} envs")
    for name, i in zip(HIP_ROLL + ANKLE_ROLL, hip_ids + ank_ids):
        print(f"  {name:18s} joint {i:2d}   limits "
              f"{math.degrees(float(lim[i, 0])):+7.2f} .. {math.degrees(float(lim[i, 1])):+7.2f} deg")

    hips = torch.linspace(h_lo, h_hi, h_n, device=dev) * math.pi / 180.0
    anks = torch.linspace(a_lo, a_hi, a_n, device=dev) * math.pi / 180.0
    H, A = torch.meshgrid(hips, anks, indexing="ij")
    H, A = H.reshape(-1), A.reshape(-1)

    q = robot.data.default_joint_pos.clone()
    # OPPOSITE signs per leg: the hip rolls are parallel in this URDF, so splaying needs them
    # antisymmetric. Same for the ankles, which must each cancel their own hip.
    q[:, hip_ids[0]] += H
    q[:, hip_ids[1]] -= H
    q[:, ank_ids[0]] += A
    q[:, ank_ids[1]] -= A
    q = q.clamp(lim[:, 0].unsqueeze(0), lim[:, 1].unsqueeze(0))
    qd = torch.zeros_like(q)
    robot.write_joint_state_to_sim(q, qd)

    # Pin the base level and clear of the ground: this is a kinematics question, not a contact one.
    root = robot.data.default_root_state.clone()
    root[:, :3] += env.scene.env_origins
    root[:, 2] += 0.30
    root[:, 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=dev)   # level, w-first
    robot.write_root_pose_to_sim(root[:, :7])
    robot.write_root_velocity_to_sim(torch.zeros_like(root[:, 7:13]))
    for _ in range(3):
        robot.write_joint_state_to_sim(q, qd)
        robot.write_root_pose_to_sim(root[:, :7])
        robot.write_root_velocity_to_sim(torch.zeros_like(root[:, 7:13]))
        env.sim.step(render=False)
        robot.update(env.physics_dt)

    corners = capture_point.sole_corners_w(
        robot.data.body_link_pos_w[:, env._feet_body_ids_robot, :],
        robot.data.body_link_quat_w[:, env._feet_body_ids_robot, :],
        env._cp_sole_centers,
        capture_point.SOLE_HALF_EXTENT,
    )                                                    # (N, 2, 4, 3)
    z = corners[..., 2]
    tilt = (z.amax(dim=2) - z.amin(dim=2)) * 1000.0      # (N, 2) mm
    centre = corners.mean(dim=2)                         # (N, 2, 3)
    stance = (centre[:, 0, 1] - centre[:, 1, 1]).abs() * 1000.0   # mm, lateral axis is y

    worst = tilt.amax(dim=1)          # both feet flat only if the WORSE one is flat
    hd, ad = H * 180 / math.pi, A * 180 / math.pi

    print(f"\n=== BOTH SOLES FLAT? worst-foot tilt over the grid ===")
    print(f"  best anywhere: {float(worst.min()):.3f} mm  at hip {float(hd[worst.argmin()]):+.1f} deg, "
          f"ankle {float(ad[worst.argmin()]):+.1f} deg, stance {float(stance[worst.argmin()]):.1f} mm")
    print(f"  (a 41 mm-wide sole tilted 1 deg lifts a corner 0.72 mm, so <0.5 mm is 'flat')")

    print("\n=== best reachable tilt AT EACH STANCE WIDTH ===")
    print("  stance mm |  best worst-foot tilt  |  needs hip / ankle deg  | ankle at its limit?")
    a_lim_deg = math.degrees(float(lim[ank_ids[0], 1]))
    a_min_deg = math.degrees(float(lim[ank_ids[0], 0]))
    for lo in range(60, 141, 10):
        sel = (stance >= lo) & (stance < lo + 10)
        if not bool(sel.any()):
            continue
        idx = torch.nonzero(sel).flatten()
        j = idx[worst[idx].argmin()]
        at_lim = "YES" if (float(ad[j]) >= a_lim_deg - 0.51 or float(ad[j]) <= a_min_deg + 0.51) else "no"
        print(f"   {lo:3d}-{lo+9:3d}  |   {float(worst[j]):8.3f} mm       |  "
              f"{float(hd[j]):+6.1f} / {float(ad[j]):+6.1f}      | {at_lim}")

    print("\n  THE STANCE THE POLICY ACTUALLY USES is 92-96 mm (track2_stance_diag, 2026-09-06),")
    print("  and it stands on a median of 3-4 of its 8 sole corners with 0.7-2.4 mm of tilt.")
    print("  If the best reachable tilt in that band is ~0, the tilt is the POLICY's choice and a")
    print("  reward could in principle fix it. If it is bounded away from 0, no reward can, and the")
    print("  two failed attempts of 2026-09-06 have one explanation.")

    if args_cli.checkpoint:
        from pathlib import Path

        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
        from rsl_rl.runners import OnPolicyRunner

        from PLEN_ISSAC.tasks.direct.plen_track2.agents.rsl_rl_ppo_cfg import PPORunnerCfg
        print("\n=== WHERE DOES THE POLICY ACTUALLY PUT THEM? ===")
        wrapped = RslRlVecEnvWrapper(env, clip_actions=None)
        runner = OnPolicyRunner(wrapped, PPORunnerCfg().to_dict(), log_dir=None, device=args_cli.device)
        runner.load(str(Path(args_cli.checkpoint).resolve()))
        pol = runner.get_inference_policy(device=dev)
        obs = wrapped.get_observations()
        hr, ar = [], []
        with torch.inference_mode():
            for i in range(1200):
                obs, _, _, _ = wrapped.step(pol(obs))
                if i > 200:                     # let the transient settle
                    jp = robot.data.joint_pos
                    hr.append(jp[:, hip_ids].clone())
                    ar.append(jp[:, ank_ids].clone())
        hr = torch.cat(hr) * 180 / math.pi
        ar = torch.cat(ar) * 180 / math.pi
        # FLAT needs each ankle to cancel its own hip: r_ankle = r_hip, l_ankle = l_hip
        # (both measured as joint angles; the sweep above found the flat line is exactly ankle=hip).
        for k, side in enumerate(("right", "left")):
            d = ar[:, k] - hr[:, k]
            print(f"  {side:5s}  hip roll med {float(hr[:, k].median()):+7.2f} deg   "
                  f"ankle roll med {float(ar[:, k].median()):+7.2f} deg   "
                  f"ankle-hip med {float(d.median()):+7.2f} deg  (0 = sole flat)")
        print("  a 41 mm sole tilted 1 deg lifts a corner 0.72 mm, so the measured 0.9-2.4 mm of")
        print("  tilt corresponds to roughly 1.3-3.4 deg of ankle-hip error.")

    env.close()
    return 0


if __name__ == "__main__":
    code = main()
    simulation_app.close()
    raise SystemExit(code)
