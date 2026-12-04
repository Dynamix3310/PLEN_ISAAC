#!/usr/bin/env python3
"""How high can this robot put its CoM while standing? Policy-free, kinematic.

`1/omega = sqrt(h/g)`, so a HIGHER CoM buys divergence time: 0.145 m gives 121.6 ms and 0.17 m
would give 131.6 ms. That is the whole case for "stand taller" -- about +10 ms of margin, roughly a
third of the deploy transport delay, for one training run and no firmware work.

**It is only a case if 0.17 m is reachable, and that has never been measured.** The nominal pose is
`joint_pos = {".*": 0.0}` -- every joint at its URDF zero -- and the measured standing CoM there is
0.1450 m. If zero pose is already full leg extension then there is no headroom at all and raising
`base_height_target` cannot produce a taller stance: the height reward is one-sided
(`clamp(base_height - target, max=0)`), so an unreachable target does not lift the robot, it just
adds a permanent penalty for the policy to trade the capture-point objective against.

So this measures the ceiling instead of assuming it, the same way `track2_splay_probe.py` measured
the stance width instead of assuming 35 mm:

  round 1   every leg joint, both directions, one env each, driven to the ACTION-SPACE limit
            (`default +- action_scale`, 0.25 rad on the legs -- the policy cannot exceed it either)
  round 2   all the directions that RAISED the CoM in round 1, applied together, at several
            magnitudes, because leg joints compose

Reported per pose: CoM z, base z, and whether both feet are still on the ground -- a pose that
lifts the CoM by leaving the ground is not a stance.

  python -u scripts/track2_height_probe.py --headless
"""

"""Launch Isaac Sim Simulator first."""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", type=str, default="PLEN-Track2-Stand-v0")
parser.add_argument("--num_envs", type=int, default=32)
parser.add_argument("--settle_steps", type=int, default=150, help="steps to hold each commanded pose.")
parser.add_argument("--seed", type=int, default=0)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import math  # noqa: E402

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import PLEN_ISSAC.tasks  # noqa: F401,E402
from PLEN_ISSAC.tasks.direct.plen_track2 import capture_point as cp  # noqa: E402


def env_cfg_for(task: str):
    import importlib
    mod, cls = gym.spec(task).kwargs["env_cfg_entry_point"].split(":")
    return getattr(importlib.import_module(mod), cls)()


def main() -> int:
    cfg = env_cfg_for(args_cli.task)
    cfg.scene.num_envs = args_cli.num_envs
    cfg.sim.device = args_cli.device
    cfg.seed = args_cli.seed
    cfg.events.push_robot = None          # no shoves while measuring a static pose

    env = gym.make(args_cli.task, cfg=cfg).unwrapped
    dev = env.device
    names = [env.robot.data.joint_names[i] for i in env._ctrl_dof_idx]
    n_leg = env._n_leg
    A = cfg.action_space

    def measure(actions: torch.Tensor) -> dict:
        """Hold one action vector PER ENV, then read each env's standing height."""
        env.reset()
        for _ in range(args_cli.settle_steps):
            env.step(actions)
        mass = env.robot.root_physx_view.get_masses().to(dev)
        com_p, _ = cp.com_state(
            env.robot.data.body_com_pos_w, env.robot.data.body_com_lin_vel_w, mass
        )
        fz = env.contact_sensor.data.net_forces_w[:, env._feet_body_ids, 2]
        both = (fz > 0.1).all(dim=1)
        upright = env.robot.data.projected_gravity_b[:, 2] < -0.95
        return {
            "com_z": com_p[:, 2],
            "base_z": env.robot.data.root_pos_w[:, 2],
            "ok": both & upright,
        }

    print(f"[HEIGHT] {A} actions, {n_leg} leg joints, action_scale "
          f"{cfg.action_scale} rad legs / {cfg.action_scale_arms} rad arms")
    print(f"[HEIGHT] nominal pose is joint_pos = 0 for every joint; the question is whether any "
          f"reachable pose stands TALLER")

    # -- round 0: the nominal pose -----------------------------------------------------------
    base = measure(torch.zeros(env.num_envs, A, device=dev))
    nom_com = float(base["com_z"][base["ok"]].median()) if base["ok"].any() else float("nan")
    nom_base = float(base["base_z"][base["ok"]].median()) if base["ok"].any() else float("nan")
    print(f"\n=== NOMINAL POSE (all actions 0) ===")
    print(f"  CoM z {nom_com*1000:7.2f} mm    base z {nom_base*1000:7.2f} mm    "
          f"both feet down + upright: {int(base['ok'].sum())}/{env.num_envs}")
    print(f"  1/omega = {1000.0*math.sqrt(nom_com/9.81):.1f} ms")

    # -- round 1: one joint at a time, both directions ----------------------------------------
    cands = [(j, s) for j in range(n_leg) for s in (+1.0, -1.0)]
    print(f"\n=== ROUND 1: each leg joint driven to +-1 action, one env each ({len(cands)} poses) ===")
    print("   joint                     dir   CoM z [mm]   d(CoM) [mm]   base z [mm]   stance ok")
    raise_dirs = []
    for k in range(0, len(cands), env.num_envs):
        blk = cands[k:k + env.num_envs]
        acts = torch.zeros(env.num_envs, A, device=dev)
        for i, (j, s) in enumerate(blk):
            acts[i, j] = s
        r = measure(acts)
        for i, (j, s) in enumerate(blk):
            ok = bool(r["ok"][i])
            cz = float(r["com_z"][i])
            d = (cz - nom_com) * 1000.0
            print(f"  {names[j]:24s} {s:+4.0f}   {cz*1000:9.2f}   {d:+10.2f}   "
                  f"{float(r['base_z'][i])*1000:9.2f}   {'yes' if ok else 'NO'}")
            if ok and d > 0.1:
                raise_dirs.append((j, s, d))

    # -- round 2: everything that helped, together --------------------------------------------
    print(f"\n=== ROUND 2: the {len(raise_dirs)} directions that RAISED the CoM, applied together ===")
    if not raise_dirs:
        print("  none. No single-joint move raises the CoM, so no combination of them can either:")
        print("  the nominal pose is the tallest stance this action space can reach.")
    else:
        mags = [0.25, 0.5, 0.75, 1.0]
        acts = torch.zeros(env.num_envs, A, device=dev)
        for i, m in enumerate(mags[:env.num_envs]):
            for j, s, _ in raise_dirs:
                acts[i, j] = s * m
        r = measure(acts)
        print("   magnitude   CoM z [mm]   d(CoM) [mm]   base z [mm]   stance ok")
        for i, m in enumerate(mags[:env.num_envs]):
            cz = float(r["com_z"][i])
            print(f"  {m:9.2f}   {cz*1000:9.2f}   {(cz-nom_com)*1000:+10.2f}   "
                  f"{float(r['base_z'][i])*1000:9.2f}   {'yes' if bool(r['ok'][i]) else 'NO'}")

    print("\n=== WHAT THIS DECIDES ===")
    print(f"  h = {nom_com:.4f} m gives 1/omega = {1000.0*math.sqrt(nom_com/9.81):.1f} ms.")
    print(f"  h = 0.1700 m would give {1000.0*math.sqrt(0.17/9.81):.1f} ms -- the +10 ms 'stand taller' buys.")
    print("  If no reachable pose stands taller than nominal, that +10 ms is not available at any")
    print("  price in cfg, because the height reward is one-sided: an unreachable target does not")
    print("  lift the robot, it only taxes it. The fix would have to be a taller ROBOT.")
    env.close()
    return 0


if __name__ == "__main__":
    code = main()
    simulation_app.close()
    raise SystemExit(code)
