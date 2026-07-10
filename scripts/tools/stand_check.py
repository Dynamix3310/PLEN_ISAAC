"""No-policy standing check + per-component mass report (raw robot, NO domain randomization).

Spawns the PLEN robot from PLEN_CFG on a ground plane, prints every body's mass + the total + COM
height, then holds the DEFAULT joint pose with the real actuators (effort_limit 0.18 Nm) and reports
whether it stays upright. Unlike inspect_robot.py it does NOT sweep joints, and unlike the RL env it
has NO domain randomization -- so it isolates "does the nominal robot passively hold its pose?".

    # watch in the GUI (recommended for the visual check):
    python scripts/tools/stand_check.py --device cuda
    # headless (numbers only):
    python scripts/tools/stand_check.py --headless --device cuda
"""
import argparse
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--seconds", type=float, default=5.0, help="How long to hold/observe the pose.")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import torch  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import Articulation  # noqa: E402
from isaaclab.sim import SimulationContext  # noqa: E402
from PLEN_ISSAC.tasks.direct.plen_issac.assets import PLEN_CFG  # noqa: E402


def main():
    sim = SimulationContext(sim_utils.SimulationCfg(device=args.device, dt=1 / 1000))
    sim.set_camera_view([0.5, 0.5, 0.35], [0.0, 0.0, 0.12])
    sim_utils.GroundPlaneCfg().func("/World/ground", sim_utils.GroundPlaneCfg())
    sim_utils.DomeLightCfg(intensity=3000.0).func("/World/Light", sim_utils.DomeLightCfg(intensity=3000.0))
    cfg = PLEN_CFG.copy(); cfg.prim_path = "/World/Robot"
    robot = Articulation(cfg)
    sim.reset()

    # -- mass report --
    masses = robot.root_physx_view.get_masses()[0]  # (num_bodies,)
    coms = robot.root_physx_view.get_coms()[0]       # (num_bodies, 3) local
    names = robot.body_names
    order = sorted(range(len(names)), key=lambda i: -masses[i].item())
    print("\n" + "=" * 60)
    print(f"PER-BODY MASS (total {masses.sum().item()*1000:.1f} g across {len(names)} bodies):")
    print("-" * 60)
    for i in order:
        print(f"  {names[i]:22s} {masses[i].item()*1000:8.2f} g")
    print("=" * 60)

    default_q = robot.data.default_joint_pos.clone()
    h0 = robot.data.root_pos_w[0, 2].item()
    steps = int(args.seconds * 1000)
    fell_at = None
    for s in range(steps):
        robot.set_joint_position_target(default_q)
        robot.write_data_to_sim()
        sim.step()
        robot.update(1 / 1000)
        tilt = torch.linalg.norm(robot.data.projected_gravity_b[0, :2]).item()
        if fell_at is None and tilt > 0.7:  # ~45deg
            fell_at = s
        if s % 500 == 0:
            print(f"  t={s/1000:.1f}s  base_h={robot.data.root_pos_w[0,2].item():.3f}m  tilt={tilt:.3f}")
    print("-" * 60)
    print(f"spawn base_h={h0:.3f}m  ->  final base_h={robot.data.root_pos_w[0,2].item():.3f}m")
    print(f"FELL (>45deg tilt): {'yes at t=%.2fs' % (fell_at/1000) if fell_at is not None else 'NO -- stayed upright'}")


if __name__ == "__main__":
    main()
    simulation_app.close()
