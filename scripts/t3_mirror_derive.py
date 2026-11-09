#!/usr/bin/env python3
"""Derive the left/right MIRROR maps the symmetry augmentation needs, by measurement (2026-11-09).

Katayama et al. (2504.00614) train every stage with symmetric data augmentation; without it, they
report, the policy turns lopsided. Track 3 never had it. The augmentation needs, for every
observation and action slot, what that slot becomes on the mirror-image robot. The URDF uses
different frame conventions on the two leg chains (see track2_symmetry_probe.py), so nothing here
is assumed -- it is read off the model:

  1. JOINT SIGNS. Pin the base, set the joints KINEMATICALLY (no servo), and for each (right, left)
     pair find the sign s with which `left = default_l + s*d` puts every left-side body exactly
     where `right = default_r + d` puts the right-side bodies, reflected in the sagittal plane.
     Also checks that the default pose itself is mirror-symmetric.
  2. SENSOR FRAMES. For a reflection M (world), a polar vector read in sensor frame A becomes
     R_B^T M R_A v in the mirrored partner frame B; a pseudovector (gyro) gets an extra minus.
     Printed as rounded matrices, with the rounding residual so a non-permutation shows up.

  python -u scripts/t3_mirror_derive.py --headless
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="PLEN-Track3-Stand-Wide19-Phys-v0")
parser.add_argument("--delta", type=float, default=0.2)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import PLEN_ISSAC.tasks  # noqa: F401,E402
from isaaclab.utils.math import matrix_from_quat  # noqa: E402
from PLEN_ISSAC.tasks.direct.plen_track2.plen_track2_env_cfg import CTRL_JOINT_NAMES  # noqa: E402


def partner(name: str) -> str | None:
    for a, b in (("l_", "r_"), ("lb_", "rb_"), ("ls_", "rs_"), ("_l_", "_r_"), ("_l", "_r")):
        pass
    swaps = {"l": "r", "r": "l", "lb": "rb", "rb": "lb", "ls": "rs", "rs": "ls"}
    parts = name.split("_")
    out = [swaps.get(p, p) for p in parts]
    return "_".join(out) if out != parts else None


def main() -> int:
    import importlib
    mod, cls = gym.spec(args_cli.task).kwargs["env_cfg_entry_point"].split(":")
    cfg = getattr(importlib.import_module(mod), cls)()
    cfg.scene.num_envs = 1
    cfg.sim.device = args_cli.device
    cfg.events.push_robot = None
    env = gym.make(args_cli.task, cfg=cfg).unwrapped
    rob = env.robot
    dev = env.device
    env.reset()
    env.step(torch.zeros(1, cfg.action_space, device=dev))

    ctrl = env._ctrl_dof_idx
    ctrl = ctrl.tolist() if torch.is_tensor(ctrl) else list(ctrl)
    jn = rob.data.joint_names
    print("root body:", rob.body_names[0], " ctrl joints:", [jn[i] for i in ctrl])
    pin = rob.data.root_state_w[:, :7].clone()
    pin[:, 2] += 0.3
    q_def = rob.data.default_joint_pos.clone()

    def fk(qc: torch.Tensor) -> torch.Tensor:
        q = q_def.clone()
        q[0, ctrl] = qc
        rob.write_root_pose_to_sim(pin)
        rob.write_root_velocity_to_sim(torch.zeros(1, 6, device=dev))
        rob.write_joint_state_to_sim(q, torch.zeros_like(q))
        env.sim.forward()
        env.scene.update(dt=0.0)
        rob.update(env.physics_dt)
        return (rob.data.body_link_pos_w[0] - rob.data.root_pos_w[0]).clone()

    d = q_def[0, ctrl].clone()
    P0 = fk(d)
    # lateral world axis: from right foot to left foot at the default pose, horizontal
    names = rob.body_names
    n = P0[names.index("l_foot")] - P0[names.index("r_foot")]
    n[2] = 0.0
    n = n / n.norm()
    M = torch.eye(3, device=dev) - 2.0 * torch.outer(n, n)
    print("lateral axis (world):", [round(float(x), 4) for x in n])

    pairs = [(i, names.index(partner(b))) for i, b in enumerate(names)
             if partner(b) in names and (b.startswith("l") or "_l_" in b or b.endswith("_l"))]
    print("body pairs:", [(names[a], names[b]) for a, b in pairs])

    def mirror_err(P: torch.Tensor) -> float:
        return max(float((P[a] - P[b] @ M.T).norm()) for a, b in pairs) * 1000.0

    # sanity: does fk move anything?
    test = d.clone()
    test[0] += 0.3
    print(f"fk sanity (moved by 0.3 rad on {CTRL_JOINT_NAMES[0]}): "
          f"{float((fk(test) - P0).norm()) * 1000:.1f} mm total body displacement")

    print(f"\ndefault pose mirror error: {mirror_err(P0):.3f} mm (max over body pairs)")
    for a, b in pairs:
        print(f"    {names[a]:14s} {float((P0[a] - P0[b] @ M.T).norm()) * 1000:8.3f} mm")
    print(f"zero pose mirror error:    {mirror_err(fk(torch.zeros_like(d))):.3f} mm")

    print(f"\nJOINT SIGNS (right +{args_cli.delta} rad; left default + s*{args_cli.delta})")
    signs = {}
    for j, name in enumerate(CTRL_JOINT_NAMES):
        p = partner(name)
        if p is None or not name.startswith(("r", "torso_r")):
            continue
        k = CTRL_JOINT_NAMES.index(p)
        errs = {}
        qr = d.clone()
        qr[j] += args_cli.delta
        dR = fk(qr) - P0
        for s in (+1.0, -1.0):
            ql = d.clone()
            ql[k] += s * args_cli.delta
            dL = fk(ql) - P0
            # displacement-based: the static default-pose asymmetry cancels out
            errs[s] = max(float((dL[a] - dR[b] @ M.T).norm()) for a, b in pairs) * 1000.0
        best = min(errs, key=errs.get)
        signs[name] = (p, best)
        print(f"  {name:22s} <-> {p:22s}  err(s=+1) {errs[1.0]:8.3f} mm  err(s=-1) {errs[-1.0]:8.3f} mm"
              f"   -> s = {best:+.0f}")
    # the ankle roll moves only the foot's ORIENTATION, which positions cannot see: compare the
    # world-frame rotation increments, mirrored as M dR M
    fl, fr = names.index("l_foot"), names.index("r_foot")

    def foot_R(qc):
        fk(qc)
        return matrix_from_quat(rob.data.body_link_quat_w[0, [fl, fr]])

    R0 = foot_R(d)
    for name in ("r_ankle_r_foot", "r_shin_r_ankle"):
        j, k = CTRL_JOINT_NAMES.index(name), CTRL_JOINT_NAMES.index(partner(name))
        qr = d.clone(); qr[j] += args_cli.delta
        dRr = foot_R(qr)[1] @ R0[1].T
        for sgn in (+1.0, -1.0):
            ql = d.clone(); ql[k] += sgn * args_cli.delta
            dRl = foot_R(ql)[0] @ R0[0].T
            print(f"  ORIENTATION {name:18s} s={sgn:+.0f}: |dR_l - M dR_r M| = {float((dRl - M @ dRr @ M).abs().max()):.4f}")
    # default-pose consistency for relative coordinates: d_l should equal s * d_r
    print("\n  default consistency (d_l - s*d_r should be 0 for a linear map on relative coords):")
    for r, (l, s) in signs.items():
        print(f"    {r:22s} d_r {float(d[CTRL_JOINT_NAMES.index(r)]):+.4f}  "
              f"{l:22s} d_l {float(d[CTRL_JOINT_NAMES.index(l)]):+.4f}  "
              f"d_l - s*d_r = {float(d[CTRL_JOINT_NAMES.index(l)] - s * d[CTRL_JOINT_NAMES.index(r)]):+.4f}")

    # sensor frames at the default pose (still pinned, kinematic)
    fk(d)
    env.scene.update(dt=env.physics_dt)

    def R_of(quat):
        return matrix_from_quat(quat[0:1])[0]

    frames = {
        "world": torch.eye(3, device=dev),
        "root": R_of(rob.data.root_quat_w),
        "torso_imu": R_of(env.imu_torso.data.quat_w),
        "l_foot_imu": R_of(env.imu_l_foot.data.quat_w),
        "r_foot_imu": R_of(env.imu_r_foot.data.quat_w),
    }
    torso_bid = names.index("torso")
    frames["torso_body"] = R_of(rob.data.body_link_quat_w[0, torso_bid:torso_bid + 1])

    print("\nSENSOR MIRROR MATRICES (polar vectors; gyro = minus this). v_B' = Mab @ v_A")
    for A, B in (("world", "world"), ("root", "root"), ("torso_body", "torso_body"),
                 ("torso_imu", "torso_imu"), ("l_foot_imu", "r_foot_imu"), ("r_foot_imu", "l_foot_imu")):
        Mab = frames[B].T @ M @ frames[A]
        Mr = torch.round(Mab)
        print(f"  {A:11s} -> {B:11s}  rounded {Mr.int().tolist()}  residual {float((Mab - Mr).abs().max()):.3f}")
    env.close()
    return 0


if __name__ == "__main__":
    code = main()
    simulation_app.close()
    raise SystemExit(code)
