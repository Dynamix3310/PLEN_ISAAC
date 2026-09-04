#!/usr/bin/env python3
"""Is the robot MIRROR-SYMMETRIC in the frame the policy sees it? Policy-free.

Written 2026-08-08, hunting the rightward standing lean after four hypotheses died:

  * not the bench asymmetry   -- swapping both hip rolls' whole measured identity and retraining
                                 400 iterations moved the lean by 0.77 deg against its own control
  * not inherited             -- the common warm-start ancestor `model_1250` stands at +0.17 deg
  * not the model at rest     -- zero action, no policy, stands at +0.02 deg
  * not the range-of-motion stop -- opening it makes the lean WORSE, so the stop is a brake

What is left is an asymmetry the policy SEES or an asymmetry in what its actions DO. Both are
checkable without a policy and without training, and the URDF gives a specific reason to look:
the two hip rolls do not even share a joint axis (`l_hip_l_thigh` is `axis="1 0 0"`,
`r_hip_r_thigh` is `axis="0 1 0"`, with different frame `rpy`), and the left and right leg chains
use different frame conventions throughout. Mixed conventions are exactly how a robot ends up
mirror-symmetric in geometry but NOT in joint space or sensor space -- and a policy learns in
joint and sensor space.

Three questions, each answered by a measurement rather than by reading the URDF:

  A. SENSOR SYMMETRY. At the nominal pose, do the two foot IMUs report mirror-image values? A
     standing robot's two feet see the same gravity; if the sim reports different vectors, the
     policy's world is lopsided before it does anything.
  B. ACTION SYMMETRY. Drive each hip roll alone to +1 and -1 and measure what the BODY does. If
     `l = -1` and `r = -1` roll the base the same way, then "both hip rolls negative" -- which is
     what every Stage D policy converges to -- IS a lean. If they roll it opposite ways, the same
     command is a splay and the lean comes from somewhere else.
  C. REWARD PRESSURE. What does the observed lean actually COST? `rew_base_rotation` is quadratic
     in projected gravity, so the answer is arithmetic, and if it is small the policy is not
     leaning against a penalty -- it is leaning because nothing meaningful stops it.

  python -u scripts/track2_symmetry_probe.py --headless
"""

"""Launch Isaac Sim Simulator first."""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", type=str, default="PLEN-Track2-Stand-v0")
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--settle_steps", type=int, default=150)
parser.add_argument("--lean_deg", type=float, default=12.0, help="observed lean, for the cost arithmetic.")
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
from PLEN_ISSAC.tasks.direct.plen_track2.plen_track2_env_cfg import ARM_MIRROR_PAIRS  # noqa: E402

MM = 1000.0


def env_cfg_for(task: str):
    import importlib
    mod, cls = gym.spec(task).kwargs["env_cfg_entry_point"].split(":")
    return getattr(importlib.import_module(mod), cls)()


def main() -> int:
    cfg = env_cfg_for(args_cli.task)
    cfg.scene.num_envs = args_cli.num_envs
    cfg.sim.device = args_cli.device
    cfg.seed = args_cli.seed
    cfg.events.push_robot = None

    env = gym.make(args_cli.task, cfg=cfg).unwrapped
    dev = env.device
    A = cfg.action_space
    feet_r = env._feet_body_ids_robot                      # [l_foot, r_foot]
    ctrl_names = [env.robot.data.joint_names[i] for i in env._ctrl_dof_idx]
    ci = {n: ctrl_names.index(n) for n in ("l_hip_l_thigh", "r_hip_r_thigh")}

    def hold(acts):
        env.reset()
        for _ in range(args_cli.settle_steps):
            env.step(acts)
        mass = env.robot.root_physx_view.get_masses().to(dev)
        com, _ = cp.com_state(env.robot.data.body_com_pos_w, env.robot.data.body_com_lin_vel_w, mass)
        g = env.robot.data.projected_gravity_b
        fpos = env.robot.data.body_link_pos_w[:, feet_r, :]
        fz = env.contact_sensor.data.net_forces_w[:, env._feet_body_ids, 2]
        # base yaw frame, so "lateral" means the robot's own left/right
        qw, qx, qy, qz = env.robot.data.root_quat_w.unbind(-1)
        yaw = torch.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        left = torch.stack((-torch.sin(yaw), torch.cos(yaw)), dim=1)
        mid = fpos[..., :2].mean(dim=1)
        return {
            "roll_deg": torch.rad2deg(torch.asin(g[:, 1].clamp(-1, 1))),
            "pitch_deg": torch.rad2deg(torch.asin(g[:, 0].clamp(-1, 1))),
            "lean_mm": ((com[:, :2] - mid) * left).sum(-1) * MM,
            "sep_mm": (fpos[:, 0, 1] - fpos[:, 1, 1]).abs() * MM,
            "both_down": (fz > 0.1).all(dim=1),
        }

    print("=" * 92)
    print("A. SENSOR SYMMETRY AT THE NOMINAL POSE  (both feet should see the same world)")
    print("=" * 92)
    env.reset()
    zero = torch.zeros(env.num_envs, A, device=dev)
    for _ in range(args_cli.settle_steps):
        env.step(zero)
    for nm, imu in (("torso", env.imu_torso), ("l_foot", env.imu_l_foot), ("r_foot", env.imu_r_foot)):
        acc = imu.data.lin_acc_b[0]
        gyr = imu.data.ang_vel_b[0]
        quat = imu.data.quat_w[0]
        print(f"  {nm:7s} lin_acc_b ({acc[0]:+8.3f} {acc[1]:+8.3f} {acc[2]:+8.3f})   "
              f"ang_vel_b ({gyr[0]:+7.3f} {gyr[1]:+7.3f} {gyr[2]:+7.3f})")
        print(f"          quat_w    ({quat[0]:+.4f} {quat[1]:+.4f} {quat[2]:+.4f} {quat[3]:+.4f})")
    la, ra = env.imu_l_foot.data.lin_acc_b[0], env.imu_r_foot.data.lin_acc_b[0]
    print(f"  left - right lin_acc_b: ({la[0]-ra[0]:+.3f} {la[1]-ra[1]:+.3f} {la[2]-ra[2]:+.3f})")
    print("  A MIRROR PAIR standing still should differ only in the sign of the lateral axis, and")
    print("  by ~0 in the vertical one. A large vertical difference means the two IMUs are not")
    print("  mounted in mirrored frames, i.e. the policy reads a lopsided world.")

    # joint positions at rest: the mirror check in JOINT space
    q = env.robot.data.joint_pos[0, env._ctrl_dof_idx]
    print("\n  joint positions at the nominal pose (should all be ~0):")
    worst = 0.0
    for n, v in zip(ctrl_names, q.tolist()):
        if abs(v) > 1e-3:
            print(f"    {n:20s} {v:+.4f} rad")
            worst = max(worst, abs(v))
    print(f"    worst deviation {worst:.4f} rad" if worst else "    all within 1 mrad")

    print()
    print("=" * 92)
    print("B. ACTION SYMMETRY  -- what does each hip roll DO to the body, alone?")
    print("=" * 92)
    print("   action                         base roll   base pitch   lean_y    foot sep   stance")
    print("                                    [deg]       [deg]       [mm]       [mm]")
    rows = []
    cases = [
        ("both 0 (nominal)", {}),
        ("l_hip = +1", {"l_hip_l_thigh": +1.0}),
        ("l_hip = -1", {"l_hip_l_thigh": -1.0}),
        ("r_hip = +1", {"r_hip_r_thigh": +1.0}),
        ("r_hip = -1", {"r_hip_r_thigh": -1.0}),
        ("BOTH = -1", {"l_hip_l_thigh": -1.0, "r_hip_r_thigh": -1.0}),
        ("BOTH = +1", {"l_hip_l_thigh": +1.0, "r_hip_r_thigh": +1.0}),
        ("l=-1, r=+1", {"l_hip_l_thigh": -1.0, "r_hip_r_thigh": +1.0}),
        ("l=+1, r=-1", {"l_hip_l_thigh": +1.0, "r_hip_r_thigh": -1.0}),
    ]
    for label, spec in cases:
        acts = torch.zeros(env.num_envs, A, device=dev)
        for jn, v in spec.items():
            acts[:, ci[jn]] = v
        r = hold(acts)
        ok = bool(r["both_down"][0])
        rows.append((label, float(r["roll_deg"][0]), float(r["lean_mm"][0])))
        print(f"  {label:28s} {float(r['roll_deg'][0]):+9.2f}  {float(r['pitch_deg'][0]):+10.2f}  "
              f"{float(r['lean_mm'][0]):+8.2f}  {float(r['sep_mm'][0]):9.1f}   {'ok' if ok else 'LOST'}")

    lm1 = dict((a, b) for a, b, _ in rows)
    print("\n  READING IT:")
    print(f"    l_hip=-1 rolls the base {lm1['l_hip = -1']:+.2f} deg, r_hip=-1 rolls it "
          f"{lm1['r_hip = -1']:+.2f} deg")
    same = (lm1["l_hip = -1"] * lm1["r_hip = -1"]) > 0
    print(f"    -> same direction: {same}. Every Stage D policy drives BOTH hip rolls NEGATIVE")
    print("       (left -78..-123 mrad, right -474 mrad), so if this is True that command IS a")
    print("       lean, and if it is False the same command is a splay and the lean is elsewhere.")

    print()
    print("=" * 92)
    print("C. WHAT DOES THE LEAN COST?  -- `rew_base_rotation` is quadratic in projected gravity")
    print("=" * 92)
    w = float(cfg.rew_base_rotation)
    alive = float(cfg.rew_alive)
    for deg in (2.5, 5.0, 6.7, 10.4, args_cli.lean_deg, 20.0):
        s = math.sin(math.radians(deg))
        cost = abs(w) * s * s
        print(f"    lean {deg:5.1f} deg -> penalty {cost:7.4f}/s   = {100*cost/alive:5.2f} % of the "
              f"alive stream ({alive:.1f}/s)")
    print(f"    weight in force: rew_base_rotation = {w}")
    print("    If a 10-12 deg lean costs a couple of percent of alive, the policy is not leaning")
    print("    against a penalty -- there is effectively nothing asking it to stand up straight,")
    print("    and any asymmetry at all will be enough to pick a side.")
    print(f"    The proposal (C802 four.4b) specifies -5.0 here; the main line halved it to -2.5 for")
    print("    a WALKING reason (a forward lean helps accelerate into a step) that a standing task")
    print("    voids. That is the first A/B to run.")

    print()
    print("=" * 92)
    print("D. KINEMATIC MIRROR TEST -- the robot PINNED IN THE AIR, so nothing can fall over")
    print("=" * 92)
    print("  Section B drives one hip roll at a time on a standing robot, so its answer mixes")
    print("  kinematics with whatever the robot does about losing balance. This pins the base and")
    print("  asks the pure question: does +d on the LEFT hip roll move the left foot exactly the")
    print("  way -d on the RIGHT hip roll moves the right foot, mirrored in y? For a mirror-")
    print("  symmetric model it must, to numerical precision.")
    pin_pose = env.robot.data.root_state_w[:, :7].clone()
    pin_pose[:, 2] += 0.25
    pin_vel = torch.zeros_like(env.robot.data.root_state_w[:, 7:13])

    def hold_pinned(acts):
        env.reset()
        for _ in range(args_cli.settle_steps):
            env.step(acts)
            env.robot.write_root_pose_to_sim(pin_pose)
            env.robot.write_root_velocity_to_sim(pin_vel)
        f = env.robot.data.body_link_pos_w[:, feet_r, :] - env.robot.data.root_pos_w[:, None, :]
        return f[0]           # (2,3) [l_foot, r_foot] relative to the base

    base_f = hold_pinned(torch.zeros(env.num_envs, A, device=dev))
    print("\n   drive            moved foot: dx        dy        dz     [mm, relative to the base]")
    for label, jn, sgn in (("l_hip +0.25 rad", "l_hip_l_thigh", +1.0),
                           ("l_hip -0.25 rad", "l_hip_l_thigh", -1.0),
                           ("r_hip +0.25 rad", "r_hip_r_thigh", +1.0),
                           ("r_hip -0.25 rad", "r_hip_r_thigh", -1.0)):
        acts = torch.zeros(env.num_envs, A, device=dev)
        acts[:, ci[jn]] = sgn
        f = hold_pinned(acts)
        k = 0 if jn.startswith("l_") else 1
        d = (f[k] - base_f[k]) * MM
        print(f"  {label:18s} {'left ' if k == 0 else 'right'} foot  "
              f"{float(d[0]):+8.2f} {float(d[1]):+9.2f} {float(d[2]):+9.2f}")
    print("\n  MIRROR CONDITION: `l_hip +x` on the left foot must equal `r_hip -x` on the right foot")
    print("  with dy NEGATED and dx, dz identical. Any other pattern means the two hip rolls are")
    print("  not the same joint on opposite sides, which is a MODEL defect and would make the")
    print("  handedness of the lean a property of the URDF rather than of the policy.")

    print()
    print("=" * 92)
    print("E. ARM MIRROR TEST -- which SIGN PAIR is the symmetric arm pose?  (2026-08-08)")
    print("=" * 92)
    print("  `rew_arm_symmetry` penalises `q_r + s*q_l` per pair, with s from ARM_MIRROR_PAIRS.")
    print("  If s has the wrong sign the term REWARDS the asymmetric pose it exists to remove, so")
    print("  this measures it instead of trusting the URDF arithmetic. Same pinned base as D.")
    hands_r, _ = env.robot.find_bodies("r_hand")
    hands_l, _ = env.robot.find_bodies("l_hand")
    hand_ids = hands_l + hands_r                       # [l_hand, r_hand], same order convention as feet

    def hold_pinned_hands(acts):
        env.reset()
        for _ in range(args_cli.settle_steps):
            env.step(acts)
            env.robot.write_root_pose_to_sim(pin_pose)
            env.robot.write_root_velocity_to_sim(pin_vel)
        h = env.robot.data.body_link_pos_w[:, hand_ids, :] - env.robot.data.root_pos_w[:, None, :]
        return h[0]                                    # (2,3) [l_hand, r_hand] relative to the base

    base_h = hold_pinned_hands(torch.zeros(env.num_envs, A, device=dev))
    scale = float(cfg.action_scale_arms)

    def drive(jn, sgn):
        acts = torch.zeros(env.num_envs, A, device=dev)
        acts[:, ctrl_names.index(jn)] = sgn
        h = hold_pinned_hands(acts)
        k = 0 if jn.startswith("l_") or jn.startswith("torso_l") else 1
        return (h[k] - base_h[k]) * MM                 # (3,) mm

    for r_name, l_name, s in ARM_MIRROR_PAIRS:
        print(f"\n  pair: {r_name} / {l_name}   (ARM_MIRROR_PAIRS says s = {s:+.0f})")
        d_r = drive(r_name, +1.0)
        print(f"    {r_name:22s} = {+scale:+.3f} rad -> right hand  "
              f"dx {float(d_r[0]):+7.2f}  dy {float(d_r[1]):+7.2f}  dz {float(d_r[2]):+7.2f}  [mm]")
        for cand in (-1.0, +1.0):
            d_l = drive(l_name, cand)
            mirrored = torch.tensor([d_r[0], -d_r[1], d_r[2]], device=d_r.device)
            err = float(torch.norm(d_l - mirrored))
            tag = "  <- MIRROR" if err < 1.0 else ""
            print(f"    {l_name:22s} = {cand*scale:+.3f} rad -> left  hand  "
                  f"dx {float(d_l[0]):+7.2f}  dy {float(d_l[1]):+7.2f}  dz {float(d_l[2]):+7.2f}"
                  f"   |err vs mirrored right| {err:6.2f} mm{tag}")
        print(f"    READING IT: the candidate marked MIRROR is the SYMMETRIC partner of q_r = "
              f"{+scale:+.3f}.")
        print(f"    A mirror at q_l = {-scale:+.3f} means symmetric <=> q_r = -q_l <=> s = +1;")
        print(f"    a mirror at q_l = {+scale:+.3f} means symmetric <=> q_r = +q_l <=> s = -1.")

    env.close()
    return 0


if __name__ == "__main__":
    code = main()
    simulation_app.close()
    raise SystemExit(code)
