#!/usr/bin/env python3
"""How wide can this robot stand, and how far can it step? Policy-free, kinematic.

Sets `velocity_range` for Stage D with a measurement instead of an estimate. Two numbers bound the
whole catch-step question, and they are both properties of the ACTION SPACE, not of the joint
limits:

  dv_stand  the push at which standing firm stops working  = omega * (widest support half-width)
  dv_step   the push at which even the widest reachable step stops working
            = omega * (widest half-width + furthest a swing foot can be planted)

Below `dv_stand` a catch step is never required -- the capture point never leaves the support
polygon, `dist(xi, S)` is identically 0, and standing firm is the CORRECT answer. Above `dv_step`
no reachable step helps. **Stage D's push range has to live between them or the task is asking for
something that is either unnecessary or impossible**, and on 2026-08-06 it was set to +-0.30 while
`dv_stand` measured 0.384 -- i.e. entirely in the "unnecessary" region, which is why the trained
policy stood on splayed feet and never stepped.

The binding constraint is `action_scale` (0.25 rad on the legs), NOT the URDF's +-0.55 rad hip
roll: the action is `target = default + action_scale * action` with action in [-1, 1], so the hip
roll can only ever reach default +- 0.25 rad however wide the joint limit is opened.

**THAT PARAGRAPH IS WRONG, found 2026-08-07 and left standing so the correction is visible.**
`action in [-1, 1]` is an assumption, not a fact: `PPORunnerCfg` sets no `clip_actions` and the env
does not clamp, so the policy's Gaussian output is unbounded. `track2_lean_probe.py` measured the
Stage D checkpoint commanding its right hip roll to **-503 mrad off default, i.e. |action| = 2.01**,
and the joint then rests on its range-of-motion stop. The sweep below still stops at +-1.0, so
**`dv_step` ~ 0.56 and the +-0.50 push window derived from it are bounds on the wrong quantity** --
too small, by an unmeasured amount. Re-run this sweep past +-1.0 before either number is used
again, and note the joint limit becomes the real ceiling once the action stops being one.

**AND SO WAS THE JOINT, found 2026-08-08 while doing exactly that.** The sweep drove
`("rb_servo_r_hip", "lb_servo_l_hip")` under the name `HIP_ROLL`. Those joints' axes, carried out
to the world frame at the nominal pose, are `[0, 0, 1]`: they are the hip **YAW**, and the URDF
gives them +-1.57. The hip **ROLL** is `*_hip_*_thigh`, axis `[1, 0, 0]`, limits +-0.55 -- the
joint every other Stage D measurement means by "hip roll". So the old `dv_stand = 0.384` bounded
"how wide can the support polygon get by TOEING OUT", not "by rolling the hips out".

Two further consequences, both from `track2_symmetry_probe.py`'s pinned mirror test:

  * the hip rolls are **PARALLEL, not mirrored** -- `l_hip +0.25` and `r_hip +0.25` both move their
    own foot ~20 mm to the robot's LEFT. So `hold(a, a)`, which is what the old sweep did, is a
    whole-body SIDE-SHIFT (a lean); a SPLAY needs the two commands opposite-signed;
  * therefore both the symmetric and the antisymmetric drive have to be swept, per pair, rather
    than assumed.

This version sweeps hip roll, hip yaw and ankle roll, symmetric and antisymmetric, out to |action|
= 4.0, and prints the achieved joint angle against its range-of-motion limit so the handover from
"action-limited" to "joint-limited" is visible instead of assumed.

  python -u scripts/track2_splay_probe.py --headless
"""

"""Launch Isaac Sim Simulator first."""

import argparse
import math

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", type=str, default="PLEN-Track2-Stand-v0")
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--settle_steps", type=int, default=120, help="steps to hold each commanded pose.")
parser.add_argument("--ground_z", type=float, default=0.0)
parser.add_argument("--min_base_height", type=float, default=0.12,
                    help="base z below this = collapsed, not a stance (nominal base sits at 0.162).")
parser.add_argument("--max_tilt_deg", type=float, default=25.0,
                    help="torso tilt above this = fallen, not a stance.")
parser.add_argument("--seed", type=int, default=0)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import PLEN_ISSAC.tasks  # noqa: F401,E402
from PLEN_ISSAC.tasks.direct.plen_track2 import capture_point as cp  # noqa: E402
from PLEN_ISSAC.tasks.direct.plen_track2 import plen_track2_env_cfg as t2cfg  # noqa: E402

# (right joint, left joint) per pair. World axes computed from real_urdf/plen_real.urdf at the
# nominal pose, so the ROLE is measured rather than inferred from the name.
JOINT_PAIRS = [
    ("hip_roll", "r_hip_r_thigh", "l_hip_l_thigh"),        # world x -- the sideways joint
    ("hip_yaw", "rb_servo_r_hip", "lb_servo_l_hip"),       # world z -- what this probe used to sweep
    ("ankle_roll", "r_ankle_r_foot", "l_ankle_l_foot"),    # world x at the foot
]
AMPS = (0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0)


def main() -> int:
    cfg = t2cfg.PlenTrack2StandEnvCfg()
    cfg.scene.num_envs = args_cli.num_envs
    cfg.sim.device = args_cli.device
    cfg.seed = args_cli.seed
    cfg.events.push_robot = None          # no shoves while measuring a static pose

    env = gym.make(args_cli.task, cfg=cfg).unwrapped
    dev = env.device
    feet = env._feet_body_ids_robot
    names = [env.robot.data.joint_names[i] for i in env._ctrl_dof_idx]
    env.reset()

    scale = float(env.cfg.action_scale)
    lim = env.robot.data.joint_pos_limits[0]      # (n_dof, 2), AFTER any T11 / override edits
    dflt = env.robot.data.default_joint_pos[0]
    print(f"[SPLAY] leg action_scale = {scale:.4f} rad, so |action| = 1.0 reaches default "
          f"+- {scale:.4f} rad ({math.degrees(scale):.1f} deg) and nothing clamps the action above that")
    print("[SPLAY] joints swept, with the RANGE OF MOTION actually in force:")
    for tag, rn, ln in JOINT_PAIRS:
        for n in (rn, ln):
            d = env._ctrl_dof_idx[names.index(n)]
            lo, hi = float(lim[d, 0]), float(lim[d, 1])
            print(f"    {tag:11s} {n:18s} default {float(dflt[d]):+.3f}   limits ({lo:+.3f}, {hi:+.3f}) rad"
                  f"   = action ({(lo - float(dflt[d]))/scale:+.2f}, {(hi - float(dflt[d]))/scale:+.2f})")

    def hold(spec: dict) -> dict:
        """Drive the named controlled joints to the given ACTION values, hold, and measure."""
        act = torch.zeros(env.num_envs, cfg.action_space, device=dev)
        for jn, v in spec.items():
            act[:, names.index(jn)] = v
        for _ in range(args_cli.settle_steps):
            env.step(act)
        q_reached = {jn: float(env.robot.data.joint_pos[:, env._ctrl_dof_idx[names.index(jn)]].median())
                     for jn in spec}
        fpos = env.robot.data.body_link_pos_w[:, feet, :]
        fquat = env.robot.data.body_link_quat_w[:, feet, :]
        corners = cp.sole_corners_w(fpos, fquat, env._cp_sole_centers, cp.SOLE_HALF_EXTENT)
        fz = env.contact_sensor.data.net_forces_w[:, env._feet_body_ids, 2]
        contact = (fz > 0.1).float()
        # STILL STANDING? "both feet touching" is NOT enough: a robot that has done the splits and
        # collapsed has both soles flat on the ground and a very wide corner-to-corner extent, and
        # it was scoring as the widest stance in this table (symmetric hip roll +-0.25 read 190 mm
        # of "support width", which a side-shift cannot physically produce). Falling contaminating
        # a policy-free probe is a documented repeat offender on this project.
        h = env.robot.data.root_pos_w[:, 2] - args_cli.ground_z
        g = env.robot.data.projected_gravity_b
        tilt = torch.rad2deg(torch.acos((-g[:, 2]).clamp(-1.0, 1.0)))
        upright = (h > args_cli.min_base_height) & (tilt < args_cli.max_tilt_deg)
        cy = corners[..., 1]
        big = 1e9
        w = (cy * contact.unsqueeze(-1) - big * (1 - contact.unsqueeze(-1))).amax(dim=(1, 2)) - \
            (cy * contact.unsqueeze(-1) + big * (1 - contact.unsqueeze(-1))).amin(dim=(1, 2))
        sep = (fpos[:, 0, 1] - fpos[:, 1, 1]).abs()
        both = (contact.sum(dim=1) == 2) & upright
        return {
            "width": float(w[both].median()) if both.any() else float("nan"),
            "sep": float(sep[both].median()) if both.any() else float("nan"),
            "both_down": float(both.float().mean()),
            "upright": float(upright.float().mean()),
            "height": float(h.median()),
            "tilt": float(tilt.median()),
            "q": q_reached,
        }

    omega = math.sqrt(9.81 / 0.145)
    print(f"\n[SPLAY] omega = {omega:.3f} rad/s (h = 0.145 m, measured)")
    best = None      # (label, half-width, dv)
    base = hold({})
    print(f"\n  nominal (all actions 0): foot sep {base['sep']*1000:.1f} mm, support width "
          f"{base['width']*1000:.1f} mm, half-width {base['width']*500:.1f} mm, "
          f"base z {base['height']*1000:.0f} mm, tilt {base['tilt']:.1f} deg, "
          f"{base['upright']*100:.0f} % upright")
    print("  A pose only counts as a STANCE if both feet touch AND the robot is still standing "
          "(base z > "
          f"{args_cli.min_base_height*1000:.0f} mm, tilt < {args_cli.max_tilt_deg:.0f} deg). Without "
          "that guard a\n  collapsed splits scores as the widest support polygon in the table.")
    if base["width"] == base["width"]:
        best = ("nominal", base["width"] / 2.0, base["width"] / 2.0 * omega)

    for tag, rn, ln in JOINT_PAIRS:
        for mode, sr, sl in (("ANTISYMMETRIC (splay)", -1.0, +1.0), ("symmetric (side-shift)", +1.0, +1.0)):
            print(f"\n  {tag} -- {mode}")
            print("   action   foot sep  support width  half-width   dv to push xi out   q_right   q_left"
                  "   both down")
            for a in AMPS:
                for s in (+1.0, -1.0):
                    r = hold({rn: s * sr * a, ln: s * sl * a})
                    lab = f"{tag} {mode.split()[0].lower()} {s*a:+.2f}"
                    if r["both_down"] < 0.5 or r["width"] != r["width"]:
                        print(f"   {s*a:+6.2f}   -- not a stance: {r['both_down']*100:.0f} % both down"
                              f" AND upright ({r['upright']*100:.0f} % upright, base z"
                              f" {r['height']*1000:.0f} mm, tilt {r['tilt']:.0f} deg) --")
                        continue
                    hw = r["width"] / 2.0
                    dv = hw * omega
                    star = ""
                    if best is None or hw > best[1]:
                        best, star = (lab, hw, dv), "  <-- widest"
                    print(f"   {s*a:+6.2f}  {r['sep']*1000:8.1f}  {r['width']*1000:12.1f}  {hw*1000:9.1f}  "
                          f"{dv:16.3f}   {r['q'][rn]:+7.3f}  {r['q'][ln]:+7.3f}   "
                          f"{r['both_down']*100:8.0f} %  z {r['height']*1000:5.0f} tilt {r['tilt']:4.0f}{star}")
            print("   q_right / q_left are the ACHIEVED joint angles [rad]. Where they stop moving as")
            print("   the action grows, the JOINT LIMIT has taken over from the action and no further")
            print("   push range is bought by a larger command.")

    print()
    if best is None:
        print("[SPLAY] no pose held double support -- cannot bound the stance.")
        env.close()
        return 1

    a_best, hw_best, dv_stand = best
    # A swing foot planted at the same hip-roll extreme reaches this far outboard of the stance
    # foot; that is the widest catch step the ACTION SPACE allows, whatever the joint limit says.
    reach = hw_best - (cp.SOLE_HALF_EXTENT[1])   # outer edge of the widest stance, minus sole half
    dv_step = (hw_best + reach) * omega

    print("=" * 88)
    print(f"  widest stance      {a_best}   support half-width {hw_best*1000:.1f} mm")
    print(f"  dv_stand           {dv_stand:.3f} m/s   <-- below this, a catch step is NEVER required")
    print(f"  dv_step (approx)   {dv_step:.3f} m/s   <-- above this, no reachable step helps")
    print(f"  Stage D's push range must sit BETWEEN them. It is currently "
          f"+-{float(t2cfg.PlenTrack2StandEnvCfg().events.push_robot.params['velocity_range'][1]):.2f}.")
    if dv_step <= dv_stand:
        print("  *** THE WINDOW IS EMPTY: the reachable step cannot outrun the widest stance. ***")
        print("      Raising the push cannot produce a catch step on this action space; it would")
        print("      only produce a wider splay and then a fall. That is a Stage D design finding,")
        print("      not a training failure -- action_scale or the stance would have to change.")
    else:
        mid = 0.5 * (dv_stand + dv_step)
        print(f"  => a push range of about +-{mid:.2f} m/s sits in the middle of the window.")
    print("=" * 88)
    env.close()
    return 0


if __name__ == "__main__":
    code = main()
    simulation_app.close()
    raise SystemExit(code)
