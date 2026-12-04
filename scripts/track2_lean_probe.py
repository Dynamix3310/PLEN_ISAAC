#!/usr/bin/env python3
"""Put a number on the rightward lean the operator sees: 「站立時身體會往右邊歪」.

Written 2026-08-07. The lean is a GUI observation with no measurement behind it, and the decisive
test for its cause -- swapping the two hip rolls' `bench_sysid.FREQ_FIT` entries and retraining --
needs a scalar that can flip sign, otherwise "did it flip?" is answered by eye on two videos.

Four quantities, all measured on a STANDING robot (the push event is off by default, because the
lean is a standing observation and a shove would swamp it):

  lean_y        CoM lateral offset from the midpoint between the feet, in the base yaw frame.
                +y is the robot's LEFT, so a RIGHTWARD lean is NEGATIVE. This is the quantity the
                operator is looking at, and it is frame-unambiguous.
  roll_deg      base roll from `projected_gravity_b[:, 1]`, same sign convention.
  load_share    right foot's share of total vertical contact force. 0.5 = even. A lean that is
                only a posture shows up in lean_y and not here; a lean that actually transfers
                weight shows up in both, and THAT is the hardware risk -- P9 says these servos are
                1.68-1.95x worse weight-bearing than hung.
  roll_cmd      each hip roll's mean position minus its default, which says whether the lean is
                being actively held or is where the robot settles.

Confounds, stated rather than buried:

  * `com_displacement` is randomized per episode, so any single env carries a lateral CoM bias.
    It is zero-mean by construction, so the POPULATION median over many envs is unbiased -- but a
    per-env reading is not evidence of anything. Hence percentiles over envs, never one env.
  * The feet are rolled ~10.8 deg outward and stand on one sole edge each (2026-08-07), so a
    left/right difference in sole tilt is expected and is NOT itself a lean.

  python -u scripts/track2_lean_probe.py --checkpoint logs/.../model_3450.pt --headless
"""

"""Launch Isaac Sim Simulator first."""

import argparse
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--checkpoint", type=str, default="",
                    help="omit together with --nominal to measure the model itself, no policy.")
parser.add_argument("--nominal", action="store_true", default=False,
                    help="POLICY-FREE control: hold every action at 0 (= the default pose) and "
                    "measure the same four quantities. This is what separates a lean the POLICY "
                    "learned from a lean the MODEL has. Without it, a frame convention or an "
                    "asymmetric ROM limit reads exactly like a learned lean.")
parser.add_argument("--task", type=str, default="PLEN-Track2-Stand-v0")
parser.add_argument("--num_envs", type=int, default=128)
parser.add_argument("--steps", type=int, default=1200, help="policy steps to watch (100 Hz).")
parser.add_argument("--settle", type=int, default=200, help="steps discarded before measuring.")
parser.add_argument(
    "--hip_roll_limit", type=float, default=-1.0,
    help="if >=0, rewrite BOTH hip-roll position limits to (-x, +x) rad for this run only. The "
    "A/B for 'is the lean the policy leaning on an asymmetric range-of-motion stop?': T11's "
    "ROM_LIMIT_RAD gives the right hip roll (-0.4736, +0.3863) against the left's (-0.3863, "
    "+0.6481), and the trained policy rests the right one ON its lower stop. Run the SAME "
    "checkpoint against symmetric limits and see whether the posture moves. Note this changes "
    "checkpoint semantics -- a policy trained against a wall balances against it -- so read the "
    "result as 'is the wall load-bearing', not as a better policy.",
)
parser.add_argument("--push", action="store_true", default=False,
                    help="leave the DR push ON. Default is off: the lean is a STANDING observation.")
parser.add_argument("--tag", type=str, default="")
parser.add_argument("--seed", type=int, default=0)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import PLEN_ISSAC.tasks  # noqa: F401,E402
from PLEN_ISSAC.tasks.direct.plen_track2 import bench_sysid  # noqa: E402
from PLEN_ISSAC.tasks.direct.plen_track2 import capture_point as cp  # noqa: E402
from PLEN_ISSAC.tasks.direct.plen_track2.agents.rsl_rl_ppo_cfg import PPORunnerCfg  # noqa: E402
from PLEN_ISSAC.tasks.direct.plen_track2.plen_track2_env_cfg import ARM_MIRROR_PAIRS  # noqa: E402

MM = 1000.0


def env_cfg_for(task: str):
    import importlib
    mod, cls = gym.spec(task).kwargs["env_cfg_entry_point"].split(":")
    return getattr(importlib.import_module(mod), cls)()


def pct(t: torch.Tensor, q: float) -> float:
    return float(torch.quantile(t.flatten().float(), q))


def main() -> int:
    ckpt = Path(args_cli.checkpoint).resolve()
    cfg = env_cfg_for(args_cli.task)
    cfg.scene.num_envs = args_cli.num_envs
    cfg.sim.device = args_cli.device
    cfg.seed = args_cli.seed
    if not args_cli.push:
        cfg.events.push_robot = None
    if args_cli.hip_roll_limit >= 0.0:
        cfg.hip_roll_limit_override = args_cli.hip_roll_limit

    agent_cfg = PPORunnerCfg()
    env = gym.make(args_cli.task, cfg=cfg)
    wrapped = RslRlVecEnvWrapper(env, clip_actions=getattr(agent_cfg, "clip_actions", None))
    if args_cli.nominal:
        policy = None
    else:
        if not ckpt.is_file():
            print(f"[LEAN] no such checkpoint: {ckpt}  (use --nominal for the policy-free control)")
            return 1
        runner = OnPolicyRunner(wrapped, agent_cfg.to_dict(), log_dir=None, device=args_cli.device)
        runner.load(str(ckpt))
        policy = runner.get_inference_policy(device=wrapped.unwrapped.device)

    e = wrapped.unwrapped
    dev = e.device
    feet_r = e._feet_body_ids_robot          # [l_foot, r_foot]
    feet_c = e._feet_body_ids

    jn = list(e.robot.data.joint_names)
    roll_i = [jn.index("l_hip_l_thigh"), jn.index("r_hip_r_thigh")]
    roll_t = torch.tensor(roll_i, device=dev)
    gl, dl = bench_sysid.FREQ_FIT["l_hip_l_thigh"]
    gr, dr = bench_sysid.FREQ_FIT["r_hip_r_thigh"]

    who = "NOMINAL POSE (policy-free)" if args_cli.nominal else ckpt.name
    print(f"[LEAN] {who} {args_cli.tag}  task {args_cli.task}  push={'ON' if args_cli.push else 'OFF'}")
    print(f"[LEAN] cfg {type(cfg).__name__}   transport {tuple(cfg.hifi.transport_delay_range_ms)} ms")
    print(f"[LEAN] hip-roll FREQ_FIT IN FORCE:  left gain {gl:.1f} delay {dl:.1f} ms   "
          f"right gain {gr:.1f} delay {dr:.1f} ms   (right/left gain {gr/gl:.2f})")
    print(f"[LEAN] {args_cli.num_envs} envs, {args_cli.steps} steps, first {args_cli.settle} discarded")
    print("[LEAN] SIGN: +y is the robot's LEFT, so a RIGHTWARD lean is NEGATIVE.")

    ARMS = ["torso_r_shoulder", "r_shoulder_rs_servo", "torso_l_shoulder", "l_shoulder_ls_servo"]
    rec = {k: [] for k in ("lean_y", "roll_deg", "pitch_deg", "share_r", "droll_l", "droll_r", "fz_l", "fz_r",
                           "trk_l", "trk_r", "tgt_l", "tgt_r", *[f"arm_{n}" for n in ARMS],
                           "arm_com_y")}
    arm_t = torch.tensor([jn.index(n) for n in ARMS], device=dev)
    arm_bodies = [i for i, n in enumerate(e.robot.data.body_names)
                  if any(k in n for k in ("shoulder", "arm", "hand", "rs_servo", "ls_servo"))]
    arm_b = torch.tensor(arm_bodies, device=dev) if arm_bodies else None
    # the two hip rolls' index within the CONTROLLED joint vector, which is what `_target_joint_pos`
    # is indexed by -- not the articulation's full joint order
    ctrl_names = [e.robot.data.joint_names[i] for i in e._ctrl_dof_idx]
    croll = [ctrl_names.index("l_hip_l_thigh"), ctrl_names.index("r_hip_r_thigh")]

    zero_act = torch.zeros(e.num_envs, cfg.action_space, device=dev)
    obs = wrapped.get_observations()
    with torch.inference_mode():
        for t in range(args_cli.steps):
            obs, _, _, _ = wrapped.step(zero_act if policy is None else policy(obs))
            if t < args_cli.settle:
                continue

            mass = e.robot.root_physx_view.get_masses().to(dev)
            com_p, _ = cp.com_state(
                e.robot.data.body_com_pos_w, e.robot.data.body_com_lin_vel_w, mass
            )
            fpos = e.robot.data.body_link_pos_w[:, feet_r, :2]        # (N,2,2) world xy
            mid = fpos.mean(dim=1)                                     # midpoint between the feet

            # base yaw frame: +y unit vector in world
            qw, qx, qy, qz = e.robot.data.root_quat_w.unbind(-1)
            yaw = torch.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
            left = torch.stack((-torch.sin(yaw), torch.cos(yaw)), dim=1)
            rec["lean_y"].append(((com_p[:, :2] - mid) * left).sum(-1).cpu())

            g_y = e.robot.data.projected_gravity_b[:, 1].clamp(-1.0, 1.0)
            rec["roll_deg"].append(torch.rad2deg(torch.asin(g_y)).cpu())
            # PITCH, added 2026-08-09. `rew_lean_bias` is roll-ONLY by design ("a forward lean is
            # how a biped accelerates into a step"), and the two `torso_*_shoulder` joints the arm
            # terms constrain are the FORE-AFT ones -- so an arm term can push the asymmetry onto
            # the pitch axis, where nothing was looking. The operator saw exactly that by eye on the
            # low-pass run and NOT on its QuarterLat twin, which is why this is now measured.
            rec["pitch_deg"].append(
                torch.rad2deg(torch.asin(e.robot.data.projected_gravity_b[:, 0].clamp(-1, 1))).cpu())

            fz = e.contact_sensor.data.net_forces_w[:, feet_c, 2].clamp_min(0.0)   # (N,2) [l,r]
            tot = fz.sum(-1).clamp_min(1e-6)
            rec["share_r"].append((fz[:, 1] / tot).cpu())
            rec["fz_l"].append(fz[:, 0].cpu())
            rec["fz_r"].append(fz[:, 1].cpu())

            # ARM POSTURE. Nothing in the reward set penalises it -- Stage A2 deleted
            # `rew_arm_posture` and `rew_joint_positions`, and `arm_swing_abs` is telemetry. An
            # asymmetric arm is therefore free, and it is not cosmetic: the arms are 38 g of a
            # 356 g robot, so one arm held 50 mm further out moves the whole CoM ~5 mm sideways,
            # which is the same order as the lean this probe measures.
            qa = e.robot.data.joint_pos[:, arm_t]
            da = e.robot.data.default_joint_pos[:, arm_t]
            for k, n in enumerate(ARMS):
                rec[f"arm_{n}"].append((qa[:, k] - da[:, k]).cpu())
            if arm_b is not None:
                am = e.robot.root_physx_view.get_masses().to(dev)[:, arm_b]
                ap = e.robot.data.body_com_pos_w[:, arm_b, :2]
                acm = (ap * am.unsqueeze(-1)).sum(1) / am.sum(1, keepdim=True).clamp_min(1e-9)
                rec["arm_com_y"].append(((acm - com_p[:, :2]) * left).sum(-1).cpu())

            q = e.robot.data.joint_pos[:, roll_t]
            d = e.robot.data.default_joint_pos[:, roll_t]
            rec["droll_l"].append((q[:, 0] - d[:, 0]).cpu())
            rec["droll_r"].append((q[:, 1] - d[:, 1]).cpu())

            # TRACKING ERROR: where the joint is versus where it was TOLD to be. The action can only
            # ask for `default +- action_scale`, so a joint resting outside that range is not
            # holding a commanded posture -- it is losing to the load. On these servos that is the
            # P9 finding (1.68-1.95x worse weight-bearing than hung) showing up in the standing pose.
            tgt = e._target_joint_pos[:, croll]
            rec["tgt_l"].append((tgt[:, 0] - d[:, 0]).cpu())
            rec["tgt_r"].append((tgt[:, 1] - d[:, 1]).cpu())
            rec["trk_l"].append((q[:, 0] - tgt[:, 0]).cpu())
            rec["trk_r"].append((q[:, 1] - tgt[:, 1]).cpu())

    wrapped.close()
    R = {k: torch.cat(v) for k, v in rec.items()}

    print("\n=== STANDING ASYMMETRY ===")
    ly = R["lean_y"]
    print(f"  lean_y  CoM - feet midpoint, base frame:  p10 {pct(ly,.1)*MM:+7.2f}  "
          f"med {pct(ly,.5)*MM:+7.2f}  p90 {pct(ly,.9)*MM:+7.2f}  mm   (- = leaning RIGHT)")
    pd = R["pitch_deg"]
    print(f"  pitch_deg base pitch from projected gravity:p10 {pct(pd,.1):+7.2f}  "
          f"med {pct(pd,.5):+7.2f}  p90 {pct(pd,.9):+7.2f}  deg   (+ = nose DOWN / leaning FORWARD)")
    rd = R["roll_deg"]
    print(f"  roll_deg base roll from projected gravity: p10 {pct(rd,.1):+7.2f}  "
          f"med {pct(rd,.5):+7.2f}  p90 {pct(rd,.9):+7.2f}  deg")
    sr = R["share_r"]
    print(f"  load_share RIGHT foot's share of Fz:      p10 {pct(sr,.1):7.3f}  "
          f"med {pct(sr,.5):7.3f}  p90 {pct(sr,.9):7.3f}        (0.5 = even)")
    print(f"  mean Fz  left {float(R['fz_l'].mean()):6.3f} N   right {float(R['fz_r'].mean()):6.3f} N   "
          f"(body weight 3.50 N)")
    print(f"  hip roll held off default:  left {pct(R['droll_l'],.5)*1000:+7.1f} mrad   "
          f"right {pct(R['droll_r'],.5)*1000:+7.1f} mrad")

    # Is either hip roll PARKED ON A STOP? The action can only reach `default +- action_scale`
    # (0.25 rad), so a joint resting further out than that is not being commanded there -- it is
    # being pushed there and held by a limit. The limits themselves are asymmetric: T11's
    # `ROM_LIMIT_RAD` measured the right hip roll's travel as (-0.4736, +0.3863) against the left's
    # (-0.3863, +0.6481), which is an alternative explanation for a lean that has nothing to do
    # with the servo fits, and the one the handoff names if the FREQ_FIT swap fails to flip it.
    print("\n=== ARM POSTURE (nothing in the reward set penalises this) ===")
    for n in ARMS:
        v = R[f"arm_{n}"]
        print(f"  {n:22s} p10 {pct(v,.1)*1000:+8.1f}  med {pct(v,.5)*1000:+8.1f}  "
              f"p90 {pct(v,.9)*1000:+8.1f}  mrad off default")
    if R.get("arm_com_y") is not None and len(R["arm_com_y"]):
        v = R["arm_com_y"]
        print(f"  arm-cluster CoM, lateral offset from the whole-body CoM:")
        print(f"    p10 {pct(v,.1)*MM:+8.2f}  med {pct(v,.5)*MM:+8.2f}  p90 {pct(v,.9)*MM:+8.2f} mm"
              f"   (- = arms hang to the RIGHT)")
    # The two SCALARS the arm reward terms actually charge, so the probe and the training telemetry
    # (`arm_dev_abs`, `arm_asym_abs`) are the same measurement. Mismatch uses ARM_MIRROR_PAIRS'
    # sign, verified by the pinned kinematic test in track2_symmetry_probe.py section E:
    # symmetric <=> q_r + q_l = 0, because the two shoulder axes are anti-mirrored in the URDF.
    dev_sq = sum(R[f"arm_{n}"] ** 2 for n in ARMS)
    mis_sq = sum((R[f"arm_{r}"] + s * R[f"arm_{l}"]) ** 2 for r, l, s in ARM_MIRROR_PAIRS)
    print(f"  deviation  sum (q - default)^2      p10 {pct(dev_sq,.1):7.4f}  med {pct(dev_sq,.5):7.4f}"
          f"  p90 {pct(dev_sq,.9):7.4f}  rad^2   <- what rew_arm_default_pose charges")
    print(f"  MISMATCH   sum (q_r + q_l)^2        p10 {pct(mis_sq,.1):7.4f}  med {pct(mis_sq,.5):7.4f}"
          f"  p90 {pct(mis_sq,.9):7.4f}  rad^2   <- what rew_arm_symmetry charges")
    print("  Both are ~0 for a symmetric pose. They separate only when the arms move TOGETHER:")
    print("  a mirrored arm SWING grows the deviation and leaves the mismatch at zero.")
    print("  MIRROR CHECK: the two shoulder abduction joints have MIRRORED urdf limits")
    print("  (r_shoulder_rs_servo -0.15..+1.57, l_shoulder_ls_servo -1.57..+0.15), so a symmetric")
    print("  arm pose needs OPPOSITE-SIGNED commands. Equal signs = one arm out, one arm in.")

    print("\n=== COMMANDED, OR LOSING TO THE LOAD? ===")
    for side, tk, qk in (("left ", "tgt_l", "trk_l"), ("right", "tgt_r", "trk_r")):
        print(f"  {side} hip roll  commanded {pct(R[tk],.5)*1000:+7.1f} mrad off default "
              f"(reachable +-{cfg.action_scale*1000:.0f})   position - target "
              f"{pct(R[qk],.5)*1000:+7.1f} mrad   p90 {pct(R[qk],.9)*1000:+7.1f}")

    print("\n=== IS A HIP ROLL SITTING ON ITS RANGE-OF-MOTION STOP? ===")
    lim = e.robot.data.joint_pos_limits[0, roll_t, :]
    for k, (side, key) in enumerate((("left ", "droll_l"), ("right", "droll_r"))):
        lo, hi = float(lim[k, 0]), float(lim[k, 1])
        q = pct(R[key], .5) + float(e.robot.data.default_joint_pos[0, roll_t[k]])
        d_lo, d_hi = q - lo, hi - q
        near = "AT THE LOWER STOP" if d_lo < 0.01 else ("AT THE UPPER STOP" if d_hi < 0.01 else "free")
        print(f"  {side} hip roll  rests {q:+.4f} rad   limits ({lo:+.4f}, {hi:+.4f})   "
              f"clearance lo {d_lo*1000:+7.1f} / hi {d_hi*1000:+7.1f} mrad   -> {near}")
    print(f"  reachable by ACTION alone: default +- {cfg.action_scale:.3f} rad "
          f"({cfg.action_scale*1000:.0f} mrad). A joint resting beyond that is held there by a")
    print("  limit or by gravity, not commanded there.")

    print("\n=== HOW TO READ THIS ===")
    print("  The population median is the number that must FLIP when the two hip rolls' FREQ_FIT")
    print("  entries are swapped, if the bench asymmetry is the cause. A single env's value is")
    print("  meaningless -- `com_displacement` randomization gives each episode its own lateral")
    print("  bias, zero-mean over the population and nothing like zero within one episode.")
    print("  lean_y and load_share answer different questions: a posture that leans without")
    print("  transferring weight is cosmetic, one that transfers weight is the hardware risk.")
    return 0


if __name__ == "__main__":
    code = main()
    simulation_app.close()
    raise SystemExit(code)
