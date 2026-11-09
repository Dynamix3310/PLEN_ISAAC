#!/usr/bin/env python3
"""Measure the standing posture a Stage D checkpoint actually produces. Policy-driven, headless.

Written 2026-08-06 to settle four things that the training scalars could not, after the operator's
GUI verdict on `model_1250.pt`: "no visible shake; the feet stand in a /\\ splay with only the left
and right EDGES of the soles touching; it never steps because it never falls."

Each of the four has a decision hanging on it:

  1. **How wide is the support polygon, really?** Every "does a catch step even get required?"
     argument rests on it. `capture_point.py`'s own gate rig assumed a 35 mm stance half-width and
     that was an ASSUMPTION, never a measurement of what the policy learned. A splayed stance is
     wider, and a wider stance needs a bigger push before stepping beats standing firm.
  2. **How wrong is the support model when the foot is not flat?** `capture_point.py` credits a
     contacting foot with its WHOLE sole rectangle and says so: "exact whenever the foot is flat,
     which is the posture the term is trying to produce". The policy did not produce a flat foot,
     so the caveat is live for the whole run. This measures the error instead of arguing about it.
  3. **Is the 50 Hz contact flicker a real bounce or a threshold artefact?** If the normal force
     actually reaches ~0 the foot is leaving the ground; if it merely dips under the 0.1 N test
     while staying loaded, the test is too sensitive at 2.8 % of body weight.
  4. **Does xi ever leave the support polygon at all?** If it does not, the capture-point term is
     identically 0 through every push and CANNOT be asking for a catch step -- which would make
     the acceptance criterion ("lateral_step_m >= 0.024 at dv 0.2") a request for a behaviour that
     is not optimal at that dv, rather than a behaviour the robot failed to learn.

Nothing here changes training. It loads a checkpoint and watches.

  python -u scripts/track2_stance_diag.py --checkpoint logs/.../model_1250.pt --headless
"""

"""Launch Isaac Sim Simulator first."""

import argparse
import math
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--task", type=str, default="PLEN-Track2-Stand-v0")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--steps", type=int, default=1500, help="policy steps to watch (100 Hz).")
parser.add_argument("--push_scale", type=float, default=-1.0, help="default: the trained ceiling.")
parser.add_argument("--force", action="store_true", default=False)
parser.add_argument(
    "--ground_band", type=float, default=0.0015,
    help="a sole corner counts as REALLY touching if it is within this of the ground [m].",
)
parser.add_argument("--ground_z", type=float, default=0.0, help="ground height [m]. Flat ground here.")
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

import importlib  # noqa: E402

import PLEN_ISSAC.tasks  # noqa: F401,E402
from PLEN_ISSAC.tasks.direct.plen_track2 import capture_point as cp  # noqa: E402
from PLEN_ISSAC.tasks.direct.plen_track2 import plen_track2_env_cfg as t2cfg  # noqa: E402
from PLEN_ISSAC.tasks.direct.plen_track2.agents.rsl_rl_ppo_cfg import PPORunnerCfg  # noqa: E402

_PIN_ITERS = 1.0e12


def pct(t: torch.Tensor, q: float) -> float:
    return float(torch.quantile(t.flatten().float(), q))


def main() -> int:
    ckpt = Path(args_cli.checkpoint).resolve()
    # `--task` was accepted but IGNORED here: the cfg was hard-coded to PlenTrack2StandEnvCfg, so
    # the env was always built with Track 2's observation (72) whatever task was named, and a
    # Track 3 checkpoint (40) simply failed to load. That is mistake #3 on this project's own list
    # ("--task ignored when building the cfg"). Resolve it from the registry, as the other probes do.
    _mod, _cls = gym.spec(args_cli.task).kwargs["env_cfg_entry_point"].split(":")
    cfg = getattr(importlib.import_module(_mod), _cls)()

    import re
    m = re.search(r"model_(\d+)\.pt$", ckpt.name)
    it = int(m.group(1)) if m else None
    start = float(cfg.push_curriculum_start)
    ceiling = (start + (1.0 - start) * min(1.0, (it or 0) / float(cfg.push_curriculum_iters))) if it else 1.0
    scale = args_cli.push_scale if args_cli.push_scale >= 0.0 else ceiling
    if scale > ceiling + 1e-9 and not args_cli.force:
        print(f"[DIAG] REFUSED: push_scale {scale:.4f} > trained ceiling {ceiling:.4f} (D15 rule).")
        return 2
    peak_dv = float(cfg.events.push_robot.params["velocity_range"][1])

    cfg.scene.num_envs = args_cli.num_envs
    cfg.sim.device = args_cli.device
    cfg.seed = args_cli.seed
    cfg.push_curriculum_start = scale
    cfg.push_curriculum_iters = _PIN_ITERS

    agent_cfg = PPORunnerCfg()
    env = gym.make(args_cli.task, cfg=cfg)
    wrapped = RslRlVecEnvWrapper(env, clip_actions=getattr(agent_cfg, "clip_actions", None))
    runner = OnPolicyRunner(wrapped, agent_cfg.to_dict(), log_dir=None, device=args_cli.device)
    runner.load(str(ckpt))
    policy = runner.get_inference_policy(device=wrapped.unwrapped.device)

    e = wrapped.unwrapped
    dev = e.device
    feet = e._feet_body_ids_robot
    dirs = cp.support_directions(cfg.capture_point_n_dirs, dev, torch.float32)
    centers = e._cp_sole_centers

    print(f"[DIAG] {ckpt.name}  iteration {it}   push scale {scale:.4f} -> dv peak "
          f"{scale * peak_dv:.4f} m/s   ({args_cli.num_envs} envs x {args_cli.steps} steps)")

    rec = {k: [] for k in (
        "stance_y", "sup_model_w", "sup_true_w", "d_model", "d_true", "tilt_l", "tilt_r",
        "tiltx_l", "tiltx_r", "fz_l", "fz_r", "n_true_corners", "xi_y", "com_y", "in_contact",
        *[f"cz_{s}{c}" for s in "lr" for c in range(4)],
    )}
    push_peaks = []          # (dv, peak d_true, peak |xi-com| ) per detected push
    active = torch.zeros(e.num_envs, dtype=torch.bool, device=dev)
    peak_d = torch.zeros(e.num_envs, device=dev)
    peak_xi = torch.zeros(e.num_envs, device=dev)
    push_dv = torch.zeros(e.num_envs, device=dev)

    obs = wrapped.get_observations()
    with torch.inference_mode():
        for _ in range(args_cli.steps):
            obs, _, _, _ = wrapped.step(policy(obs))

            mass = e.robot.root_physx_view.get_masses().to(dev)
            com_p, com_v = cp.com_state(
                e.robot.data.body_com_pos_w, e.robot.data.body_com_lin_vel_w, mass
            )
            fpos = e.robot.data.body_link_pos_w[:, feet, :]
            fquat = e.robot.data.body_link_quat_w[:, feet, :]
            corners = cp.sole_corners_w(fpos, fquat, centers, cp.SOLE_HALF_EXTENT)  # (N,2,4,3)
            fz = e.contact_sensor.data.net_forces_w[:, e._feet_body_ids, 2]          # (N,2)
            contact = (fz > 0.1).float()

            out_model = cp.capture_point_distance(
                com_p, com_v, corners, contact, dirs,
                min_height=cfg.capture_point_min_height,
                flight_distance=cfg.capture_point_flight_dist,
                max_distance=cfg.capture_point_max_dist,
            )

            # TRUE support: only corners actually within `ground_band` of THE GROUND, on a foot that
            # is in contact. This is the polygon the robot can really put its CoP in.
            #
            # The reference MUST be the ground plane, not the lowest corner. Referencing it to
            # `min(corner z)` (as the first version of this script did) collapses the polygon to a
            # point the instant any corner penetrates slightly: the plane follows the deepest corner
            # down, every other corner is then "too high", and the measurement reports a robot
            # balancing on one vertex. That produced a nonsense 50 mm median excursion against a
            # 16 mm capture point -- two numbers that cannot both be true, which is what gave it
            # away. Flat ground here, so the ground is z = 0.
            near = (corners[..., 2] - args_cli.ground_z) < args_cli.ground_band   # (N,2,4)
            true_act = near.float() * contact.unsqueeze(-1)                          # (N,2,4)
            # reuse the support-function machinery with a per-CORNER mask
            proj = torch.einsum("nfcj,kj->nfck", corners[..., :2], dirs)
            proj = torch.where(true_act.bool().unsqueeze(-1), proj, torch.full_like(proj, -float("inf")))
            sup = torch.amax(proj, dim=(1, 2))
            gap = out_model["xi"] @ dirs.t() - sup
            d_true = torch.clamp(torch.amax(gap, dim=-1), min=0.0)
            any_true = true_act.sum(dim=(1, 2)) > 0
            d_true = torch.where(any_true, d_true, torch.full_like(d_true, cfg.capture_point_flight_dist))
            d_true = torch.clamp(d_true, max=cfg.capture_point_max_dist)

            # lateral extents
            cy = corners[..., 1]
            w_model = (cy * contact.unsqueeze(-1) - 1e9 * (1 - contact.unsqueeze(-1))).amax(dim=(1, 2)) - \
                      (cy * contact.unsqueeze(-1) + 1e9 * (1 - contact.unsqueeze(-1))).amin(dim=(1, 2))
            w_true = (cy * true_act - 1e9 * (1 - true_act)).amax(dim=(1, 2)) - \
                     (cy * true_act + 1e9 * (1 - true_act)).amin(dim=(1, 2))

            # Per-foot tilt in BOTH axes. `sole_corners_w` orders the corners
            # (-hx,-hy), (-hx,+hy), (+hx,+hy), (+hx,-hy), so 1,2 are the +y side and 2,3 the +x side.
            # Measuring only the lateral one is how the first run of this script reported "the feet
            # are flat" while simultaneously reporting only 4 of 8 corners on the ground -- two
            # results that cannot both hold, and the fore-aft axis was the missing half.
            tilt = corners[:, :, [1, 2], 2].mean(-1) - corners[:, :, [0, 3], 2].mean(-1)  # (N,2) lateral
            tilt_x = corners[:, :, [2, 3], 2].mean(-1) - corners[:, :, [0, 1], 2].mean(-1)  # (N,2) fore-aft

            rec["stance_y"].append((fpos[:, 0, 1] - fpos[:, 1, 1]).abs().cpu())
            rec["sup_model_w"].append(w_model.cpu())
            rec["sup_true_w"].append(w_true.cpu())
            rec["d_model"].append(out_model["dist"].cpu())
            rec["d_true"].append(d_true.cpu())
            rec["tilt_l"].append(tilt[:, 0].cpu())
            rec["tilt_r"].append(tilt[:, 1].cpu())
            rec["tiltx_l"].append(tilt_x[:, 0].cpu())
            rec["tiltx_r"].append(tilt_x[:, 1].cpu())
            for _f, _s in ((0, "l"), (1, "r")):
                for _c in range(4):
                    rec[f"cz_{_s}{_c}"].append((corners[:, _f, _c, 2] - args_cli.ground_z).cpu())
            rec["fz_l"].append(fz[:, 0].cpu())
            rec["fz_r"].append(fz[:, 1].cpu())
            rec["n_true_corners"].append(true_act.sum(dim=(1, 2)).cpu())
            rec["xi_y"].append(out_model["xi"][:, 1].cpu())
            rec["com_y"].append(com_p[:, 1].cpu())
            rec["in_contact"].append(contact.sum(dim=1).cpu())

            # push bookkeeping: rising edge of the recovery window
            w = e._push_window_left
            fresh = (w >= e.cfg.push_recovery_window_steps) & (~active)
            if fresh.any():
                push_dv = torch.where(fresh, e._push_force_b[:, :2].norm(dim=1), push_dv)
                peak_d = torch.where(fresh, torch.zeros_like(peak_d), peak_d)
                peak_xi = torch.where(fresh, torch.zeros_like(peak_xi), peak_xi)
            live = w > 0
            peak_d = torch.where(live, torch.maximum(peak_d, d_true), peak_d)
            peak_xi = torch.where(
                live, torch.maximum(peak_xi, (out_model["xi"] - com_p[:, :2]).norm(dim=1)), peak_xi
            )
            done = active & (~live)
            if done.any():
                for i in torch.nonzero(done).flatten().tolist():
                    push_peaks.append((float(push_dv[i]), float(peak_d[i]), float(peak_xi[i])))
            active = live

    R = {k: torch.cat(v) for k, v in rec.items()}
    # Read the two body constants off the robot rather than hard-coding them: this script carried
    # 0.3564 kg and a 0.145 m CoM height, both from the 356 g description, and silently reported
    # them for the 800 g one (2026-09-06).
    _m = e.robot.root_physx_view.get_masses()[0]
    R["total_mass_kg"] = float(_m.sum())
    _com_w = e.robot.data.body_com_pos_w[0].cpu()          # per-link CoM, already in world
    _com_z = float((_com_w[:, 2] * _m).sum() / _m.sum())
    R["com_height_m"] = _com_z - float(e.scene.env_origins[0, 2].cpu())
    mm = 1000.0

    print("\n=== 1. STANCE AND SUPPORT POLYGON (what the policy actually learned) ===")
    print(f"  foot-to-foot lateral separation   p10 {pct(R['stance_y'],.1)*mm:7.1f}  "
          f"med {pct(R['stance_y'],.5)*mm:7.1f}  p90 {pct(R['stance_y'],.9)*mm:7.1f}  mm")
    print(f"  support width, MODEL (whole soles) med {pct(R['sup_model_w'],.5)*mm:7.1f} mm "
          f"-> half-width {pct(R['sup_model_w'],.5)*mm/2:6.1f} mm")
    print(f"  support width, TRUE  (touching)    med {pct(R['sup_true_w'],.5)*mm:7.1f} mm "
          f"-> half-width {pct(R['sup_true_w'],.5)*mm/2:6.1f} mm")
    hw = pct(R["sup_true_w"], .5) / 2.0
    # omega = sqrt(g / CoM height). This was hard-coded to 0.145 m -- the 356 g robot's CoM height.
    # The mass-corrected description sits at 0.1323 m, which moves omega 8.226 -> 8.612 and the
    # threshold below by about 5 %. Read it from the robot instead of assuming it (2026-09-06).
    omega = math.sqrt(9.81 / max(1e-6, R["com_height_m"]))
    print(f"  CoM height {R['com_height_m'] * 1000:.1f} mm -> omega {omega:.3f} rad/s")
    print(f"  => dv needed to push xi OUT of the TRUE polygon: {hw * omega:.3f} m/s")
    print(f"     (trained ceiling here is dv {scale * peak_dv:.3f}; configured max is {peak_dv:.3f})")

    print("\n=== 2. IS THE FOOT FLAT? ===")
    # AXIS NAMES, and they are the opposite of the obvious guess. The sole box is
    # `size="0.041 0.0629 0.004"`, so local x is the 41 mm dimension and local y the 62.9 mm one --
    # a foot is longer than it is wide, which makes local y the FORE-AFT axis and local x LATERAL.
    # Labelling them the other way round is what made the first run of this script report "the feet
    # are flat" (it was reading the long axis, which genuinely is flat) while the operator was
    # looking at an 11 deg sideways roll.
    for side, key, axis in (("left", "tiltx_l", "LATERAL (41mm axis)  +x - -x"),
                            ("right", "tiltx_r", "LATERAL (41mm axis)  +x - -x"),
                            ("left", "tilt_l", "FORE-AFT (63mm axis) +y - -y"),
                            ("right", "tilt_r", "FORE-AFT (63mm axis) +y - -y")):
        t = R[key]
        print(f"  {side:5s} {axis}:  p10 {pct(t,.1)*mm:+7.2f}  "
              f"med {pct(t,.5)*mm:+7.2f}  p90 {pct(t,.9)*mm:+7.2f}  mm   (0 = flat)")
    print("  per-corner height above ground [mm]  (corner order: -x-y, -x+y, +x+y, +x-y)")
    for s, nm in (("l", "left "), ("r", "right")):
        vals = "  ".join(f"{pct(R[f'cz_{s}{c}'], .5)*mm:+7.2f}" for c in range(4))
        print(f"    {nm} med:{vals}")
    n = R["n_true_corners"].float()
    print(f"  sole corners actually within {args_cli.ground_band*1000:.1f} mm of the ground, of 8:")
    print(f"    med {pct(n,.5):.1f}   p10 {pct(n,.1):.1f}   p90 {pct(n,.9):.1f}   "
          f"(8 = both feet flat, 4 = two edges, 2 = one edge)")

    print("\n=== 3. CONTACT FORCE -- real bounce or threshold artefact? ===")
    # Was hard-coded 0.3564 kg -- the 356 g robot. This one weighs what its description says.
    total_w = R["total_mass_kg"] * 9.81
    for side, key in (("left", "fz_l"), ("right", "fz_r")):
        f = R[key]
        below = float((f <= 0.1).float().mean()) * 100
        print(f"  {side:5s} Fz [N]  p01 {pct(f,.01):7.3f}  med {pct(f,.5):7.3f}  p99 {pct(f,.99):7.3f}"
              f"   below the 0.1 N contact test {below:5.1f} % of steps")
    print(f"  body weight is {total_w:.2f} N ({R['total_mass_kg'] * 1000:.0f} g), "
          f"so the 0.1 N test trips at "
          f"{0.1/total_w*100:.1f} % of body weight")

    print("\n=== 4. HOW WRONG IS THE SUPPORT MODEL? ===")
    dm, dt_ = R["d_model"], R["d_true"]
    print(f"  dist(xi,S) MODEL  med {pct(dm,.5)*mm:7.2f}  p90 {pct(dm,.9)*mm:7.2f}  p99 {pct(dm,.99)*mm:7.2f} mm")
    print(f"  dist(xi,S) TRUE   med {pct(dt_,.5)*mm:7.2f}  p90 {pct(dt_,.9)*mm:7.2f}  p99 {pct(dt_,.99)*mm:7.2f} mm")
    print(f"  the model UNDERSTATES the distance by  med {(pct(dt_,.5)-pct(dm,.5))*mm:+7.2f} mm, "
          f"p90 {(pct(dt_,.9)-pct(dm,.9))*mm:+7.2f} mm")
    print(f"  fraction of steps where MODEL says 0 but TRUE says > 0:  "
          f"{float(((dm <= 0) & (dt_ > 0)).float().mean())*100:5.1f} %")

    print("\n=== 5. DOES xi EVER LEAVE THE SUPPORT POLYGON DURING A PUSH? ===")
    if not push_peaks:
        print("  no completed push windows observed -- raise --steps")
    else:
        import statistics as st
        dvs = [p[0] for p in push_peaks]
        pds = [p[1] for p in push_peaks]
        pxs = [p[2] for p in push_peaks]
        out = sum(1 for d in pds if d > 1e-6)
        print(f"  {len(push_peaks)} push windows.  applied |dv| med {st.median(dvs):.3f} "
              f"max {max(dvs):.3f} m/s")
        print(f"  peak |xi - CoM| during the window   med {st.median(pxs)*mm:6.2f}  max {max(pxs)*mm:6.2f} mm")
        print(f"  peak TRUE dist(xi,S)                med {st.median(pds)*mm:6.2f}  max {max(pds)*mm:6.2f} mm")
        print(f"  windows where xi left the polygon at all: {out}/{len(push_peaks)} "
              f"({out/len(push_peaks)*100:.1f} %)")
        print("  => if this is ~0, the capture-point term is identically 0 through the pushes and")
        print("     CANNOT be requesting a catch step. Standing firm would then be the CORRECT")
        print("     answer at this dv, not a failure to learn one.")

    wrapped.close()
    return 0


if __name__ == "__main__":
    code = main()
    simulation_app.close()
    raise SystemExit(code)
