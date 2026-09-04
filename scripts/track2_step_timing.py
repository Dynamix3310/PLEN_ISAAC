#!/usr/bin/env python3
"""Measure `lateral_step_m` -- the Stage D acceptance quantity -- time-aligned to push events.

Written 2026-08-07. Stage D has been trained four times and the operator has WATCHED a multi-step
lateral catch recovery, but the number the plan accepts on has never been measured on any
checkpoint. `track2_stance_diag.py` counts touchdowns and `track2_push_recovery_probe.py` takes a
running max of foot displacement over a fixed window -- neither answers "how far did the swing foot
travel between lifting off and planting, and how long did that take from the impulse".

What this measures, per PUSH EVENT (not per step, not per episode):

  t0        rising edge of `_push_window_left` == the impulse instant. Record dv (world-frame,
            planar), the CoM, the base and both feet.
  lift-off  a foot that was in contact leaves it AFTER t0 -> the swing foot, and its lift position.
  plant     that same foot regains contact -> `t_plant` and three displacements, all projected on
            the push direction `u = dv/|dv|`:

              lateral_step_m   (foot_plant - foot_liftoff) . u    the foot's OWN travel
              foot - CoM       (foot_plant - com_plant)    . u    the criterion's frame
              foot - base      (foot_plant - base_plant)   . u    what the old probe reported

            `TRACK2_PLAN.md` Stage D asks for `foot - CoM` and the old probe reports `foot - base`;
            those differ by the CoM's offset from the root link, so BOTH are printed here rather
            than one being silently substituted for the other.

Three traps this script is built around, each of which has already produced a wrong conclusion on
this project:

  1. **A falling robot fakes every stepping statistic.** A toppling robot is on one foot constantly
     and its feet travel a long way. Events whose episode terminated inside the window are counted
     and reported SEPARATELY and never enter the step statistics. The reported step rate is over
     SURVIVORS, with the survivor count printed next to it.
  2. **The null behaviour is not zero-with-noise, it is NO EVENT AT ALL.** A robot that stands firm
     produces no lift-off, so it contributes to the denominator of "did it step" and to nothing
     else. Averaging a 0 m step into `lateral_step_m` would drag the number toward zero for a
     policy that is correctly declining to step. Standing-firm events are counted, not averaged in.
  3. **dv here is the PLANAR MAGNITUDE |dv|**, measured from the impulse actually applied, not the
     per-axis `velocity_range` bound. The impulse samples x and y independently, so a "+-0.50"
     range reaches |dv| = 0.71. Binning by the per-axis bound would compare two different pushes.
     `dv_stand` = 0.409 m/s and `dv_step` ~ 0.56 are planar quantities, so this is the frame that
     makes them comparable.

Everything is world-frame. The impulse is applied as `root_vel_w[:, :3] += dv` (the buffer's `_b`
suffix is a misnomer inherited from the persistent-force term it replaced), so the push direction
is a world direction and the feet and CoM are read in the same frame.

  python -u scripts/track2_step_timing.py --checkpoint logs/.../model_3450.pt --headless
"""

"""Launch Isaac Sim Simulator first."""

import argparse
import math
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--task", type=str, default="PLEN-Track2-Stand-v0")
parser.add_argument("--num_envs", type=int, default=128)
parser.add_argument("--steps", type=int, default=3000, help="policy steps to watch (100 Hz).")
parser.add_argument("--window", type=int, default=100, help="steps tracked after each impulse (100 = 1.0 s).")
parser.add_argument(
    "--min_air_ms", type=float, default=40.0,
    help="an air phase shorter than this is the sole's edge bounce, not a step. A real catch step "
    "is ~120 ms of air; the measured contact flicker is ~20 ms (see track2_stance_diag.py).",
)
parser.add_argument("--push_scale", type=float, default=-1.0, help="default: the checkpoint's trained ceiling.")
parser.add_argument("--force", action="store_true", default=False, help="allow push_scale above that ceiling.")
parser.add_argument("--dv_lo", type=float, default=0.409, help="dv_stand: below this no step is required.")
parser.add_argument("--dv_hi", type=float, default=0.56, help="dv_step: above this no reachable step helps.")
parser.add_argument("--com_height", type=float, default=0.1450, help="measured CoM height [m] for omega.")
parser.add_argument("--tag", type=str, default="", help="label printed in the header.")
parser.add_argument("--seed", type=int, default=0)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import statistics as st  # noqa: E402

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import PLEN_ISSAC.tasks  # noqa: F401,E402
from PLEN_ISSAC.tasks.direct.plen_track2 import capture_point as cp  # noqa: E402
from PLEN_ISSAC.tasks.direct.plen_track2.agents.rsl_rl_ppo_cfg import PPORunnerCfg  # noqa: E402

_PIN_ITERS = 1.0e12
MM = 1000.0


def med(v):
    return st.median(v) if v else float("nan")


def env_cfg_for(task: str):
    """Build the cfg the TASK registers, not a hardcoded one.

    The three Stand variants differ only in `transport_delay_range_ms`, so instantiating
    `PlenTrack2StandEnvCfg` for every task would silently measure the ablations at FULL transport
    delay -- i.e. it would answer the latency question with the latency removed from the answer.
    """
    import importlib
    mod, cls = gym.spec(task).kwargs["env_cfg_entry_point"].split(":")
    return getattr(importlib.import_module(mod), cls)()


def main() -> int:
    ckpt = Path(args_cli.checkpoint).resolve()
    cfg = env_cfg_for(args_cli.task)
    if not hasattr(cfg, "push_curriculum_start"):
        print(f"[STEP] REFUSED: {args_cli.task} is not a Stand-family task.")
        return 2
    td = tuple(cfg.hifi.transport_delay_range_ms)
    print(f"[STEP] cfg {type(cfg).__name__}   transport_delay_range_ms {td[0]:.1f}-{td[1]:.1f} ms")

    # -- the D15 rule, enforced in code: never probe above the dv this checkpoint was trained at.
    import re
    m = re.search(r"model_(\d+)\.pt$", ckpt.name)
    it = int(m.group(1)) if m else None
    start = float(cfg.push_curriculum_start)
    ceiling = (start + (1.0 - start) * min(1.0, (it or 0) / float(cfg.push_curriculum_iters))) if it else 1.0
    scale = args_cli.push_scale if args_cli.push_scale >= 0.0 else ceiling
    if scale > ceiling + 1e-9 and not args_cli.force:
        print(f"[STEP] REFUSED: push_scale {scale:.4f} > trained ceiling {ceiling:.4f} (D15 rule).")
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
    N = e.num_envs
    dt = e.step_dt
    feet_r = e._feet_body_ids_robot          # [l_foot, r_foot] articulation ids
    feet_c = e._feet_body_ids                # same order, contact-sensor ids
    dirs = cp.support_directions(cfg.capture_point_n_dirs, dev, torch.float32)
    centers = e._cp_sole_centers
    omega = math.sqrt(9.81 / args_cli.com_height)

    jnames = list(e.robot.data.joint_names)
    roll_idx = torch.tensor([jnames.index("l_hip_l_thigh"), jnames.index("r_hip_r_thigh")], device=dev)

    print(f"[STEP] {ckpt.name} {args_cli.tag}  task {args_cli.task}  iteration {it}")
    print(f"[STEP] push scale {scale:.4f} -> per-axis dv peak {scale * peak_dv:.4f} m/s "
          f"(planar reaches x sqrt(2) = {scale * peak_dv * math.sqrt(2):.4f})")
    print(f"[STEP] {N} envs x {args_cli.steps} steps = {N * args_cli.steps * dt:.0f} robot-seconds; "
          f"window {args_cli.window} steps = {args_cli.window * dt * 1000:.0f} ms")
    print(f"[STEP] omega {omega:.3f} rad/s from h = {args_cli.com_height:.4f} m  ->  1/omega "
          f"{1000.0 / omega:.1f} ms")

    # ---- per-FOOT air-phase state, tracked continuously (NOT per event) -------------------------
    # The feet bounce. `track2_stance_diag.py` measured the contact force reaching 0.000 N at p01
    # with the sole standing on one long edge at ~10.8 deg of roll, and the first version of THIS
    # script duly reported a median of 6 touchdowns per second and "steps" of 3 mm arriving 30 ms
    # after the impulse. Those are the bounce, not steps. A step is credited only when the air phase
    # that precedes the touchdown lasts at least `--min_air_ms`; a real catch step is ~120 ms of
    # air (that is why `feet_air_time`'s 0.2 s threshold had to be dropped in Stage C), so the
    # debounce is far below the signal and far above the bounce.
    min_air = max(1, int(round(args_cli.min_air_ms / 1000.0 / dt)))
    air_n = torch.zeros(N, 2, dtype=torch.long, device=dev)      # consecutive steps out of contact
    air_p0 = torch.zeros(N, 2, 2, device=dev)                    # foot xy when the air phase began
    air_g0 = torch.full((N, 2), -1, dtype=torch.long, device=dev)  # global step when it began

    # ---- per-event tracking state -------------------------------------------------------------
    ev_on = torch.zeros(N, dtype=torch.bool, device=dev)
    ev_t = torch.zeros(N, dtype=torch.long, device=dev)
    ev_g0 = torch.zeros(N, dtype=torch.long, device=dev)         # global step of the impulse
    ev_dv = torch.zeros(N, device=dev)
    ev_u = torch.zeros(N, 2, device=dev)
    ev_com0 = torch.zeros(N, 2, device=dev)
    ev_foot0 = torch.zeros(N, 2, 2, device=dev)
    ev_plant = torch.zeros(N, dtype=torch.bool, device=dev)      # a catch step has been recorded
    ev_pt = torch.zeros(N, dtype=torch.long, device=dev)         # its plant time [steps since t0]
    ev_trav = torch.zeros(N, device=dev)                         # lateral_step_m
    ev_fcom = torch.zeros(N, device=dev)                         # (foot - CoM) . u at plant
    ev_fbase = torch.zeros(N, device=dev)                        # (foot - base) . u at plant
    ev_fcom0 = torch.zeros(N, device=dev)                        # same foot, (foot - CoM) . u at t0
    ev_air = torch.zeros(N, device=dev)                          # that step's air time [s]
    ev_which = torch.zeros(N, dtype=torch.long, device=dev)      # 0 = left, 1 = right
    ev_best = torch.full((N,), -9.9, device=dev)                 # best (foot - CoM).u over ALL plants
    ev_nstep = torch.zeros(N, dtype=torch.long, device=dev)      # debounced steps in the window
    ev_lifted = torch.zeros(N, dtype=torch.bool, device=dev)     # a real (debounced) air phase began
    ev_lms = torch.zeros(N, device=dev)                          # impulse -> lift-off of that step
    ev_peakxi = torch.zeros(N, device=dev)                       # peak |xi - CoM|
    # dist(xi, S) is read ONLY on frames with at least one foot down. `capture_point_distance`
    # returns `flight_distance` (0.3 m) whenever both feet are airborne, so a peak taken over all
    # frames reports 300.00 mm for any robot that hops -- the flight constant, not an excursion.
    ev_dist_pk = torch.zeros(N, device=dev)                      # peak dist(xi, S), in support only
    ev_dist_end = torch.zeros(N, device=dev)                     # dist(xi, S) at the last in-support frame
    ev_caught = torch.zeros(N, dtype=torch.bool, device=dev)     # dist went out and came back to 0
    ev_marg_p = torch.zeros(N, device=dev)                       # support edge - xi, along u, at plant
    ev_marg_m = torch.full((N,), 9.9, device=dev)                # worst such margin in the window
    ev_sat = torch.zeros(N, 2, device=dev)                       # hip-roll steps at >=99 % effort
    ev_died = torch.zeros(N, dtype=torch.bool, device=dev)

    rows = []            # closed events

    def close(mask):
        """Flush finished events into `rows`."""
        for i in torch.nonzero(mask).flatten().tolist():
            p = bool(ev_plant[i])
            rows.append(dict(
                dv=float(ev_dv[i]),
                died=bool(ev_died[i]),
                lifted=bool(ev_lifted[i]),
                planted=p,
                t_plant_ms=float(ev_pt[i]) * dt * 1000.0 if p else float("nan"),
                t_lift_ms=float(ev_lms[i]) * 1000.0 if p else float("nan"),
                air_ms=float(ev_air[i]) * 1000.0 if p else float("nan"),
                marg_p=float(ev_marg_p[i]) if p else float("nan"),
                marg_m=float(ev_marg_m[i]),
                travel=float(ev_trav[i]) if p else float("nan"),
                fcom=float(ev_fcom[i]) if p else float("nan"),
                fbase=float(ev_fbase[i]) if p else float("nan"),
                dfcom=float(ev_fcom[i] - ev_fcom0[i]) if p else float("nan"),
                best=float(ev_best[i]) if p else float("nan"),
                nstep=int(ev_nstep[i]),
                peakxi=float(ev_peakxi[i]),
                dist_pk=float(ev_dist_pk[i]),
                dist_end=float(ev_dist_end[i]),
                caught=bool(ev_caught[i]),
                which="L" if int(ev_which[i]) == 0 else "R",
                sat_l=float(ev_sat[i, 0]) / max(1, int(ev_t[i])),
                sat_r=float(ev_sat[i, 1]) / max(1, int(ev_t[i])),
                steps=int(ev_t[i]),
            ))

    obs = wrapped.get_observations()
    n_interrupted = 0
    gstep = 0

    with torch.inference_mode():
        for _ in range(args_cli.steps):
            obs, _, dones, _ = wrapped.step(policy(obs))
            dones = dones.to(dev).bool().flatten()

            # re-read each step: the mass/CoM randomization events rewrite these on every reset
            mass = e.robot.root_physx_view.get_masses().to(dev)
            com_p, com_v = cp.com_state(
                e.robot.data.body_com_pos_w, e.robot.data.body_com_lin_vel_w, mass
            )
            fpos = e.robot.data.body_link_pos_w[:, feet_r, :]          # (N,2,3) world
            fquat = e.robot.data.body_link_quat_w[:, feet_r, :]
            base = e.robot.data.root_pos_w[:, :2]
            fz = e.contact_sensor.data.net_forces_w[:, feet_c, 2]
            contact = fz > 0.1                                          # (N,2)
            corners = cp.sole_corners_w(fpos, fquat, centers, cp.SOLE_HALF_EXTENT)
            out = cp.capture_point_distance(
                com_p, com_v, corners, contact.float(), dirs,
                min_height=cfg.capture_point_min_height,
                flight_distance=cfg.capture_point_flight_dist,
                max_distance=cfg.capture_point_max_dist,
            )
            tau = e.robot.data.applied_torque[:, roll_idx].abs()
            elim = e.robot.data.joint_effort_limits[:, roll_idx].abs()

            # -- 1. deaths first. An env that terminated has ALREADY been teleported back to its
            #       reset pose by this point, so every position read this step is meaningless for
            #       it. Close the event as died BEFORE any transition detection touches it.
            d_ev = dones & ev_on
            if d_ev.any():
                ev_died = torch.where(d_ev, torch.ones_like(ev_died), ev_died)
                close(d_ev)
                ev_on = ev_on & ~d_ev

            # -- 2. per-foot air phases, tracked for EVERY env whether or not an event is open, so
            #       a phase that began before the impulse is recognisable as such and never
            #       credited as a response to it.
            began = (~contact) & (air_n == 0) & (~dones.unsqueeze(-1))
            air_p0 = torch.where(began.unsqueeze(-1), fpos[..., :2], air_p0)
            air_g0 = torch.where(began, torch.full_like(air_g0, gstep), air_g0)
            landed = contact & (air_n > 0)
            air_len = air_n.clone()                                       # length of the phase ending now
            air_n = torch.where(contact, torch.zeros_like(air_n), air_n + 1)
            air_n = torch.where(dones.unsqueeze(-1), torch.zeros_like(air_n), air_n)

            live = ev_on & ~dones
            if live.any():
                ev_t = torch.where(live, ev_t + 1, ev_t)
                u = ev_u
                # per-foot displacement along the push direction, in three frames
                f_u = (fpos[..., :2] * u.unsqueeze(1)).sum(-1)                     # (N,2)
                com_u = (com_p[:, :2] * u).sum(-1)                                 # (N,)
                base_u = (base * u).sum(-1)                                        # (N,)
                lift_u = (air_p0 * u.unsqueeze(1)).sum(-1)                          # (N,2)

                # support function along the push direction, over the corners of the feet that are
                # actually down: `sup_u - xi_u` is the margin by which the polygon covers the
                # capture point in the direction that matters. Unlike `foot - CoM` this accounts
                # for the sole's own 20.5 mm half-width, and unlike dist(xi,S) it is signed.
                proj_u = (corners[..., :2] * u[:, None, None, :]).sum(-1)            # (N,2,4)
                in_sup = contact.any(-1)
                sup_u = torch.where(
                    contact.unsqueeze(-1), proj_u, torch.full_like(proj_u, -float("inf"))
                ).amax(dim=(1, 2))
                marg = sup_u - (out["xi"] * u).sum(-1)

                # a REAL step: an air phase at least `min_air` long, that began STRICTLY after the
                # impulse, ending in a touchdown inside the window. Strictly: the interval event
                # fires at the END of a control step, so a phase beginning on the impulse's own
                # step began before the shove reached the robot.
                step = (
                    live.unsqueeze(-1)
                    & landed
                    & (air_len >= min_air)
                    & (air_g0 > ev_g0.unsqueeze(-1))
                )
                ev_lifted = ev_lifted | (
                    live.unsqueeze(-1) & (~contact) & (air_n >= min_air) & (air_g0 > ev_g0.unsqueeze(-1))
                ).any(-1)
                if step.any():
                    ev_nstep = ev_nstep + step.sum(-1)
                    ar = torch.arange(N, device=dev)
                    # if both feet plant on the same step, take the left one (arbitrary, rare)
                    w = torch.argmax(step.long(), dim=-1)
                    sel = step.any(-1)
                    # (a) the FIRST such step fixes the timing and `lateral_step_m`
                    first = sel & ~ev_plant
                    ev_which = torch.where(first, w, ev_which)
                    ev_pt = torch.where(first, ev_t, ev_pt)
                    ev_air = torch.where(first, air_len[ar, w].float() * dt, ev_air)
                    ev_lms = torch.where(first, (air_g0[ar, w] - ev_g0).float() * dt, ev_lms)
                    ev_marg_p = torch.where(first, marg, ev_marg_p)
                    ev_trav = torch.where(first, f_u[ar, w] - lift_u[ar, w], ev_trav)
                    ev_fcom = torch.where(first, f_u[ar, w] - com_u, ev_fcom)
                    ev_fbase = torch.where(first, f_u[ar, w] - base_u, ev_fbase)
                    ev_fcom0 = torch.where(
                        first, (ev_foot0[ar, w] * u).sum(-1) - (ev_com0 * u).sum(-1), ev_fcom0
                    )
                    ev_plant = ev_plant | sel
                    # (b) the BEST plant over the whole window. The first foot to land is not
                    #     necessarily the catching one -- the operator watched this policy CHAIN
                    #     steps, and it is the furthest-out plant that decides whether the support
                    #     polygon ever covers xi.
                    cand = torch.where(step, f_u - com_u.unsqueeze(-1), torch.full_like(f_u, -9.9))
                    ev_best = torch.where(sel, torch.maximum(ev_best, cand.amax(-1)), ev_best)

                ev_peakxi = torch.where(
                    live, torch.maximum(ev_peakxi, (out["xi"] - com_p[:, :2]).norm(dim=1)), ev_peakxi
                )
                # dist(xi, S) is the quantity the reward actually optimizes, and unlike a foot
                # displacement it answers the physical question directly: did the support polygon
                # end up covering the capture point again? Read only while a foot is down.
                sup_live = live & in_sup
                ev_dist_pk = torch.where(sup_live, torch.maximum(ev_dist_pk, out["dist"]), ev_dist_pk)
                ev_dist_end = torch.where(sup_live, out["dist"], ev_dist_end)
                ev_caught = ev_caught | (sup_live & (ev_dist_pk > 1e-4) & (out["dist"] <= 1e-4))
                ev_marg_m = torch.where(sup_live, torch.minimum(ev_marg_m, marg), ev_marg_m)
                ev_sat = torch.where(
                    live.unsqueeze(-1), ev_sat + (tau >= 0.99 * elim).float(), ev_sat
                )

                fin = live & (ev_t >= args_cli.window)
                if fin.any():
                    close(fin)
                    ev_on = ev_on & ~fin

            # -- 3. new impulses. `_push_window_left` is set to its maximum by the event and
            #       decremented once per control step, so it equals the maximum only on the step
            #       the push landed.
            fresh = e._push_window_left >= e.cfg.push_recovery_window_steps
            fresh = fresh & ~dones
            if fresh.any():
                clash = fresh & ev_on
                if clash.any():
                    n_interrupted += int(clash.sum())
                    ev_on = ev_on & ~clash          # dropped, not closed: its window was cut short
                dvv = e._push_force_b[:, :2]
                mag = dvv.norm(dim=1)
                ok = fresh & (mag > 1e-6)
                ev_on = ev_on | ok
                ev_t = torch.where(ok, torch.zeros_like(ev_t), ev_t)
                ev_dv = torch.where(ok, mag, ev_dv)
                ev_u = torch.where(ok.unsqueeze(-1), dvv / mag.clamp_min(1e-9).unsqueeze(-1), ev_u)
                ev_com0 = torch.where(ok.unsqueeze(-1), com_p[:, :2], ev_com0)
                ev_foot0 = torch.where(ok.unsqueeze(-1).unsqueeze(-1), fpos[..., :2], ev_foot0)
                # the impulse's global step: an air phase that began BEFORE it is not a response
                # to it, and must not be credited as one
                ev_g0 = torch.where(ok, torch.full_like(ev_g0, gstep), ev_g0)
                ev_plant = ev_plant & ~ok
                ev_lifted = ev_lifted & ~ok
                ev_died = ev_died & ~ok
                ev_caught = ev_caught & ~ok
                ev_pt = torch.where(ok, torch.zeros_like(ev_pt), ev_pt)
                ev_air = torch.where(ok, torch.zeros_like(ev_air), ev_air)
                ev_nstep = torch.where(ok, torch.zeros_like(ev_nstep), ev_nstep)
                ev_trav = torch.where(ok, torch.zeros_like(ev_trav), ev_trav)
                ev_fcom = torch.where(ok, torch.zeros_like(ev_fcom), ev_fcom)
                ev_fbase = torch.where(ok, torch.zeros_like(ev_fbase), ev_fbase)
                ev_fcom0 = torch.where(ok, torch.zeros_like(ev_fcom0), ev_fcom0)
                ev_best = torch.where(ok, torch.full_like(ev_best, -9.9), ev_best)
                ev_peakxi = torch.where(ok, torch.zeros_like(ev_peakxi), ev_peakxi)
                ev_lms = torch.where(ok, torch.zeros_like(ev_lms), ev_lms)
                ev_dist_pk = torch.where(ok, torch.zeros_like(ev_dist_pk), ev_dist_pk)
                ev_dist_end = torch.where(ok, torch.zeros_like(ev_dist_end), ev_dist_end)
                ev_marg_p = torch.where(ok, torch.zeros_like(ev_marg_p), ev_marg_p)
                ev_marg_m = torch.where(ok, torch.full_like(ev_marg_m, 9.9), ev_marg_m)
                ev_sat = torch.where(ok.unsqueeze(-1), torch.zeros_like(ev_sat), ev_sat)

            gstep += 1

    wrapped.close()

    # ---- report --------------------------------------------------------------------------------
    if not rows:
        print("[STEP] no completed push windows -- raise --steps")
        return 1

    surv = [r for r in rows if not r["died"]]
    dead = [r for r in rows if r["died"]]
    print(f"\n=== EVENTS ===  {len(rows)} push windows closed "
          f"({len(surv)} survived the window, {len(dead)} terminated inside it, "
          f"{n_interrupted} re-pushed mid-window and dropped)")
    print("  A terminated event contributes to survival and to NOTHING else: a toppling robot is on")
    print("  one foot constantly and its feet travel far, which fakes every stepping statistic.")

    print(f"  step = an air phase >= {args_cli.min_air_ms:.0f} ms ({min_air} control steps) that BEGAN after "
          f"the impulse and ended in a touchdown.")
    print("  Shorter air phases are the sole-edge bounce measured in track2_stance_diag.py and are")
    print("  NOT steps; counting them reported 3 mm 'steps' arriving 30 ms after the impulse.")

    edges = [0.0, 0.10, 0.20, 0.30, 0.409, 0.50, 0.56, 0.70, 9.9]
    print(f"\n=== BY PLANAR |dv| ===   (dv_stand {args_cli.dv_lo:.3f}, dv_step {args_cli.dv_hi:.2f})")
    print("   |dv| band   |   n   surv | stepped  |lateral_step| foot-CoM  foot-base| t_plant |"
          " peak dist | xi back")
    print("      m/s      |        %   | %of surv |     mm     |    mm        mm    |   ms    |"
          " (xi,S) mm |  inside")
    for a, b in zip(edges[:-1], edges[1:]):
        blk = [r for r in rows if a <= r["dv"] < b]
        if not blk:
            continue
        bs = [r for r in blk if not r["died"]]
        pl = [r for r in bs if r["planted"]]
        out_ev = [r for r in bs if r["dist_pk"] > 1e-4]
        back = sum(1 for r in out_ev if r["caught"])
        print(f"  {a:5.3f}-{min(b,0.75):5.3f}  | {len(blk):4d} {100*len(bs)/len(blk):5.1f} | "
              f"{100*len(pl)/max(1,len(bs)):5.1f}({len(pl):3d})| "
              f"{med([r['travel'] for r in pl])*MM:9.1f}  | "
              f"{med([r['fcom'] for r in pl])*MM:8.1f} {med([r['fbase'] for r in pl])*MM:9.1f} | "
              f"{med([r['t_plant_ms'] for r in pl]):7.1f} | "
              f"{med([r['dist_pk'] for r in bs])*MM:9.2f} | "
              f"{100*back/max(1,len(out_ev)):5.1f}% ({back}/{len(out_ev)})")

    band = [r for r in rows if args_cli.dv_lo <= r["dv"] <= args_cli.dv_hi]
    bs = [r for r in band if not r["died"]]
    pl = [r for r in bs if r["planted"]]
    lifted_only = [r for r in bs if r["lifted"] and not r["planted"]]
    firm = [r for r in bs if not r["lifted"]]
    print(f"\n=== ACCEPTANCE BAND  {args_cli.dv_lo:.3f} <= |dv| <= {args_cli.dv_hi:.2f} ===")
    print(f"  events {len(band)}   survived the window {len(bs)} ({100*len(bs)/max(1,len(band)):.1f} %)")
    if not bs:
        print("  NO SURVIVORS in the band -- every acceptance number below would be measured on a")
        print("  falling robot. Nothing is reported.")
    else:
        print(f"  of the {len(bs)} survivors:  {len(pl)} lifted a foot AND planted it "
              f"({100*len(pl)/len(bs):.1f} %)")
        print(f"                          {len(lifted_only)} lifted but had not planted inside the "
              f"{args_cli.window*dt*1000:.0f} ms window")
        print(f"                          {len(firm)} never left the ground (stood firm)")
        if pl:
            def q(vals, p):
                v = sorted(vals)
                return v[min(len(v) - 1, max(0, int(p * len(v))))]

            for key, name in (("travel", "lateral_step_m   (foot_plant - foot_liftoff) . u"),
                              ("fcom", "foot - CoM at plant, FIRST step            . u"),
                              ("best", "foot - CoM at plant, FURTHEST step         . u"),
                              ("fbase", "foot - base at plant, FIRST step           . u"),
                              ("dfcom", "GROWTH of foot-CoM over the event          . u")):
                vals = [r[key] for r in pl]
                print(f"  {name}:  p10 {q(vals,.1)*MM:7.1f}  med {med(vals)*MM:7.1f}  "
                      f"p90 {q(vals,.9)*MM:7.1f}  mm")
            tl = [r["t_lift_ms"] for r in pl]
            tp = [r["t_plant_ms"] for r in pl]
            am = [r["air_ms"] for r in pl]
            print(f"  time impulse -> LIFT-OFF:                        p10 {q(tl,.1):7.1f}  "
                  f"med {med(tl):7.1f}  p90 {q(tl,.9):7.1f}  ms   <- the latency-sensitive half")
            print(f"  time impulse -> plant:                           p10 {q(tp,.1):7.1f}  "
                  f"med {med(tp):7.1f}  p90 {q(tp,.9):7.1f}  ms")
            print(f"  air time of that step:                           p10 {q(am,.1):7.1f}  "
                  f"med {med(am):7.1f}  p90 {q(am,.9):7.1f}  ms")
            mp = [r["marg_p"] for r in pl]
            mm_ = [r["marg_m"] for r in bs]
            print(f"  support edge - xi along u, AT THE PLANT:          p10 {q(mp,.1)*MM:7.1f}  "
                  f"med {med(mp)*MM:7.1f}  p90 {q(mp,.9)*MM:7.1f}  mm   (>0 = xi covered)")
            print(f"  worst such margin during the window:             p10 {q(mm_,.1)*MM:7.1f}  "
                  f"med {med(mm_)*MM:7.1f}  p90 {q(mm_,.9)*MM:7.1f}  mm")
            print(f"  steps taken inside the window: med {med([float(r['nstep']) for r in pl]):.1f}   "
                  f"max {max(r['nstep'] for r in pl)}   (chained catch steps show up here)")
            xi = [r["peakxi"] for r in bs]
            dvm = med([r["dv"] for r in bs])
            print(f"  peak |xi - CoM| over the window:                 p10 {q(xi,.1)*MM:7.1f}  "
                  f"med {med(xi)*MM:7.1f}  p90 {q(xi,.9)*MM:7.1f}  mm")
            print(f"  |dv|/omega for the band's median |dv| {dvm:.3f}:      {dvm/omega*MM:7.1f} mm  "
                  f"(the first-order xi offset)")
            sl = med([r["sat_l"] for r in bs])
            sr = med([r["sat_r"] for r in bs])
            print(f"  hip-roll torque sat frac during the window: left {sl:.2f}  right {sr:.2f}   "
                  f"(pass <= 0.50; 1.0 would be a NEW wall)")

            out_ev = [r for r in bs if r["dist_pk"] > 1e-4]
            back = [r for r in out_ev if r["caught"]]
            print(f"\n  dist(xi, S) -- THE PHYSICAL QUESTION, and the quantity the reward optimizes:")
            print(f"    {len(out_ev)} of {len(bs)} survivors had xi leave the support polygon at all")
            print(f"    of those, {len(back)} ({100*len(back)/max(1,len(out_ev)):.1f} %) got it back "
                  f"INSIDE before the window ended")
            if out_ev:
                dp = [r["dist_pk"] for r in out_ev]
                de = [r["dist_end"] for r in out_ev]
                print(f"    peak dist(xi,S)  med {med(dp)*MM:6.2f}  p90 {q(dp,.9)*MM:6.2f} mm   "
                      f"->  at the window's end  med {med(de)*MM:6.2f}  p90 {q(de,.9)*MM:6.2f} mm")

            print("\n=== VERDICT vs TRACK2_PLAN.md Stage D ===")
            lm = med([r["travel"] for r in pl])
            fc = med([r["best"] for r in pl])
            xm = med([r["peakxi"] for r in bs])
            tm = med([r["t_plant_ms"] for r in pl])
            budget = 91.0 + 34.0

            def verdict(ok):
                return "PASS" if ok else "FAIL"

            print(f"  lateral_step_m {lm*MM:6.1f} mm  >=  xi excursion {xm*MM:6.1f} mm   "
                  f"{verdict(lm >= xm)}")
            print(f"  foot-CoM       {fc*MM:6.1f} mm  >=  xi offset    {dvm/omega*MM:6.1f} mm   "
                  f"{verdict(fc >= dvm/omega)}   (furthest plant)")
            print(f"  t_plant        {tm:6.1f} ms  <=  budget       {budget:6.1f} ms   "
                  f"{verdict(tm <= budget)}   (91.0 servo + 34 transport)")
            print(f"  hip-roll sat   {max(sl,sr):6.2f}     <=  0.50            {verdict(max(sl,sr) <= 0.5)}")
            print("  The GUI and the operator's eyes remain the final verdict. These are the numbers")
            print("  the plan asks for, not a replacement for that.")
            print("  NOTE the two frames disagree by construction: `lateral_step_m` is how far the")
            print("  FOOT moved, while the excursion it is compared against is measured from the")
            print("  CoM. The support polygon already extends ~47-63 mm from the CoM before the")
            print("  step, so a step SHORTER than the excursion can still recapture xi -- which is")
            print("  what the dist(xi,S) block above measures directly.")

    if dead:
        dpl = [r for r in dead if r["planted"]]
        print(f"\n=== THE {len(dead)} TERMINATED EVENTS, reported separately ===")
        if dpl:
            print(f"  {len(dpl)} of them planted a foot before dying "
                  f"(med travel {med([r['travel'] for r in dpl])*MM:.1f} mm, "
                  f"med t_plant {med([r['t_plant_ms'] for r in dpl]):.1f} ms) -- these are catch steps")
            print("  that came too late or were not enough, NOT evidence of stepping ability.")
        else:
            print("  none of them planted a step before dying.")
        print("  They are excluded from every number above.")
    return 0


if __name__ == "__main__":
    code = main()
    simulation_app.close()
    raise SystemExit(code)
