# Copyright (c) 2026, PLEN_ISAAC project.
# SPDX-License-Identifier: BSD-3-Clause

"""Stage B gate: does the sim's joint RESPOND like the robot's joint? Policy-free.

Stage A voided every checkpoint, so this gate must not need one -- it drives the joints open-loop
with a synthetic command stream and measures the response, exactly as the bench sweep and the
hung-up capture did on the robot. Four phases, one run, in this order:

  REST   hold the default pose and measure the residual band. The robot's own 30 s stationary hold
         (P6, 2026-07-29) says the joints DO NOT BUZZ: within-window sigma is 0.0049-0.0066 rad,
         which is exactly the potentiometer's documented noise floor. The sim's servo loop is
         perfectly capable of a permanent limit cycle instead, and on 2026-07-28 it had one -- which
         is also what contaminated that session's step-phase numbers. Measured FIRST, from a clean
         reset, so nothing is ringing when it starts.

  STEP   a single large step from the default pose, held, ramped at the bench's own `fast_slew 600`
         deg/s. Yields dead time, t10, t90 and mean traverse speed, defined as
         `plen_motor_data_report` defines them. Runs BEFORE the swing phase for the same reason.

  SWING  a per-joint sinusoid at the gait period, ALL SIXTEEN JOINTS AT ONCE, amplitude = the
         command span the ROBOT was actually driven with on 2026-07-27. Yields `pos/cmd` and
         `sat frac`. Comparable to the robot's whole-body hung capture (mean 1.19).

  SOLO   ONE joint per env, everything else parked, sinusoid at `--solo_hz`. Comparable to the
         robot's P2 sine sweep (2026-07-29), which measured a gain of <= 0.99 on every joint at
         every frequency 0.3-4 Hz -- at +-30 deg, a LARGER amplitude than most of the gait spans.
         Requires `--num_envs >= 16`; skipped otherwise.

**SOLO is the criterion; SWING is a diagnostic. Operator decision, 2026-07-30.** The two phases
measure the same ratio in two regimes and the robot answers differently in each: >= 1.11 whole-body
(2026-07-27), <= 0.99 solo (2026-07-29, at a LARGER amplitude). Only one of those is a controlled
experiment -- known amplitude, known frequency, one moving part -- and it is SOLO. The whole-body
1.19 is an uncontrolled by-product of a policy run on a compliant harness, and a servo model tuned
to reproduce it by making each joint overshoot ON ITS OWN would be putting a whole-body coupling
effect inside the actuator, which is exactly what the 2026-07-28 fitted model did.

So `pos/cmd` is still measured, still printed, and still worth watching -- a large move in it means
something changed -- but it no longer passes or fails anything.

TRAP (TRACK2_PLAN.md Stage B): `--pin_air 0.16` is NOT hung up. 0.16 m is standing height and the
feet stay on the floor -- the first attempt at this comparison read hip-roll `pos/cmd` 0.13 for
that reason. Use 0.30.

LIMIT OF THIS GATE, stated plainly: everything here is measured HUNG UP. Ground friction, foot
contact and rail sag under load remain unmeasured until the robot lands. Passing this is NECESSARY,
NOT SUFFICIENT.

Usage (from the worktree, PYTHONPATH set; CPU is fine and is the default):

  python -u scripts/track2_actuator_gate.py --num_envs 16 --device cpu
  python -u scripts/track2_actuator_gate.py --randomized     # with per-episode DR left on
"""

"""Launch Isaac Sim Simulator first."""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Stage B actuator-fidelity gate (policy-free).")
parser.add_argument("--task", type=str, default="PLEN-Track2-Flat-HiFi-v0")
parser.add_argument("--num_envs", type=int, default=16, help="16+ enables the SOLO phase.")
parser.add_argument("--pin_air", type=float, default=0.30, help="base pin height [m]. 0.16 is NOT hung up.")
parser.add_argument("--swing_cycles", type=int, default=6, help="sinusoid cycles (first one discarded).")
parser.add_argument("--cycle_s", type=float, default=1.57, help="sinusoid period [s] = the gait period.")
parser.add_argument("--step_rad", type=float, default=1.047, help="STEP phase amplitude [rad] (60 deg).")
parser.add_argument("--step_hold_s", type=float, default=0.6, help="STEP phase hold [s].")
parser.add_argument(
    "--step_slew_deg_s",
    type=float,
    default=600.0,
    help="STEP phase command RAMP rate [deg/s]. The bench swept at `fast_slew 600`, i.e. it ramped "
    "the command at 600 deg/s rather than jumping it -- see the `fast_slew` field of every sysid "
    "block in plen_pot_calibration.json. Commanding a jump here measures a different experiment and "
    "reads back a t90 and a traverse speed that cannot be compared with the bench's. 0 = jump.",
)
parser.add_argument(
    "--solo_hz",
    type=float,
    default=0.8,
    help="SOLO phase frequency [Hz]. Compared against the measured P2 gain at the nearest swept "
    "frequency; 0.8 Hz sits in the flat part of every joint's measured response.",
)
parser.add_argument("--solo_cycles", type=int, default=4, help="SOLO cycles (first one discarded).")
parser.add_argument("--skip_solo", action="store_true", default=False, help="skip the SOLO phase.")
parser.add_argument(
    "--skip_hf",
    action="store_true",
    default=False,
    help="skip the high-frequency saturation diagnostic (1.8-4 Hz). Costs ~6 s of sim; it is not a "
    "criterion, but it is the only thing that tests the loaded-speed cap where it binds.",
)
parser.add_argument(
    "--randomized",
    action="store_true",
    default=False,
    help="leave per-episode DR on. Default is NOMINAL: every joint at its own measured centre, no "
    "torque derate, no joint-friction draw -- because the gate compares against ONE physical robot, "
    "not against a distribution.",
)
parser.add_argument(
    "--gain_sweep",
    type=str,
    default="",
    help="comma-separated servo_gain values [1/s], one per env, e.g. 60,120,200,320. Turns the run "
    "into a per-joint FIT: every env sees the identical command stream and differs only in the "
    "servo loop's one free parameter. Requires --num_envs == the number of values, and disables "
    "SOLO (which needs one joint per env).",
)
parser.add_argument(
    "--lag_sweep",
    type=str,
    default="",
    help="comma-separated servo feedback lags in SECONDS, one per env. NOTE 2026-07-29: the "
    "feedback lag is now MEASURED per joint (bench_sysid), not fitted, so this sweep is a "
    "sensitivity tool, not the fitting procedure it used to be. Requires --num_envs == the number "
    "of values, and disables SOLO.",
)
parser.add_argument(
    "--servo_accel",
    type=float,
    default=-1.0,
    help="override the servo loop's acceleration bound [rad/s^2] on every joint (<0 = leave the "
    "cfg value, 0 = disable the bound). This is the term that makes the sim's STEP traverse rate "
    "scale with the size of the step, which the robot's does (per-amplitude re-derivation of the "
    "P1 traces, 2026-08-05) and a pure rate bound cannot.",
)
parser.add_argument(
    "--speed_pooled",
    action="store_true",
    default=False,
    help="A/B: go back to the amplitude-POOLED loaded speed (BENCH[...].loaded_speed_rad_s) as the "
    "slew cap. The shipped value is the large-amplitude one since 2026-08-05 -- a cap has to be "
    "fitted where it binds, and the pooled median mixes in amplitudes where it never does. This "
    "flag exists so that change stays measurable, not to be used.",
)
parser.add_argument(
    "--dump_step_amp",
    action="store_true",
    default=False,
    help="DIAGNOSTIC: print the SOLO step table split by commanded amplitude for every joint, "
    "instead of only the pooled median. The robot's published t90 and loaded speed are medians "
    "pooled over 15/30/60/90 deg, and the sim's pooled median is taken over whichever of those "
    "the joint's range of motion lets it run -- so on a range-limited joint the two medians are "
    "not the same measurement. This prints both sides' amplitude structure so they can be read "
    "like for like.",
)
parser.add_argument(
    "--servo_gain",
    type=float,
    default=0.0,
    help="override the servo rate-loop gain [1/s] on every joint (0 = leave the cfg value). The "
    "phase criterion is the only thing that can determine this parameter; the amplitude criteria "
    "cannot see it (a 60 -> 520 sweep moved pos/cmd by <0.1).",
)
parser.add_argument(
    "--backlash_scale",
    type=float,
    default=1.0,
    help="DIAGNOSTIC: multiply every joint's measured gear lash by this. Gear lash is a fixed ANGLE, "
    "so it should cost a larger FRACTION of a small excursion and dwell through every reversal -- "
    "i.e. it is the one term in the model that can produce lag, reduced gain and amplitude "
    "dependence at once, which is exactly the signature the two hip rolls have. 0 removes it.",
)
parser.add_argument(
    "--rig_latency",
    type=float,
    default=-1.0,
    help="EXPERIMENT: override the bench-rig latency [s] subtracted from every measured dead time "
    "before it becomes the sim's command delay. The shipped 0.010 is an ESTIMATE I made -- half a "
    "PWM frame at the bench rig's 50 Hz -- not a measurement. If the report's onset search already "
    "timed from the MCU's command instant, the PWM frame is part of the servo's real dead time on "
    "the deploy path too and subtracting it double-counts. Pure input delay is the only term that "
    "adds output phase 1:1. -1 = use bench_sysid.BENCH_RIG_LATENCY_S.",
)
parser.add_argument(
    "--deadband_scale",
    type=float,
    default=1.0,
    help="EXPERIMENT: scale every joint's measured servo error deadband. It was measured by the P4 "
    "STATIC staircase (walk the command up in rungs); a joint arriving with momentum and then "
    "settling is a different regime. The deadband is 2-12 %% of a 15 deg move but only 0.3-2 %% of "
    "a 90 deg one, so it scales with amplitude exactly the way the residual does.",
)
parser.add_argument(
    "--zoh_period",
    type=int,
    default=0,
    help="EXPERIMENT: override `zoh_period_steps`. 0 = leave the cfg (1 = 100 Hz). The BENCH rig "
    "that produced every step trace ran its PWM at 50 Hz, so 2 reproduces the bench's own command "
    "rate. A 90 ms move gets 4-5 update opportunities at 50 Hz against 9 at 100 -- a difference "
    "that only bites on short moves, which is the shape of the whole remaining residual.",
)
parser.add_argument(
    "--no_freq_fit",
    action="store_true",
    default=False,
    help="A/B: go back to the global gain and the UNIFORM dead time. `bench_sysid.FREQ_FIT` is the "
    "shipped source since 2026-08-06 for BOTH the loop gain and the command dead time per joint. "
    "`bench_sysid.FREQ_FIT`, which fits them jointly to the robot's own 0.3-4.0 Hz sweep. The "
    "shipped model uses a global gain and a UNIFORM dead time; the fit says the real delay is "
    "17-37.5 ms per joint, so several joints carry delay they do not have and the gain has been "
    "running high to compensate. That compensation is what makes their step too fast.",
)
parser.add_argument(
    "--gain_from_step",
    type=float,
    default=0.0,
    help="EXPERIMENT: blend each joint's gain toward `bench_sysid.STEP_IMPLIED_GAIN` -- the value "
    "backed out of that joint's OWN step response -- by this fraction. 0 = leave the global, 1 = "
    "use the implied value outright, 0.5 = halfway. A fraction is offered because the step and the "
    "phase want different gains on the same joint, so the honest question is where between them a "
    "joint should sit, not which one wins.",
)
parser.add_argument(
    "--fb_lag_scale",
    type=float,
    default=1.0,
    help="EXPERIMENT: scale every joint's measured `feedback_lag_s` by this factor, SOLO still on. "
    "0 removes it. The fitted lag charges all of the robot's sine phase to transport and none to "
    "the servo loop, but the loop's own first-order phase at 0.8 Hz (33 ms at gain 30, 49 at 20) "
    "plus the dead time already exceeds every joint's measured total -- so the lag is a double "
    "count that survives the phase criterion only because its 'arrive early' effect cancels the "
    "excess. That cancellation does not hold for a short step, which is where the sim is too fast.",
)
parser.add_argument(
    "--fb_lag_at_solo_hz",
    action="store_true",
    default=False,
    help="EXPERIMENT: re-derive every joint's servo feedback lag at --solo_hz instead of from the "
    "report's >=1.5 Hz median. `bench_sysid.BENCH[...].feedback_lag_s` is `sine_total(>=1.5 Hz "
    "median) - dead_time`, so the model's whole lag budget is capped at 53-64 ms while the 0.8 Hz "
    "criterion asks for 48.9-76.4. The robot's lag is strongly frequency-dependent (r_hip_r_thigh: "
    "88.5 ms at 0.3 Hz falling to 61.8 at 2.5 Hz) and `SINE_LAG_MS` already carries every row, so "
    "this is a re-derivation from frozen measurements, not a fit.",
)
parser.add_argument(
    "--effort_scale",
    type=float,
    default=1.0,
    help="EXPERIMENT: scale `saturation_effort`, `effort_limit` and `effort_limit_sim` together by "
    "this factor. P9 put the steady-state shortfall on TORQUE -- it grows with load and with "
    "amplitude, which a fixed angular deadband cannot do -- and all three of those numbers are "
    "still guesses (0.19 / 0.18 N m). Sweeping them is the only way to ask what value would "
    "reproduce the robot's completion without a torque sensor. 1.0 = leave alone.",
)
parser.add_argument(
    "--joint_friction",
    type=float,
    default=-1.0,
    help="EXPERIMENT: pin every controlled joint's Coulomb friction to this value [N m] instead of "
    "leaving it at the USD's 0. NOMINAL runs disable the `joint_parameters` DR term, so the gate "
    "has always measured a FRICTIONLESS joint -- which is why the sim can be as quick as the "
    "machine on a large step and 15-20 ms quicker in phase on a small slow sinusoid. P8 bounds this "
    "from below: six of ten joints did not move at all when the servo went limp. The cfg's guess is "
    "`joint_friction_range = (0.003, 0.02)`. -1 = leave the term off.",
)
parser.add_argument(
    "--uniform_servo_deadband",
    action="store_true",
    default=False,
    help="EXPERIMENT: give every joint the MEDIAN servo error deadband (0.0120 rad) instead of its "
    "own. The per-joint values span 0.0045-0.0303 and the deadband is the term that decides "
    "whether the loop limit-cycles at rest; `l_ankle_l_foot`, which owns the smallest of them, is "
    "the one joint still ringing (rest p2p 0.0044 against 0.00000 on eight of the others) and its "
    "ring contaminates its own step traces.",
)
parser.add_argument(
    "--dump_step",
    default="",
    help="DIAGNOSTIC: joint name whose individual step traces to print before pooling.",
)
parser.add_argument(
    "--rom_limits",
    choices=("reachable", "suggested", "none"),
    default="reachable",
    help="Which T11 range-of-motion table to write into sim. 'reachable' (default here) reproduces "
    "the bench exactly; 'suggested' is the TRAINING default and shrinks every axis by 0.05 rad of "
    "safety margin, which alone blocks the 90 deg step on three joints; 'none' leaves the URDF.",
)
parser.add_argument(
    "--uniform_dead_time",
    action="store_true",
    default=False,
    help="EXPERIMENT: give every joint the MEDIAN command dead time instead of its own measured "
    "one. The bench's per-joint dead times span 25-62 ms, but the robot's measured total lag is "
    "near-uniform (49-76 ms at 0.8 Hz) and the report's own variance decomposition found per-joint "
    "lag identity not separable from repeat noise -- so this asks whether the per-joint spread is "
    "signal or noise. Diagnostic only; it does not change the model.",
)
parser.add_argument("--settle_s", type=float, default=1.2, help="quiet time before REST/STEP.")
parser.add_argument("--gui", action="store_true", default=False)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--hifi", type=str, default="",
                    help="servo-model overrides, e.g. 'phys_motor_inertia=3e-4,phys_bandwidth_1_s=30'")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = not args_cli.gui

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import math  # noqa: E402
import sys  # noqa: E402

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import PLEN_ISSAC.tasks  # noqa: F401,E402
from PLEN_ISSAC.tasks.direct.plen_track2 import bench_sysid  # noqa: E402
from PLEN_ISSAC.tasks.direct.plen_track2 import plen_track2_env_cfg as t2cfg  # noqa: E402

# Command spans the ROBOT was driven with during the 2026-07-27 hung-up capture, per joint [rad].
# Source: docs/track2/archive/TRACK2_SIM2REAL.md section 6 ("實機 cmd span"), reordered from the
# deploy channel order into CTRL_JOINT_NAMES order. Driving the sim with the same amplitudes is what
# makes the two `pos/cmd` columns comparable -- a servo's overshoot depends on how far it is asked
# to go, so a sinusoid of our own choosing would not be the same measurement.
ROBOT_CMD_SPAN = {
    "rb_servo_r_hip": 0.425,
    "r_hip_r_thigh": 0.654,
    "r_thigh_r_knee": 1.197,
    "r_knee_r_shin": 1.001,
    "r_shin_r_ankle": 1.185,
    "r_ankle_r_foot": 0.641,
    "lb_servo_l_hip": 0.331,
    "l_hip_l_thigh": 0.778,
    "l_thigh_l_knee": 0.863,
    "l_knee_l_shin": 1.132,
    "l_shin_l_ankle": 0.696,
    "l_ankle_l_foot": 1.234,
    # arms: never instrumented, never driven in that capture. A modest span so they are exercised
    # rather than frozen, and their rows are reported as UNMEASURED.
    "torso_r_shoulder": 0.400,
    "r_shoulder_rs_servo": 0.300,
    "torso_l_shoulder": 0.400,
    "l_shoulder_ls_servo": 0.300,
}

# The potentiometer noise floor, 18-26 counts ~ 0.005-0.007 rad (P6, 2026-07-29, and the same figure
# in TRACK2_SIM2REAL section 6). The bench's "when did it start moving" could not resolve anything
# finer, so neither may this gate -- a tighter sim threshold would report a dead time the robot's
# method could never have seen.
MOTION_THRESHOLD_RAD = 0.007

STEP_AMPS_DEG = (15.0, 30.0, 60.0, 90.0)
"""The bench's own four step amplitudes (`motordata.py::DEFAULT_AMPS`). The published dead time /
t90 / loaded speed are medians pooled across all four and both directions, so the gate must drive
all of them -- a single 60 deg step is a different experiment and would be scored against a number
no experiment produced."""

TOL_FRAC = 0.20  # the plan's "within 20 %" for the step-response quantities
SOLO_GAIN_TOL = 0.15
"""Per-joint tolerance on the solo amplitude ratio. THE headline criterion since 2026-07-30."""
SINE_LAG_FREQS_HZ = (1.8, 2.5, 3.2, 4.0)
"""The frequencies the report takes its total-lag median over ("`>= 1.5 Hz`"). Below 1.5 Hz the
phase is a small angle on a long period, so a millisecond of timing error reads as tens of
milliseconds of lag -- the robot's own 0.3 Hz rows run 70-95 ms against a 55-64 ms median."""

SOLO_MEAN_TOL = 0.10
"""Tolerance on the MEAN solo gain across the comparable measured joints -- the successor to the old
`mean pos/cmd 1.19 +- 0.10`. A per-joint tolerance alone cannot see a systematic bias: eight joints
each 0.14 high would all pass individually while the whole model tracked better than the machine."""


def _fmt(vals, prec=3):
    return " ".join(f"{v:.{prec}f}" for v in vals)


def _crossing_ms(moved: torch.Tensor, thr: torch.Tensor, dt_ms: float) -> torch.Tensor:
    """First time [ms] each (env, joint) trace crosses `thr`, LINEARLY INTERPOLATED. -1 = never.

    The trajectory is sampled once per policy step (10 ms) while the robot's bench sampled at
    180 Hz (5.6 ms). Taking the raw sample index would quantize every dead time to a multiple of
    10 ms, which is the same size as the 20 % tolerance on a 40 ms dead time -- the criterion would
    be testing the sampling grid. Interpolating between the bracketing samples is what a bench
    operator reading a chart recorder does anyway.
    """
    n, envs, joints = moved.shape
    hit = moved >= thr.unsqueeze(0)
    ever = hit.any(dim=0)
    idx = hit.float().argmax(dim=0)  # first True, 0 where never (masked by `ever` below)
    prev = (idx - 1).clamp(min=0)
    ar_e = torch.arange(envs, device=moved.device).unsqueeze(1).expand(envs, joints)
    ar_j = torch.arange(joints, device=moved.device).unsqueeze(0).expand(envs, joints)
    y1 = moved[idx, ar_e, ar_j]
    y0 = moved[prev, ar_e, ar_j]
    denom = (y1 - y0).abs().clamp_min(1e-9)
    frac = ((thr - y0) / denom).clamp(0.0, 1.0)
    frac = torch.where(idx > 0, frac, torch.zeros_like(frac))
    t = (prev.float() + frac) * dt_ms
    t = torch.where(idx > 0, t, torch.zeros_like(t))
    return torch.where(ever, t, torch.full_like(t, -1.0))


def main() -> int:
    cfg_cls = {
        "PLEN-Track2-Flat-HiFi-v0": t2cfg.PlenTrack2HiFiEnvCfg,
        "PLEN-Track2-Flat-v0": t2cfg.PlenTrack2EnvCfg,
        "PLEN-Track3-Stand-MassFix-v0": t2cfg.PlenTrack3StandMassFixEnvCfg,
        "PLEN-Track3-Stand-MassFix-Phys-v0": t2cfg.PlenTrack3StandMassFixPhysEnvCfg,
    }[args_cli.task]
    cfg = cfg_cls()
    if args_cli.hifi:
        import dataclasses

        kv = dict(item.split("=") for item in args_cli.hifi.split(","))
        cfg.hifi = dataclasses.replace(cfg.hifi, **{k: type(getattr(cfg.hifi, k))(v) for k, v in kv.items()})
        print(f"[GATE] hifi overrides: {kv}")
    cfg.scene.num_envs = args_cli.num_envs
    cfg.sim.device = args_cli.device
    cfg.seed = args_cli.seed
    # a shove mid-measurement would be measured as part of the response
    cfg.events.push_robot = None
    # The gate's job is to REPRODUCE the bench, so it takes the raw measured travel rather than the
    # training default's margin-shrunk version. T11's 0.05 rad margin plus this script's own 0.02
    # rad guard band is 0.07, which is exactly enough to put the 90 deg step out of reach on three
    # joints -- and the comparison would then report NOT COMPARABLE for a reason that is entirely
    # our own safety factor rather than anything about the machine.
    cfg.rom_limit_override = None if args_cli.rom_limits == "none" else args_cli.rom_limits
    if args_cli.zoh_period > 0:
        # the bench rig's own PWM rate, which is NOT the deployed robot's -- see the flag's help.
        cfg.hifi.zoh_period_steps = args_cli.zoh_period
        print(f"[GATE] zoh_period_steps -> {args_cli.zoh_period} "
              f"({100.0 / args_cli.zoh_period:.0f} Hz command rate)")
    if not args_cli.randomized:
        # NOMINAL: the gate compares against one physical robot on a fresh pack, so the per-episode
        # draws are switched off and every joint sits at its own measured centre. `--randomized`
        # keeps them on, which answers a different question (how much of the gap is DR spread).
        for _term in ("torque_derate", "joint_parameters", "actuator_gains"):
            if hasattr(cfg.events, _term):
                setattr(cfg.events, _term, None)
    if args_cli.effort_scale > 0.0 and args_cli.effort_scale != 1.0:
        # P9 (2026-08-05, real robot) located the steady-state shortfall in TORQUE, not in the
        # deadband and not in the rig: the shortfall grows with load (weight-bearing 1.68-1.95x
        # hung) AND with amplitude, which is what running out of torque looks like and what a fixed
        # angular deadband cannot be. `saturation_effort` / `effort_limit` remain guesses, so this
        # scales them together -- the stall torque and the clip move as one part, not independently.
        _n_act = 0
        for _act in cfg.robot_cfg.actuators.values():
            for _f in ("saturation_effort", "effort_limit", "effort_limit_sim"):
                _v = getattr(_act, _f, None)
                if isinstance(_v, (int, float)):
                    setattr(_act, _f, float(_v) * args_cli.effort_scale)
                    _n_act += 1
        print(f"[GATE] effort scaled x{args_cli.effort_scale:.3f} "
              f"({_n_act} actuator fields across {len(cfg.robot_cfg.actuators)} groups)")
    if args_cli.joint_friction >= 0.0 and not hasattr(cfg.events, "joint_parameters"):
        print(f"[GATE] --joint_friction ignored: {args_cli.task} has no joint_parameters term "
              f"(friction is part of the hi-fi actuator stack)")
    elif args_cli.joint_friction >= 0.0:
        # Put the friction term back, but PINNED (lo == hi) so it is still one robot, not a draw.
        # Without this the NOMINAL gate measures a frictionless joint: the USD's joint friction is 0
        # and the only thing that ever sets it is the DR term the line above deletes.
        import copy

        # `joint_parameters` lives on HiFiEventCfg, not the base EventCfg -- friction is part of the
        # T2-P2 actuator stack, so `--task PLEN-Track2-Flat-v0` has no such term to restore.
        _fric = copy.deepcopy(t2cfg.HiFiEventCfg().joint_parameters)
        _fric.params["friction_distribution_params"] = (
            args_cli.joint_friction, args_cli.joint_friction)
        cfg.events.joint_parameters = _fric
        print(f"[GATE] joint friction PINNED at {args_cli.joint_friction} N m on every controlled "
              f"joint (USD default is 0)")
    if args_cli.gui:
        cfg.viewer.eye = (0.55, -0.55, 0.45)
        cfg.viewer.lookat = (0.0, 0.0, max(0.10, args_cli.pin_air * 0.7))

    env = gym.make(args_cli.task, cfg=cfg).unwrapped
    dev = env.device
    names = [env.robot.data.joint_names[i] for i in env._ctrl_dof_idx]
    n_j = len(names)

    if args_cli.rig_latency >= 0.0:
        # Rebuild the command-delay indices with a different rig latency. Same arithmetic the env
        # does, so this stays one number away from the shipped behaviour.
        _dead = torch.tensor(
            bench_sysid.joint_vector(names, "dead_time_s"), device=dev
        ).unsqueeze(0) - args_cli.rig_latency
        _steps = torch.clamp(
            torch.round(_dead / env.physics_dt).long(),
            min=int(round(env.cfg.hifi.servo_dead_time_floor_s / env.physics_dt)),
        )
        _depth = env._servo_cmd_hist.shape[1] - 1
        if int(_steps.max()) > _depth:
            _pad = env._servo_cmd_hist[:, :1, :].repeat(1, int(_steps.max()) - _depth, 1)
            env._servo_cmd_hist = torch.cat((_pad, env._servo_cmd_hist), dim=1)
            env._servo_pos_hist = torch.cat((_pad.clone(), env._servo_pos_hist), dim=1)
            _depth = env._servo_cmd_hist.shape[1] - 1
            env._servo_fb_idx = (_depth - env._servo_fb_steps).repeat(env.num_envs, 1)
        env._servo_dead_steps = _steps
        env._servo_dead_idx = (_depth - _steps).repeat(env.num_envs, 1)
        print(f"[GATE] EXPERIMENT: bench-rig latency {args_cli.rig_latency * 1e3:.0f} ms instead of "
              f"{bench_sysid.BENCH_RIG_LATENCY_S * 1e3:.0f} -- command delay now "
              + " ".join(f"{float(v) * 1e3:.0f}" for v in _dead[0]) + " ms")

    lags = [float(x) for x in args_cli.lag_sweep.split(",") if x.strip()]
    if lags:
        if len(lags) != args_cli.num_envs:
            print(f"[GATE] --lag_sweep has {len(lags)} values but --num_envs is {args_cli.num_envs}")
            env.close()
            return 1
        # the feedback index is built once at construction from the measured table; rebuild it per env
        base = env._servo_dead_steps  # (1, J)
        # deepen the history buffers so the largest swept lag fits
        need = int(base.max().item()) + int(round(max(lags) / env.physics_dt)) + 1
        cur = env._servo_cmd_hist.shape[1]
        if need > cur:
            pad = env._servo_cmd_hist[:, :1, :].repeat(1, need - cur, 1)
            env._servo_cmd_hist = torch.cat((pad, env._servo_cmd_hist), dim=1)
            env._servo_pos_hist = torch.cat((pad.clone(), env._servo_pos_hist), dim=1)
            env._servo_dead_idx = (env._servo_cmd_hist.shape[1] - 1 - base).repeat(env.num_envs, 1)
        depth = env._servo_cmd_hist.shape[1] - 1
        lag_steps = torch.round(torch.tensor(lags, device=dev) / env.physics_dt).long().unsqueeze(1)
        env._servo_fb_steps = torch.clamp(lag_steps.repeat(1, base.shape[1]), max=depth)
        env._servo_fb_idx = depth - env._servo_fb_steps
        print(f"[GATE] feedback-lag sweep per env [s]: {lags}")

    if args_cli.fb_lag_scale != 1.0:
        # Scale every joint's MEASURED feedback lag by one factor, keeping SOLO alive (unlike
        # --lag_sweep, which pins one absolute value on all joints and disables it).
        #
        # Why this exists: `feedback_lag_s` was derived as (sine total lag) - (step dead time), a
        # subtraction that charges ALL the observed phase to transport and none of it to the servo
        # loop. The loop is first-order with gain `servo_gain`, so at 0.8 Hz it contributes
        # ~33 ms of its own (49 ms on the two hip rolls at gain 20). Dead time 33.6 + loop 33.0 =
        # 66.6 ms already exceeds every joint's measured sine total (53-64 ms), so there is no room
        # left for a transport-style lag on top and the fitted 0-30 ms is a double count.
        #
        # It survives the SOLO lag criterion because two errors cancel there: the excess loop phase
        # is offset by the lag's own "arrive early" effect (a staler feedback keeps the error large,
        # so the loop drives harder). They do NOT cancel in the step test -- when a 15 deg move
        # takes ~35 ms and the lag is 25 ms, the loop runs effectively open for most of the move,
        # which is exactly where the sim is too fast.
        _depth0 = env._servo_cmd_hist.shape[1] - 1
        env._servo_fb_steps = torch.clamp(
            torch.round(env._servo_fb_steps.float() * args_cli.fb_lag_scale).long(), max=_depth0
        )
        env._servo_fb_idx = (_depth0 - env._servo_fb_steps).repeat(env.num_envs, 1)
        print(f"[GATE] feedback lag scaled x{args_cli.fb_lag_scale:.2f} -> steps "
              f"{env._servo_fb_steps.flatten().tolist()}")

    if args_cli.fb_lag_at_solo_hz:
        # Re-derive feedback lag at the frequency the criterion is read at, from the same frozen
        # per-frequency table the criterion itself uses. Same subtraction as bench_sysid does
        # (total lag minus the step's own dead time, floored at 0) -- only the row changes.
        _depth = env._servo_cmd_hist.shape[1] - 1
        _fb = []
        for _n in names:
            _tot = bench_sysid.sine_lag_ms_at(_n, args_cli.solo_hz)
            if _tot is None:  # the six uninstrumented joints keep their median row
                _fb.append(float(bench_sysid.BENCH[_n].feedback_lag_s))
            else:
                _fb.append(max(0.0, _tot * 1e-3 - bench_sysid.BENCH[_n].dead_time_s))
        _fb_steps = torch.round(
            torch.tensor(_fb, device=dev).unsqueeze(0) / env.physics_dt).long()
        if int(_fb_steps.max()) > _depth:
            _pad = env._servo_cmd_hist[:, :1, :].repeat(1, int(_fb_steps.max()) - _depth, 1)
            env._servo_cmd_hist = torch.cat((_pad, env._servo_cmd_hist), dim=1)
            env._servo_pos_hist = torch.cat((_pad.clone(), env._servo_pos_hist), dim=1)
            _new = env._servo_cmd_hist.shape[1] - 1
            env._servo_dead_idx = (_new - env._servo_dead_steps).repeat(env.num_envs, 1)
            _depth = _new
        env._servo_fb_steps = _fb_steps
        env._servo_fb_idx = (_depth - _fb_steps).repeat(env.num_envs, 1)
        print(f"[GATE] EXPERIMENT: feedback lag re-derived at {args_cli.solo_hz:.2f} Hz -- "
              + " ".join(f"{v * 1e3:.0f}" for v in _fb) + " ms (was "
              + " ".join(f"{bench_sysid.BENCH[n].feedback_lag_s * 1e3:.0f}" for n in names) + ")")

    if args_cli.uniform_dead_time:
        # honour --rig_latency: this branch used to hardcode BENCH_RIG_LATENCY_S and silently
        # overwrote whatever the rig-latency experiment had just set, making the two flags together
        # indistinguishable from --uniform_dead_time alone.
        _rig = (args_cli.rig_latency if args_cli.rig_latency >= 0.0
                else bench_sysid.BENCH_RIG_LATENCY_S)
        med = int(round((bench_sysid.MEDIAN_DEAD_TIME_S - _rig) / env.physics_dt))
        env._servo_dead_steps = torch.full_like(env._servo_dead_steps, max(med, 0))
        depth = env._servo_cmd_hist.shape[1] - 1
        env._servo_dead_idx = (depth - env._servo_dead_steps).repeat(env.num_envs, 1)
        print(f"[GATE] EXPERIMENT: uniform command dead time {med} ms on every joint "
              f"(median {bench_sysid.MEDIAN_DEAD_TIME_S * 1e3:.1f} ms minus the bench rig's "
              f"{_rig * 1e3:.0f} ms)")

    if args_cli.servo_accel >= 0.0:
        print(f"[GATE] servo_accel overridden to "
              f"{'DISABLED' if args_cli.servo_accel == 0.0 else f'{args_cli.servo_accel:.1f}'}"
              f" rad/s^2 on every joint")

    gains = [float(x) for x in args_cli.gain_sweep.split(",") if x.strip()]
    if args_cli.servo_gain > 0.0:
        gains = gains or []
        print(f"[GATE] servo_gain overridden to {args_cli.servo_gain:.1f} 1/s on every joint")
    if gains and len(gains) != args_cli.num_envs and args_cli.num_envs < len(gains) * n_j:
        print(f"[GATE] --gain_sweep has {len(gains)} values: use --num_envs {len(gains)} (one env "
              f"per candidate, no SOLO) or --num_envs {len(gains) * n_j} (the per-joint SOLO grid). "
              f"Got {args_cli.num_envs}.")
        env.close()
        return 1

    # SOLO needs one env per joint. A gain sweep can ride along IF there are enough envs for a full
    # grid -- env `g * n_j + j` drives joint j with candidate gain g -- which turns one run into a
    # per-joint fit of `servo_gain` against the measured phase. That is the only parameter in the
    # servo model the phase criterion can determine and the amplitude criteria cannot see.
    n_gain_grid = len(gains) if gains else 1
    solo_grid = args_cli.num_envs >= n_j * n_gain_grid
    run_solo = not args_cli.skip_solo and not lags and solo_grid
    if gains and not solo_grid:
        print(f"[GATE] --gain_sweep with {len(gains)} values needs --num_envs >= {n_j * len(gains)} "
              f"for the SOLO grid; got {args_cli.num_envs}. SOLO will be skipped.")

    env.reset()
    if not args_cli.randomized and getattr(env.cfg, "mg90s_hifi", False):
        # _reset_idx has just drawn per-episode backlash and speed around each centre; pin them BACK
        # to the centres. Re-applied after every reset below.
        # The gate reproduces a BENCH experiment, so the command path must be the bench rig's, not
        # the walk app's. `_reset_idx` draws the deployment transport delay (26-42 ms) every reset;
        # pinned here to the bench rig's own latency, which is what each measured dead time already
        # contains. Leaving the deployment value in would add ~24 ms to every dead time the gate
        # reads and score it against a number measured without it.
        _bench_delay_steps = int(round(bench_sysid.BENCH_RIG_LATENCY_S / env.physics_dt))

        def _pin_nominal():
            env._deadband_rad[:] = env._bench_backlash * args_cli.backlash_scale
            if args_cli.speed_pooled:
                env._servo_speed[:] = torch.tensor(
                    bench_sysid.joint_vector(names, "loaded_speed_rad_s"), device=dev
                ).unsqueeze(0)
            else:
                env._servo_speed[:] = env._bench_speed
            env._delay_steps[:] = _bench_delay_steps
            if args_cli.uniform_servo_deadband:
                env._servo_err_deadband[:] = bench_sysid.MEDIAN_SERVO_DEADBAND_RAD
            if args_cli.deadband_scale != 1.0:
                env._servo_err_deadband[:] = (
                    torch.tensor(bench_sysid.joint_vector(names, "servo_deadband_rad"), device=dev)
                    .unsqueeze(0) * args_cli.deadband_scale
                )
            if args_cli.no_freq_fit:
                # gain and dead time from ONE joint fit -- they are not independent, and applying
                # only the gain (as --gain_from_step does) leaves the false delay in place.
                _g, _d = [], []
                for n in names:
                    gg = float(env.cfg.hifi.servo_gain)
                    tt = bench_sysid.MEDIAN_DEAD_TIME_S * 1e3
                    _g.append(gg)
                    # the gate feeds the rig's own latency separately as transport, so the servo's
                    # dead time is the fitted total minus it
                    _d.append(max(0.0, tt * 1e-3 - bench_sysid.BENCH_RIG_LATENCY_S))
                env._servo_gain[:] = torch.tensor(_g, device=dev).unsqueeze(0)
                _steps = torch.round(
                    torch.tensor(_d, device=dev).unsqueeze(0) / env.physics_dt).long()
                _dep = env._servo_cmd_hist.shape[1] - 1
                env._servo_dead_steps = torch.clamp(_steps, max=_dep)
                env._servo_dead_idx = (_dep - env._servo_dead_steps).repeat(env.num_envs, 1)
            if args_cli.gain_from_step > 0.0:
                _b = args_cli.gain_from_step
                _g = [ (1.0 - _b) * float(env.cfg.hifi.servo_gain)
                       + _b * bench_sysid.STEP_IMPLIED_GAIN.get(
                           n, float(env.cfg.hifi.servo_gain))
                       for n in names ]
                env._servo_gain[:] = torch.tensor(_g, device=dev).unsqueeze(0)
            if args_cli.servo_gain > 0.0:
                env._servo_gain[:] = args_cli.servo_gain
            if args_cli.servo_accel >= 0.0:
                env._servo_accel[:] = (args_cli.servo_accel if args_cli.servo_accel > 0.0
                                       else float("inf"))
            if gains:
                # grid layout: env `g * n_j + j` carries candidate gain g (and, in SOLO, drives
                # joint j). Falls back to one gain per env when the grid does not fit.
                if solo_grid:
                    g_idx = (torch.arange(args_cli.num_envs, device=dev) // n_j).clamp(
                        max=len(gains) - 1)
                    env._servo_gain[:] = torch.tensor(gains, device=dev)[g_idx].unsqueeze(1)
                else:
                    env._servo_gain[:] = torch.tensor(gains, device=dev).unsqueeze(1)
    else:
        def _pin_nominal():
            return None
    _pin_nominal()

    origins = env.scene.env_origins
    pin_pose = torch.zeros(args_cli.num_envs, 7, device=dev)
    pin_pose[:, :3] = origins + torch.tensor([0.0, 0.0, args_cli.pin_air], device=dev)
    pin_pose[:, 3] = 1.0  # identity quat, w first
    pin_vel = torch.zeros(args_cli.num_envs, 6, device=dev)

    scale = env._action_scale_vec  # (1, J) rad per unit action
    default = env._default_ctrl_joint_pos  # (N, J)
    limits = env.robot.data.joint_pos_limits[0, env._ctrl_dof_idx, :]  # (J, 2)

    def drive(target_abs: torch.Tensor) -> None:
        """Step the env with whatever action realises `target_abs` [rad] as the commanded target."""
        env.step((target_abs - default) / scale)
        env.robot.write_root_pose_to_sim(pin_pose)
        env.robot.write_root_velocity_to_sim(pin_vel)
        _pin_nominal()

    def reset_phase() -> None:
        """Start a phase from a fresh episode.

        The env truncates at `episode_length_s = 20 s` = 2000 policy steps, and the four phases
        together run past that -- so until 2026-07-30 a reset was landing INSIDE a measurement,
        teleporting the robot to its spawn pose and re-seeding every servo state mid-sweep. Each
        phase now starts its own episode and each is comfortably under the limit.
        """
        env.reset()
        env.robot.write_root_pose_to_sim(pin_pose)
        env.robot.write_root_velocity_to_sim(pin_vel)
        _pin_nominal()

    def settle(seconds: float) -> torch.Tensor:
        """Hold the default pose and return the last quarter of the trace, shape (n, N, J)."""
        n = int(round(seconds / env.step_dt))
        keep = max(n // 4, 2)
        buf = torch.zeros(keep, args_cli.num_envs, n_j, device=dev)
        for k in range(n):
            drive(default)
            if k >= n - keep:
                buf[k - (n - keep)] = env.robot.data.joint_pos[:, env._ctrl_dof_idx]
        return buf

    # the amplitude ceiling used by SWING and SOLO alike: keep the whole sinusoid inside the joint
    # limits with margin, and report what was actually used
    head_lo = (default - (limits[:, 0].unsqueeze(0) + 0.02)).clamp(min=0.0)
    head_hi = ((limits[:, 1].unsqueeze(0) - 0.02) - default).clamp(min=0.0)

    # ----------------------------------------------------------------------------------- REST --
    # Measured FIRST, from the reset pose, so nothing is ringing. The robot's answer (P6) is that
    # the residual is the potentiometer, not the joint.
    reset_phase()
    rest_trace = settle(args_cli.settle_s)
    rest_sd = rest_trace.std(dim=0)
    rest_p2p = rest_trace.amax(dim=0) - rest_trace.amin(dim=0)

    # ----------------------------------------------------------------------------------- STEP --
    # The bench's own protocol, reproduced (`motordata.py::program_step`): ONE joint at a time,
    # parked at home - amp/2, stepped to home + amp/2 and back, command RAMPED at `fast_slew 600`
    # deg/s, four amplitudes 15/30/60/90 deg, both directions. Each combination is one trace; the
    # published figures are the MEDIAN over the surviving traces, which is what
    # `t9_trace_report.py` prints, so this pools the same way.
    #
    # Three definitions that must match the report's estimator or the comparison is meaningless:
    #   * `t10`/`t90` are absolute times from the COMMAND INSTANT and therefore CONTAIN the dead
    #     time (`_step_metrics` sets them from the trace clock; only the onset search is separate).
    #   * a trace whose travel falls well short of its command is RANGE-LIMITED -- the joint is on
    #     a stop -- and the report excludes it (31 of 376) rather than averaging it in. Here that is
    #     a URDF limit instead of a mechanical stop, and it is excluded the same way.
    #   * one joint moves at a time. Driving all sixteen together is the SWING experiment, not this
    #     one, and a limb being swung by its neighbours does not have a clean step response.
    dt_ms = env.step_dt * 1000.0
    ramp_rate = args_cli.step_slew_deg_s * math.pi / 180.0 * env.step_dt  # rad per policy step
    per_joint_step = args_cli.num_envs >= n_j
    step_mask = torch.zeros(args_cli.num_envs, n_j, device=dev)
    if per_joint_step:
        step_mask[:n_j] = torch.eye(n_j, device=dev)
    else:
        step_mask[:] = 1.0

    def _diag(x: torch.Tensor) -> torch.Tensor:
        """Read joint j from the env that was driving it, or from env 0 if they all were."""
        return x[:n_j].diagonal() if per_joint_step else x[0]

    n_hold = int(round(args_cli.step_hold_s / env.step_dt))
    step_traces: list[dict] = []
    # How far each side could actually go. `room` is the URDF's; `robot_max` is what the machine
    # achieved (bench_sysid.MEASURED_HALF_TRAVEL_RAD). An amplitude is only comparable if BOTH could
    # run it -- the robot's own 90 deg traces were excluded by the report wherever the joint was on
    # its stop (31 of 376), so pooling a sim 90 deg trace against that median would compare a set
    # the robot never had.
    room = torch.minimum(head_lo, head_hi)[0]
    robot_max = torch.tensor(
        [bench_sysid.MEASURED_HALF_TRAVEL_RAD.get(n, float("inf")) for n in names], device=dev
    )
    # A joint whose URDF is TIGHTER than the machine loses amplitudes the robot ran, so its pooled
    # t90 and loaded speed are medians over different sets and are not comparable at all.
    # `room` is already 0.02 rad inside the limit (head_lo/head_hi hold back a guard band so the
    # joint never sits exactly on a stop). An amplitude the robot ran that misses by no more than
    # that guard is NOT a modelling difference -- it is this script's own margin -- so it is allowed
    # through and the step is simply clamped by up to 0.02 rad (<=1.2 deg on a 90 deg step).
    GUARD_RAD = 0.021
    # An amplitude that ENDS on the mechanical stop is a stop-collision test, not a step response --
    # on either machine. `l_ankle_l_foot` travels -0.524..+1.484, so the 60 deg step parks it 0.02
    # rad off its own hard stop; the bounce collapsed t10->t90 and the gate read 16.1 rad/s out of a
    # servo whose slew cap was pinned at 6.61. Amplitudes must clear the travel by the same guard.
    robot_runnable = robot_max - GUARD_RAD
    urdf_blocks = torch.zeros(n_j, dtype=torch.bool, device=dev)
    for _a in STEP_AMPS_DEG:
        _h = torch.tensor(0.5 * _a * math.pi / 180.0, device=dev)
        urdf_blocks |= (_h <= robot_runnable) & (_h > room + GUARD_RAD)

    reset_phase()
    for amp_deg in STEP_AMPS_DEG:
        half = torch.full_like(head_hi, 0.5 * amp_deg * math.pi / 180.0)
        usable = (half <= room.unsqueeze(0) + GUARD_RAD) & (half <= robot_runnable.unsqueeze(0))
        half = torch.minimum(half, room)
        for direction in (+1.0, -1.0):
            half_c = torch.minimum(half, torch.minimum(room, robot_runnable).unsqueeze(0))
            park = default - direction * half_c * step_mask
            target = default + direction * half_c * step_mask
            # Park and let it settle. 0.8 s, not 0.4: a 90 deg move at 6.5 rad/s takes ~0.24 s plus
            # dead time plus ring-down, and starting the recording while the joint is still
            # arriving reads a dead time of ~0 -- which is exactly what the first run of this
            # protocol reported (1.3 ms on `l_ankle_l_foot`).
            park_win = torch.zeros(20, args_cli.num_envs, n_j, device=dev)
            n_park = int(round(0.8 / env.step_dt))
            for pk in range(n_park):
                drive(park)
                if pk >= n_park - park_win.shape[0]:
                    park_win[pk - (n_park - park_win.shape[0])] = \
                        env.robot.data.joint_pos[:, env._ctrl_dof_idx]
            # the bench builds its onset threshold from the PRE-STEP park window, where the servo is
            # genuinely quiet, and not from the post-arrival tail where it hunts (see
            # `t9_trace_report.py::_step_metrics`). Same here, with the same floor.
            motion_thr = torch.clamp(3.0 * park_win.std(dim=0), min=MOTION_THRESHOLD_RAD)
            start_pos = env.robot.data.joint_pos[:, env._ctrl_dof_idx].detach().clone()
            traj = torch.zeros(n_hold, args_cli.num_envs, n_j, device=dev)
            cmd_now = park.clone()
            for k in range(n_hold):
                if ramp_rate > 0.0:
                    cmd_now = cmd_now + torch.clamp(target - cmd_now, min=-ramp_rate, max=ramp_rate)
                else:
                    cmd_now = target
                drive(cmd_now)
                traj[k] = env.robot.data.joint_pos[:, env._ctrl_dof_idx].detach()

            travel = (traj[-1] - start_pos).abs()
            moved = (traj - start_pos).abs()

            def _crossing(frac, _moved=moved, _travel=travel):
                return _crossing_ms(_moved, torch.maximum(_travel * frac, motion_thr), dt_ms)

            t_start, t_10, t_90 = _crossing(0.0), _crossing(0.10), _crossing(0.90)
            span_s = ((t_90 - t_10).clamp(min=dt_ms) * 1e-3)
            step_traces.append({
                "amp_deg": amp_deg,
                "dir": direction,
                "usable": _diag(usable.float()) > 0.5,
                "cmd": _diag(2.0 * half_c),
                "travel": _diag(travel),
                "dead": _diag(t_start),
                "t10": _diag(t_10),
                "t90": _diag(t_90),
                "speed": _diag((travel * 0.8) / span_s),
            })

    if args_cli.dump_step:
        # Per-trace dump for one joint. The pooled medians are taken field by field, so a single
        # contaminated trace can set the median speed while a different trace sets the median t90 --
        # which makes an impossible pair (a speed above the pinned slew cap) look like a model
        # failure. This prints the traces the median was taken over.
        dj = names.index(args_cli.dump_step)
        print()
        print(f"[DUMP] {args_cli.dump_step}: every step trace, before pooling")
        print(f"  {'amp':>5} {'dir':>4} {'use':>4} {'cmd':>7} {'travel':>7} "
              f"{'dead':>7} {'t10':>7} {'t90':>7} {'speed':>7}")
        for tr in step_traces:
            print(f"  {tr['amp_deg']:5.0f} {tr['dir']:+4.0f} "
                  f"{int(bool(tr['usable'][dj])):>4} {float(tr['cmd'][dj]):7.3f} "
                  f"{float(tr['travel'][dj]):7.3f} {float(tr['dead'][dj]):7.1f} "
                  f"{float(tr['t10'][dj]):7.1f} {float(tr['t90'][dj]):7.1f} "
                  f"{float(tr['speed'][dj]):7.2f}")

    if args_cli.dump_step_amp:
        # The pooled medians on both sides average over amplitude, and the robot's traverse rate is
        # strongly amplitude-dependent (2.27 -> 10.02 rad/s across 15 -> 90 deg on `r_ankle_r_foot`).
        # Worse, the two sides do not average over the SAME amplitudes: a joint whose range of
        # motion cannot reach 60/90 deg contributes only its small steps to the sim's median while
        # the robot's median still contains its large ones. This prints the structure both medians
        # hide, so a failure can be read as "wrong at this amplitude" instead of "wrong".
        print()
        print("[AMP] SOLO step response by commanded amplitude. 'use' 0 = dropped from the sim's")
        print("      pooled median because the joint's range of motion cannot run that step.")
        print(f"  {'joint':22s} {'amp':>5} {'use':>4} {'cmd':>7} {'travel':>7} {'t90 ms':>7} "
              f"{'speed':>7}")
        for j, nm in enumerate(names):
            for tr in step_traces:
                if float(tr["dir"]) < 0.0:      # one direction is enough; both are printed by
                    continue                    # --dump_step when a single joint is in question
                print(f"  {nm:22s} {tr['amp_deg']:5.0f} "
                      f"{int(bool(tr['usable'][j])):>4} {float(tr['cmd'][j]):7.3f} "
                      f"{float(tr['travel'][j]):7.3f} {float(tr['t90'][j]):7.1f} "
                      f"{float(tr['speed'][j]):7.2f}")

    # -- PER-AMPLITUDE table: the step criterion since 2026-08-05 (operator decision) ------------
    #
    # `t90` and traverse speed are not properties of a joint, they are properties of a joint AT AN
    # AMPLITUDE: the robot's rate rises 3-5x from a 15 deg step to a 90 deg one. Comparing pooled
    # medians therefore compared two different mixtures -- and on six joints the range of motion
    # drops the 60/90 rows from the sim's mixture but not from the robot's. Scoring cell by cell
    # removes the mixture from both sides; a cell the sim cannot run is SKIPPED, which is a
    # statement about the range of motion and not a verdict on the actuator.
    sim_by_amp: dict[int, dict[int, tuple[float, float, bool]]] = {}
    for j in range(n_j):
        cells: dict[int, tuple[float, float, bool]] = {}
        for amp in STEP_AMPS_DEG:
            rows = [tr for tr in step_traces if tr["amp_deg"] == amp]
            if not rows:
                continue
            usable_here = all(bool(tr["usable"][j]) for tr in rows)
            t9 = sorted(float(tr["t90"][j]) for tr in rows if float(tr["t90"][j]) >= 0.0)
            sp = sorted(float(tr["speed"][j]) for tr in rows if float(tr["speed"][j]) > 0.0)
            if not t9 or not sp:
                continue
            # steady-state shortfall in DEGREES, the quantity P9 measured on the real robot
            _short = [math.degrees(float(tr["cmd"][j]) - float(tr["travel"][j])) for tr in rows]
            _short.sort()
            cells[amp] = (
                t9[len(t9) // 2] if len(t9) % 2 else 0.5 * (t9[len(t9) // 2 - 1] + t9[len(t9) // 2]),
                sp[len(sp) // 2] if len(sp) % 2 else 0.5 * (sp[len(sp) // 2 - 1] + sp[len(sp) // 2]),
                usable_here,
                (_short[len(_short) // 2] if len(_short) % 2
                 else 0.5 * (_short[len(_short) // 2 - 1] + _short[len(_short) // 2])),
            )
        sim_by_amp[j] = cells

    # -- pool exactly as the report does: drop range-limited traces, then take the median --
    # "range-limited" is the report's own criterion: the trace tracked its command materially worse
    # than that joint does at the smallest amplitude.
    ratio15 = None
    for tr in step_traces:
        if tr["amp_deg"] == STEP_AMPS_DEG[0]:
            r = tr["travel"] / tr["cmd"].clamp_min(1e-6)
            ratio15 = r if ratio15 is None else torch.maximum(ratio15, r)
    dead_ms = torch.full((n_j,), float("nan"), device=dev)
    t10_ms = dead_ms.clone()
    t90_ms = dead_ms.clone()
    speed = dead_ms.clone()
    n_used = torch.zeros(n_j, device=dev)
    for j in range(n_j):
        keep = [
            tr for tr in step_traces
            if bool(tr["usable"][j])
            and float(tr["dead"][j]) >= 0.0
            and float(tr["t90"][j]) >= 0.0
            and float(tr["travel"][j]) >= 0.8 * float(ratio15[j]) * float(tr["cmd"][j])
        ]
        n_used[j] = len(keep)
        if not keep:
            continue
        for field, out in (("dead", dead_ms), ("t10", t10_ms), ("t90", t90_ms), ("speed", speed)):
            vals = sorted(float(tr[field][j]) for tr in keep)
            m = len(vals)
            out[j] = vals[m // 2] if m % 2 else 0.5 * (vals[m // 2 - 1] + vals[m // 2])

    # ---------------------------------------------------------------------------------- SWING --
    # All sixteen joints at once -- the regime the robot's 2026-07-27 whole-body capture was in.
    amp = torch.tensor([ROBOT_CMD_SPAN[n] / 2.0 for n in names], device=dev).unsqueeze(0)
    amp_used = torch.minimum(amp, torch.minimum(head_lo, head_hi))

    reset_phase()
    settle(args_cli.settle_s * 0.5)
    steps_per_cycle = int(round(args_cli.cycle_s / env.step_dt))
    total = steps_per_cycle * args_cli.swing_cycles
    cmd_lo = cmd_hi = pos_lo = pos_hi = None
    sat = torch.zeros(args_cli.num_envs, n_j, device=dev)
    n_meas = 0
    for k in range(total):
        phase = 2.0 * math.pi * (k / steps_per_cycle)
        drive(default + amp_used * math.sin(phase))
        if k < steps_per_cycle:  # discard the first cycle: transient from the standing start
            continue
        cmd = env._target_joint_pos.detach().clone()
        pos = env.robot.data.joint_pos[:, env._ctrl_dof_idx].detach().clone()
        tau = env.robot.data.applied_torque[:, env._ctrl_dof_idx].detach().abs()
        elim = env.robot.data.joint_effort_limits[:, env._ctrl_dof_idx].detach().abs()
        if cmd_lo is None:
            cmd_lo, cmd_hi, pos_lo, pos_hi = cmd.clone(), cmd.clone(), pos.clone(), pos.clone()
        cmd_lo, cmd_hi = torch.minimum(cmd_lo, cmd), torch.maximum(cmd_hi, cmd)
        pos_lo, pos_hi = torch.minimum(pos_lo, pos), torch.maximum(pos_hi, pos)
        sat += (tau >= 0.99 * elim).float()
        n_meas += 1

    cmd_span = (cmd_hi - cmd_lo)
    pos_span = (pos_hi - pos_lo)
    pos_over_cmd = pos_span / cmd_span.clamp_min(1e-6)
    sat_frac = sat / max(n_meas, 1)

    # ----------------------------------------------------------------------------------- SOLO --
    # env j drives ONLY joint j -- the robot's P2 regime, where the measured gain never exceeds 0.99.
    solo_gain = solo_lag_s = None
    if run_solo:
        reset_phase()
        settle(args_cli.settle_s * 0.5)
        # env e drives joint `e % n_j`; with a gain grid, envs repeat the joint list once per
        # candidate gain, so a whole sweep costs one run instead of len(gains) runs.
        mask = torch.zeros(args_cli.num_envs, n_j, device=dev)
        n_grid = n_j * n_gain_grid
        for _e in range(min(n_grid, args_cli.num_envs)):
            mask[_e, _e % n_j] = 1.0
        # Per joint, the amplitude ITS OWN reference row was swept at. Three joints were re-swept at
        # +-0.400 rad on 2026-07-30 because +-0.524 over-drove them, and the lag is measurably
        # amplitude-dependent (bench_sysid.SINE_LAG_MS_CLIPPED: up to +20.7 ms at 0.3 Hz), so driving
        # the sim at a different amplitude than the robot folds that dependence into the residual.
        solo_amp = torch.tensor(
            [bench_sysid.SINE_SWEEP_AMP_RAD.get(n, bench_sysid.SINE_AMP_RAD) for n in names],
            device=dev,
        ).unsqueeze(0).expand_as(head_hi)
        solo_amp = torch.minimum(solo_amp, torch.minimum(head_lo, head_hi))
        solo_amp_used = solo_amp[0]  # per joint, after the sim's own limits had their say

        def sweep(freq_hz: float) -> tuple[torch.Tensor, torch.Tensor]:
            """One solo sine. Returns (amplitude ratio, total lag [s]) per joint.

            Both quantities are read the way `t9_trace_report.py` reads them: the ratio from the
            spans, and the lag from the PHASE of the fundamental --
            `lag = -(phase_pos - phase_cmd) / (2 pi f)`. For x = A sin(wt + phi),
            `sum(x cos wt) ∝ A sin phi` and `sum(x sin wt) ∝ A cos phi`, so `phi = atan2(c, s)`.
            No fitting anywhere.
            """
            spc = int(round(1.0 / (freq_hz * env.step_dt)))
            n_cyc = max(args_cli.solo_cycles, 2)
            acc = {k: torch.zeros(args_cli.num_envs, n_j, device=dev)
                   for k in ("cc", "cs", "pc", "ps", "cm", "pm")}
            lo = hi = plo = phi_ = None
            n_win = 0
            for k in range(spc * n_cyc):
                ph = 2.0 * math.pi * (k / spc)
                drive(default + mask * solo_amp * math.sin(ph))
                if k < spc:  # discard the first cycle: start-up transient
                    continue
                cmd = env._target_joint_pos.detach()
                pos = env.robot.data.joint_pos[:, env._ctrl_dof_idx].detach()
                c, s = math.cos(ph), math.sin(ph)
                acc["cc"] += cmd * c
                acc["cs"] += cmd * s
                acc["pc"] += pos * c
                acc["ps"] += pos * s
                acc["cm"] += cmd
                acc["pm"] += pos
                if lo is None:
                    lo, hi, plo, phi_ = cmd.clone(), cmd.clone(), pos.clone(), pos.clone()
                lo, hi = torch.minimum(lo, cmd), torch.maximum(hi, cmd)
                plo, phi_ = torch.minimum(plo, pos), torch.maximum(phi_, pos)
                n_win += 1
            # remove the DC term before taking the phase: these joints swing about a non-zero
            # default pose, and a mean offset rotates the fundamental's phase
            mean_c = acc["cm"] / n_win
            mean_p = acc["pm"] / n_win
            dc_c = sum(math.cos(2.0 * math.pi * (k / spc)) for k in range(spc, spc * n_cyc))
            dc_s = sum(math.sin(2.0 * math.pi * (k / spc)) for k in range(spc, spc * n_cyc))
            ph_cmd = torch.atan2(acc["cc"] - mean_c * dc_c, acc["cs"] - mean_c * dc_s)
            ph_pos = torch.atan2(acc["pc"] - mean_p * dc_c, acc["ps"] - mean_p * dc_s)
            d = ph_pos - ph_cmd
            d = torch.atan2(torch.sin(d), torch.cos(d))  # wrap to (-pi, pi]
            lag_s = (-d) / (2.0 * math.pi * freq_hz)
            ratio = (phi_ - plo) / (hi - lo).clamp_min(1e-6)
            # read each env's OWN driven joint, then fold into (gain candidate, joint)
            rows = torch.arange(n_grid, device=dev)
            cols = rows % n_j
            return (ratio[rows, cols].view(n_gain_grid, n_j),
                    lag_s[rows, cols].view(n_gain_grid, n_j))

        # ONE sweep at 0.8 Hz yields both criteria: the amplitude ratio and the total lag. That
        # frequency is chosen so NOTHING saturates -- peak commanded rate 2.63 rad/s against loaded
        # speeds of 3.90-8.33 -- because a slew-saturated response's phase is set by the speed cap
        # rather than by the latency. See `bench_sysid.SINE_LAG_MS`.
        solo_gain_grid, solo_lag_grid = sweep(args_cli.solo_hz)
        # the criterion is read on the first row: the nominal model, or the first swept candidate
        solo_gain, solo_lag_s = solo_gain_grid[0], solo_lag_grid[0]
        if gains:
            print()
            print(f"[FIT] total lag [ms] at {args_cli.solo_hz:.2f} Hz by servo_gain [1/s] -- pick "
                  f"the column nearest 'robot'. This is the ONE parameter the phase criterion can "
                  f"determine and the amplitude criteria cannot see.")
            print(f"  {'joint':<22} " + " ".join(f"{g:>7.0f}" for g in gains)
                  + f" {'robot':>8} {'best':>7}")
            for j, n in enumerate(names):
                want = bench_sysid.sine_lag_ms_at(n, args_cli.solo_hz)
                row = solo_lag_grid[:, j] * 1e3
                cells = " ".join(f"{float(v):7.1f}" for v in row)
                if want is None:
                    print(f"  {n:<22} {cells} {'--':>8} {'--':>7}  (unmeasured)")
                    continue
                k = int(torch.argmin((row - want).abs()).item())
                print(f"  {n:<22} {cells} {want:8.1f} {gains[k]:7.0f}")
        # The high-frequency rows are kept as a DIAGNOSTIC, not a criterion: they are exactly where
        # the speed cap binds, so they are the one measurement that tests it. The robot saturates
        # more gently than a hard rate limit does, and this table is where that shows up.
        sat_diag = []
        if not args_cli.skip_hf:
            reset_phase()
            settle(0.3)
            for f_hz in SINE_LAG_FREQS_HZ:
                g_hf, l_hf = sweep(f_hz)
                sat_diag.append((f_hz, g_hf[0], l_hf[0]))

    # ---------------------------------------------------------------------------------- report --
    print()
    print(f"[GATE] task={args_cli.task} pin_air={args_cli.pin_air} "
          f"{'RANDOMIZED' if args_cli.randomized else 'NOMINAL'} "
          f"envs={args_cli.num_envs} swing={args_cli.swing_cycles}x{args_cli.cycle_s}s "
          f"solo={'%.2f Hz' % args_cli.solo_hz if run_solo else 'SKIPPED'}")
    print(f"[GATE] joint order: {' '.join(names)}")
    # env 0 is the reported one unless a sweep is running (then every env is a candidate)
    e0 = 0
    print(f"[GATE] rest sd:    {_fmt(rest_sd[e0].tolist(), 4)}")
    print(f"[GATE] rest p2p:   {_fmt(rest_p2p[e0].tolist(), 4)}")
    print(f"[GATE] cmd span:   {_fmt(cmd_span[e0].tolist())}")
    print(f"[GATE] pos span:   {_fmt(pos_span[e0].tolist())}")
    print(f"[GATE] pos/cmd:    {_fmt(pos_over_cmd[e0].tolist())}")
    print(f"[GATE] sat frac:   {_fmt(sat_frac[e0].tolist(), 2)}")
    print(f"[GATE] step traces used per joint (of {len(step_traces)}): "
          f"{' '.join(str(int(v)) for v in n_used.tolist())}")
    print(f"[DIAG] dead ms:    {_fmt(dead_ms.tolist(), 1)}   (no longer a criterion -- see SOLO lag)")
    print(f"[GATE] t10 ms:     {_fmt(t10_ms.tolist(), 1)}   (absolute, contains the dead time)")
    print(f"[GATE] t90 ms:     {_fmt(t90_ms.tolist(), 1)}   (absolute, contains the dead time)")
    print(f"[GATE] speed rad/s:{_fmt(speed.tolist(), 2)}")
    if solo_gain is not None:
        print(f"[GATE] solo gain:  {_fmt(solo_gain.tolist())}")

    if gains or lags:
        _sweep = gains if gains else lags
        _label = "servo_gain [1/s]" if gains else "feedback lag [s]"
        # Every env saw the identical command stream and differs ONLY in the swept parameter.
        print()
        print(f"[SWEEP] pos/cmd by {_label} -- pick the column nearest 'robot' per joint")
        print(f"  {'joint':<22} " + " ".join(f"{g:>7.3f}" for g in _sweep) + f" {'robot':>8} {'best':>7}")
        best = {}
        for j, n in enumerate(names):
            row = pos_over_cmd[:, j]
            tgt = bench_sysid.BENCH[n].pos_over_cmd
            k = int(torch.argmin((row - tgt).abs()).item())
            best[n] = _sweep[k]
            mark = "" if bench_sysid.BENCH[n].measured else "  (unmeasured)"
            print(f"  {n:<22} " + " ".join(f"{float(v):7.2f}" for v in row)
                  + f" {tgt:8.2f} {_sweep[k]:7.2f}{mark}")

    print()
    print("[GATE] per joint, sim vs robot (only the 10 instrumented joints count):")
    print(f"  {'joint':<22} {'pos/cmd':>16} {'dead ms':>16} {'t90 ms':>16} {'speed':>14} {'sat':>6}")
    fails: list[str] = []
    blocked_notes: list[str] = []
    # per-amplitude step criterion bookkeeping (2026-08-05). `skipped` is a range-of-motion
    # statement, `thin` is a "not enough robot traces to carry a criterion" statement, and neither
    # is a failure -- but both are printed, because a criterion that quietly evaluates nothing is
    # exactly the failure mode the pooled median had.
    amp_cells = 0
    amp_skipped: list[str] = []
    amp_thin: list[str] = []
    measured_ratio = []
    pos_over_cmd_e0 = pos_over_cmd[e0]
    sat_frac_e0, dead_e0, t90_e0, speed_e0 = sat_frac[e0], dead_ms, t90_ms, speed
    for j, n in enumerate(names):
        b = bench_sysid.BENCH[n]
        tag = "" if b.measured else "  (UNMEASURED joint -- reference only)"
        print(
            f"  {n:<22} "
            f"{float(pos_over_cmd_e0[j]):7.2f} /{b.pos_over_cmd:6.2f} "
            f"{float(dead_e0[j]):7.1f} /{b.dead_time_s * 1e3:6.1f} "
            f"{float(t90_e0[j]):7.1f} /{b.t90_s * 1e3:6.1f} "
            f"{float(speed_e0[j]):6.2f} /{b.loaded_speed_rad_s:5.2f} "
            f"{float(sat_frac_e0[j]):5.2f}{tag}"
        )
        if not b.measured:
            continue
        measured_ratio.append(float(pos_over_cmd_e0[j]))
        if float(sat_frac_e0[j]) > 0.50:
            fails.append(f"{n}: sat frac {float(sat_frac_e0[j]):.2f} > 0.50")
        if int(n_used[j]) == 0:
            fails.append(f"{n}: no usable step trace (every amplitude was range-limited)")
            continue
        # Per-joint step DEAD TIME is no longer gated (operator decision, 2026-07-30). It is
        # replaced by the sine sweep's TOTAL lag, checked in the SOLO block below. The reason is in
        # the data: the same two hip rolls' measured dead time moved -51 and -59 ms between the
        # 2026-07-26 and 2026-07-29 sweeps of the same machine and the joint ordering inverted, so a
        # +-20 % per-joint tolerance is tighter than the quantity's own repeatability. The sine total
        # (53.4-63.6 ms, near-uniform, two independent estimators agreeing) is the better-determined
        # quantity, and it CONTAINS the dead time -- nothing about the command path stops being
        # tested. Dead time is still measured and printed.
        # PER-AMPLITUDE step criterion (operator decision, 2026-08-05 -- replaced the pooled
        # medians, which were two different mixtures compared to each other; the old
        # `urdf_blocks` whole-joint BLOCK is gone with them, because a range-of-motion limit now
        # costs exactly the cells it actually prevents instead of the whole joint).
        ref_t90 = bench_sysid.STEP_T90_BY_AMP_MS.get(n, {})
        ref_spd = bench_sysid.STEP_SPEED_BY_AMP_RAD_S.get(n, {})
        ref_n = bench_sysid.STEP_N_BY_AMP.get(n, {})
        for amp in STEP_AMPS_DEG:
            cell = sim_by_amp[j].get(amp)
            if cell is None or amp not in ref_t90:
                continue                       # the bench never ran this rung on this joint
            got_t90, got_spd, usable_here, _short_deg = cell
            if not usable_here:
                # the sim moved a different distance, so the two are not the same experiment
                amp_skipped.append(f"{n}@{int(amp)}")
                continue
            if ref_n.get(amp, 0) < bench_sysid.MIN_ROBOT_TRACES:
                amp_thin.append(f"{n}@{int(amp)} (n={ref_n.get(amp, 0)})")
                continue
            amp_cells += 1
            # Tolerance per cell = max(TOL_FRAC, the REFERENCE'S OWN repeat scatter). Scoring a
            # cell inside the bench's own noise cannot distinguish a model error from a rerun --
            # at 15 deg the robot's speed scatter is 25.9 %, wider than the flat 20 % band that
            # was being applied to it. See `bench_sysid.CELL_SCATTER`. Only ever relaxes.
            _sc = bench_sysid.CELL_SCATTER.get(n, {}).get(int(amp), (None, None))
            _tol_t90 = max(TOL_FRAC, _sc[0] or 0.0)
            _tol_spd = max(TOL_FRAC, _sc[1] or 0.0)
            _checks = [("t90", got_t90, ref_t90[amp], _tol_t90)]
            if n not in bench_sysid.CONTAMINATED_SPEED_JOINTS:
                _checks.append(("speed", got_spd, ref_spd.get(amp, 0.0), _tol_spd))
            for label, got, want, _tol in _checks:
                if want > 0 and abs(got - want) > _tol * want:
                    fails.append(f"{n}@{int(amp)}deg: {label} {got:.1f} vs {want:.1f} "
                                 f"({(got - want) / want:+.0%})")

    # -- URDF travel vs the machine's own, because it decides which bench amplitudes are usable --
    print()
    print()
    print(f"[GATE] STEP BY AMPLITUDE -- sim vs the robot's own row at the SAME commanded amplitude "
          f"[THE CRITERION, replaced the pooled t90/loaded-speed medians 2026-08-05]")
    print(f"  {'joint':22s} {'amp':>4} {'t90 sim/robot':>16} {'dev':>6} "
          f"{'speed sim/robot':>16} {'dev':>6}  note")
    for j, n in enumerate(names):
        ref_t90 = bench_sysid.STEP_T90_BY_AMP_MS.get(n, {})
        ref_spd = bench_sysid.STEP_SPEED_BY_AMP_RAD_S.get(n, {})
        ref_n = bench_sysid.STEP_N_BY_AMP.get(n, {})
        for amp in STEP_AMPS_DEG:
            cell = sim_by_amp[j].get(amp)
            if cell is None or amp not in ref_t90:
                continue
            got_t90, got_spd, usable_here, short_deg = cell
            w_t90, w_spd = ref_t90[amp], ref_spd.get(amp, 0.0)
            if not usable_here:
                note = "SKIP: range of motion cannot run this step"
                dev_t = dev_s = "--"
            elif ref_n.get(amp, 0) < bench_sysid.MIN_ROBOT_TRACES:
                note = f"DIAG only: {ref_n.get(amp, 0)} robot traces"
                dev_t = f"{(got_t90 - w_t90) / w_t90:+.0%}"
                dev_s = f"{(got_spd - w_spd) / w_spd:+.0%}" if w_spd > 0 else "--"
            else:
                _spd_gated = n not in bench_sysid.CONTAMINATED_SPEED_JOINTS
                d_t = (got_t90 - w_t90) / w_t90
                d_s = (got_spd - w_spd) / w_spd if w_spd > 0 else 0.0
                dev_t, dev_s = f"{d_t:+.0%}", f"{d_s:+.0%}"
                _sc = bench_sysid.CELL_SCATTER.get(n, {}).get(int(amp), (None, None))
                _tt = max(TOL_FRAC, _sc[0] or 0.0)
                _ts = max(TOL_FRAC, _sc[1] or 0.0)
                note = "FAIL" if (abs(d_t) > _tt
                                  or (_spd_gated and abs(d_s) > _ts)) else ""
                if _tt > TOL_FRAC or _ts > TOL_FRAC:
                    note += f"  [tol {_tt:.0%}/{_ts:.0%} from bench scatter]"
                if not _spd_gated:
                    note = (note + "  speed DIAG only: intermittent pot").strip()
            # P9's steady-state shortfall, where that capture ran. DIAGNOSTIC, not a criterion:
            # P9 covered two channels, and choosing between its hung and weight-bearing rows is a
            # criterion decision (the gate hangs the robot; the policy will not be hung).
            _p9 = bench_sysid.P9_SHORTFALL_DEG.get(n, {})
            _p9s = ""
            if _p9:
                _h = _p9.get("hung", {}).get(amp)
                _g = _p9.get("ground", {}).get(amp)
                if _h is not None:
                    _p9s = (f"  short {short_deg:+.2f} deg vs P9 hung {_h:.2f}"
                            + (f" / bearing {_g:.2f}" if _g is not None else ""))
            print(f"  {n:22s} {int(amp):4d} {got_t90:7.1f} /{w_t90:7.1f} {dev_t:>6} "
                  f"{got_spd:7.2f} /{w_spd:7.2f} {dev_s:>6}  {note}{_p9s}")
    print(f"  -- {amp_cells} cells judged, {len(amp_skipped)} skipped for range of motion, "
          f"{len(amp_thin)} held back as too thin")
    if amp_skipped:
        print(f"     skipped: {', '.join(amp_skipped)}")
    if amp_thin:
        print(f"     thin:    {', '.join(amp_thin)}")

    print()
    print("[GATE] TRAVEL: sim headroom about the default pose vs the T11 measured range of motion")
    print("       ('>=' = that end is a LOWER BOUND, the 600-2400 us pulse window ran out first)")
    for j, n in enumerate(names):
        span = bench_sysid.MEASURED_TRAVEL_RAD.get(n)
        lo_room, hi_room = -float(head_lo[0][j]), float(head_hi[0][j])
        if span is None:
            print(f"  {n:<22} sim {lo_room:+.3f} .. {hi_room:+.3f}    (never measured)")
            continue
        clip_lo, clip_hi = bench_sysid.ROM_PULSE_CLIPPED.get(n, (False, False))
        tag = "  SIGN UNVERIFIED" if n in bench_sysid.ROM_SIGN_UNVERIFIED else ""
        # Compared against ROM_REACH_RAD, not the raw travel: several joints MOVE further than the
        # deploy path can COMMAND them (`r_knee_r_shin` travels to -2.18, bottoms out at -1.5708 as
        # a command), and a sim held to the command clamp there is correct, not tight.
        # `head_lo/head_hi` already hold back 0.02 rad of guard band, so that much is expected --
        # without allowing for it the deliberate margin reads as a mismatch on every joint.
        # NOTE both sides are compared as MAGNITUDES; `lo_room` is signed and the first version of
        # this line compared it against a magnitude, which flagged all sixteen rows.
        guard = 0.021
        reach = bench_sysid.ROM_REACH_RAD[n]
        short = (abs(lo_room) < abs(reach[0]) - guard) or (hi_room < reach[1] - guard)
        wide = (abs(lo_room) > abs(reach[0]) + guard) or (hi_room > reach[1] + guard)
        note = "   <-- SIM TIGHTER" if short else ("   <-- SIM WIDER (stronger than the machine)"
                                                   if wide else "")
        # where the COMMAND path, not the mechanism, is what stops the sim
        if not short and not wide and (abs(reach[0] - span[0]) > 1e-3 or abs(reach[1] - span[1]) > 1e-3):
            note = "   (travel beyond this cannot be COMMANDED)"
        print(
            f"  {n:<22} sim {lo_room:+.3f} .. {hi_room:+.3f}   robot "
            f"{'>=' if clip_lo else '  '}{span[0]:+.3f} .. "
            f"{'>=' if clip_hi else '  '}{span[1]:+.3f}{note}{tag}"
        )

    # -- REST, against the robot's own stationary hold --
    print()
    print(f"[GATE] REST: sim residual vs the robot's 30 s hold (P6: sigma <= "
          f"{bench_sysid.REST_BAND_RAD:.4f} rad IS the pot noise floor -- the joints do not buzz)")
    for j, n in enumerate(names):
        sd = float(rest_sd[e0][j])
        flag = "  <-- limit cycle" if sd > bench_sysid.REST_BAND_RAD else ""
        print(f"  {n:<22} sigma {sd:.5f}  p2p {float(rest_p2p[e0][j]):.5f}{flag}")
        if sd > bench_sysid.REST_BAND_RAD:
            fails.append(f"{n}: rest sigma {sd:.5f} > {bench_sysid.REST_BAND_RAD:.4f} (robot does not buzz)")

    # -- SOLO, against the P2 sine sweep --
    if solo_gain is not None:
        print()
        print(f"[GATE] SOLO: one joint driven at a time, {args_cli.solo_hz:.2f} Hz, at each joint's "
              f"OWN swept amplitude -- vs the robot's P2 sine sweep [THE CRITERION]")
        # No joint is BLOCKED for a clipped sweep any more. The 2026-07-30 re-sweep at +-0.400 rad
        # settled it: `r_ankle_r_foot` and `l_hip_l_thigh` moved by less than the sweep's own repeat
        # spread, so their gains were real tracking ratios and the clip prediction was simply wrong
        # (the estimator projects onto the fundamental, which a shaved peak barely moves, and the
        # asymmetric travel meant only one half-cycle could clip at all). `r_hip_r_thigh` moved
        # +0.048, a quarter of the prediction. All three now carry clean rows.
        solo_pairs: list[tuple[float, float]] = []
        for j, n in enumerate(names):
            want = bench_sysid.sine_gain_at(n, args_cli.solo_hz)
            got = float(solo_gain[j])
            if want is None:
                print(f"  {n:<22} {got:6.2f} /    --   (UNMEASURED joint -- reference only)")
                continue
            # The sim must have been able to run the amplitude the robot's row was taken at, or the
            # amplitude-dependence of the lag (up to +20.7 ms at 0.3 Hz) lands in the residual.
            _want_amp = bench_sysid.SINE_SWEEP_AMP_RAD.get(n, bench_sysid.SINE_AMP_RAD)
            _got_amp = float(solo_amp_used[j])
            if _got_amp < _want_amp - 0.021:
                blocked_notes.append(
                    f"{n}: solo NOT COMPARABLE -- the robot's row was swept at "
                    f"+-{_want_amp:.3f} rad but the sim could only drive +-{_got_amp:.3f}, and the "
                    f"lag is amplitude-dependent"
                )
                print(f"  {n:<22} {got:6.2f} /{want:6.2f}   <-- amplitude mismatch "
                      f"(+-{_got_amp:.3f} vs the robot's +-{_want_amp:.3f})")
                continue
            bad = abs(got - want) > SOLO_GAIN_TOL
            print(f"  {n:<22} {got:6.2f} /{want:6.2f}{'  <-- off' if bad else ''}")
            solo_pairs.append((got, want))
            if bad:
                fails.append(f"{n}: solo gain {got:.2f} vs {want:.2f} (>{SOLO_GAIN_TOL:.2f})")

        # -- total lag from the phase slope: the successor to the per-joint step dead time --
        print()
        print(f"[GATE] SOLO total lag [ms] from the phase slope at {args_cli.solo_hz:.2f} Hz -- vs "
              f"the robot's P2 row at the same frequency "
              f"[THE CRITERION, replaced per-joint dead time 2026-07-30]")
        for j, n in enumerate(names):
            got = float(solo_lag_s[j]) * 1e3
            want = bench_sysid.sine_lag_ms_at(n, args_cli.solo_hz)
            if want is None:
                print(f"  {n:<22} {got:7.1f} /     --   (UNMEASURED joint -- reference only)")
                continue
            # Every joint's row is now taken at an amplitude it could reach, and the sim is driven at
            # the same one, so there is nothing left to exempt here.
            bad = abs(got - want) > TOL_FRAC * want
            print(f"  {n:<22} {got:7.1f} /{want:7.1f}{'  <-- off' if bad else ''}")
            if bad:
                fails.append(f"{n}: total lag {got:.1f} vs {want:.1f} ms (>{int(TOL_FRAC * 100)} %)")

        if sat_diag:
            print()
            print("[DIAG] high-frequency saturation, sim/robot -- NOT a criterion. At these "
                  "frequencies the peak commanded rate exceeds the loaded speed, so this is a test "
                  "of the rate cap, not of the latency.")
            hdr = "  ".join(f"{f:>13.1f} Hz" for f, _, _ in sat_diag)
            print(f"  {'joint':<22} {hdr}")
            for j, n in enumerate(names):
                if not bench_sysid.BENCH[n].measured:
                    continue
                cells = []
                for f, g_hf, l_hf in sat_diag:
                    rg = bench_sysid.sine_gain_at(n, f)
                    cells.append(f"{float(g_hf[j]):5.2f}/{rg:4.2f} {float(l_hf[j]) * 1e3:4.0f}ms")
                print(f"  {n:<22} " + "  ".join(cells))

        if solo_pairs:
            sim_mean = sum(p[0] for p in solo_pairs) / len(solo_pairs)
            rob_mean = sum(p[1] for p in solo_pairs) / len(solo_pairs)
            bias = sim_mean - rob_mean
            print(f"  {'MEAN of the comparable':<22} {sim_mean:6.2f} /{rob_mean:6.2f}   "
                  f"bias {bias:+.3f} over {len(solo_pairs)} joint(s)")
            if abs(bias) > SOLO_MEAN_TOL:
                fails.insert(
                    0,
                    f"mean solo gain {sim_mean:.3f} vs {rob_mean:.3f}, bias {bias:+.3f} "
                    f"outside +-{SOLO_MEAN_TOL:.2f}",
                )

    mean_ratio = sum(measured_ratio) / max(len(measured_ratio), 1)
    target = bench_sysid.MEAN_POS_OVER_CMD_MEASURED
    print()
    print(f"[DIAG] mean pos/cmd (whole-body SWING) over the 10 instrumented joints: {mean_ratio:.3f}"
          f"   robot's whole-body capture: {target:.2f}   sim before Stage B: 0.77")
    print("[DIAG] NOT a criterion since 2026-07-30 (operator decision). The robot's own controlled "
          "single-joint sweep never exceeds 0.99, so a whole-body ratio above 1 is a property of "
          "that regime -- compliant harness, limbs back-driving each other -- and not of the servo. "
          "Watch it for large MOVES; do not tune to it. SOLO is the criterion.")

    if solo_gain is None:
        # Failing loudly beats passing quietly: with SOLO skipped there is no criterion left that
        # tests the actuator's amplitude response at all.
        fails.insert(0, "SOLO phase did not run -- the gate's headline criterion was not evaluated "
                        "(needs --num_envs >= 16 and no sweep)")

    if blocked_notes:
        print()
        print(f"[GATE] BLOCKED -- {len(blocked_notes)} criterion/criteria could not be judged:")
        for b_ in blocked_notes:
            print(f"  - {b_}")
        print("  These are URDF joint-limit questions, not actuator ones. Stage B cannot be called "
              "complete while they stand, and they are not failures of the servo model.")

    print()
    if fails:
        print(f"GATE FAILED -- {len(fails)} criterion/criteria:")
        for f in fails:
            print(f"  - {f}")
    else:
        print("GATE PASSED -- the sim joint responds like the robot joint, HUNG UP. "
              "Ground contact and rail sag are still unmeasured; this is necessary, not sufficient.")
    print()

    env.close()
    return 1 if fails else 0


if __name__ == "__main__":
    _rc = 1
    try:
        _rc = main()
    except Exception:  # noqa: BLE001
        import traceback

        traceback.print_exc()
    finally:
        simulation_app.close()
    sys.exit(_rc)
