# Copyright (c) 2026, PLEN_ISAAC project.
# SPDX-License-Identifier: BSD-3-Clause

"""T2-P2 (D6): high-fidelity MG90S actuator stack -- single source of truth.

`MG90S_PARAMS` is the one place every MG90S number lives, exactly as D6 requires: PLAN.md Phase 5b
(real bench system-ID) later replaces these guesses with fitted values, and that swap must be one
edit here, not a hunt through the env/asset/cfg files.

What this module adds on top of T2-P1's `plen_issac/actuators/mg90s_proxy.py` (backlash deadband +
slew limit, which stays in the chain):

* **Torque-speed coupling** -- modeled by swapping the joints' `ImplicitActuatorCfg` for
  `DCMotorCfg` (see `assets_track2.py`); the linear four-quadrant curve is PhysX-side, not here.
* **Zero-order hold** -- the servo's input register refreshes once per command frame.
  `zoh_period_steps=1` since the firmware went to 100 Hz (2026-07-27), with a per-env random phase
  offset retained so the batch cannot alias against the policy clock in lockstep.
* **Command quantization** -- the PCA9685 pulse grid, 0.0043 rad at the 100 Hz frame rate; targets
  are snapped to it before the hold latches them.
* **Per-JOINT backlash and speed** -- each joint carries its own measured centre from
  `bench_sysid.BENCH`, randomised per episode around that centre (cheap gearboxes are not identical
  part to part, and the differences are fixed, not noise).
* **Battery sag / joint friction / armature** -- the first two as reset-mode DR events (see
  `mdp/events.py::randomize_torque_derate_and_track` and Isaac Lab's `randomize_joint_parameters`),
  armature as a static actuator-cfg field.

Both helpers below are shape-generic over (num_envs, num_joints), so the arms ride the identical
path as the legs (D3), and nothing here changes any observation or action width (16 / 72 / 132).

STAGE B, 2026-07-28: every number in the discretization block below is now MEASURED rather than
guessed, and the per-joint centres live in `bench_sysid.py`.

STAGE B, 2026-08-05: the torque fields were reconciled against the TowerPro MG90S datasheet on the
operator's instruction to assume this robot's servos match the published part. The outcome is worth
stating plainly because it is easy to misread as progress: **the values did not move, because they
were already the datasheet.** `effort_limit` 0.18 was 1.8 kgf*cm @4.8 V all along, and
`torque_derate_range`'s 0.8 turns out to equal the voltage ratio implied by the measured 19 % rail
sag. Only `velocity_limit` changed, 11.0 -> 10.47, to the datasheet's exact 0.10 s/60 deg.

STAGE B, 2026-08-05 (later the same day): **the operator ran the lever-arm measurement. Stall torque
is ~0.18 N.m on this robot's own servos, uniform across the units tested.** `effort_limit` was
already 0.18, so nothing moves -- but the field's STATUS does, from guess to measurement, and that
changes what the residual can be blamed on.

Specifically: the sim already applies the correct stall torque, so its failure to reproduce the
robot's steady-state shortfall is NOT a wrong torque number. Either the sim never demands enough
torque to notice (the gate hangs the robot -- `--effort_scale` 1.0 -> 0.2 changes nothing, and the
fastest measured traverse is 96 % of no-load speed, so the hung bench barely loads the servo), or
something other than stall torque limits the real machine under load. Those are distinguishable and
the experiment is in `TRACK2_LOG.md` under this date.

`armature` and `joint_friction_range` remain guesses outright.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class Mg90sHiFiCfg:
    """MG90S high-fidelity parameters (D6). Values are engineering guesses pending Phase 5b."""

    # -- PhysX-side actuator model (DCMotorCfg fields; see assets_track2.py) --
    saturation_effort: float = 0.19
    """Stall torque [Nm] -- the torque-speed line's zero-speed intercept. Slightly above the
    continuous cap so the curve, not the clamp, is what binds at low speed.

    **Reconciled against the TowerPro datasheet 2026-08-05, on the operator's instruction to assume
    this robot's servos match the published part.** They already did: 1.8 kgf*cm @4.8 V = 0.1765 Nm
    and 2.2 kgf*cm @6.0 V = 0.2157 Nm, so 0.19 sits between the two, which is right for a 5 V rail.
    Interpolating the datasheet at 5.0 V gives 0.1831 Nm.

    **MEASURED ON THIS ROBOT'S OWN SERVOS, 2026-08-05: ~0.18 N.m, uniform across the units the
    operator tested.** That closes the longest-standing hole in the actuator model -- stall torque
    has been an admitted guess since Stage B opened -- and it lands on the datasheet's 4.8 V figure
    (0.1765) and on the value the sim was already using.

    ASSUMPTION, correct it if wrong: taken on a bench supply rather than through the robot's own
    5 V rail, which is the conventional way to measure stall torque and is consistent with the
    number matching the 4.8 V datasheet row. `torque_derate_range` therefore still applies ON TOP
    of this. If the 0.18 was measured through the loaded rail it already contains the sag and the
    derate would double-count it."""
    effort_limit: float = 0.18
    """Continuous torque cap [Nm] -- MG90S datasheet 1.8 kgf*cm @4.8 V = 0.1765 Nm.

    What this number means for the robot, worked from the URDF's own mass (356 g, weight 3.49 N):
    a joint reaches STALL when the supported centre of mass is **50.6 mm** horizontally from its
    axis (42.7 mm once the 5 V rail sags its measured 19 %). The leg chain hip-to-foot is ~133 mm,
    so roughly a THIRD of a leg length of lateral offset is enough to stall a leg joint.

    That is the quantitative form of what capture P9 measured: weight-bearing shortfall 1.68-1.95x
    the hung one, and `l_thigh_l_knee` completion 0.566 with individual samples running BACKWARDS.
    The servo is marginal for weight-bearing, not comfortable -- and a lateral catch-step (Stage D)
    creates exactly that offset on purpose."""
    velocity_limit: float = 10.47
    """No-load speed [rad/s] -- the torque-speed line's zero-torque intercept.

    **11.0 -> 10.47 on 2026-08-05**: the datasheet's 0.10 s/60 deg at 4.8 V is exactly 600 deg/s =
    10.47 rad/s, and 11.0 had no source. (At 6.0 V it would be 0.08 s/60 deg = 13.09.)

    Worth knowing when reading the bench: the fastest large-amplitude traverse ever measured on this
    robot is 10.02 rad/s, which is **96 % of the no-load speed**. A servo at 96 % of no-load is
    delivering almost no torque, i.e. the hung bench barely loads it -- which is why sweeping
    `--effort_scale` from 1.0 down to 0.2 changed the gate by nothing at all."""
    stiffness: float = 20.0
    """P gain [Nm/rad]. Same as T2-P1, but now an EXPLICIT-PD gain evaluated at dt=1 ms rather
    than an implicit one solved by PhysX -- if the joints ring at contact, halve `damping` first
    (D6/T2-P2 kill condition), do not touch this."""
    damping: float = 0.05
    """D gain [Nm*s/rad]. See the long empirical note in `plen_issac/assets/plen.py`."""
    armature: float = 2.0e-5
    """Reflected geartrain inertia [kg*m^2] added to the joint-space inertia. A geared hobby servo's
    rotor inertia times gear ratio squared dominates the link inertia at these scales; without it
    the joint is unrealistically eager. Initial guess -- Phase 5b fits it."""

    # -- reset-mode domain randomization --
    torque_derate_range: tuple[float, float] = (0.8, 1.0)
    """Per-episode scale on the continuous torque cap: battery sag over a run. 1.0 = fresh pack.

    **Independently confirmed 2026-08-05 and left alone.** A DC motor's stall torque scales with
    applied volts; the robot's 5 V servo rail is measured to sag **19 %** under load, so the sagged
    operating point is 4.05 V and its stall torque is 1.8 kgf*cm x (4.05/4.8) = 0.1489 Nm against
    0.1831 Nm at a nominal 5.0 V -- a ratio of **0.81**. The range's lower bound of 0.8 is that
    number, arrived at from a different direction. Nothing to change."""
    joint_friction_range: tuple[float, float] = (0.003, 0.02)
    """Per-episode joint friction. NOTE (deviation from D6's letter): D6 states these numbers in
    Nm, but Isaac Lab's `randomize_joint_parameters` sets PhysX's *unitless* joint friction
    coefficient. The numeric range is kept as specified and reinterpreted as that coefficient --
    small either way; Phase 5b's bench data is what makes it physical."""
    # `deadband_scale_range` was DELETED on 2026-07-28 (Stage B). It drew ONE scale per env and
    # applied it to every joint, which claims the gearboxes are identical to each other and merely
    # unknown as a set. They are not: measured backlash runs 0.026-0.069 rad joint to joint and the
    # same joint measures the same way every sweep. Per-joint centres now live in `bench_sysid.BENCH`
    # and the spread is `bench_sysid.BENCH_SPREAD` (wider for the six uninstrumented joints).

    # -- command-path discretization (Stage B: all three corrected from measurement) --
    zoh_period_steps: int = 1
    """Policy steps per servo command frame. **2 -> 1 on 2026-07-28**: the UNO Q firmware went to
    100 Hz on 2026-07-27 and writes all channels EVERY tick, so the servo's input register is
    refreshed on every policy step. The 50 Hz assumption was a full policy step of phantom lag."""
    quantization_rad: float = 0.0043
    """Command-angle grid [rad]. **0.01 -> 0.0043 on 2026-07-28**: the PCA9685 LSB at the 100 Hz
    frame rate, not the ~0.01 rad the old comment guessed. 0 disables quantization."""
    output_play_rad: float = 0.0
    """OUTPUT-SIDE gear play [rad], half-width. 0 = off (the default; every archived run had it off).

    `deadband_rad` above lives on the DRIVE side -- it is a play operator on the servo loop's
    reference, so it shapes commanded motion and is invisible to a load pushing on the joint. With
    this on, the joint may be pushed +-output_play_rad about the servo's target with NO restoring
    torque (only damping), the way a real geared output wobbles when the body is shaken. Operator
    observation 2026-11-05: the powered robot's legs move under a hand shake far more than the sim's.
    Added for the shake probe (`scripts/track2_shake_probe.py`); not yet fitted to anything."""
    deadband_rad: float = 0.0330
    """Nominal backlash deadband [rad] before per-joint centring and per-env scaling.
    **0.0262 -> 0.038 (2026-07-28) -> 0.0330 (2026-07-29)**: the MEDIAN of the ten measured joints
    (bench_sysid.py). The 2026-07-29 re-measurement waited 2.5 s per rung against a ring-down of
    ~1.45 s; the earlier pass waited 1.0 s and read positions that were still moving. The original
    0.0262 happened to equal the SMALLEST measured joint, i.e. the sim gave every joint the best
    gearbox on the robot."""
    max_speed_rad_s: float = 6.560
    """Slew-rate limit [rad/s] of the servo's internal reference. **10.47 -> 6.023 (2026-07-28) ->
    6.560 (2026-07-29)**: 10.47 is the DATASHEET NO-LOAD speed; under the robot's own limb load the
    ten measured joints run 3.90-8.33 with a median of 6.560. Per-joint centres live in
    `bench_sysid.BENCH` -- this scalar is only the fallback for code paths with no joint context."""

    # -- transport delay: a DROP-OUT process, not a fixed per-episode lag (Stage B) --
    # The old model drew ONE delay in [0, 30] ms per episode and held it. The robot does not behave
    # that way: the measured transport is 26-42 ms of genuine baseline latency, and on top of it a
    # SPIKE to 74-111 ms a few times a minute -- and a spike is a FRAME THAT DID NOT ARRIVE (the
    # last command keeps being held), not a longer pipe. Modelling it as extra delay lets the policy
    # assume the command eventually lands intact, which is the failure the operator sees as
    # 「走不完整」. See [[unoq-uart-latency-tail]] and TRACK2_PLAN.md's parallel track.
    transport_delay_range_ms: tuple[float, float] = (26.0, 42.0)
    """Baseline command latency [ms], drawn per episode. Measured end-to-end on the robot."""
    system_delay_max_steps: int = 45
    """Ring-buffer depth in physics substeps (1 substep = 1 ms). Must exceed the top of
    `transport_delay_range_ms`; 45 leaves 3 ms of headroom over 42."""
    dropout_burst_prob: float = 5.0e-4
    """Per-policy-step probability of STARTING a drop-out burst. 5e-4 at 100 Hz is ~3 bursts per
    minute, matching "a few times a minute"."""
    dropout_burst_steps: tuple[int, int] = (3, 8)
    """Length of a burst in policy steps (inclusive low, exclusive high). At 10 ms each, 3-7 lost
    frames is the 30-70 ms of extra staleness that turns the measured 42 ms into 74-111 ms."""

    # -- the servo's OWN closed loop (Stage B) --
    # This is the piece the old chain had no representation of at all, and the reason its `pos/cmd`
    # could never exceed 1. The old model was: filter the command, then slew-limit a reference
    # straight to it. A reference that only ever moves TOWARD the command cannot overshoot, so the
    # sim measured 0.77 (always lagging) where the robot measures 1.19 (overshooting and ringing).
    #
    # What an MG90S actually is: a potentiometer feeds an error amplifier that drives the motor
    # essentially at full speed until the error is small, with tens of milliseconds of lag in that
    # feedback path. Model it as exactly that -- a rate command proportional to a DEAD-TIME-DELAYED
    # position error, saturating at the joint's own loaded speed:
    #
    #     e(t)    = q_cmd(t - T_servo) - q_joint(t - T_servo)
    #     ref_dot = clamp(servo_gain * e, +- loaded_speed)
    #     ref    += ref_dot * dt
    #
    # The overshoot is then not asserted, it is a CONSEQUENCE: the loop keeps commanding motion for
    # T_servo after the joint has actually arrived, so it sails past by roughly
    # loaded_speed x T_servo and has to come back -- which is precisely the ringing the calibration
    # run's velocity estimator tripped over ("到位振鈴會重新進入 10-90 % 區間").
    servo_gain: float = 40.0
    """Rate-loop gain [1/s]: the error amplifier. Large enough that the loop saturates at
    `loaded_speed` for all but the last `loaded_speed / servo_gain` rad of travel, which is what
    makes the response bang-bang-like. This is the ONE free parameter in the whole servo model --
    everything else (dead time, loaded speed, backlash, error deadband, feedback lag) is measured.

    **30 -> 40 on 2026-08-06 (operator decision), together with zeroing `feedback_lag_s`.** The two
    changes are one change: the fitted feedback lag was double-counting this loop's own first-order
    phase, and once it is removed the gain has to rise to keep the phase right. Measured hung, 64
    envs: gain 30 + lag = 23 failures, gain 30 + no lag = 33, **gain 40 + no lag = 13**, gain 55 +
    no lag = 18. At 40 the `t90` cells outside tolerance drop 5 -> 1, the speed median error 32 % ->
    20 %, the worst speed error +178 % -> +98 %, and solo gain stays at 0 failures. Full reasoning is
    on `bench_sysid.FEEDBACK_LAG_SCALE`; the per-joint hip-roll overrides went with it.

    Residual, stated because it is real: phase alone would want ~55 (at which the lag criterion
    passes 10 of 10) while the step response wants ~34-40. One first-order loop cannot serve both.
    40 minimises the total.

    Superseded note -- **60 -> 30 on 2026-07-30, determined from the SOLO phase criterion.** It had never been fitted to
    anything; 60 was a placeholder, and a 2026-07-28 sweep concluded it was "not the knob" because a
    60 -> 520 sweep moved `pos/cmd` by less than 0.1. That is true of AMPLITUDE and false of PHASE:
    below saturation the loop is first-order and this gain IS its bandwidth. The phase criterion is
    the only observable that constrains it, so determining it there is the measurement, not a fudge.

    Measured, after the dead-time and rig-latency corrections landed (gate, 64 envs, 0.8 Hz):

    | gain | fails | of which lag | solo-gain bias |
    |---|---|---|---|
    | 60 | 14 | 7 | +0.078 |
    | 40 | 9 | 4 | +0.052 |
    | **30** | **9** | **3** | **+0.043** |
    | 20 | 19 | 7 (now too SLOW) | — |

    30 and 40 tie on the count; 30 wins on both of the criteria the operator designated (solo gain
    and solo lag), and its residual errs toward MORE lag than the robot rather than less. That
    direction matters for transfer: a sim with too little lag teaches a policy tighter feedback than
    the hardware can support, which is the failure that lands on the floor. Too much lag is merely
    conservative.

    The three lag failures that survive at 30 are the two HIP ROLLS and `l_shin_l_ankle`. The hip
    rolls are the same two joints the 2026-07-30 re-sweep singles out on gain (0.87-0.88 against
    0.93-0.99 everywhere else) and on amplitude-dependence (+16 to +21 ms at 0.3 Hz, against +1 in
    sim). They want a per-joint load/compliance treatment, not a different global gain."""
    servo_accel_rad_s2: float = 0.0
    """Bound on how fast the loop's own rate may change [rad/s^2]. 0 disables it.

    Added 2026-08-05 because the gate was scoring the sim's `t90` against a robot number that is not
    a single quantity. The bench sweeps 15/30/60/90 deg and publishes ONE median per joint; splitting
    those traces by amplitude shows the robot's traverse rate rising steadily with the size of the
    step (`r_ankle_r_foot`: 2.27 / 5.56 / 8.44 / 10.02 rad/s), while the sim's rate is flat by
    construction once `servo_gain * error` clears `loaded_speed`. Rate growing as roughly sqrt of
    distance is what an acceleration bound produces and what a rate bound cannot.

    It is also the only term that resolves the model's one structural contradiction: the robot's
    0.8 Hz phase implies a loop bandwidth near 37 1/s, its step traverse implies ~10 1/s, and no
    single first-order gain is both. An acceleration bound is invisible at 0.8 Hz (that sweep needs
    ~5 rad/s^2) and binding on a step, so the two observables stop fighting over `servo_gain`.

    NOT yet a measured per-joint value -- one global number, swept by the gate's `--servo_accel`."""
    servo_feedback_lag_ratio: float = 0.5
    """DEAD FIELD as of 2026-07-29 -- kept only so an old config that sets it fails loudly rather
    than silently. The feedback lag is no longer a ratio of anything and is no longer fitted: it is
    MEASURED per joint in `bench_sysid.BENCH[...].feedback_lag_s` (sine total lag minus step dead
    time, two independent estimators agreeing within 3-24 % on eight of ten joints). Nothing reads
    this value. Original note follows.

    EXTRA lag on the loop's POSITION FEEDBACK, as a multiple of that joint's own servo dead time.

    This -- not `servo_gain` -- is what sets the overshoot, which a gain sweep proved directly: with
    the loop saturated at `loaded_speed`, sweeping the gain 60 -> 520 1/s moved `pos/cmd` by <0.1 on
    every joint, because a saturated loop's overshoot is (speed x feedback lag) and the gain only
    decides how sharply it decelerates at the very end.

    The command path's dead time and the feedback path's lag are DIFFERENT physical quantities and
    the bench only measured the first: command-to-first-motion (`latency_ms`) says when the motor
    started, and says nothing about how stale the potentiometer reading driving the error amplifier
    is. So the command dead time is fixed at the measured value and this ratio is fitted per joint
    against the measured `pos/cmd`. Fit it with `scripts/track2_actuator_gate.py --lag_sweep`.
    """
    servo_error_deadband_rad: float = 0.0120
    """The servo's own POSITION DEADBAND: error smaller than this commands no motion. Scalar
    FALLBACK only -- the env uses `bench_sysid.BENCH[...].servo_deadband_rad` per joint.

    **MEASURED 2026-07-29** (P4 minimum-motion staircase, corrected for the half-lash bias the
    load-side potentiometer adds): 0.0045-0.0185 rad, median 0.0120. The old 0.017 was a datasheet
    ~1 deg assumption with nothing behind it -- right order, over by ~1.4x. The staircase could not
    go finer than 0.488 deg because that is one PCA9685 count at the bench rig's 50 Hz, so two
    joints (CH4, CH10) moved on every rung and are only bounded from above.

    Every hobby servo has one -- it is the "deadband width" on an MG90S datasheet, a few microseconds
    of pulse -- and without it the model is unphysical in a way that only shows at REST: a saturating
    loop with feedback lag T and speed v limit-cycles forever at roughly v*T, which for
    `r_thigh_r_knee` (7.04 rad/s, 36 ms) is 0.25 rad = 14 deg of permanent shake. The robot plainly
    does not do that. The deadband stops the loop from chasing an error it cannot resolve, killing
    the rest oscillation while leaving the large-move overshoot -- which is what the fitted feedback
    lag is there to produce -- untouched.

    NOT the same thing as `deadband_rad`, which is GEAR LASH on the output side.
    """
    servo_dead_time_scale: float = 1.0
    """2026-11-30: multiplies the per-joint servo dead time (after the bench-rig subtraction). 2.0 is the
    fit to the robot's steplat (knee 27 -> 54 ms with ~0 transport); 1.0 = unchanged."""
    servo_err_deadband_scale: float = 1.0
    """2026-11-30: multiplies the per-joint error deadband (bench `servo_deadband_rad`). 0.3 is the steplat
    fit (the robot answers a 3 deg step almost like a 5 deg one); 1.0 = unchanged."""
    servo_dead_time_floor_s: float = 0.0
    """Lower clamp on (measured dead time - transport baseline). The bench measured command-to-motion
    END TO END, so its 40.5-96.3 ms already contains the 26-42 ms of transport that the delay ring
    buffer models separately; the servo's own share is the remainder. Joints whose measured latency
    is at or below the transport baseline get 0 here, not a negative dead time."""

    servo_dead_time_uniform: bool = True
    """Give every joint `bench_sysid.MEDIAN_DEAD_TIME_S` instead of its own measured dead time.

    **True since 2026-07-30.** The per-joint values span 25.5-62.2 ms, but that spread is not a
    property of the joints: the two hip rolls' measured dead time moved -51 and -59 ms between the
    2026-07-26 and 2026-07-29 sweeps of the same machine and their ordering inverted, and the motor
    report's own variance decomposition states that per-joint lag identity cannot be separated from
    repeat-to-repeat noise. Carrying it per joint models the noise and, at the gate, spread the sim's
    lag over 15.7-98.4 ms against a robot whose own spread is 48.9-80.0.

    This is NOT a claim that per-joint differences are always noise -- the servo error deadband and
    the two hip rolls' gain are per-joint and real. It is a claim about THIS quantity, which is the
    one whose repeat scatter was measured and found to swamp it."""


    # -- "physical" servo model (2026-11-05), selected by servo_model; OFF by default --
    servo_model: str = "loop"
    """"loop" = the Stage B chain (integrating reference -> drive-side lash -> PhysX PD), every run
    up to 2026-11-05. "physical" = `mg90s_physical_step`: the MG90S as built -- a proportional
    control IC sampling once per PWM frame, a DC motor on its torque-speed line, a motor-side
    inertia with Coulomb friction, and the gear lash BETWEEN motor and output, inside the pot loop.

    Why: the loop model's reference INTEGRATES position error, so any load is eventually cancelled
    and the joint cannot be made compliant -- softening it (stiffness x0.25 .. x0.04) or adding
    output play made the hung robot limit-cycle 8-28 deg at rest (shake probe, 2026-11-05), while
    the robot holds within ~0.3 deg (P6) and, by the operator's eye, gives way far more under a hand
    shake. A real analog servo's drive is PROPORTIONAL to error and its gears are backdrivable."""
    phys_no_load_speed_rad_s: float = 10.47
    """Motor no-load speed referred to the output [rad/s]: datasheet 0.10 s/60 deg @ 4.8 V. The
    robot's fastest measured large traverse is 10.02 (96 %), so this is the unit, not a guess."""
    phys_bandwidth_1_s: float = 37.0
    """Small-signal loop bandwidth [1/s] = no_load_speed / proportional band. 37 is what the robot's
    phase at 0.8 Hz implies (bench, see `apply_mg90s_servo_loop`), giving a proportional band of
    10.47 / 37 = 0.283 rad = 16 deg: full drive beyond 16 deg of error. Cross-check, not a fit: a
    first-order loop at 37 1/s traverses a 12 deg step at 0.8 x A / (2.2 tau) = 2.8 rad/s and an
    85 deg step at the speed cap -- the bench measured 2.84 and 9.79 rad/s on r_ankle_r_foot. The
    Stage B model needed a separate acceleration bound to get that; here it falls out."""
    phys_pband_rad: float = 0.07
    """Proportional band [rad] set directly (4 deg); 0 = derive it as no_load_speed / bandwidth (16 deg).
    0.07 with `phys_vel_feedback_s` 0.030 is the single-joint fit (2026-11-05): 15/30/60 deg step
    speeds 3.0/6.2/9.1 rad/s against the bench's 2.8/6.6/9.2, and a 4 Hz inertial shake 1/4 of the
    pure-proportional band's -- the operator's eye estimate of the robot against that model.
    The derived band ties holding stiffness (stall / pband = 0.67 Nm/rad) to small-step speed, and
    the robot has both slower small steps AND ~4x less shake swing than that band gives (operator,
    2026-11-05) -- which only a velocity term (`phys_vel_feedback_s`) can reconcile."""
    phys_pband_range_rad: tuple | None = None
    # 2026-12-01 per-env DR of the velocity feedback and the no-load speed (scale on omega0, on top of
    # the bench speed spread). The robot's steplat fit (kv 0.01, omega0 3 rad/s = x0.29) breaks every
    # policy's first step in MuJoCo; Isaac nominal (0.030, 10.47) never showed it. None = scalar nominal.
    phys_kv_range_s: tuple | None = None
    phys_omega0_scale_range: tuple | None = None
    """Per-episode proportional band DR [rad], (lo, hi) uniform; None = the fixed `phys_pband_rad`.
    Added 2026-11-28: the robot's servo was fitted (MuJoCo, passive hold + the 6-7 Hz closed-loop
    shake) to 0.08-0.12 rad, so one fixed value is the wrong question."""
    phys_vel_feedback_s: float = 0.030
    """Back-EMF speed feedback in the control IC [s]: drive = (e - kv * omega_m) / pband. With a
    narrow band this sets the small-signal time constant to ~kv (bench: 1/37 s) while leaving the
    static stiffness at stall / pband. 0 = off (pure proportional, the first physical model)."""
    phys_play_scale: float = 0.5
    """Gear lash half-width as a fraction of the bench `backlash_rad`. The bench number is the
    reversal LOOP WIDTH (P3), i.e. the full width, while the lash dead zone is +-play -- so 0.5. The
    first physical model used 1.0 and rattled through twice the measured slop."""
    phys_frame_steps: int = 10
    """Physics substeps per PWM frame: the control IC compares pulse and pot once per frame and
    holds its drive until the next. T10 runs the PCA9685 at 100 Hz = 10 ms = 10 substeps."""
    phys_motor_inertia: float = 2.0e-5
    """Rotor inertia referred to the output [kg m^2] (motor side of the lash). Same number as
    `armature`, which is ALSO kept on the PhysX joint for explicit-integration stability -- so the
    reflected inertia is counted twice while engaged. Known, small next to the torque terms."""
    phys_gear_stiffness: float = 20.0
    """Gear-mesh stiffness once the lash is taken up [Nm/rad]. The Stage B PD stiffness, which is
    known to be stable explicit at 1 ms on every joint of this robot."""
    phys_gear_damping: float = 0.05
    """Gear-mesh damping while engaged [Nm s/rad]. The Stage B PD damping; ~critical for the rotor."""
    phys_motor_friction: float = 0.006
    """Coulomb friction on the motor side [Nm, referred to the output], ~3 % of stall. A guess,
    bounded by two observations: the robot holds still at rest (needs some) and is backdrivable by
    hand (cannot be large). Tuned by the shake probe and the rest band."""
    phys_output_friction: float = 0.004
    """Coulomb friction on the OUTPUT shaft [Nm] (bearing, horn, link), smoothed as
    f * tanh(qd / 0.05 rad/s) so it is explicit-stable at 1 ms. Without it a joint whose lash is not
    preloaded by gravity -- the two hip YAWS, vertical axes -- floats inside the lash and the pot loop
    hunts: 6.1 / 3.6 deg at rest on CH0 / CH6 (2026-11-05), against the robot's quiet hold."""
    phys_inner_substeps: int = 10
    """Motor/gear ODE substeps per physics step (0.1 ms): the rotor-on-mesh mode is ~1000 rad/s."""


MG90S_PARAMS: Mg90sHiFiCfg = Mg90sHiFiCfg()
"""The module-level instance. `assets_track2.py` and `plen_track2_env_cfg.py` both read THIS."""


def quantize_targets(target: torch.Tensor, step_rad: float) -> torch.Tensor:
    """Snap commanded angles to the servo driver's pulse grid.

    Args:
        target: commanded target positions, shape (N, J).
        step_rad: grid spacing [rad]; <= 0 returns `target` unchanged.

    Returns:
        The quantized targets, same shape.
    """
    if step_rad <= 0.0:
        return target
    return torch.round(target / step_rad) * step_rad


def apply_zero_order_hold(
    target: torch.Tensor,
    held: torch.Tensor,
    latch_mask: torch.Tensor,
) -> torch.Tensor:
    """Latch a new command only on the envs whose servo frame boundary falls on this policy step.

    Args:
        target: this step's commanded target, shape (N, J).
        held: the previously latched command, shape (N, J).
        latch_mask: bool, shape (N,) -- True where the hold refreshes this step.

    Returns:
        The held command after this step's (possible) refresh, shape (N, J).
    """
    return torch.where(latch_mask.unsqueeze(-1), target, held)


def apply_mg90s_backlash(
    raw_target: torch.Tensor,
    prev_target: torch.Tensor,
    dt: float,
    deadband_rad: torch.Tensor,
    max_speed_rad_s: torch.Tensor | float,
) -> torch.Tensor:
    """Per-env variant of `plen_issac.actuators.apply_mg90s_proxy`.

    Identical operator; the only difference is that `deadband_rad` is a broadcastable TENSOR
    (per-env, per-joint gear slop) instead of a scalar config constant, so the deadband can be
    domain-randomized per episode. Kept here rather than edited into the shared proxy because
    Track 2 is additive-only -- `plen_issac/` is never touched.

    Args:
        raw_target: commanded target this substep, shape (N, J).
        prev_target: the proxy's own held output from the previous call, shape (N, J).
        dt: physics substep duration [s].
        deadband_rad: per-env deadband, broadcastable to (N, J).
        max_speed_rad_s: slew-rate limit.

    Returns:
        The effective target after backlash + slew limiting, shape (N, J).
    """
    delta = raw_target - prev_target
    deadband_applied = torch.sign(delta) * torch.clamp(delta.abs() - deadband_rad, min=0.0)

    # Stage B: `max_speed_rad_s` may be a PER-JOINT tensor (each servo has its own measured loaded
    # speed, 4.45-9.13 rad/s), so the clamp is written with maximum/minimum rather than the scalar
    # `torch.clamp(min=, max=)` form.
    max_step = max_speed_rad_s * dt
    if torch.is_tensor(max_step):
        slew_limited = torch.maximum(torch.minimum(deadband_applied, max_step), -max_step)
    else:
        slew_limited = torch.clamp(deadband_applied, min=-max_step, max=max_step)

    return prev_target + slew_limited


def apply_mg90s_servo_loop(
    cmd_delayed: torch.Tensor,
    pos_delayed: torch.Tensor,
    ref: torch.Tensor,
    dt: float,
    servo_gain: torch.Tensor | float,
    max_speed_rad_s: torch.Tensor | float,
    error_deadband_rad: torch.Tensor | float | None = None,
    prev_rate: torch.Tensor | None = None,
    max_accel_rad_s2: torch.Tensor | float | None = None,
) -> torch.Tensor:
    """Advance the servo's internal reference by one substep of its own rate loop.

    This is the mechanism that lets the sim OVERSHOOT, which the old chain structurally could not:
    both `cmd_delayed` and `pos_delayed` are read through the joint's dead time, so for T_servo
    after the joint has physically arrived the loop is still driving it onward.

    Args:
        cmd_delayed: commanded position as the loop sees it (dead-time delayed), shape (N, J).
        pos_delayed: MEASURED joint position as the loop sees it (same delay), shape (N, J).
        ref: the loop's own reference from the previous substep, shape (N, J).
        dt: physics substep [s].
        servo_gain: rate-loop gain [1/s], scalar or (N, J).
        max_speed_rad_s: rate saturation = the joint's loaded speed, scalar or (N, J).
        error_deadband_rad: the servo's own position deadband; None disables it.
        prev_rate: the rate this loop applied on the previous substep, shape (N, J). Required
            for acceleration limiting and ignored without it.
        max_accel_rad_s2: bound on how fast the loop's rate may change [rad/s^2]; None disables.

    Returns:
        The advanced reference, shape (N, J).

    Acceleration limit -- why it is here and what it is for:

    Without it the loop's traverse rate is `min(gain * error, loaded_speed)`, so any step whose
    error exceeds `loaded_speed / gain` (0.24 rad at gain 30) traverses at the SAME rate no matter
    how large it is. The robot does not: its measured step traverse rate scales with the size of the
    step -- `r_ankle_r_foot` runs 2.84 rad/s on a 12 deg step and 9.79 rad/s on an 85 deg one, and
    every instrumented joint shows the same pattern (2026-08-05, per-amplitude re-derivation of the
    P1 traces; the published bench scalar is a median POOLED over 15/30/60/90 deg and hides it).

    Rate rising as roughly the square root of the distance is the signature of an acceleration
    bound, not of a rate bound: a triangular velocity profile over distance A peaks at
    `sqrt(accel * A)`. A pure first-order loop cannot produce it either -- and note that the robot's
    small-signal phase at 0.8 Hz implies a bandwidth near 37 1/s while its step traverse implies
    ~10 1/s, a contradiction no single `servo_gain` resolves. An acceleration bound does: it costs
    nothing at 0.8 Hz (that sweep needs only ~5 rad/s^2) and dominates the step.
    """
    err = cmd_delayed - pos_delayed
    if error_deadband_rad is not None:
        # the servo's own position deadband: no drive at all inside it (see the cfg field's note --
        # without this the loop limit-cycles at rest at roughly loaded_speed x feedback lag)
        err = torch.sign(err) * torch.clamp(err.abs() - error_deadband_rad, min=0.0)
    rate = servo_gain * err
    if torch.is_tensor(max_speed_rad_s):
        rate = torch.maximum(torch.minimum(rate, max_speed_rad_s), -max_speed_rad_s)
    else:
        rate = torch.clamp(rate, min=-max_speed_rad_s, max=max_speed_rad_s)
    if max_accel_rad_s2 is not None and prev_rate is not None:
        # applied AFTER the speed clamp, so the two bounds compose: the loop ramps up to whichever
        # of the two binds first. Writing the accepted rate back into `prev_rate` in place keeps
        # the loop's velocity state with the caller and leaves this function's return unchanged.
        step = max_accel_rad_s2 * dt
        rate = torch.maximum(torch.minimum(rate, prev_rate + step), prev_rate - step)
        prev_rate.copy_(rate)
    return ref + rate * dt


def apply_backlash_play(
    drive: torch.Tensor,
    prev_output: torch.Tensor,
    deadband_rad: torch.Tensor,
) -> torch.Tensor:
    """Gear slop as a PLAY OPERATOR (backlash with memory): out = clamp(prev, in - db, in + db).

    The output stands still while the driving side moves inside the slop, then follows it at a fixed
    distance `db`; on a reversal it waits until the driver has crossed 2*db. That is what a gear
    train with lash does.

    NOT the incremental form used by `apply_mg90s_backlash` (`delta = in - prev`, subtract the
    deadband from THIS step's increment). That form is only equivalent when the input arrives in
    jumps larger than the deadband. Downstream of the servo loop it is catastrophically wrong: the
    loop advances its reference by at most `loaded_speed * dt` = 6 rad/s * 1 ms = 0.006 rad per
    substep, which is a sixth of the 0.038 rad deadband, so EVERY increment is swallowed and the
    joint never moves at all. That is exactly what the first Stage B gate run measured -- pos span
    0.000 on all sixteen joints.

    Used downstream of `apply_mg90s_servo_loop`, which already rate-limits; applying a slew limit
    again would halve the joint's speed and would also stop it overshooting, which is the whole
    point of the loop.
    """
    return torch.minimum(
        torch.maximum(prev_output, drive - deadband_rad), drive + deadband_rad
    )



def mg90s_physical_step(
    q: torch.Tensor,
    qd: torch.Tensor,
    cmd: torch.Tensor,
    theta_m: torch.Tensor,
    omega_m: torch.Tensor,
    duty: torch.Tensor,
    latch: bool,
    *,
    stall: torch.Tensor | float,
    omega0: torch.Tensor | float,
    pband: torch.Tensor | float,
    deadband: torch.Tensor | float,
    play: torch.Tensor | float,
    k_gear: float,
    c_gear: float,
    j_motor: float,
    friction: float,
    dt: float,
    n_sub: int,
    kv: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """One physics step of the MG90S as built. Returns (output torque, theta_m, omega_m, duty).

    control IC   once per PWM frame (`latch`): e = cmd - pot(q); zero inside `deadband`; the
                 normalised error u = e' / pband is held for the frame. Every substep the drive is
                 duty = clamp(u - kv * omega_m / pband, -1, 1): proportional on the latched error,
                 minus CONTINUOUS back-EMF speed feedback (sampling it once per 10 ms frame against
                 a ~1 ms motor is a gain-4 discrete loop and oscillates). The returned `duty` slot
                 carries u, the frame-held state.
    motor        tau_m = stall * clamp(duty - omega_m / omega0, -1, 1): the DC torque-speed line.
                 duty 0 is a shorted H-bridge, i.e. back-EMF braking, which is what holds a servo.
    gear lash    the output feels k_gear * dz(theta_m - q, play) + c_gear * (omega_m - qd) only once
                 the lash is taken up; inside it the output is free (only its own joint friction).
    rotor        j_motor * omega_m' = tau_m - tau_gear - Coulomb friction, semi-implicit, n_sub
                 substeps with q advanced at qd (the output is PhysX's, fixed for this step).

    All tensors (N, J). The pot reads the OUTPUT, so the lash sits inside the loop -- as on the part.
    """
    if latch:
        e = cmd - q
        e = torch.sign(e) * torch.clamp(e.abs() - deadband, min=0.0)
        duty = e / pband
    h = dt / n_sub
    tau_acc = torch.zeros_like(q)
    for i in range(n_sub):
        q_i = q + qd * (i * h)
        d = theta_m - q_i
        dz = d - torch.clamp(d, -play, play) if torch.is_tensor(play) else d - d.clamp(-play, play)
        engaged = (dz != 0.0).float()
        tau_g = k_gear * dz + c_gear * (omega_m - qd) * engaged
        drive = torch.clamp(duty - kv * omega_m / pband, -1.0, 1.0) if (torch.is_tensor(kv) or kv > 0.0) else torch.clamp(duty, -1.0, 1.0)
        tau_m = stall * torch.clamp(drive - omega_m / omega0, -1.0, 1.0)
        w = omega_m + h * (tau_m - tau_g) / j_motor
        # Coulomb friction as a bounded impulse: it can stop the rotor, never reverse it
        f_imp = h * friction / j_motor
        omega_m = torch.where(w.abs() <= f_imp, torch.zeros_like(w), w - torch.sign(w) * f_imp)
        theta_m = theta_m + h * omega_m
        tau_acc = tau_acc + tau_g
    return tau_acc / n_sub, theta_m, omega_m, duty

__all__ = [
    "mg90s_physical_step",
    "MG90S_PARAMS",
    "apply_backlash_play",
    "apply_mg90s_servo_loop",
    "Mg90sHiFiCfg",
    "apply_mg90s_backlash",
    "apply_zero_order_hold",
    "quantize_targets",
]
