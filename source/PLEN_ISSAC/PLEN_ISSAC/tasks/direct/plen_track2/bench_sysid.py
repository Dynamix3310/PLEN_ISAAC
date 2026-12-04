# Copyright (c) 2026, PLEN_ISAAC project.
# SPDX-License-Identifier: BSD-3-Clause

"""Measured per-joint servo characteristics -- the Stage B bench system-ID table.

**Provenance, 2026-07-29 re-measurement.** Every column except `t10_s` and `pos_over_cmd` now comes
from `plen_motor_data_report.md` / `.txt` (repo root of the MAIN checkout), which analyses
`plen_servo_traces.jsonl` -- 1624 RAW traces from the T9 bench, ten instrumented leg channels, hung
up. That run exists because the 2026-07-26 sweep kept five scalars per capture and threw the samples
away; the traces are now stored, so a better estimator can be re-run without touching the robot.

What changed on 2026-07-29, and it is not a small edit:

* **`feedback_lag_s` stopped being fitted.** It was THE one fitted number in the servo model. It is
  now measured two independent ways -- overshoot/arrival-speed off each step trace, and gain/phase
  off a 0.3-4 Hz sine sweep -- and set per joint as `sine_total_lag_s - dead_time_s`.
* **Dead time fell across the board** (25-62 ms against 41-96 ms). Same robot, same rig: this is an
  ESTIMATOR change, not mechanical drift. The new one builds its noise threshold from the pre-step
  park where the servo is genuinely quiet, and requires three consecutive samples past it; the old
  one fired on a single raw ADC sample past 4 sigma. Do not read a drift into it.
* **`servo_deadband_rad` is measured** (P4 minimum-motion staircase), where the sim had a
  datasheet-class 0.017 rad assumption for every joint.
* **Backlash re-measured** with a settle longer than the ring-down. The first P3 pass waited 1.0 s
  against a median ring of 1453 ms and produced two absurd values; only the 2.5 s pass is used.

**The two disagreements the report refuses to average away, carried here:**

1. `r_thigh_r_knee` (CH2) has an **intermittent potentiometer** -- a bad contact in the wiper or mux
   lead, which for 1 min 43 s attenuated its reading ~50x while still tracking motion. Its 2026-07-29
   loaded speed (2.11 rad/s) is contaminated, so this table keeps the 2026-07-26 value (7.037) for
   that one field and marks it. Resolder before trusting anything else about that joint.
2. `l_shin_l_ankle` (CH10) has the largest dead time in the set (62.2 ms) and its step-derived and
   sine-derived lags disagree by 39 %. Its `feedback_lag_s` comes out NEGATIVE from the sine
   difference and is floored at 0. No explanation yet.

**What the sine sweep says about per-joint identity, and it contradicts this file's original
rationale.** The report's variance decomposition (like with like, never pooling amplitudes):

    loaded speed   within-joint 10.9 %   between-joint 19.7 %   not separable (1.8x)
    feedback lag   within-joint 38.5 %   between-joint 42.1 %   NOT SEPARABLE (1.1x)
    overshoot      within-joint 25.4 %   between-joint 72.6 %   SEPARABLE (2.9x)

So **overshoot has real per-joint identity; lag has essentially none** -- corroborated independently
by the sine sweep, where the total command-to-response lag is 53.4-63.6 ms and near-uniform across
all ten joints. The per-joint lag centres below are kept because they are what was measured, but
their spread is the honest carrier of the uncertainty: `BENCH_SPREAD` +-40 % is, in the report's
words, "about right for lag and generous for speed" against measured within-joint scatter of 11-38 %.

`scripts/track2_bench_table.py` is the other half of the bargain: it re-derives this table from the
2026-07-29 report and names any drifted field. Note `plen_pot_calibration.json` was deliberately NOT
re-exported by that run, so it is now a 2026-07-26 artefact and is no longer this file's source.

THE SIX UNINSTRUMENTED JOINTS -- the two hip yaws (no potentiometer channel points at them:
`plen_pot_calibration.json` gives CH0/CH6 `n_points: 0` and `sysid: null`) and the four arm joints
(CH12-15 carry `policy_joint_name: null` and an untested `sign`). They take the MEDIAN of the ten
measured joints with a WIDER spread, and every one of them is marked `measured=False`. Do not
report a result for those joints as if it were validated.
"""

from __future__ import annotations

from dataclasses import dataclass

# --------------------------------------------------------------------------------------------
# Measured, per joint
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class JointSysId:
    """One joint's measured step response. Times in seconds, speeds rad/s, angles rad."""

    dead_time_s: float
    """Command-to-first-motion delay, END TO END (it contains the transport latency the delay ring
    buffer models separately -- the env subtracts the transport midpoint). 2026-07-29 estimator;
    see the module docstring for why these are ~40 % below the 2026-07-26 column."""
    loaded_speed_rad_s: float
    """Mean traverse speed under the robot's own limb load. The sim once assumed 10.47 (no-load)."""
    backlash_rad: float
    """Gear slop, measured as the reversal loop width (P3, 2.5 s settle)."""
    t10_s: float
    """Time to 10 % of travel -- the acceleration knee. **2026-07-26 value: the 2026-07-29 report
    does not re-derive t10.** Nothing gates on it; do not treat it as current."""
    t90_s: float
    """Time from the COMMAND INSTANT to 90 % of travel (2026-07-29), i.e. it CONTAINS `dead_time_s`
    -- read `t9_trace_report.py::_step_metrics`, where `t90` is an absolute trace time and only the
    onset search is separate. The rise time proper is `t90_s - dead_time_s`.

    It is also a MEDIAN POOLED OVER FOUR AMPLITUDES (15/30/60/90 deg) and both directions, so it
    corresponds to no single experiment. A gate that drives one 60 deg step and compares against
    this number is comparing different experiments; `scripts/track2_actuator_gate.py` therefore
    reproduces the whole 4-amplitude, 2-direction protocol and pools it the same way. The same
    caveat applies to `loaded_speed_rad_s`; `dead_time_s` is amplitude-independent and pools
    cleanly."""
    pos_over_cmd: float
    """Swing amplitude / commanded amplitude, measured on the hung-up robot on 2026-07-27 **while
    the whole body was driven by a policy at once**. > 1 means the joint's excursion EXCEEDED its
    command. Read the note on `SINE_GAIN` before using this as a servo property: the same robot,
    driven ONE JOINT AT A TIME at a larger amplitude, never exceeds 0.99. Whatever pushes this
    above 1 is a whole-body effect, not a single servo's tracking gain."""
    feedback_lag_s: float = 0.0
    """Staleness of the position feedback inside the servo's own error amplifier, ON TOP of the
    command dead time. **MEASURED 2026-07-29, no longer fitted**: `sine_total_lag_s - dead_time_s`,
    floored at 0. The sine sees everything between command and response (dead time + feedback lag)
    and is the better-determined quantity of the two; the step separates them. Both estimates agree
    within 3-24 % on eight of ten joints; the two that do not are named in the module docstring.

    It is the parameter that sets OVERSHOOT (a saturated loop overshoots by speed x lag), which a
    gain sweep proved directly: sweeping `servo_gain` 60 -> 520 1/s moved pos/cmd by <0.1 on every
    joint. It is NOT the command dead time (that says when the motor started) and NOT a multiple of
    it -- tying the two together gave every slow joint a floor of overshoot it could not come down
    from."""
    sine_total_lag_s: float = 0.0
    """Total command-to-response lag from the P2 sine sweep's phase slope, no fitting. 53.4-63.6 ms
    across all ten joints -- far tighter than the per-joint step numbers, and the reason the report
    calls this the better-determined quantity. `feedback_lag_s` is derived FROM this."""
    servo_deadband_rad: float = 0.0120
    """The servo's own POSITION deadband (P4 minimum-motion staircase, corrected for half the gear
    lash because the pot sits on the LOAD side of it). Measured 0.0045-0.0185 rad, median 0.0120 --
    the sim's old global 0.017 was an over-estimate by ~1.4x but the right order.

    Load-bearing: without a deadband the sim's servo loop limit-cycles at rest by up to 14 deg, and
    the robot demonstrably does not (see `REST_BAND_RAD`). NOT the same thing as `backlash_rad`,
    which is gear lash on the OUTPUT side.

    Three joints take the median instead of their own reading: CH4 and CH10 moved on every rung, so
    the ladder never bracketed them (their deadband is below 0.5 deg, one PCA9685 LSB at the rig's
    50 Hz), and CH5's lash correction drove it negative."""
    measured: bool = True
    """False = this joint has no instrumentation; the row is the median of those that do."""


# Columns: dead time / loaded speed / backlash / t90 / feedback lag / sine total lag / servo
# deadband are all MEASURED (2026-07-29) except where flagged inline. t10 is 2026-07-26 and nothing
# gates on it. pos/cmd is the 2026-07-27 whole-body hung capture -- see the field's own note.
BENCH: dict[str, JointSysId] = {
    # -- right leg --
    "rb_servo_r_hip": JointSysId(
        0.0386, 6.560, 0.0330, 0.0146, 0.1276, 1.00, 0.0170, 0.0555, 0.0120, measured=False
    ),
    "r_hip_r_thigh": JointSysId(0.0401, 4.570, 0.0666, 0.0053, 0.1180, 1.11, 0.0235, 0.0636, 0.0185),
    # loaded speed held at the 2026-07-26 value: CH2's 2026-07-29 reading (2.11) is contaminated by
    # the intermittent pot documented in the module docstring.
    "r_thigh_r_knee": JointSysId(0.0382, 7.037, 0.0369, 0.0202, 0.0976, 1.30, 0.0160, 0.0542, 0.0123),
    "r_knee_r_shin": JointSysId(0.0500, 7.660, 0.0403, 0.0124, 0.1262, 1.28, 0.0052, 0.0552, 0.0099),
    "r_shin_r_ankle": JointSysId(0.0530, 5.020, 0.0323, 0.0605, 0.1525, 0.91, 0.0085, 0.0615, 0.0120),
    "r_ankle_r_foot": JointSysId(0.0299, 7.140, 0.0336, 0.0498, 0.1342, 1.65, 0.0252, 0.0551, 0.0120),
    # -- left leg --
    "lb_servo_l_hip": JointSysId(
        0.0386, 6.560, 0.0330, 0.0146, 0.1276, 0.99, 0.0170, 0.0555, 0.0120, measured=False
    ),
    "l_hip_l_thigh": JointSysId(0.0255, 3.900, 0.0260, 0.00125, 0.1136, 1.22, 0.0303, 0.0558, 0.0148),
    "l_thigh_l_knee": JointSysId(0.0354, 4.940, 0.0276, 0.0053, 0.1290, 1.15, 0.0180, 0.0534, 0.0120),
    "l_knee_l_shin": JointSysId(0.0390, 8.330, 0.0319, 0.0054, 0.1331, 1.45, 0.0151, 0.0541, 0.0092),
    # feedback lag floored at 0: the sine total (58.0 ms) is BELOW this joint's own step dead time
    # (62.2 ms), the 39 % disagreement named in the module docstring.
    "l_shin_l_ankle": JointSysId(0.0622, 6.510, 0.0434, 0.0168, 0.1369, 1.17, 0.0000, 0.0580, 0.0120),
    "l_ankle_l_foot": JointSysId(0.0310, 6.610, 0.0193, 0.0691, 0.1204, 1.10, 0.0257, 0.0567, 0.0045),
    # -- arms: NO instrumentation. Median row, wider spread, and no pos/cmd was ever measured
    # (the arms have no potentiometer at all), so 1.0 is a placeholder, not a target.
    "torso_r_shoulder": JointSysId(
        0.0386, 6.560, 0.0330, 0.0146, 0.1276, 1.00, 0.0170, 0.0555, 0.0120, measured=False
    ),
    "r_shoulder_rs_servo": JointSysId(
        0.0386, 6.560, 0.0330, 0.0146, 0.1276, 1.00, 0.0170, 0.0555, 0.0120, measured=False
    ),
    "torso_l_shoulder": JointSysId(
        0.0386, 6.560, 0.0330, 0.0146, 0.1276, 1.00, 0.0170, 0.0555, 0.0120, measured=False
    ),
    "l_shoulder_ls_servo": JointSysId(
        0.0386, 6.560, 0.0330, 0.0146, 0.1276, 1.00, 0.0170, 0.0555, 0.0120, measured=False
    ),
}

# Aggregates over the TEN measured joints only (the median row above is built from these).
MEDIAN_DEAD_TIME_S = 0.0386
MEDIAN_LOADED_SPEED_RAD_S = 6.560
MEDIAN_BACKLASH_RAD = 0.0330
MEDIAN_T10_S = 0.0146
MEDIAN_T90_S = 0.1276
MEDIAN_FEEDBACK_LAG_S = 0.0170
MEDIAN_SINE_TOTAL_LAG_S = 0.0555
MEDIAN_SERVO_DEADBAND_RAD = 0.0120
MEAN_POS_OVER_CMD_MEASURED = 1.19
"""Mean over the robot's twelve leg channels during the 2026-07-27 WHOLE-BODY hung capture.

**DIAGNOSTIC ONLY since 2026-07-30 (operator decision).** It was the Stage B headline target; it is
not a servo tracking gain and never was. The same robot driven ONE JOINT AT A TIME at a larger
amplitude never exceeds 0.99 (`SINE_GAIN`), so the excess above 1 belongs to the whole-body regime --
a compliant harness and limbs back-driving each other through the lash -- which a rigidly pinned sim
cannot reproduce and should not be tuned to. Watch it for large MOVES between runs; do not fit to
it. The criterion is the solo gain."""

# --------------------------------------------------------------------------------------------
# The single-joint regime -- P2 sine sweep, 2026-07-29
# --------------------------------------------------------------------------------------------
# Amplitude ratio |pos| / |cmd| with ONE joint driven at +-30 deg (60 deg peak to peak, LARGER than
# most of the gait spans in the 2026-07-27 capture) and every other joint parked. Measured on the
# same robot, hung up the same way, on the same rig.
#
# READ THIS BEFORE FITTING ANYTHING TO `pos_over_cmd`: the gain is <= 0.99 at EVERY joint and EVERY
# frequency 0.3-4 Hz. A single MG90S on this robot does not overshoot its commanded amplitude. The
# 2026-07-27 whole-body capture nevertheless measured 1.11-1.65. Both are measurements of the same
# machine; the difference is the regime, and the honest reading is that whatever pushes pos/cmd
# above 1 during a gait is a WHOLE-BODY effect (neighbouring limbs back-driving a joint through its
# gear lash and the servo's finite stiffness), not a property of the servo in isolation.
#
# The consequence for the model is direct: a per-joint `feedback_lag_s` large enough to make a SOLO
# joint overshoot would be reproducing the whole-body number by the wrong mechanism. The
# 2026-07-28 FITTED lags (24-47 ms) were 2-6x these measured ones and did exactly that.
#
# **RE-SWEPT 2026-07-30 on the three joints the +-0.524 amplitude over-drove** (CH1/CH5/CH7, at
# +-0.400 rad, inside their measured reach). The rows below are the CLEAN ones; the clipped rows they
# replaced are kept in `SINE_GAIN_CLIPPED` because the comparison is the interesting part -- see
# `SINE_SWEEP_AMP_RAD`.
SINE_GAIN: dict[str, dict[float, float]] = {
    # +-0.400 rad, re-swept 2026-07-30
    "r_hip_r_thigh": {0.3: 0.824, 0.5: 0.896, 0.8: 0.879, 1.2: 0.873, 1.8: 0.847, 2.5: 0.871, 3.2: 0.795, 4.0: 0.855},
    "r_thigh_r_knee": {0.3: 0.933, 0.5: 0.960, 0.8: 0.960, 1.2: 0.943, 1.8: 0.935, 2.5: 0.911, 3.2: 0.903, 4.0: 0.802},
    "r_knee_r_shin": {0.3: 0.929, 0.5: 0.940, 0.8: 0.948, 1.2: 0.948, 1.8: 0.925, 2.5: 0.903, 3.2: 0.875, 4.0: 0.839},
    "r_shin_r_ankle": {0.3: 0.909, 0.5: 0.917, 0.8: 0.919, 1.2: 0.924, 1.8: 0.898, 2.5: 0.813, 3.2: 0.667, 4.0: 0.600},
    # +-0.400 rad, re-swept 2026-07-30
    "r_ankle_r_foot": {0.3: 0.972, 0.5: 0.978, 0.8: 0.981, 1.2: 0.964, 1.8: 0.957, 2.5: 0.944, 3.2: 0.877, 4.0: 0.849},
    # +-0.400 rad, re-swept 2026-07-30
    "l_hip_l_thigh": {0.3: 0.841, 0.5: 0.867, 0.8: 0.872, 1.2: 0.901, 1.8: 0.883, 2.5: 0.860, 3.2: 0.955, 4.0: 0.865},
    "l_thigh_l_knee": {0.3: 0.859, 0.5: 0.897, 0.8: 0.895, 1.2: 0.873, 1.8: 0.863, 2.5: 0.683, 3.2: 0.789, 4.0: 0.789},
    "l_knee_l_shin": {0.3: 0.958, 0.5: 0.954, 0.8: 0.978, 1.2: 0.957, 1.8: 0.928, 2.5: 0.924, 3.2: 0.863, 4.0: 0.798},
    "l_shin_l_ankle": {0.3: 0.919, 0.5: 0.930, 0.8: 0.933, 1.2: 0.924, 1.8: 0.876, 2.5: 0.865, 3.2: 0.795, 4.0: 0.743},
    "l_ankle_l_foot": {0.3: 0.986, 0.5: 0.991, 0.8: 0.994, 1.2: 0.987, 1.8: 0.983, 2.5: 0.930, 3.2: 0.795, 4.0: 0.650},
}
SINE_LAG_MS: dict[str, dict[float, float]] = {
    # +-0.400 rad, re-swept 2026-07-30
    "r_hip_r_thigh": {0.3: 104.9, 0.5: 91.6, 0.8: 80.0, 1.2: 73.8, 1.8: 64.4, 2.5: 62.6, 3.2: 63.5, 4.0: 63.4},
    "r_thigh_r_knee": {0.3: 70.5, 0.5: 68.2, 0.8: 60.0, 1.2: 59.0, 1.8: 54.2, 2.5: 53.9, 3.2: 54.0, 4.0: 57.6},
    "r_knee_r_shin": {0.3: 72.4, 0.5: 63.6, 0.8: 61.2, 1.2: 57.1, 1.8: 55.1, 2.5: 54.4, 3.2: 54.0, 4.0: 58.5},
    "r_shin_r_ankle": {0.3: 83.0, 0.5: 66.0, 0.8: 57.2, 1.2: 54.9, 1.8: 53.3, 2.5: 59.0, 3.2: 64.8, 4.0: 64.7},
    # +-0.400 rad, re-swept 2026-07-30
    "r_ankle_r_foot": {0.3: 70.0, 0.5: 62.0, 0.8: 60.6, 1.2: 57.6, 1.8: 55.0, 2.5: 53.9, 3.2: 53.0, 4.0: 55.3},
    # +-0.400 rad, re-swept 2026-07-30
    "l_hip_l_thigh": {0.3: 68.6, 0.5: 65.5, 0.8: 63.4, 1.2: 61.5, 1.8: 54.9, 2.5: 54.1, 3.2: 55.8, 4.0: 61.1},
    "l_thigh_l_knee": {0.3: 51.9, 0.5: 60.0, 0.8: 59.7, 1.2: 57.2, 1.8: 51.6, 2.5: 54.5, 3.2: 53.9, 4.0: 54.5},
    "l_knee_l_shin": {0.3: 73.8, 0.5: 65.8, 0.8: 57.6, 1.2: 54.4, 1.8: 53.9, 2.5: 54.4, 3.2: 53.7, 4.0: 56.6},
    "l_shin_l_ankle": {0.3: 75.6, 0.5: 70.1, 0.8: 62.8, 1.2: 58.1, 1.8: 59.5, 2.5: 56.7, 3.2: 54.9, 4.0: 59.2},
    "l_ankle_l_foot": {0.3: 67.6, 0.5: 58.0, 0.8: 48.9, 1.2: 48.5, 1.8: 48.0, 2.5: 53.0, 3.2: 60.3, 4.0: 61.5},
}
"""Total command-to-response lag [ms] from the P2 phase slope, PER FREQUENCY (mean of the repeats).

`sine_total_lag_s` in the table above is the report's median over the `>= 1.5 Hz` rows. **That
median must not be used as a gate criterion, and this per-frequency table exists because of it:**

At the P2 amplitude of +-0.524 rad the peak commanded rate is `2*pi*f*A` -- 5.9 rad/s at 1.8 Hz and
13.2 rad/s at 4 Hz -- against measured loaded speeds of 3.90-8.33. So from 1.8 Hz upward the joints
are SLEW-SATURATED, and a saturated response's phase is set by the speed cap, not by the lag. The
sim's cap is a hard rate limit at exactly the measured loaded speed and saturates harder than the
robot does, so gating on the high-frequency median scores the speed model, not the latency: the
first attempt read 22-107 ms in sim against the robot's tight 53-64, and the sim's per-joint value
tracked its loaded speed almost monotonically.

**Nothing saturates below ~1.18 Hz** (`2*pi*f*0.524 < 3.90`), so 0.8 Hz is where the two sides can
be compared as latencies. That is also the frequency `SINE_GAIN` is read at, so one sweep yields
both criteria.

The 0.3 Hz column is visibly inflated on most joints (65-89 ms against 48-76 at 0.8 Hz). That is
real behaviour, not noise -- deadband and friction cost proportionally more time when the joint is
creeping -- and it is another reason the lag is only comparable frequency for frequency."""

SINE_AMP_RAD = 0.5236
"""+-30 deg, the P2 amplitude. Clamped per channel so the sine never drives into a command end."""

SINE_SWEEP_AMP_RAD: dict[str, float] = {
    "r_hip_r_thigh": 0.400,
    "r_ankle_r_foot": 0.400,
    "l_hip_l_thigh": 0.400,
}
"""Amplitude the ROBOT's own sweep used, where it was not the default `SINE_AMP_RAD`.

The gate must drive each joint at the amplitude its reference row was measured at, because the lag
is **amplitude-dependent** (below) -- comparing a sim sweep at +-0.524 against a robot row taken at
+-0.400 would fold that dependence into the residual."""

SINE_GAIN_CLIPPED: dict[str, dict[float, float]] = {
    "r_hip_r_thigh": {0.3: 0.711, 0.5: 0.819, 0.8: 0.831, 1.2: 0.836, 1.8: 0.835, 2.5: 0.806, 3.2: 0.754, 4.0: 0.631},
    "r_ankle_r_foot": {0.3: 0.962, 0.5: 0.974, 0.8: 0.978, 1.2: 0.978, 1.8: 0.963, 2.5: 0.926, 3.2: 0.884, 4.0: 0.827},
    "l_hip_l_thigh": {0.3: 0.812, 0.5: 0.819, 0.8: 0.865, 1.2: 0.870, 1.8: 0.875, 2.5: 0.851, 3.2: 0.808, 4.0: 0.742},
}
SINE_LAG_MS_CLIPPED: dict[str, dict[float, float]] = {
    "r_hip_r_thigh": {0.3: 88.5, 0.5: 85.0, 0.8: 76.4, 1.2: 69.5, 1.8: 64.2, 2.5: 61.8, 3.2: 63.0, 4.0: 66.8},
    "r_ankle_r_foot": {0.3: 65.3, 0.5: 59.5, 0.8: 58.6, 1.2: 56.5, 1.8: 55.4, 2.5: 54.1, 3.2: 55.0, 4.0: 58.4},
    "l_hip_l_thigh": {0.3: 47.9, 0.5: 64.3, 0.8: 61.1, 1.2: 57.0, 1.8: 53.8, 2.5: 53.1, 3.2: 60.0, 4.0: 61.6},
}
"""The +-0.524 rad rows the +-0.400 re-sweep replaced. **Kept because the difference is a
measurement, and it settles two open questions at once.**

**1. The clip explanation was WRONG on two of the three joints.** Gain at 0.8 Hz, +-0.524 -> +-0.400:

| joint | clipped | clean | delta | what the clip predicted |
|---|---|---|---|---|
| `r_hip_r_thigh` | 0.831 | 0.879 | +0.048 | 0.83 |
| `r_ankle_r_foot` | 0.978 | 0.981 | +0.003 | 0.93 |
| `l_hip_l_thigh`  | 0.865 | 0.872 | +0.007 | 0.83 |

`r_ankle_r_foot` and `l_hip_l_thigh` moved by less than the sweep's own repeat spread (`l_hip_l_thigh`
has two old repeats 0.016 apart), so their gains were real tracking ratios all along, and only
`r_hip_r_thigh` moved -- by a quarter of the predicted amount. Why the prediction missed: `reach/amp`
predicts the loss of a PEAK, but the estimator projects onto the fundamental, which a shaved tip
barely moves; and all three joints' travel is asymmetric, so only the nearer end could clip at all --
one half-cycle, not both.

So the two hip rolls genuinely track **0.87-0.88** where the knees, shins and ankles track 0.93-0.99.
That is a real servo/load property of those two joints, and they are exactly the two Stage D's
lateral catch-step is made of.

**2. The lag is AMPLITUDE-DEPENDENT, and the dependence grows as the frequency falls.** Amplitude was
the only variable and nothing is slew-saturated at or below 0.8 Hz, so this is not a saturation
artefact. Lag increase from +-0.524 to +-0.400 [ms]:

| joint | 0.3 Hz | 0.8 Hz | 1.8 Hz |
|---|---|---|---|
| `r_hip_r_thigh` | **+16.4** | +3.6 | +0.2 |
| `r_ankle_r_foot` | +4.7 | +2.0 | −0.4 |
| `l_hip_l_thigh` | **+20.7** | +2.3 | +1.1 |

A pure dead time plus a feedback lag is amplitude-INDEPENDENT and cannot do this. Smaller excursion
and slower creep both mean a larger fraction of the stroke spent at breakaway -- which is what
static friction predicts, and P8 bounds `joint_friction_range` from below (six of ten joints did not
fall at all when the servo went limp). Three joints for three, in the predicted direction.

Magnitude, stated honestly: at the gating frequency this effect is **2-4 ms**, against a sim-vs-robot
lag deficit of 20-45 ms. Friction is real and is the right mechanism for the amplitude and frequency
STRUCTURE; it is not, on its own, large enough to be the missing 30 ms."""


def _nearest(table: dict[float, float] | None, freq_hz: float) -> float | None:
    if not table:
        return None
    return table[min(table, key=lambda f: abs(f - freq_hz))]


def sine_gain_at(joint: str, freq_hz: float) -> float | None:
    """Measured solo-joint gain at the swept frequency nearest `freq_hz`, or None if unmeasured."""
    return _nearest(SINE_GAIN.get(joint), freq_hz)


def sine_lag_ms_at(joint: str, freq_hz: float) -> float | None:
    """Measured total lag [ms] at the swept frequency nearest `freq_hz`, or None if unmeasured."""
    return _nearest(SINE_LAG_MS.get(joint), freq_hz)


FEEDBACK_LAG_SCALE = 0.0
"""Multiplier on every joint's `feedback_lag_s`. **ZERO since 2026-08-06 (operator decision).**

`feedback_lag_s` was derived as `sine_total_lag(0.8 Hz) - step_dead_time`. That subtraction charges
ALL of the robot's observed phase to a transport-style delay and NONE of it to the servo loop -- but
the loop is first-order, so at 0.8 Hz it contributes its own phase (33 ms at gain 30, 25 ms at 40).
Adding the measured pure delay (38.6 ms, and the sim reproduces it to within 4 ms) to the loop's own
phase already meets or exceeds every joint's measured sine total of 53-64 ms. There is no budget
left for a transport lag on top, so the fitted 0-30 ms was a DOUBLE COUNT.

It survived the phase criterion because two errors cancelled: the excess loop phase was offset by
the fitted lag's own "arrive early" effect (a staler feedback keeps the error large, so the loop
drives harder and gets there sooner). That cancellation does not hold for a STEP -- a 15 deg move
takes ~35 ms while the lag was 25 ms, so the loop ran effectively open for most of it, which is
precisely where the sim was too fast.

Measured, hung, 64 envs, with `servo_gain` raised to pay for the removed lag:

| config | fails | speed @15/30 | t90 | solo lag |
|---|---|---|---|---|
| gain 30, lag x1.0 (old) | 23 | 16 | 5 | 1 |
| gain 30, lag x0 | 33 | 10 | 12 | 10 |
| **gain 40, lag x0** | **13** | 10 | **1** | **1** |
| gain 55, lag x0 | 18 | 16 | 1 | 0 |

The values in `BENCH[...].feedback_lag_s` are LEFT IN PLACE as the record of what that subtraction
produced; this is the switch that says the model does not use them. `--fb_lag_scale` overrides it.

HONEST RESIDUAL: this shrinks the model's internal contradiction but does not remove it. Phase alone
wants gain ~55 (and at 55 the lag criterion passes 10 of 10); the step response wants ~34-40. 40
minimises the total. A single first-order loop cannot serve both observables exactly -- that is a
structural limit of this model, not a fitting error, and it is now visible instead of being papered
over by a fitted delay."""

FREQ_FIT: dict[str, tuple[float, float]] = {
    # joint: (loop gain [1/s], PURE DELAY [ms] as seen by the bench, rig latency included)
    "r_hip_r_thigh":  (24.2, 37.5),
    "r_thigh_r_knee": (33.8, 31.5),
    "r_knee_r_shin":  (34.8, 32.0),
    "r_shin_r_ankle": (20.5, 19.0),
    "r_ankle_r_foot": (37.8, 33.0),
    "l_hip_l_thigh":  (37.5, 35.0),
    "l_thigh_l_knee": (24.0, 17.0),
    "l_knee_l_shin":  (32.5, 29.5),
    "l_shin_l_ankle": (25.2, 25.5),
    "l_ankle_l_foot": (28.2, 22.5),
}
"""Gain AND pure delay, fitted JOINTLY per joint to the robot's own 0.3-4.0 Hz sweep, 2026-08-06.

Model: `mag = 1/sqrt(1+(w/g)^2)`, `lag_ms = T + atan(w/g)/w * 1000`, least squares over both
`SINE_GAIN` and `SINE_LAG_MS` at all eight frequencies. No new bench data -- this is the sweep that
was already frozen, read for the two parameters it actually determines instead of for one row.

**A second-order model was fitted alongside and REJECTED.** Nine of ten joints improve by 0 %, and
their fitted second-order solutions come back heavily overdamped (zeta 2.45-3.00, wn 119-218) --
which is a first-order system written with an extra symbol. Only `l_ankle_l_foot` prefers a genuine
second order (wn 29, zeta 0.80, -28 % error). So the servo IS first-order and no structural change
to the loop is warranted; the frequency data settled that without touching the robot.

**WHY THIS MATTERS MORE THAN THE GAIN.** The fitted pure delay is 17.0-37.5 ms PER JOINT, and the
model was using a UNIFORM 38.6 ms. `l_thigh_l_knee` was carrying ~21 ms of delay it does not have,
and the only way the model could still meet the phase was to run the gain too high -- which is
exactly why its step is too fast. The "structural contradiction between step and phase" recorded
earlier is, in part, an artefact of that uniform delay: with the delay fitted per joint, this
table's gains and `STEP_IMPLIED_GAIN` agree within a ratio of 0.74-1.59 (mean 1.19), i.e. two noisy
estimates of the same thing rather than two irreconcilable demands.

The 2026-07-30 decision to make the dead time uniform was taken because the STEP-derived per-joint
dead times were not repeatable (the hip rolls moved -51 and -59 ms between sweeps). That reasoning
stands for step-derived values. These are not step-derived: they come from eight frequencies fitted
together, which is a far better conditioned estimate than a single onset threshold.

Applied via `--freq_fit`; the delay used for the servo's own dead time is `T` minus
`BENCH_RIG_LATENCY_S`, since the gate feeds the rig's 5 ms separately as transport."""

STEP_IMPLIED_GAIN: dict[str, float] = {
    "r_hip_r_thigh": 31.2,
    "r_thigh_r_knee": 24.9,
    "r_knee_r_shin": 42.5,
    "r_shin_r_ankle": 29.9,
    "r_ankle_r_foot": 27.9,
    "l_hip_l_thigh": 38.7,
    "l_thigh_l_knee": 27.7,
    "l_knee_l_shin": 44.1,
    "l_shin_l_ankle": 33.1,
    "l_ankle_l_foot": 44.7,
}
"""Each joint's loop gain [1/s] BACKED OUT OF ITS OWN STEP RESPONSE, 2026-08-06.

A first-order loop of gain g stepping a distance A traverses 10->90 % in ln(9)/g, so the mean rate
the bench reports is `0.8*A*g/ln(9)`. Inverting that on the robot's own per-amplitude speeds gives
a gain per joint, averaged over the cells where the loop is NOT rate-saturated (a cell within 10 %
of that joint's own slew cap is a ramp, not an exponential, and the inversion just returns the cap).

This is a DERIVATION from measured data, not a fit to a residual -- and it predicts the gate's own
failures without having been shown them:

| implied gain | joints | speed cells failing at the global 40 |
|---|---|---|
| >= 38.7 | `l_hip_l_thigh`, `l_knee_l_shin`, `l_ankle_l_foot` | **none** |
| 24.9-33.1 | the other six instrumented joints | **all of them** |

One exception in ten: `r_knee_r_shin` implies 42.5 yet fails at 15 deg.

CAUTION -- this collides with the phase criterion, per joint, the same way the global gain does.
`l_thigh_l_knee` at 27.7 gives a 0.8 Hz loop phase of 35.7 ms which, on top of the 38.6 ms of
measured delay, is 74.3 ms against the robot's own 59.7 -- so fixing its step breaks its lag. The
step and the phase want different gains on the SAME joint, which is the structural limit named on
`FEEDBACK_LAG_SCALE`, now visible one joint at a time. Swept by `--gain_from_step` before anything
is adopted."""

SERVO_GAIN: dict[str, float] = {}
"""Per-joint rate-loop gain [1/s] where the global `hifi.servo_gain` is wrong. Absent = global.

**EMPTIED 2026-08-06 (operator decision: "全關節 40").** The two hip-roll overrides below are kept
as text because the four measurements behind them are still real -- but they were determined at the
OLD operating point (global gain 30, feedback lag on), and at gain 40 with the lag removed
`l_hip_l_thigh` fails no cell at all and `r_hip_r_thigh` fails one. Re-derive before reinstating.

Historical, 2026-07-30: `r_hip_r_thigh` and `l_hip_l_thigh` took 20.0.

**The two hip rolls, added 2026-07-30.** They are not a special case bolted on: they are the two
joints that FOUR independent measurements single out, all in the same direction.

| | loaded speed | gear lash | robot gain @0.8 Hz | lag rise, +-0.524 -> +-0.400 @0.3 Hz |
|---|---|---|---|---|
| `r_hip_r_thigh` | **4.57** | **0.0666** (largest of ten) | 0.879 | **+16.4 ms** |
| `l_hip_l_thigh` | **3.90** (slowest) | 0.0260 | 0.872 | **+20.7 ms** |
| the other eight | 4.94-8.33 | 0.019-0.043 | 0.93-0.99 | <= +4.7 ms |

Slowest, lowest gain, most lag, most amplitude-dependent. A lower closed-loop BANDWIDTH produces
lower gain and more phase together -- one parameter, two independent observations agreeing on it --
and lower bandwidth is what the same servo does under a heavier load. These two carry the whole
leg's weight laterally on the hung harness.

Determined from the phase criterion, not fitted to a residual: at 20 the sim reads 80.5 ms against
the robot's 80.0 and 66.7 against 63.4, and both solo gains stay inside tolerance. At the global 30
they read 61.2 and 49.1 -- the only two lag failures left after the 2026-07-30 corrections.

**Gear lash was tested first and REJECTED as the explanation.** It is the one term that could in
principle give lag, reduced gain and amplitude dependence at once, and `r_hip_r_thigh` owns the
largest lash of the ten. Measured with `--backlash_scale 0`: removing it entirely moves the sim's lag
by only 4.3 ms (`r_hip_r_thigh` 61.2 -> 56.9) and 1.4 ms (`l_hip_l_thigh` 49.1 -> 47.7). The lash
cannot hold a dwell in this loop -- the feedback reads the real, post-lash joint position, so the
error keeps integrating during the dwell and the reference clears 2*lash almost immediately. Its
sim-side amplitude dependence is +1.1 / +0.9 ms against the robot's +16.4 / +20.7."""

STEP_SPEED_BY_AMP_RAD_S: dict[str, dict[int, float]] = {
    # bench P1, re-derived per COMMANDED AMPLITUDE on 2026-08-05 from `plen_servo_traces.jsonl`
    # via `t9_trace_report.analyse_step` (the same analyser that produced the published table --
    # only the pooling differs). Amplitudes the bench did not run for a joint are absent.
    "r_hip_r_thigh":  {15: 2.50, 30: 5.00, 60: 7.35},
    "r_thigh_r_knee": {15: 1.74, 90: 8.27},
    "r_knee_r_shin":  {15: 2.80, 30: 6.60, 60: 9.24, 90: 9.89},
    "r_shin_r_ankle": {15: 2.88, 30: 4.89, 60: 5.91, 90: 7.71},
    "r_ankle_r_foot": {15: 2.27, 30: 5.56, 60: 8.44, 90: 10.02},
    "l_hip_l_thigh":  {15: 2.86, 30: 5.35, 60: 6.06},
    "l_thigh_l_knee": {15: 2.57, 30: 4.16, 60: 8.51, 90: 8.71},
    "l_knee_l_shin":  {15: 3.59, 30: 5.89, 60: 9.09, 90: 9.67},
    "l_shin_l_ankle": {15: 1.86, 30: 4.35, 60: 7.67, 90: 8.15},
    "l_ankle_l_foot": {15: 4.70, 30: 5.65, 60: 7.37, 90: 7.58},
}
"""THE ROBOT'S STEP TRAVERSE RATE IS NOT A CONSTANT, and `loaded_speed_rad_s` hides that.

Every joint's rate rises by 3-5x from a 15 deg step to a 90 deg one. `loaded_speed_rad_s` in
`BENCH` is the MEDIAN over all of a joint's traces, so what it actually reports is that joint's
own mix of amplitudes -- and the mixes differ: `r_thigh_r_knee` has 8 usable traces at 15 deg and
3 at 90, so its published 2.11 rad/s is essentially its 15 deg number, while `l_knee_l_shin` has
10 at every amplitude and its 8.33 sits mid-range.

Two consequences, both load-bearing:

1. **As a sim parameter it is wrong in a specific direction.** `max_speed_rad_s` is used as a HARD
   SLEW CAP, so a joint whose median came out low can never reach the rate the robot demonstrably
   does at large amplitude -- `l_hip_l_thigh` is capped at 3.90 where the machine does 6.06. The
   five joints the gate scores as "sim too slow" at every amplitude are exactly the five with the
   lowest published medians. A cap should be fitted where a cap BINDS, i.e. at the largest
   amplitude, not averaged with amplitudes where it never binds at all.

2. **As a gate target it is not comparable to what the sim reports.** The sim's own median is taken
   over whichever amplitudes the joint's range of motion can run, and on six joints the T11 limits
   drop the 60 and/or 90 deg steps entirely. `r_ankle_r_foot`'s headline "-33 % t90" is largely
   this: sim pooled 15+30 deg against a robot number pooled over 15/30/60/90.

Read with `--dump_step_amp`, which prints the sim's side of the same table."""

STEP_T90_BY_AMP_MS: dict[str, dict[int, float]] = {
    "r_hip_r_thigh":  {15: 101.5, 30: 123.2, 60: 150.5},
    "r_thigh_r_knee": {15: 96.4, 90: 182.8},
    "r_knee_r_shin":  {15: 104.5, 30: 114.9, 60: 145.0, 90: 189.4},
    "r_shin_r_ankle": {15: 91.5, 30: 116.7, 60: 192.2, 90: 213.0},
    "r_ankle_r_foot": {15: 115.7, 30: 115.0, 60: 148.6, 90: 189.4},
    "l_hip_l_thigh":  {15: 91.0, 30: 120.6, 60: 131.8},
    "l_thigh_l_knee": {15: 96.5, 30: 119.4, 60: 146.0, 90: 187.5},
    "l_knee_l_shin":  {15: 99.8, 30: 109.8, 60: 145.9, 90: 191.8},
    "l_shin_l_ankle": {15: 101.9, 30: 125.9, 60: 144.4, 90: 193.6},
    "l_ankle_l_foot": {15: 83.8, 30: 106.4, 60: 165.7, 90: 223.8},
}
"""Robot `t90` [ms] per commanded amplitude -- THE STEP CRITERION'S REFERENCE since 2026-08-05.

Keyed on the gate's nominal 15/30/60/90; the bench's own requested values wander 14-16 on the
smallest rung and the traces are grouped to the nearest nominal. Same analyser and same
travel-ratio filter as the published pooled column, so any disagreement with `BENCH[...].t90_s` is
the POOLING and nothing else."""

STEP_N_BY_AMP: dict[str, dict[int, int]] = {
    "r_hip_r_thigh":  {15: 16, 30: 12, 60: 10},
    "r_thigh_r_knee": {15: 8, 90: 3},
    "r_knee_r_shin":  {15: 10, 30: 10, 60: 10, 90: 10},
    "r_shin_r_ankle": {15: 10, 30: 10, 60: 10, 90: 10},
    "r_ankle_r_foot": {15: 10, 30: 10, 60: 10, 90: 10},
    "l_hip_l_thigh":  {15: 10, 30: 10, 60: 3},
    "l_thigh_l_knee": {15: 10, 30: 10, 60: 7, 90: 10},
    "l_knee_l_shin":  {15: 10, 30: 10, 60: 10, 90: 10},
    "l_shin_l_ankle": {15: 9, 30: 10, 60: 10, 90: 10},
    "l_ankle_l_foot": {15: 10, 30: 10, 60: 10, 90: 7},
}
"""How many robot traces each cell's median rests on. Cells below `MIN_ROBOT_TRACES` are printed
as a diagnostic and gate NOTHING -- `r_thigh_r_knee` at 90 deg and `l_hip_l_thigh` at 60 deg have
three each, which is not enough to carry a +-20 % criterion. Without this rule the per-amplitude
criterion would trade the pooled median's bias for the thin cells' variance."""

CELL_SCATTER: dict[str, dict[int, tuple[float, float | None]]] = {
    "r_hip_r_thigh": {15: (0.093, 0.251), 30: (0.060, 0.366), 60: (0.144, 0.081)},
    "r_thigh_r_knee": {15: (0.314, 0.229), 90: (0.126, None)},
    "r_knee_r_shin": {15: (0.106, 0.176), 30: (0.049, 0.198), 60: (0.049, 0.120), 90: (0.027, 0.109)},
    "r_shin_r_ankle": {15: (0.169, 0.216), 30: (0.105, 0.033), 60: (0.075, 0.204), 90: (0.034, 0.103)},
    "r_ankle_r_foot": {15: (0.127, 0.225), 30: (0.071, 0.190), 60: (0.055, 0.147), 90: (0.033, 0.074)},
    "l_hip_l_thigh": {15: (0.179, 0.381), 30: (0.080, 0.499), 60: (0.074, 0.529)},
    "l_thigh_l_knee": {15: (0.123, 0.349), 30: (0.166, 0.138), 60: (0.146, 0.199), 90: (0.089, 0.170)},
    "l_knee_l_shin": {15: (0.086, 0.336), 30: (0.084, 0.446), 60: (0.056, 0.093), 90: (0.079, 0.137)},
    "l_shin_l_ankle": {15: (0.303, 0.360), 30: (0.127, 0.435), 60: (0.131, 0.224), 90: (0.119, 0.039)},
    "l_ankle_l_foot": {15: (0.195, 0.267), 30: (0.094, 0.120), 60: (0.068, 0.076), 90: (0.068, 0.123)},
}
"""The ROBOT's OWN repeat scatter, per cell: `(t90, speed)` as robust relative sigma.

`1.4826 * MAD / median` over that cell's repeats, computed from `plen_servo_traces.jsonl` with the
same analyser and the same travel-ratio filter the reference medians use. `None` where fewer than
three repeats survived.

**This is why the flat +-20 % tolerance was wrong, and it is measured rather than argued.** The
reference is not equally precise at every amplitude:

| amplitude | median t90 scatter | median SPEED scatter |
|---|---|---|
| 15 deg | 14.8 % | **25.9 %** |
| 30 deg | 8.4 % | 19.8 % |
| 60 deg | 7.4 % | 14.7 % |
| 90 deg | 7.4 % | **10.9 %** |

The 90 deg figure reproduces the bench report's own pooled "loaded speed within-joint 10.9 %"
exactly, which is the cross-check that this computation is right -- that pooled number was
dominated by the large amplitudes and hid everything above.

**At 15 deg the reference's own speed scatter is 25.9 %, wider than the +-20 % band it was being
scored against.** A cell judged there was being judged inside the noise: a repeat of the same bench
run would have "failed" as often as the sim did. Three joints are worse still -- `l_hip_l_thigh`
reaches 38-53 %, and its 60 deg cell rests on three traces.

Used as `tolerance = max(TOL_FRAC, cell scatter)`: the sim must land inside the reference's own
uncertainty, and where that uncertainty is smaller than 20 % the 20 % still governs. It only ever
relaxes, never tightens, and it relaxes exactly where the reference cannot tell the difference.
"""

MIN_ROBOT_TRACES = 5
"""Below this a per-amplitude cell is a diagnostic, never a criterion. See `STEP_N_BY_AMP`."""

P9_SHORTFALL_DEG: dict[str, dict[str, dict[int, float]]] = {
    # capture P9, 2026-08-05, real robot. Median steady-state shortfall (commanded minus achieved)
    # in DEGREES, by commanded amplitude, in two postures. Only two channels were run.
    "r_ankle_r_foot": {
        "hung":   {15: 0.43, 30: 1.06, 60: 0.87, 90: 4.66},
        "ground": {15: 1.07, 30: 2.18, 60: 3.35, 90: 7.34},
    },
    "l_thigh_l_knee": {
        "hung":   {15: 0.87, 30: 1.46, 60: 3.97, 90: 7.87},
        "ground": {15: 2.98, 30: 3.58, 60: 3.48, 90: 7.96},
    },
}
"""P9 -- THE STEADY-STATE SHORTFALL IS TORQUE, and it is worse when the leg carries weight.

This capture was requested to decide between two explanations of the gate's small-amplitude
residual: a larger effective deadband, or gravity droop specific to the hung bench rig. **Both are
refuted, and the rig hypothesis is refuted with its sign inverted.** Weight-bearing makes the
shortfall 1.68x (`r_ankle_r_foot`) and 1.95x (`l_thigh_l_knee`) WORSE, and it grows with amplitude
in both postures. A fixed angular deadband plus lash can do neither: it is posture-independent and
amplitude-independent by construction.

So the earlier plan -- "if it is the rig, exclude it from the model" -- was exactly backwards. The
effect is larger in the posture the robot actually walks in.

Median `completion` (achieved / commanded), for comparison with the gate's own column:

| joint | hung | weight-bearing |
|---|---|---|
| `r_ankle_r_foot` | 0.923 | **0.813** |
| `l_thigh_l_knee` | 0.821 | **0.566** (sd 6-12 deg; individual samples reach -0.16, i.e. driven
backwards by the load) |

The gate runs HUNG (`--pin_air 0.30`) and the sim completes ~1.00, so the sim is short of the robot
even in the easier posture. What is missing is a torque limit that binds: `saturation_effort`
(0.19), `effort_limit` (0.18) and `torque_derate_range` are all still guesses, and P9 promotes them
from "nice to have" to the critical path. **Do not enlarge `servo_error_deadband_rad` or
`backlash_rad` to close the gate** -- P9 says that would over-correct small amplitudes while still
under-correcting large ones.

Caveats stated by the capture itself: two channels only, not ten; `short deg` and `completion` are
not related by a single amplitude factor because the park baseline is displaced by half a lash, so
`completion` carries two lash terms and `short deg` one."""

CONTAMINATED_SPEED_JOINTS = frozenset({"r_thigh_r_knee"})
"""Joints whose 2026-07-29 SPEED readings are not data, at any amplitude.

`r_thigh_r_knee` is CH2, the channel with the intermittent potentiometer documented in this
module's docstring: its 2026-07-29 pooled loaded speed came out 2.11 against 7.037 on 2026-07-26,
and `BENCH` already holds the older value for exactly this reason. `STEP_SPEED_BY_AMP_RAD_S` is
derived from the same 2026-07-29 traces, so its cells inherit the same contamination and must be
excluded from the criterion the same way -- otherwise the per-amplitude gate reports a +243 %
"failure" that is a wiring fault, not a model error.

`t90` is NOT excluded: the pooled table kept CH2's 97.6 ms, and an intermittent dropout delays an
arrival threshold far less than it corrupts a 10-90 % rate. Treat its t90 cells as the weakest of
the ten regardless."""

LARGE_AMP_SPEED_RAD_S: dict[str, float] = {n: v[max(v)] for n, v in STEP_SPEED_BY_AMP_RAD_S.items()}
"""Each joint's traverse rate at the LARGEST amplitude the bench ran on it -- the candidate value
for a slew cap, per the reasoning in `STEP_SPEED_BY_AMP_RAD_S`. **ADOPTED as `_bench_speed`
2026-08-05** (operator decision); `--speed_pooled` restores the old median so the change stays
measurable. The six uninstrumented joints take the median of these, not of the published column.

Weakest cells, and they are the ones that matter most: `r_hip_r_thigh` (7.35) and `l_hip_l_thigh`
(6.06) have no 90 deg data at all, and `l_hip_l_thigh`'s 60 deg rests on three traces. Those are
the two hip rolls Stage D's lateral catch-step is made of. One more bench sweep at 60-90 deg on
channels 1 and 7 would settle them; until then these two caps are the least determined numbers in
the actuator model."""

MEDIAN_LARGE_AMP_SPEED_RAD_S = 8.21
"""Median of `LARGE_AMP_SPEED_RAD_S` (10 joints). Stands in for the six uninstrumented joints."""


def adopted_speed_vector(joint_names: list[str]) -> list[float]:
    """The slew cap actually shipped, per joint, in `joint_names` order.

    ONE definition, because there are three readers -- the env builds `_bench_speed` from it, the
    gate re-pins it after every reset, and the smoke test checks the domain-randomised draw against
    it. When the env moved off the pooled median on 2026-08-05 the smoke test did not, and its
    per-joint DR check failed against a centre nothing used any more. A shared accessor is what
    stops that happening the next time this value moves."""
    return [LARGE_AMP_SPEED_RAD_S.get(n, MEDIAN_LARGE_AMP_SPEED_RAD_S) for n in joint_names]

BENCH_RIG_LATENCY_S = 0.005
"""How much of every measured `dead_time_s` belongs to the BENCH RIG and not to the deployed robot.

**Settled from the firmware on 2026-07-30. It was 0.010 and that was too much by 5 ms.**

The chain, verified in code rather than assumed:

1. The estimator's trace clock **starts at the command instant** -- `t9_trace_report.py` says so in
   as many words ("The capture starts AT the command instant") and takes `dead_s` straight off that
   clock. So whatever happens between the command and the pulse edge is INSIDE the published number.
2. `t9_pot_app/sketch.ino` sets **`#define PWM_HZ 50`**. A PCA9685 duty change takes effect at the
   next pulse edge, so the bench adds a uniform 0-20 ms, **median 10 ms**.
3. `t10_walk_app/sketch.ino` sets **`PWM_HZ_DEFAULT 100`**. The deployed robot pays the same delay,
   but at twice the rate: 0-10 ms, **median 5 ms**.
4. The sim models NONE of it. `zoh_period_steps = 1` latches on every policy step, so the servo
   frame contributes no delay at all.

So the sim's command dead time should be `bench measured - 10 ms (bench PWM) + 5 ms (deploy PWM)`,
i.e. **5 ms removed, not 10**. Subtracting the full 10 made every joint 5 ms quicker in sim than the
robot can ever be -- on top of a lag deficit that was already 20-45 ms, and in the same direction.

What is still folded in rather than modelled: the deploy PWM phase is 0-10 ms of JITTER, not a
constant 5, and the MCU tick (8.3-8.6 ms) and the RPC sit inside the bench budget without being
separately resolvable. So each servo's own dead time remains an UPPER bound, and the residual error
is now bounded by ~5 ms instead of ~10.

Historical note, because the earlier error was much larger and in the other direction: until
2026-07-29 the env subtracted the midpoint of `transport_delay_range_ms` (26-42 ms, mean 34) on the
assumption that the bench measured the walk app's path. It does not -- the bench issues one RPC
straight to the MCU, while the walk app streams a 100 Hz downlink over the UART bridge. With the
2026-07-29 dead times (25.5-62.2 ms) that subtraction floored half the joints at zero."""

REST_BAND_RAD = 0.0066
"""Widest within-window standard deviation measured over a 30 s stationary hold (P6): 18.5-25.8 ADC
counts = 0.0049-0.0066 rad, which IS the documented potentiometer noise floor (18-26 counts).

**The joints do not buzz.** Creep over 30 s is 0.0007-0.0018 rad, i.e. nothing. This is a clean
negative result and it is a gate criterion, not a footnote: the sim's servo loop is capable of a
permanent limit cycle at rest, that limit cycle is what contaminated the 2026-07-28 step-phase
measurements, and the robot proves there is nothing there to reproduce."""

# --------------------------------------------------------------------------------------------
# Free decay, P8 -- a BOUND, not a fit
# --------------------------------------------------------------------------------------------
# The PCA9685's OE was dropped (servo power cannot be cut -- the potentiometer IS the servo's own
# pot and dies with the rail), leaving the joint limp with the sensor still reading. Six of ten
# joints DID NOT FALL AT ALL: static friction at that pose exceeds the gravity torque there. That
# bounds `joint_friction_range` from BELOW and suggests the sim's (0.003, 0.02) may be too low.
# A single gravity-driven fall cannot separate inertia from friction without a known torque, so
# these traces constrain the pair and do NOT determine `armature`. Recorded, not applied.
FREE_DECAY_STATIC_JOINTS = (
    "r_hip_r_thigh", "r_knee_r_shin", "r_shin_r_ankle", "r_ankle_r_foot",
    "l_shin_l_ankle", "l_ankle_l_foot",
)

# --------------------------------------------------------------------------------------------
# Mechanical travel -- T11, all sixteen axes, and it disputes the URDF on nine of them
# --------------------------------------------------------------------------------------------
# Source: `plen_rom_limits.json` / `.md`, 2026-07-29T17:30, T11 range-of-motion app
# (`deploy/unoq_bringup/t11_rom_app`). The operator jogged each PCA9685 channel until the joint
# stopped following its command or began to bind, and marked that commanded angle.
#
# **This is a COMMANDED-ANGLE measurement -- no potentiometer, no ADC fit.** Every channel's
# rad-per-degree is exactly pi/180 (direct drive, no linkage ratio), so the conversion
# `rad = (deg - default_deg) * sign * pi/180` is exact. That is precisely why it supersedes the
# P1-trace-derived travel numbers this block used to carry: those came through the pot/ADC path,
# which TRACK2_SIM2REAL.md (1d) could only believe on two of ten channels.
#
# Origin convention: every number is a difference against `default_deg`, the mechanical origin
# (2026-07-25, post wiper surgery, mirrors `DEFAULT_DEG` in sketch.ino). The sim's
# `init_state.joint_pos` is `.*: 0.0`, so the robot's origin and the sim's zero are the same pose
# and these numbers are directly comparable to URDF limits. The T11 report makes the same
# assumption when it prints `urdf_too_tight_rad`.
MEASURED_TRAVEL_RAD: dict[str, tuple[float, float]] = {
    # legs -- sign verified on the machine
    "rb_servo_r_hip": (-1.3090, 0.9599),
    "r_hip_r_thigh": (-0.5236, 0.4363),
    "r_thigh_r_knee": (-1.0472, 0.8727),
    "r_knee_r_shin": (-2.1817, 0.6981),
    "r_shin_r_ankle": (-1.3090, 0.7854),
    "r_ankle_r_foot": (-1.8675, 0.4887),
    "lb_servo_l_hip": (-0.5236, 1.8326),
    "l_hip_l_thigh": (-0.4363, 0.6981),
    "l_thigh_l_knee": (-1.3963, 1.3963),
    "l_knee_l_shin": (-0.7330, 1.6232),
    "l_shin_l_ankle": (-1.2217, 0.7854),
    "l_ankle_l_foot": (-0.5236, 1.4835),
    # arms -- sign VERIFIED on the machine 2026-07-30 (operator: all four read +1, as assumed)
    "torso_r_shoulder": (-1.4661, 1.6755),
    "torso_l_shoulder": (-1.8326, 1.3090),
    "r_shoulder_rs_servo": (-0.1745, 2.9671),
    "l_shoulder_ls_servo": (-2.8798, 0.0873),
}
"""(lower, upper) travel about the default pose that each axis REACHED, T11 2026-07-29, in rad.

These are MECHANICAL TRAVEL limits -- servo stop plus linkage -- not a recommended usage range, and
the joint was driven there by its own motor rather than pushed by hand. A mark taken while the
servo was still straining reads WIDER than the true stop, so on the tight side these are if
anything generous.

Ends listed in `ROM_PULSE_CLIPPED` are LOWER BOUNDS: the mark sits at 0 or 180 deg, i.e. the
600-2400 us pulse window ran out before the mechanism did."""

ROM_LIMIT_RAD: dict[str, tuple[float, float]] = {
    "rb_servo_r_hip": (-1.2590, 0.9099),
    "r_hip_r_thigh": (-0.4736, 0.3863),
    "r_thigh_r_knee": (-0.9972, 0.8227),
    "r_knee_r_shin": (-1.5708, 0.6481),
    "r_shin_r_ankle": (-1.2590, 0.7354),
    "r_ankle_r_foot": (-1.5708, 0.4387),
    "lb_servo_l_hip": (-0.4736, 1.5708),
    "l_hip_l_thigh": (-0.3863, 0.6481),
    "l_thigh_l_knee": (-1.3463, 1.3463),
    "l_knee_l_shin": (-0.6830, 1.5708),
    "l_shin_l_ankle": (-1.1717, 0.7354),
    "l_ankle_l_foot": (-0.4736, 1.4335),
    # arms -- unlocked 2026-07-30 when the operator verified all four signs read +1
    "torso_r_shoulder": (-1.4161, 1.5708),
    "torso_l_shoulder": (-1.5708, 1.2590),
    "r_shoulder_rs_servo": (-0.1245, 1.5708),
    "l_shoulder_ls_servo": (-1.5708, 0.0373),
}
"""The limits to WRITE INTO SIM for TRAINING: `MEASURED_TRAVEL_RAD` shrunk by 0.05 rad of safety
margin and intersected with the command path's own clamps (MCU +-90 deg, host `clip_rad` 1.6).

All sixteen since 2026-07-30. It carried twelve while T11's arm channels (CH12-15) still had their
sign by inspection only -- a wrong sign swaps which end is lower and which is upper, so writing one
would have been worse than leaving the URDF alone. The operator verified all four read +1."""

COMMAND_REACHABLE_RAD: dict[str, tuple[float, float]] = {
    "rb_servo_r_hip": (-1.5708, 1.4835),
    "r_hip_r_thigh": (-1.0472, 1.5708),
    "r_thigh_r_knee": (-1.5708, 1.4835),
    "r_knee_r_shin": (-1.5708, 0.9599),
    "r_shin_r_ankle": (-1.5708, 0.7854),
    "r_ankle_r_foot": (-1.5708, 1.2741),
    "lb_servo_l_hip": (-1.2217, 1.5708),
    "l_hip_l_thigh": (-1.3090, 1.5708),
    "l_thigh_l_knee": (-1.5708, 1.3963),
    "l_knee_l_shin": (-1.1694, 1.5708),
    "l_shin_l_ankle": (-1.5708, 1.1345),
    "l_ankle_l_foot": (-1.5708, 1.4835),
    "torso_r_shoulder": (-1.4661, 1.5708),
    "torso_l_shoulder": (-1.5708, 1.3090),
    "r_shoulder_rs_servo": (-0.1745, 1.5708),
    "l_shoulder_ls_servo": (-1.5708, 0.2618),
}
"""How far the DEPLOY PATH can command each axis from its origin: the MCU's +-90 deg clamp and the
host's 1.6 rad clip, converted through each channel's own `default_deg`.

Not a mechanical fact -- a property of the command chain. It matters because several joints TRAVEL
further than they can be COMMANDED: `r_knee_r_shin` reaches -2.18 rad but bottoms out at -1.5708 as
a command, and `r_shoulder_rs_servo` reaches +2.97 against +1.5708. A sim that allows the raw travel
is stronger than the machine in a way the policy will happily exploit and the robot can never
reproduce."""

ROM_REACH_RAD: dict[str, tuple[float, float]] = {
    n: (max(lo, COMMAND_REACHABLE_RAD[n][0]), min(hi, COMMAND_REACHABLE_RAD[n][1]))
    for n, (lo, hi) in MEASURED_TRAVEL_RAD.items()
}
"""What the machine can actually be DRIVEN to: travel intersected with the command clamps, no
safety margin. `ROM_LIMIT_RAD` is this minus 0.05 rad wherever the margin did not collapse onto a
clamp.

This is the GATE's table. The gate has to reproduce the bench's own step amplitudes, and 0.05 rad
of margin is enough to put the 90 deg step out of reach on three joints -- but it must not hand the
sim travel the deploy path could never ask for either. Derived, so it cannot drift."""

ROM_PULSE_CLIPPED: dict[str, tuple[bool, bool]] = {
    "r_knee_r_shin": (True, False),
    "r_shin_r_ankle": (False, True),
    "r_ankle_r_foot": (True, False),
    "l_thigh_l_knee": (False, True),
    "l_ankle_l_foot": (False, True),
    "torso_r_shoulder": (True, True),
    "torso_l_shoulder": (True, True),
    "r_shoulder_rs_servo": (True, True),
    "l_shoulder_ls_servo": (True, False),
}
"""Which END of `MEASURED_TRAVEL_RAD` is a LOWER BOUND because the pulse window ran out first.

Derived from the raw marked degrees (a mark at 0 or 180 deg), not copied from the JSON's
per-channel `clipped_by_pulse_range` flag -- that flag says `false` for CH15 even though its
`marked_hi_deg` is 0, i.e. hard against the bound. CH15's sign is unverified anyway."""

ROM_SIGN_UNVERIFIED: tuple[str, ...] = ()
"""Channels whose URDF-joint map and sign are by inspection only, and which must therefore never be
written into sim.

**Empty since 2026-07-30.** It held T11's four arm channels (CH12-15) until the operator verified
their signs on the machine -- all four read +1, which is what the JSON had assumed. Kept as a
named, checked concept rather than deleted: the next channel measured by inspection belongs here,
and both the env and the gate already honour it."""

MEASURED_HALF_TRAVEL_RAD: dict[str, float] = {
    n: min(abs(lo), hi) for n, (lo, hi) in ROM_REACH_RAD.items()
}
"""The SYMMETRIC amplitude each axis can be DRIVEN to about the default pose -- `min(|lo|, hi)` of
`ROM_REACH_RAD`, i.e. of travel already intersected with the command clamps. The bench went through
the same command path, so its amplitudes are bounded the same way.

This is the number the step protocol needs, because P1 parks at `home - amp/2` and steps to
`home + amp/2`: an amplitude is only reproducible if BOTH sides have room. It is derived, never
hand-entered, so it cannot drift away from `MEASURED_TRAVEL_RAD`.

**It got smaller on three joints when T11 replaced the P1-derived table, and that is the point.**
The old entries were single symmetric numbers inferred from how far P1's traces travelled
(`r_ankle_r_foot` 0.730, `l_ankle_l_foot` 0.729, `r_thigh_r_knee` 0.735). T11 measures each side
separately and finds those joints badly asymmetric -- `r_ankle_r_foot` goes -1.87 one way but only
+0.489 the other. Both observations are true; the old one just could not see the asymmetry, and a
symmetric amplitude is governed by the tight side. It also explains why the bench report had to
exclude 31 of 376 traces as range-limited."""

# Travel under the SERVO'S OWN TORQUE with the body hung -- the 2026-07-29 P1 finding, kept because
# it measures something T11 does not. T11 marks where the joint stops following or binds; this
# marks where the servo gives up against the limb's own weight mid-flight. T11 CONFIRMS the number
# (right hip roll +0.436 / -0.524, left +0.698 / -0.436, against +-0.55 in the training asset), so
# the sim is still stronger than the machine on three of the four hip-roll ends -- exactly the axis
# a lateral catch-step is made of. Capture-point arithmetic survives either way:
# 0.1055 m * sin(0.436) = 4.45 cm of reach against the 4.21 cm needed at dv 0.35 m/s.
HIP_ROLL_SERVO_TRAVEL_RAD = {"r_hip_r_thigh": 0.46, "l_hip_l_thigh": 0.42}

# Per-episode randomisation around each joint's own centre. The plan's ~+-40 % for measured joints
# so the policy learns a TENDENCY rather than one serial number; wider for the six guessed rows,
# because a guess deserves less confidence, not more. The 2026-07-29 variance decomposition
# (module docstring) measured within-joint repeat scatter at 11-38 %, so +-40 % is about right for
# lag and generous for speed -- and it is the honest carrier of the finding that per-joint LAG
# identity is not separable from repeat noise at all.
BENCH_SPREAD = 0.40
BENCH_SPREAD_UNMEASURED = 0.70


def joint_vector(joint_names: list[str], field: str) -> list[float]:
    """Per-joint column in CTRL_JOINT_NAMES order -- how the env builds its parameter tensors."""
    return [float(getattr(BENCH[n], field)) for n in joint_names]


def spread_vector(joint_names: list[str]) -> list[float]:
    """Per-joint randomisation half-width, wider where the row is a guess."""
    return [BENCH_SPREAD if BENCH[n].measured else BENCH_SPREAD_UNMEASURED for n in joint_names]


__all__ = [
    "BENCH",
    "BENCH_SPREAD",
    "BENCH_SPREAD_UNMEASURED",
    "FREE_DECAY_STATIC_JOINTS",
    "HIP_ROLL_SERVO_TRAVEL_RAD",
    "JointSysId",
    "MEASURED_HALF_TRAVEL_RAD",
    "MEASURED_TRAVEL_RAD",
    "COMMAND_REACHABLE_RAD",
    "ROM_LIMIT_RAD",
    "ROM_REACH_RAD",
    "ROM_PULSE_CLIPPED",
    "ROM_SIGN_UNVERIFIED",
    "MEAN_POS_OVER_CMD_MEASURED",
    "MEDIAN_BACKLASH_RAD",
    "MEDIAN_DEAD_TIME_S",
    "MEDIAN_FEEDBACK_LAG_S",
    "MEDIAN_LOADED_SPEED_RAD_S",
    "MEDIAN_SERVO_DEADBAND_RAD",
    "SERVO_GAIN",
    "MEDIAN_SINE_TOTAL_LAG_S",
    "BENCH_RIG_LATENCY_S",
    "MEDIAN_T10_S",
    "MEDIAN_T90_S",
    "REST_BAND_RAD",
    "SINE_AMP_RAD",
    "SINE_GAIN",
    "SINE_GAIN_CLIPPED",
    "SINE_LAG_MS",
    "SINE_LAG_MS_CLIPPED",
    "SINE_SWEEP_AMP_RAD",
    "joint_vector",
    "sine_gain_at",
    "sine_lag_ms_at",
    "spread_vector",
]
