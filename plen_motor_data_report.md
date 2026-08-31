# PLEN servo motor-data report — 2026-07-29

Bench system-ID on the real robot, hung up, ten instrumented leg channels. Answers
`PROMPT_MOTOR_DATA.md`: one row per simulator parameter, the measured value, how it was measured,
and whether it agrees with what the sim assumes today.

**Data:** `plen_servo_traces.jsonl` (4.9 MB, 1624 records — P1 408 step traces, P2 136 sine sweeps,
P3 520 reversal points, P4 270 deadband rungs, P6 217 idle windows, P8 30 free decays).
Full machine-generated output: `plen_motor_data_report.txt`.
Regenerate any time with `deploy/unoq_bringup/t9_trace_report.py` — the analysis reads the stored
bytes, so a better estimator can be re-run without touching the robot. That is the whole point of
this round: the 2026-07-26 sweep kept only summary statistics and its samples are gone forever.

**Tooling and method:** `deploy/unoq_bringup/MOTOR_DATA.md` (in the `track1` worktree).

---

## 1. `feedback_lag_s` — the one FITTED parameter in the servo model

**Measured, two independent ways, and they agree.**

Method A (step): the servo keeps driving at its saturated rate for `feedback_lag_s` after it truly
reaches the target, because the feedback it acts on is that stale. So
`feedback_lag_s = overshoot_distance / speed_at_target_crossing` — both read off one trace.

Method B (sine, 0.3→4 Hz): gain and phase against frequency give the lag directly, no fitting.
The sine sees **everything** between command and response, so it measures `dead time + feedback lag`;
the step separates the two. The honest comparison is against the sum.

| ch | joint | dead time (ms) | feedback lag (ms) | sum | sine total lag (ms) | agree |
|---|---|---|---|---|---|---|
| 1 | r_hip_r_thigh | 40.1 | 21.7 | 61.8 | 63.6 | 3 % |
| 2 | r_thigh_r_knee | 38.2 | 47.0 | 85.2 | 54.2 | **36 %** |
| 3 | r_knee_r_shin | 50.0 | 14.7 | 64.7 | 55.2 | 15 % |
| 4 | r_shin_r_ankle | 53.0 | — | — | 61.5 | — |
| 5 | r_ankle_r_foot | 29.9 | 12.1 | 42.0 | 55.1 | 24 % |
| 7 | l_hip_l_thigh | 25.5 | 22.6 | 48.1 | 55.8 | 14 % |
| 8 | l_thigh_l_knee | 35.4 | 32.4 | 67.8 | 53.4 | 21 % |
| 9 | l_knee_l_shin | 39.0 | 16.6 | 55.6 | 54.1 | 3 % |
| 10 | l_shin_l_ankle | 62.2 | 32.6 | 94.8 | 58.0 | **39 %** |
| 11 | l_ankle_l_foot | 31.0 | 7.6 | 38.6 | 56.7 | 32 % |

**`feedback_lag_s` = 7.6–47 ms, median 22 ms.** Use per joint; the sim's fitted column is replaced.

**The stronger result is the sine's:** total command→response lag is **53.4–63.6 ms and essentially
uniform across all ten joints** — far tighter than the per-joint step numbers. If only one number is
wanted, the total lag is the better-determined quantity, and `feedback_lag_s` should be set as
`total_lag − dead_time` per joint.

Two disagreements, both reported rather than averaged away: **CH2** has an intermittent pot (§8) so
its step numbers are suspect; **CH10** has the largest dead time in the set and no explanation yet.

CH4 yields no step-derived lag at all: its overshoot never exceeds the sensor noise band. That is an
honest null, not a failure — use its sine number.

---

## 2. Overshoot, and a gravity asymmetry the sim does not have

Overshoot ratio (peak beyond final ÷ travel), same joint, opposite directions, hung up:

| ch | joint | up % | down % | ratio |
|---|---|---|---|---|
| 1 | r_hip_r_thigh | 15.1 | 3.6 | 4.25 |
| 2 | r_thigh_r_knee | 34.8 | 10.1 | 3.45 |
| 5 | r_ankle_r_foot | 2.6 | 0.9 | 2.98 |
| 8 | l_thigh_l_knee | 9.9 | 1.8 | 5.37 |
| 9 | l_knee_l_shin | 1.0 | 3.8 | 0.27 |
| 11 | l_ankle_l_foot | 1.0 | 3.0 | 0.35 |

Up-vs-down differs by up to **5.4×**, in both directions depending on the joint. The sim's actuator
model is direction-symmetric. **Do not average these two columns.** Note also that this is the
*hung-up* gravity vector; on the ground it is different again, so this asymmetry is measured but not
yet the one that matters for walking.

---

## 3. `servo_error_deadband_rad` — a datasheet-class assumption, now measured

Sim assumes **0.017 rad (1.0°)** with nothing behind it. It is load-bearing: without a deadband the
sim's servo loop limit-cycles at rest by up to 14°.

| ch | joint | raw threshold (°) | − backlash/2 (°) | rad | vs 0.017 |
|---|---|---|---|---|---|
| 1 | r_hip_r_thigh | 2.968 | 1.061 | 0.0185 | 1.09× |
| 2 | r_thigh_r_knee | 1.759 | 0.703 | 0.0123 | 0.72× |
| 3 | r_knee_r_shin | 1.723 | 0.569 | 0.0099 | 0.58× |
| 5 | r_ankle_r_foot | 0.288 | −0.675 | — | ladder too coarse |
| 7 | l_hip_l_thigh | 1.595 | 0.850 | 0.0148 | 0.87× |
| 8 | l_thigh_l_knee | 1.480 | 0.690 | 0.0120 | 0.71× |
| 9 | l_knee_l_shin | 1.442 | 0.528 | 0.0092 | 0.54× |
| 11 | l_ankle_l_foot | 0.813 | 0.261 | 0.0045 | 0.27× |
| 4, 10 | — | every rung moved | | | deadband < 0.5° |

**Measured deadband ≈ 0.012 rad median (0.0045–0.0185).** The sim's 0.017 is an over-estimate by
roughly 1.4×, but it is the right order — the assumption survives, tightened.

Two things this measurement is not:

* **It is an upper bound before correction.** The pot sits on the *load* side of the gear lash, so
  the position error it reports is biased high by ~half the play — in the before-read and the
  after-read alike, so it does not cancel. The corrected column subtracts P3's half-loop.
* **The ladder the prompt asked for is partly impossible.** The PCA9685 pulse register is integer
  counts; at 50 Hz one count is 4.88 µs = **0.488°** through this rig's 600–2400 µs / 180° mapping.
  A 0.2° or 0.4° command is *the same pulse* as no command. The ladder therefore starts at one LSB
  (0.5, 1.0, 1.5, 2.0, 3.0°), and `t9_set_deci` was added to the firmware to reach 0.5° at all.
  At the robot's own 100 Hz the LSB is 0.244° (0.00426 rad) — exactly the `quantization_rad` Track 2
  plans to adopt. Measuring finer than 0.488° needs the rig at 100 Hz PWM: a one-line change and a
  deliberate reflash.

---

## 4. `backlash_rad` — re-measured, and a method correction

| ch | joint | loop (rad) | loop (°) | 2026-07-26 |
|---|---|---|---|---|
| 1 | r_hip_r_thigh | 0.0666 | 3.81 | 0.0547 |
| 2 | r_thigh_r_knee | 0.0369 | 2.11 | 0.0468 |
| 3 | r_knee_r_shin | 0.0403 | 2.31 | 0.0388 |
| 4 | r_shin_r_ankle | 0.0323 | 1.85 | 0.0686 |
| 5 | r_ankle_r_foot | 0.0336 | 1.93 | 0.0307 |
| 7 | l_hip_l_thigh | 0.0260 | 1.49 | 0.0321 |
| 8 | l_thigh_l_knee | 0.0276 | 1.58 | 0.0489 |
| 9 | l_knee_l_shin | 0.0319 | 1.83 | 0.0345 |
| 10 | l_shin_l_ankle | 0.0434 | 2.49 | 0.0372 |
| 11 | l_ankle_l_foot | 0.0193 | 1.11 | 0.0260 |

**Range 0.019–0.067 rad**, consistent with 2026-07-26 (0.026–0.069). Sim's `deadband_rad` = 0.038 sits
inside the measured range.

**The correction, and it invalidated the first pass:** the settle between rungs must exceed the
*ring-down*, and the ring-down was not known until P1 measured it (median **1453 ms**). The first P3
run waited 1.0 s, so its "settled" reads were taken while the joint was still moving; it reported
0.195 rad on one joint (against 0.0345 in the old file) and 0.0003 on another. Re-run at 2.5 s
settle, both outliers vanished. The report now refuses to merge passes and states which settle it
used. **Any future backlash measurement must wait longer than the ring-down.**

---

## 5. `BENCH_SPREAD` — is per-joint randomisation the right model?

The sim's claim is that joint-to-joint differences are *fixed and repeatable*, justifying ±40 %
randomisation around each joint's own centre. Comparing **like with like** — repeats of the same
amplitude and direction, never pooled across amplitudes:

| quantity | within-joint | between-joint | verdict |
|---|---|---|---|
| loaded speed | 10.9 % | 19.7 % | not separable (1.8×) |
| feedback lag | 38.5 % | 42.1 % | not separable (1.1×) |
| **overshoot** | 25.4 % | **72.6 %** | **SEPARABLE (2.9×)** |

**Overshoot has real per-joint identity; loaded speed marginally; feedback lag essentially none.**
This is corroborated independently by the sine sweep, where total lag is nearly uniform across joints
(53–64 ms).

So: keep per-joint centres for overshoot-related behaviour; for lag, one shared distribution is the
honest model. Within-joint repeat scatter of **11–38 %** is the measured basis for the spread — the
sim's ±40 % is about right for lag and generous for speed.

*(Pooling amplitudes reverses this conclusion and makes everything look like noise. It is not — the
gravity asymmetry in §2 is real physics. The first version of this analysis got it wrong that way.)*

---

## 6. Noise floor, creep and buzz — 30 s stationary hold

| ch | buzz σ (counts) | buzz (rad) | creep (counts) | creep (rad) |
|---|---|---|---|---|
| 1 | 19.1 | 0.0052 | 2.9 | 0.0008 |
| 2 | 19.5 | 0.0060 | 2.4 | 0.0007 |
| 3 | 19.0 | 0.0052 | 4.3 | 0.0012 |
| 4 | 25.8 | 0.0066 | 7.1 | 0.0018 |
| 5 | 19.0 | 0.0051 | 2.8 | 0.0008 |
| 7 | 19.2 | 0.0056 | 3.8 | 0.0011 |
| 8 | 19.7 | 0.0051 | 2.5 | 0.0007 |
| 9 | 19.1 | 0.0053 | 3.1 | 0.0009 |
| 10 | 19.3 | 0.0052 | 4.0 | 0.0011 |
| 11 | 18.5 | 0.0049 | 3.0 | 0.0008 |

**Clean negative result.** Within-window σ is 18.5–25.8 counts = **0.0049–0.0066 rad**, which is
exactly the documented pot noise floor (18–26 counts). The joints are **not** buzzing — that is the
sensor. Creep over 30 s is 0.0007–0.0018 rad, i.e. nothing.

**The sim's servo model predicts a small residual oscillation on some joints while holding. It is not
there.** Whatever rest behaviour the model produces should be checked against this.

---

## 7. `armature` / `joint_friction_range` — free decay

Method correction, forced by the hardware: **"servo power OFF" is impossible.** The potentiometer
*is* the servo's internal pot, fed from the servo 5 V rail; with the rail down all ten channels read
0–11 counts (measured directly). Instead the PCA9685 **OE is dropped** — PWM removed, rail up, servo
limp, pot still reading. No hand needed either: the joint is commanded to a displaced angle, allowed
to hold, then released by dropping OE, so the release instant is known to the millisecond.

| ch | start ° | moved ° | t90 s | peak °/s |
|---|---|---|---|---|
| 1 | 84.3 | 0.48 | 0.06 | 73.4 |
| 2 | 118.5 | 7.92 | 0.31 | 315.5 |
| 3 | 150.1 | 0.40 | 0.04 | 39.2 |
| 4 | 159.6 | 0.12 | 0.02 | 52.3 |
| 5 | 132.5 | 0.27 | 0.05 | 26.2 |
| 7 | 99.5 | 12.83 | 0.43 | 137.8 |
| 8 | 122.5 | 3.53 | 0.23 | 147.7 |
| 9 | 92.3 | 2.49 | 0.33 | 100.4 |
| 10 | 138.4 | 0.05 | 0.02 | 47.1 |
| 11 | 120.7 | 0.04 | 0.00 | 26.0 |

**Six of ten joints did not fall at all** (CH1, 3, 4, 5, 10, 11 — under 0.5°). That is a result, not a
failed capture: **static friction exceeds the gravity torque at that pose**, which bounds
`joint_friction_range` from below and suggests the sim's (0.003, 0.02) may be too low.

A single gravity-driven fall cannot separate inertia from friction without a known torque, so these
traces **constrain** the pair and do not determine `armature` = 2.0e-5 on their own. Said plainly
rather than quoting a fitted number.

---

## 8. Findings that were not asked for

**A. Mechanical travel — measured, and it matters for the URDF.**

| ch | joint | cmd 15° | 30° | 60° | 90° | max ° | max rad | half-range |
|---|---|---|---|---|---|---|---|---|
| 1 | r_hip_r_thigh | 12.5 | 25.4 | 48.3 | **53.2** | 53.2 | 0.928 | **±0.46** |
| 7 | l_hip_l_thigh | 11.1 | 22.9 | 34.6 | **48.2** | 48.2 | 0.841 | **±0.42** |
| 2 | r_thigh_r_knee | 11.0 | — | — | 84.1 | 84.1 | 1.469 | ±0.73 |
| 3 | r_knee_r_shin | 10.4 | 24.4 | 52.5 | 72.5 | 72.5 | 1.266 | ±0.63 |
| 4 | r_shin_r_ankle | 10.8 | 25.7 | 51.9 | 76.3 | 76.3 | 1.332 | ±0.67 |
| 5 | r_ankle_r_foot | 12.3 | 27.6 | 57.6 | 83.6 | 83.6 | 1.459 | ±0.73 |
| 8 | l_thigh_l_knee | 13.0 | 27.0 | 46.0 | 70.0 | 70.0 | 1.222 | ±0.61 |
| 9 | l_knee_l_shin | 11.3 | 24.2 | 55.6 | 81.8 | 81.8 | 1.428 | ±0.71 |
| 10 | l_shin_l_ankle | 8.6 | 21.0 | 45.8 | 72.6 | 72.6 | 1.267 | ±0.63 |
| 11 | l_ankle_l_foot | 12.5 | 29.5 | 58.6 | 83.5 | 83.5 | 1.458 | ±0.73 |

The two **hip rolls stop growing well before the others** — commanded 90°, they reach 48–53°.
Half-range **±0.42 / ±0.46 rad**, against the **±0.55 rad** Track 2 just adopted in
`real_urdf/plen_real.urdf`. TRACK2_PLAN was right that the old ±0.15 was a fake wall, but the
replacement looks **~20 % too generous** on exactly the joints a lateral catch-step is made of.
Worth re-measuring by hand before Stage D trains against it.

Caveat: this is travel under the servo's own torque with the body hung, so it is a *usable* range,
not necessarily the hard mechanical stop.

**B. Every joint undershoots its commanded step**, at every amplitude, by a consistent 0.73–0.88.
Steady-state error (deadband + gravity droop), not a stop. The sim should reproduce this; the
`pos/cmd` figure Stage B fits against is a *swing amplitude* during gait, a different quantity —
do not conflate them.

**C. CH2 (`r_thigh_r_knee`, mux 6) has an intermittent potentiometer connection.** For 1 min 43 s
its readings collapsed to 50–190 counts while still tracking the commanded motion (attenuated ~50×),
then recovered on its own. Not the 5 V rail — a dead rail takes all ten down to a flat 0–11 counts,
and no other channel was affected. That signature is a **large series resistance: a bad contact** in
the wiper lead or its mux input. 29 traces were discarded. **That joint's feedback is in the policy's
closed loop** — worth resoldering at the next teardown. The report detects and names this
automatically now.

---

## 9. What could NOT be measured

**Torque, and not for want of trying.** `saturation_effort` = 0.19 Nm, `effort_limit` = 0.18 Nm and
`torque_derate_range` = (0.8, 1.0) **remain guesses.** This robot has no torque sensor and no current
sense; the `rail` telemetry field is harness crosstalk (mux C12 was never wired). Nothing in captures
1–8 touches torque. The sim keeps fitting against kinematic targets — the current, documented method,
and a legitimate outcome. Cheapest way to change that: a lever arm and a kitchen scale on one
**detached** servo gives stall torque and the torque-speed line for a few dollars.

**5 V rail under load** — operator decision 2026-07-28, out of scope this round. Consequence:
`torque_derate_range` stays a guess and `TRACK2_PLAN.md` Stage E still lists a rail measurement under
load as a blocking prerequisite before first ground contact. Deferred, not cancelled.

**P7 downlink gap distribution** — belongs to the T10 walk app, which owns the 100 Hz downlink. T9 has
no downlink to soak. `transport_delay_range_ms` = 26–42 and the drop-out process are unchanged.

**P5 cross-time repeatability** — deliberately not run today. It measures repeatability *across* a
battery swap or another day; running it back-to-back with P1 would measure nothing new. Re-run
`P1` with `channels=1,3,7&repeats=5&tag=P5` on a different day.

---

## 10. Comparison with the 2026-07-26 calibration

| ch | dead time now / then | loaded speed now / then |
|---|---|---|
| 1 | 40.1 / 91.0 | 4.57 / 4.45 |
| 2 | 38.2 / 66.6 | 2.11 / 7.04 ⚠ |
| 3 | 50.0 / 73.7 | 7.66 / 6.05 |
| 4 | 53.0 / 63.8 | 5.02 / 5.65 |
| 5 | 29.9 / 63.4 | 7.14 / 9.13 |
| 7 | 25.5 / 84.7 | 3.90 / 4.69 |
| 8 | 35.4 / 56.7 | 4.94 / 5.17 |
| 9 | 39.0 / 41.7 | 8.33 / 5.99 |
| 10 | 62.2 / 96.3 | 6.51 / 6.88 |
| 11 | 31.0 / 40.5 | 6.61 / 7.59 |

**Dead time is systematically lower now.** Same robot, same rig, same hung-up condition — the
difference is the estimator, not the machine. This report uses smoothed position, a noise threshold
built from the *pre-step* park (where the servo is genuinely quiet, not the post-arrival tail where it
hunts), and requires three consecutive samples past it; the old one triggered on a single raw-ADC
sample past 4σ. **Treat this as an estimator change and do not read a mechanical drift into it.**

Loaded speeds agree within ~30 % except **CH2**, whose 2.11 vs 7.04 is contaminated by the pot fault
in §8 — discount it.

`plen_pot_calibration.json` was **not** re-exported: no summary statistic in it was re-derived by this
run in a way that should overwrite the file, and the traces carry their own fit constants. The
frozen per-joint table in `plen_track2/bench_sysid.py` is what this report is meant to update.

---

## 11. Data quality caveats, all of them

* **Sample rate 180 Hz** (not the ~1 kHz the prompt hoped for). `capService()` takes at most one
  sample per MCU loop; the firmware default gives ~300 Hz and the capture programs cap it at 200 Hz
  deliberately to keep the bridge alive. 180 Hz still puts ~20 samples across a 90–140 ms rise and is
  an order of magnitude above the ring frequency.
* **Ring-down is truncated on many traces.** Median ring 1.2–1.5 s against a ~1.9 s window (the MCU
  caps a capture at 2.5 s and the 600-sample buffer runs out near 2.0 s). Reported ring times are
  **lower bounds** and the report says how many traces are affected.
* **31 of 376 step traces are range-limited** (joint on its stop) and excluded from lag/overshoot.
* **29 traces discarded** for the CH2 pot fault.
* **Everything here is measured hung up.** Ground friction, foot contact and rail sag under load
  remain unmeasured. Stage B's gate is necessary, not sufficient.

---

## 12. Addendum, 2026-07-30 — CH1 / CH5 / CH7 re-swept at ±0.40 rad

**Why.** `TRACK2_PLAN.md` lists this as the only way to clear its last three BLOCKED gate criteria.
The 2026-07-29 P2 sweep drove one amplitude, ±30° = ±0.524 rad, on every channel; T11
(`plen_rom_limits.json`) then measured that three joints reach less than that about their own origin
(CH1 ±0.436, CH5 ±0.489, CH7 ±0.436 symmetric). The plan's reading was that their published gains
were therefore *clipped commands, not tracking ratios*, and that clipping alone predicted
0.83 / 0.93 / 0.83.

**Method.** Same rig, same app, same eight frequencies (0.3–4 Hz), 3 cycles, one joint at a time,
body hung up, amplitude ±22.9° = ±0.400 rad — inside all three joints' measured travel (margins
0.036 / 0.089 / 0.036 rad). Driver: `deploy/unoq_bringup/t9_resweep_amp040.py`. No reflash, no servo
power cycle. Traces appended to `plen_servo_traces.jsonl` (now 1678 lines, P2 = 160; the 24 new P2 captures
carry `cmd.amp_deg = 22.9`).

### Result at 0.8 Hz — the frequency the gate reads

| ch | joint | gain ±0.524 (clipped) | gain ±0.400 (clean) | Δ | clip-alone prediction |
|---|---|---|---|---|---|
| 1 | `r_hip_r_thigh` | 0.831 | **0.879** | +0.048 | 0.83 |
| 5 | `r_ankle_r_foot` | 0.978 | **0.981** | +0.003 | 0.93 |
| 7 | `l_hip_l_thigh` | 0.865 | **0.872** | +0.007 | 0.83 |

**The clip hypothesis is refuted on CH5 and CH7 and only weakly supported on CH1.** Removing the
clip moves CH5 by 0.003 and CH7 by 0.007 — inside the repeat spread of the sweep itself (CH7's two
±0.524 repeats at 0.8 Hz differ by 0.016). Those two joints' published gains were **real tracking
ratios all along**. CH1 gains 0.048, which matters at a 0.15 tolerance but is a quarter of what the
clip argument predicted.

**Why the prediction was wrong, stated so it is not repeated.** `reach / amp` predicts the loss of a
*peak*. The gain estimator is a least-squares projection onto the **fundamental** (`analyse_sine`),
and shaving the tips off a sinusoid barely moves its fundamental amplitude. Two further reasons the
loss is smaller still: the travel is **asymmetric** about the origin on all three joints (CH1
−0.52..+0.44, CH7 −0.44..+0.70, CH5 −1.87..+0.49), so only the nearer end can clip — one half-cycle,
not both — and a servo commanded past its stop stops driving rather than distorting the whole cycle.

**Consequence for the three joints' real behaviour:** the two hip rolls genuinely track only
**0.87–0.88** where the knees, shins and ankles track 0.93–0.99. That is a servo/load property, not
a measurement artifact, and it is the same two joints the Stage D lateral catch-step depends on.

### Full unclipped tables, for `bench_sysid.SINE_GAIN` / `SINE_LAG_MS`

Gain, ±0.400 rad:

| joint | 0.3 | 0.5 | 0.8 | 1.2 | 1.8 | 2.5 | 3.2 | 4.0 |
|---|---|---|---|---|---|---|---|---|
| `r_hip_r_thigh` | 0.824 | 0.896 | 0.879 | 0.873 | 0.847 | 0.871 | 0.795 | 0.855 |
| `r_ankle_r_foot` | 0.972 | 0.978 | 0.981 | 0.964 | 0.957 | 0.944 | 0.877 | 0.849 |
| `l_hip_l_thigh` | 0.841 | 0.867 | 0.872 | 0.901 | 0.883 | 0.860 | 0.955 | 0.865 |

Total lag [ms], ±0.400 rad:

| joint | 0.3 | 0.5 | 0.8 | 1.2 | 1.8 | 2.5 | 3.2 | 4.0 |
|---|---|---|---|---|---|---|---|---|
| `r_hip_r_thigh` | 104.9 | 91.6 | 80.0 | 73.8 | 64.4 | 62.6 | 63.5 | 63.4 |
| `r_ankle_r_foot` | 70.0 | 62.0 | 60.6 | 57.6 | 55.0 | 53.9 | 53.0 | 55.3 |
| `l_hip_l_thigh` | 68.6 | 65.5 | 63.4 | 61.5 | 54.9 | 54.1 | 55.8 | 61.1 |

One capture per frequency (against two on 2026-07-29), so a single row carries the estimator's own
noise: `l_hip_l_thigh` at 3.2 Hz reads 0.955 where its two clipped repeats read 0.884 and 0.732.
Read the 0.8–1.8 Hz rows, which are the unsaturated ones.

**A smaller amplitude raises the slew-saturation knee, which is a side benefit.** Saturation starts
where `2·π·f·A` exceeds the joint's loaded speed: at ±0.524 rad that is 1.35 Hz for `r_hip_r_thigh`
(4.45 rad/s) and 1.42 Hz for `l_hip_l_thigh` (4.69), so their 1.8 Hz rows were already speed-capped.
At ±0.400 rad the knee moves to 1.77 / 1.86 Hz, so the 1.2 Hz row is clean on both and 1.8 Hz sits
right at the edge.

### Independent support for the friction hypothesis

`TRACK2_PLAN.md`'s decision table argues (option B) that the sim's 15–20 ms phase shortfall is
**friction**, on the grounds that stiction costs proportionally more on a slow, small excursion than
on a fast, large one. This re-sweep is a direct test of exactly that shape, on the robot, with
amplitude as the only variable — and the lag goes the way friction predicts:

| ch | lag @0.8 Hz, ±0.524 | lag @0.8 Hz, ±0.400 | Δ |
|---|---|---|---|
| 1 | 76.4 ms | 80.0 ms | **+3.6** |
| 5 | 58.6 ms | 60.6 ms | **+2.0** |
| 7 | 61.1 ms | 63.4 ms | **+2.3** |

Same joint, same frequency, same rig, 22 % less amplitude, and every one lags **more**. A pure
dead-time-plus-lag servo would be amplitude-independent here (nothing is slew-saturated at 0.8 Hz on
either amplitude). Small effect, three for three, and it is a measurement rather than an inference —
worth having before `--joint_friction` is bisected.

### What this does NOT settle

Torque is still unmeasured: `saturation_effort`, `effort_limit` and `torque_derate_range` remain
guesses, and no sine sweep can touch them. Nor does it settle whether the two hip rolls' 0.87–0.88
is load or friction or servo variation — it establishes only that it is real.
