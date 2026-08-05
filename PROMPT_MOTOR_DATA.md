# Prompt for the motor-data agent — paste the block below

Task: run the PLEN robot on the bench and bring back the servo data Track 2's actuator model is
currently guessing. Hardware work, operator present, no GPU, no training.

---

You are collecting **servo system-ID data on a real robot** for the PLEN Sim2Real project. The robot
is a 356 g 3D-printed humanoid on MG90S hobby servos, driven by an Arduino UNO Q. You are not
training anything and not touching any policy — you are producing one data file.

## Why (read this, it decides what "good data" means)

The simulator's actuator model was rebuilt on 2026-07-28 from the bench sweep of 2026-07-26. That
sweep is stored in `plen_pot_calibration.json` as **summary statistics only** — dead time, loaded
speed, backlash, t10, t90 per joint. The underlying samples (207 per capture) were computed and
thrown away.

Two consequences, and they are the whole reason you are being asked to do this:

1. **One model parameter had to be fitted instead of measured.** The sim now reproduces the robot's
   *overshoot* (`pos/cmd` 1.19 on the robot against 0.77 before the rebuild) with a servo loop whose
   position feedback is deliberately stale by `feedback_lag_s`. That number was fitted per joint by
   sweeping it until the sim's swing amplitude matched the robot's. **Raw traces would measure it
   directly instead**, and would also settle the arrival ringing, which nothing in the summary
   statistics describes.
2. **Every torque-related number in the sim is an unbacked guess**: stall torque, continuous torque
   cap, battery-sag derate, armature, joint friction. Output torque, working current and rail sag
   have never been instrumented on this robot.

Do **not** try to build the textbook actuator network (state history → measured torque) unless you
also solve the torque-measurement problem below. It has no label without a torque sensor.

## The tool already exists — extend it, do not rewrite it

`deploy/unoq_bringup/t9_pot_app/` in the **`track1` worktree**
(`/home/dynamix/ws/PLEN_ISAAC/.claude/worktrees/track1/deploy/unoq_bringup/t9_pot_app/`) is the app
that produced the existing calibration file. It runs on the board itself:

```
arduino-app-cli app start ~/ArduinoApps/plen_t9_pot
# then open http://<board-ip>:7090
```

It already does everything except keep the data:

* `python/main.py::_fetch_capture(ch, mux, hi_deg, dur_ms)` **already returns the raw
  `(t_ms, adc)` trace**, pulled back from the MCU 60 pairs at a time.
* `_analyse_step(trace)` reduces it to backlash / loaded speed / latency, and only the reduction is
  written to `~/plen_pot_calibration.json`.
* `_sysid_channel(ch, lo_deg, hi_deg, dur_ms, fast_slew)` is the per-channel sequence, and it
  restores the slew rate and parks the joint afterwards.

**Change 1 (small, and the single most valuable thing you can do): persist the raw traces.** Write
every capture's `(t_ms, adc)` array, plus the commanded profile that produced it, to a companion file
(`plen_servo_traces.npz` or JSON-lines — anything that keeps full resolution). Keep the existing
calibration JSON's schema untouched so nothing downstream breaks.

## What to capture

Body **hung up, off the ground** for all of it, all ten instrumented leg channels unless noted.

Every row below exists because a specific number in the simulator is currently a **guess or a
derivation, not a measurement**. The sim parameter is named so you can tell when a capture is good
enough: it is good enough when it pins that number.

| # | capture | replaces which sim guess |
|---|---|---|
| 1 | **Step response, 4 amplitudes** (15 deg, 30, 60, 90), **both directions**, >= 5 repeats each. Ramp the command at the same `fast_slew` the old sweep used (600 deg/s) and record it | `feedback_lag_s` -- **the one fitted parameter in the whole servo model**. It was fitted per joint against swing amplitude; your overshoot + ring-down traces measure it instead. Also re-confirms dead time / t10 / t90, which the existing file already has |
| 2 | **Sine sweep** 0.3 -> 4 Hz at ~30 deg amplitude, >= 3 cycles per frequency | the same parameter, measured a second independent way: gain and phase vs frequency give the lag directly, with no fitting at all. If (1) and (2) disagree, say so -- that is a finding |
| 3 | **Reversal staircase** (small steps, direction reversed mid-way) | `backlash_rad` per joint -- already measured, repeated so the new file is comparable and so (5) has something to compute variance over |
| 4 | **Minimum-motion staircase**: from rest, command steps of 0.2, 0.4, 0.8, 1.5, 3 deg and find the smallest that produces motion above the potentiometer noise floor | `servo_error_deadband_rad` = 0.017 rad (1 deg), a **datasheet-class assumption with no measurement behind it**. It is load-bearing: without a deadband the sim's servo loop limit-cycles at rest by up to 14 deg, and its width is what trades rest-quiet against overshoot |
| 5 | **Repeatability**: repeat capture (1) five times on at least three joints, and once more after a battery swap or on another day | `BENCH_SPREAD` = +-40 % (+-70 % for the six uninstrumented joints), a **guess at how much to randomise around each joint's centre**. What matters is within-joint variance vs between-joint variance: the sim's claim is that joint-to-joint differences are fixed and repeatable, and this is the capture that confirms or refutes it |
| 6 | **30 s stationary**, servos powered and holding | `noise_imu_accel` = 0.2 m/s^2, currently **derived from the robot's observed 3.14 m/s^2 span, not measured**. Also: do the joints creep or buzz while holding, and by how much? The sim's servo model predicts a small residual oscillation on some joints and nobody has checked |
| 7 | **Downlink gap soak**, 3 minutes at 100 Hz, logging the full `max_cmd_gap_ms` distribution (not just the maximum) | `transport_delay_range_ms` = 26-42 ms and the drop-out process (`dropout_burst_prob` 5e-4 per step, bursts of 3-7 frames), which were **arithmetic from "a few times a minute" and "74-111 ms"**, not a measured distribution. This is the same soak the UART-tail task needs, so it is one run serving two purposes |
| 8 | **Free decay, servo power OFF**: displace each leg joint by hand and let it fall, recording the pot | `armature` = 2.0e-5 kg m^2 and `joint_friction_range` = (0.003, 0.02), both **pure engineering guesses**. A decay trace gives the effective inertia and the friction that stops it. Cheap, and it needs no servo power at all |

Sample as fast as the capture path allows -- the existing one manages ~1 kHz internally; 100 Hz is
the floor and is enough for everything except (1)'s ring-down, which wants the full rate.

Record for every capture: joint name, channel, the **commanded profile including its slew rate**,
direction, amplitude, timestamp, battery state.

**NOT in scope this round (operator decision, 2026-07-28): the 5 V rail under load.** Consequence,
stated so nobody forgets: `torque_derate_range = (0.8, 1.0)` stays a guess, and `TRACK2_PLAN.md`
Stage E still lists a rail measurement under load as a blocking prerequisite before the robot's first
ground contact. Deferred, not cancelled.

### If you can measure torque, say so loudly

Still unbacked in the sim, and none of the captures above touch them: `saturation_effort` = 0.19 Nm,
`effort_limit` = 0.18 Nm, `torque_derate_range` = (0.8, 1.0). Output torque, stall torque and working
current have never been instrumented on this robot.

The textbook actuator net needs `(state history) -> measured torque`. Options, in order of how likely
they are to work here: a lever arm plus a kitchen scale on one **detached** servo (stall torque and
the torque-speed line, for a few dollars); a bench dynamometer; an inline current shunt on the servo
supply plus a torque constant (an estimate, not truth); or nothing. **If none is available, report
that plainly** -- the sim will keep fitting against kinematic targets, which is the current,
documented method, and a legitimate outcome. Do not quietly leave a guess looking measured.

## Safety chain — each item on this list has already cost this project a session

* **Servo power OFF while reflashing.** After a reflash, verify the firmware actually took: check
  `raw_len == 68` from `/api/state`, and compare the decoder patch by **md5** — do not count
  `LV_INVALID` occurrences (that has been miscounted before).
* **After a cold boot, start the app exactly ONCE.** If the router misses the MCU's one-time method
  registration in `setup()`, every CALL returns `method not available (2)` while the frames still
  look perfectly normal. The only fix is `app stop` / `app start` so the MCU re-runs `setup()`.
  `docker restart` does not help, and repeated reflashing makes it progressively worse (42 s → 10 s →
  no answer at all; the last incident needed a cold boot to recover).
* **Servo power on → the ten potentiometers must read 3500–10500 counts.** If all ten read 0–6
  counts the **5 V rail is dead** — it is not a potentiometer fault. Stop and fix the rail.
* **Hand-wiggle every joint and watch the counts move.** A static reading proves nothing.
* Outputs start disabled; the 200 ms poll is the MCU heartbeat (close the tab and the servos limp
  within 1 s); STOP drops OE immediately; the MCU slews and never jumps.
* The sweep raises the slew rate — **put it back afterwards**. Leaving `slewDegPerS` at 600 makes the
  next jog a lunge.
* Operator present, hand on the power, STOP visible. The body stays hung up for every capture here.

## Deliverables

1. `plen_servo_traces.npz` (or equivalent) with every raw trace and its commanded profile.
2. The updated `plen_pot_calibration.json` if any summary number changed.
3. A short report written as **one row per sim parameter in the table above**: the measured value,
   how it was measured, and whether it agrees with what the sim assumes today. Include per joint the
   **overshoot ratio and ring-down time** (1), the **gain and phase curves** (2), the **measured
   deadband** (4), the **within-joint vs between-joint variance** (5), the **IMU noise floor** (6),
   the **gap distribution** (7), the **decay-derived inertia and friction** (8), and an explicit
   statement of whether torque could be measured.
4. The patch to `t9_pot_app` that persists traces, kept minimal and separate from the analysis code.

## Where it lands afterwards

`source/PLEN_ISSAC/PLEN_ISSAC/tasks/direct/plen_track2/bench_sysid.py` in the **`track2` worktree**
holds the frozen per-joint table; `scripts/track2_bench_table.py` re-derives it from the JSON and
names any field that drifted. The fitted `feedback_lag_s` column is the one your data replaces.
`scripts/track2_actuator_gate.py` is the acceptance gate that will read the result.

**Do not commit and do not push. Do not edit anything under `tasks/direct/plen_issac/`.** The Track 1
champion is on the physical robot and must not be disturbed.

---

## ADDED 2026-08-05 — capture P9: steady-state shortfall, hung vs weight-bearing

**Why this one is worth the bench time.** The per-amplitude gate says the sim finishes a 15 deg
step at 100 % of the command while the robot reaches 73-83 %. Across the ten joints the shortfall
is a roughly CONSTANT ANGLE, 2.4-5.8 deg, at every amplitude — which is deadband plus lash, not
friction (friction was swept 0.005-0.035 N.m and rejected: it buys small-amplitude speed but costs
`t90` twice as fast). The sim's own deadband and lash values ADD UP to that angle, so the numbers
may already be right and the sim may simply be cancelling them: its servo loop reads load-side
feedback and drives until the real position is inside the deadband, so it finishes with a shortfall
of zero.

**The question this capture answers:** is the robot's shortfall a property of the SERVO, or of the
HUNG TEST RIG? If the limb sags back within the deadband after the servo stops driving, the effect
is specific to hanging and would invert or vanish under load — and modelling it into a walking
robot would be wrong.

**Protocol.** Same step programme as P1 (15/30/60/90 deg, both directions, 10 repeats), but the
quantity of interest is the FINAL STEADY-STATE position, so:

* hold each target for **at least 2 s** after arrival before recording (P1's window is too short —
  its own `t90` traces show ring-down still running past 200 ms and one joint still moving at 1.5 s)
* record commanded angle, final measured angle, and their difference, per trace
* run the whole programme **TWICE**: once **hung** exactly as P1 was, once **weight-bearing** with
  the foot on the ground and the leg carrying the robot's mass

**What each outcome means:**

| result | conclusion |
|---|---|
| shortfall the same in both postures | it is the servo. Raise the effective deadband in the model and the residual closes |
| shortfall smaller / reversed weight-bearing | it is gravity droop on the rig. **Do not model it**; part of the current gate residual is an artefact of hanging and the criterion should exclude it |
| shortfall grows with amplitude in both | neither — look at torque, which is still unmeasured |

Ten channels, four amplitudes, two directions, two postures. If time is short, **`r_ankle_r_foot`
and `l_thigh_l_knee` alone would settle it** — they carry the largest speed failures (+179 % and
+133 % at 15 deg).
