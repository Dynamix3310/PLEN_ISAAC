# Track 2 handoff — state as of 2026-07-30

> **START HERE: §"2026-08-06 — STAGE B CLOSED" and the (cont. 3) P9 section, at the
> bottom, then the 2026-07-30 section above it.** Everything above those is the
> 2026-07-28 text, kept for the trail, and three of its claims have since been overturned by
> measurement (the `pos/cmd` 1.19 target, "`servo_gain` is not the knob", and the per-joint dead
> times). Each is flagged in place.

Live handoff for the next agent. Supersedes `docs/track2/archive/TRACK2_HANDOFF.md` (pre-2026-07-28,
describes the superseded reference-gait design). Read `TRACK2_PLAN.md` first — it is the runbook;
this file is only "where the work actually stands".

`TRACK2_SIM2REAL.md` sits at the repo root, not in `docs/track2/archive/`: the operator pulled it
back out on 2026-07-28 for easy reading. That is deliberate. Leave it there.

---

## Status

| stage | state |
|---|---|
| **A** — docs, purge, four fixes | ✅ **DONE**. `SMOKE PASSED` (`--build` and `--hifi`) |
| **B** — actuator fidelity | ✅ **CLOSED 2026-08-06** — **11 failed** on the per-amplitude criterion (25 cells; **not comparable to the pooled 8 of 2026-07-30**). Speed 4 of 24 out, median dev 13.6 %; t90 6 of 25 out, median dev 10.3 %. Solo gain **10 of 10**, solo lag 9 of 10, rest 16 of 16. **Zero fitted numbers left**; residual sits at the bench's own repeat-scatter floor — see the 2026-08-06 closing section |
| C–F | not started |

Nothing is committed and nothing is pushed. `git -C ../track1 status` is clean — Track 1 untouched.

Dimensions are **action 16 / obs 72 / state 132**. Every pre-2026-07-28 checkpoint is void
(dimensions, semantics and the robot model all changed).

---

## What Stage A did

Deleted, not disabled: the Walk_Forward reference table, `_sample_ref`, the residual action space,
the gait clock and its 2 obs slots, RSI, the imitation reward, the reference-deviation termination,
`rew_joint_positions`, `rew_hip_yaw`, `rew_arm_posture`, `_standing_mask` + stand deadbands, and the
whole `push_step` / recovery-forgiveness machinery. The action is now the joint target itself:
`target = default + action_scale * action`.

Forced consequences the plan did not list: `contact_state`, `swing_contact` and `feet_clearance` are
clock-defined and died with it; `stance_feet_slip` survived re-gated on **actual** contact; the two
privileged slots that held the clock's target-contact flags now carry **per-foot air time**, which is
the only reason the state width is still the documented 132.

Four fixes: the push-curriculum divisor (`/max_episode_length` → `/push_curriculum_steps_per_iter`,
83× — this alone invalidated all four D15 runs), `PLEN_CFG_HIFI` (was silently loading the main
line's OLD walled USD at the old spawn height), the recovery window's unit (25 steps is 0.25 s at
100 Hz, not the 0.5 s the comment claimed), and both elbows → `type="fixed"` with the USD
re-converted. `entropy_coef` 0.0007 → 0.00075 (= 0.001 × 12/16).

`ema_alpha` reconciled: **0.6 wins**, the proposal's 0.8 is not adopted — the shipped robot runs
α=0.6 × 10 substeps and every bench number Stage B fits was measured through that chain. Full
reasoning in `TRACK2_PLAN.md` §A3 and `TRACK2_LOG.md`.

---

## What Stage B has done

### The method changed, and why

The textbook actuator net (proposal §四.1b, Hwangbo et al.) is supervised on **measured torque**.
**This robot cannot produce that label** — no torque sensor, no current sense, nowhere to put one.
Fresh bench traces would give better *kinematic* references but still could not supervise a
torque-output MLP. So the fit runs through the **closed loop against kinematic targets** either way.
What was built instead is a physically-structured servo model with one fitted parameter per joint.

### The model (all in `plen_track2_env.py::_apply_action`, hi-fi path only)

```
policy target -> quantize (0.0043) -> drop-out gate -> ZOH (1 step)
              -> transport delay ring buffer (26-42 ms/episode)
              -> EMA (alpha 0.6, 1 kHz)                      <- host-side filter, matches the robot
              -> SERVO LOOP:  e = cmd(t - T_dead) - q(t - T_fb)
                              e = deadzone(e, 0.017)          <- the servo's position deadband
                              ref += clamp(gain * e, +-loaded_speed) * dt
              -> backlash PLAY operator (per-joint lash)
              -> PhysX DCMotor PD
```

Overshoot is a **consequence** of `T_fb` (the loop keeps driving for the feedback lag after the joint
has arrived), not an assertion. That is the property the plan wanted from the actuator net.

### Result

> **STALE — the table below is the 2026-07-28 reading and its target is void.** The whole-body
> `pos/cmd` 1.19 ± 0.10 was **demoted to a diagnostic on 2026-07-30**: the robot's own controlled
> single-joint sweep never exceeds 0.99, so a whole-body ratio above 1 is a property of that regime
> (compliant harness, limbs back-driving each other) and not of the servo. The 1.251 below was
> reached only by fitting per-joint feedback lags 2–6× the measured values, i.e. by putting a
> whole-body coupling effect inside the actuator. **SOLO is the criterion.** See the bottom section.

| metric | before Stage B | 2026-07-28 | then-target |
|---|---|---|---|
| mean `pos/cmd`, 10 instrumented joints | 0.77 | 1.251 | ~~1.19 ± 0.10~~ **VOID** |
| `sat frac`, every joint | 1.00 on hip rolls | **0.00** | ≤ 0.50 |
| dead time per joint | flat 30 ms, no variation | tracks measured on most joints | within 20 % |
| t90 / traverse speed | — | fails on the highest-lag joints | within 20 % |

The gate is `scripts/track2_actuator_gate.py` (policy-free, hung at `--pin_air 0.30`). Run it with
no flags for the verdict; `--lag_sweep a,b,c` with `--num_envs` = the number of values runs every
candidate in parallel and prints the per-joint fit table directly.

### Four bugs found the hard way — do not re-introduce

1. **Backlash as a per-step deadband freezes every joint solid.** The loop advances its reference by
   ≤ `6 rad/s × 1 ms = 0.006 rad` per substep, a sixth of the 0.038 deadband, so every increment is
   swallowed. Backlash must be a **play operator with memory**.
2. **Feeding the loop its own post-lash output deadlocks it.** Motor-side reference and output-side
   position are two separate states.
3. **`servo_gain` is not the overshoot knob.** 60 → 520 1/s moved `pos/cmd` by < 0.1 on every joint:
   a saturated loop's overshoot is `speed × feedback lag`.
   > **HALF WRONG, corrected 2026-07-30.** True of AMPLITUDE, false of PHASE. Below saturation the
   > loop is first-order and this gain IS its bandwidth; the phase criterion is the only observable
   > that constrains it, which is how it was determined (60 → **30** global, **20** on the two hip
   > rolls). The 2026-07-28 sweep only ever looked at amplitude, so it could not have seen this.
4. **The command dead time must not be in the feedback path.** Tying them together gave every slow
   joint an overshoot floor it could not come down from (`l_shin_l_ankle` 2.10 vs a measured 1.17).

And one physical finding: without the servo's **position deadband** (~1°) the loop limit-cycles
forever at rest with amplitude ≈ `speed × lag` — 14° on `r_thigh_r_knee`. The robot does not do that.

---

## Provenance audit — where every applied number comes from

Asked for explicitly on 2026-07-28. `PLAN` = `TRACK2_PLAN.md`, `S2R` = `TRACK2_SIM2REAL.md`,
`JSON` = `plen_pot_calibration.json` (main checkout root, untracked).

### Measured, traceable to a named source

| what | value | source |
|---|---|---|
| per-joint dead time, loaded speed, backlash, t10, t90 | 10 joints | **JSON** `sysid` blocks; identical to PLAN §Stage B's table; re-checked every run by `scripts/track2_bench_table.py` |
| per-joint `pos/cmd` targets | 0.91–1.65 | **S2R §1b** per-joint table |
| mean `pos/cmd` target | 1.19 ± 0.10 | **S2R §1b**, PLAN §Stage B gate |
| robot command spans (the gate's drive amplitudes) | 0.331–1.234 | **S2R §6.1** 實機 cmd span row |
| `zoh_period_steps` = 1 | | **PLAN §Stage B** table (100 Hz firmware, 2026-07-27) |
| `quantization_rad` = 0.0043 | | **PLAN §Stage B** table |
| `deadband_rad` = 0.038 | | **PLAN §Stage B** ("bench median"); verified = median of the JSON's 10 values |
| transport 26–42 ms, spikes 74–111 ms | | **PLAN §Stage B** table + §Reference data |
| IMU accel clip ±2 g = 19.613 | | **S2R §6** (robot pinned at ±19.613), PLAN §Stage B |
| gyro clips ±250 / ±1000 °/s | | **S2R** line 486 (「IMU 量程（已定案）」) |
| 44 Hz accel low-pass | | **PLAN §Stage B** table; S2R §6 explains why the shape, not just the amplitude, matters |
| `projected_gravity` noise left at ±0.05 | | **PLAN §Stage B** ("leave alone") |
| `ema_alpha` = 0.6 | | `deploy/plen_champion/pi5_run.py` + `deploy/HARDWARE_UNOQ.md` (shared with Track 1) |
| `entropy_coef` = 0.00075 | | **PLAN §A3** arithmetic |

### Derived by me from a measured number — say so when quoting these

| what | value | derivation |
|---|---|---|
| `max_speed_rad_s` | 6.023 | median of the JSON's 10 loaded speeds. PLAN gives the range (4.45–9.13) and says 10.47 is the no-load datasheet figure, but names no scalar |
| `noise_imu_accel` | 0.2 m/s² | ~6 % of the robot's measured 3.14 m/s² torso-accel span (S2R §6). PLAN says only "the real noise floor". **The correct measurement is 30 s of stationary IMU and nobody has taken it** |
| drop-out burst prob / length | 5e-4/step, 3–7 steps | arithmetic from PLAN's "a few times a minute" and "74–111 ms" at 100 Hz |
| transport midpoint used to split dead time | 34 ms | midpoint of the measured 26–42 ms |
| `BENCH_SPREAD` | ±40 % / ±70 % | PLAN says "spread ≈ ±40 %" and "wider" for the uninstrumented six; the 70 is mine |

### Neither measured nor derived — assumptions, flagged in code

| what | value | note |
|---|---|---|
| `servo_error_deadband_rad` | 0.017 (1°) | datasheet-class figure for a hobby servo. Not measured on this robot |
| `servo_gain` | 60 1/s | shown insensitive over 60–520; not fitted |
| `feedback_lag_s` | per joint, fitted | **fitted against `pos/cmd`, not measured.** The one thing real traces would replace |
| `saturation_effort`, `effort_limit`, `torque_derate_range`, `armature`, `joint_friction_range` | | **never measured on this robot** — output torque, stall torque, working current and rail sag have no instrumentation (S2R §1 says so explicitly; the `rail` channel C12 was never wired) |

---

## URDF vs the real robot — the limits that disagree

Asked for on 2026-07-28. Two of the three categories are hard evidence, not inference.

### (a) The robot physically travelled further than the joint's entire URDF range

From **S2R §6.1**'s 實機 pos span row, against `real_urdf/plen_real.urdf`:

| joint | URDF total range | robot pos span | over by |
|---|---|---|---|
| `l_knee_l_shin` | 1.200 | **1.641** | **+0.441 rad (137 %)** |
| `l_ankle_l_foot` | 1.200 | **1.358** | +0.158 (113 %) |
| `r_knee_r_shin` | 1.200 | **1.284** | +0.084 (107 %) |

`r_thigh_r_knee` (1.552 / 1.700) and `r_ankle_r_foot` (1.057 / 1.200) are already hard against theirs.

### (b) Severely asymmetric about the default pose, so the usable symmetric swing is halved

| joint | URDF lo..hi | max symmetric swing | robot cmd span |
|---|---|---|---|
| `r_knee_r_shin` | −0.900 .. +0.300 | 0.600 | 1.001 |
| `l_knee_l_shin` | −0.300 .. +0.900 | 0.600 | 1.132 |
| `r_ankle_r_foot` | −0.800 .. +0.400 | 0.800 | 0.641 |
| `l_ankle_l_foot` | −0.400 .. +0.800 | 0.800 | 1.234 |

The Stage B gate had to clip two of its drive sinusoids because of this (0.559 and 0.757 rad against
the robot's 1.001 and 1.234).

### (c) URDF much tighter than the servo's electrical travel (±90° of pulse)

`r_hip_r_thigh` 1.10 / 2.62, `l_hip_l_thigh` 1.10 / 2.88, `r_ankle_r_foot` 1.20 / 2.84,
`l_ankle_l_foot` 1.20 / 3.05, `l_knee_l_shin` 1.20 / 2.74, `r_knee_r_shin` 1.20 / 2.53,
`r_thigh_r_knee` 1.70 / 3.05, `l_thigh_l_knee` 1.70 / 2.97 [rad].
**Whether the mechanism allows that travel is unmeasured for every joint except the hip rolls.**

### (d) Already fixed, kept as the reference case

Hip roll was one-sided 0.15 rad (8.6°) against a hand-measured ±0.6; now symmetric ±0.55 in
`real_urdf/plen_real.urdf`. That single wall pinned `lateral_step_m` at 0.009–0.015 m across four
training runs.

**Recommendation:** (a) and (b) are the same defect seen twice, and both knees and the left foot roll
are exactly the joints a lateral catch-step needs. Fix them the way the hip roll was fixed — hand-measure
both mechanical stops, edit `plen_real.urdf`, re-run the conversion command in `TRACK2_PLAN.md` §2.
**Needs hands on the robot; it cannot be done from here.**

---

## Files this work owns

```
TRACK2_PLAN.md                     runbook (v2). Stage A marked DONE, Stage B IN PROGRESS
TRACK2_LOG.md                      dated journal. Two 2026-07-28 entries: Stage A, and Stage B part 1
TRACK2_SIM2REAL.md                 measured robot data (operator pulled it back to the root)
PROMPT_MOTOR_DATA.md               self-contained brief for a hardware agent to collect motor data
source/.../plen_track2/
  bench_sysid.py                   NEW. Per-joint measured table + the fitted feedback lags
  actuators_hifi.py                servo loop, play-operator backlash, drop-out, measured constants
  plen_track2_env.py               the purge, the servo chain, the IMU model
  plen_track2_env_cfg.py           16/72/132, IMU model fields, curriculum divisor fix
  assets_track2.py                 PLEN_CFG_HIFI fix, 4-joint arm actuator list
  real_urdf/plen_real.urdf         elbows fixed; hip-roll ±0.55
scripts/
  track2_smoke.py                  Stage A gate — 99 checks
  track2_actuator_gate.py          NEW. Stage B gate, policy-free, + the fitting sweeps
  track2_bench_table.py            NEW. Re-derives bench_sysid from the JSON, no Isaac needed
  track2_residual_ab_probe.py      joint_stats / pin_air / hip_roll_limit (A/B paths deleted)
  track2_push_recovery_probe.py    Stage D acceptance probe (its D15 baselines are VOID)
```

---

## Next steps, in order

1. **Finish Stage B's gate.** The feedback lags were re-fitted with the deadband in place; check the
   latest `track2_actuator_gate.py` run. If the step-response criteria still fail on the highest-lag
   joints, the next parameter to open is the **per-joint position deadband** (it is what trades
   rest-quiet against overshoot). Do **not** touch `armature` or `damping` — the plan forbids faking
   overshoot that way.
2. **Motor data on the real robot** — see `PROMPT_MOTOR_DATA.md`. It replaces the one fitted
   parameter with a measured one and would settle the torque figures that are currently guesses.
3. **Hand-measure the three joint limits in (a)/(b) above** and re-convert the USD.
4. Only then Stage C (reward rewrite). Stage D needs GPU and the operator's go.

## Standing rules that cost sessions when broken

`PYTHONPATH=$PWD/source/PLEN_ISSAC` before anything · `python -u` for every Isaac script · no GPU
without explicit operator go · never two Isaac apps at once · do not commit, do not push · additive
only (no edits to `tasks/direct/plen_issac/` or non-`track2_*` scripts) · **the GUI and the
operator's eyes are the verdict, never the scalars.**

---

# 2026-07-30 — Stage B, final state

**Gate: 8 failed, 0 blocked** (`python -u scripts/track2_actuator_gate.py --headless --num_envs 64`),
down from 23 at the Stage B baseline and 15 at the start of this session. Nothing committed.

## What the criteria are now

The operator changed them twice, both recorded in `TRACK2_PLAN.md`:

* **SOLO, not SWING.** One joint driven at a time, at the amplitude its own reference row was swept
  at. The whole-body `pos/cmd` is a diagnostic, printed and worth watching for large moves, but it
  passes and fails nothing.
* **The SINE TOTAL LAG, not the per-joint step dead time.** Read at **0.8 Hz** — not at the report's
  headline ≥1.5 Hz median, because above ~1.18 Hz both sides are slew-saturated and the phase there
  measures the speed cap rather than the latency. `bench_sysid.SINE_LAG_MS` carries every frequency.

Current scoreboard: solo gain **10 of 10** (bias +0.042, best recorded), solo lag **9 of 10**, rest
**16 of 16**. The 8 failures are four `t90`, two loaded speed, one lag (`l_shin_l_ankle` 75.4 vs 62.8,
sim too SLOW — the safe direction), one solo-gain-adjacent none.

## The adopted actuator model — everything measured except one number

| term | value | source |
|---|---|---|
| command dead time | 38.6 ms, **UNIFORM** | bench median. The per-joint spread (25.5–62.2) is repeat noise: the two hip rolls moved −51 and −59 ms between two sweeps of the same machine with their ordering inverted. `hifi.servo_dead_time_uniform=False` restores per-joint |
| bench rig latency removed | **5 ms** | `t9_pot_app` runs 50 Hz PWM (median 10 ms of phase inside every published dead time); `t10_walk_app` runs 100 Hz (5 ms); the sim models neither. Both read from `sketch.ino` |
| loaded speed | per joint, 3.90–8.33 | bench P1 |
| gear lash | per joint, 0.019–0.067 | bench P3 |
| servo error deadband | per joint, 0.0045–0.0303 | bench P4 staircase |
| feedback lag | per joint, 0–30 ms | sine total minus step dead time |
| `servo_gain` | **30**; hip rolls **20** (`bench_sysid.SERVO_GAIN`) | the phase criterion — the only observable that sees it |
| joint position limits | T11, all 16 axes | `plen_rom_limits.json`, commanded-angle method |
| joint friction | 0 (DR term only) | tested and rejected as a lever |

Two frozen tables are diffed against their sources every run by
`python -u scripts/track2_bench_table.py` — the bench table against `plen_motor_data_report.txt`, the
ROM table against `plen_rom_limits.json`. If one drifts, that script says which number.

## Three things settled by measurement this session, so nobody re-litigates them

1. **The URDF joint limits were wrong on all twelve leg joints**, by up to 0.77 rad — and the hip
   rolls were not tight but **on the wrong side** (URDF gave `r_hip_r_thigh` −0.15..+1.50 where the
   machine does −0.524..+0.436). Fixed at runtime via `cfg.rom_limit_override`, no USD reconversion.
   **This changes checkpoint semantics** — a policy trained against the old walls balanced on them.
2. **Joint friction is not the phase lever.** 0.02 N·m leaves the lag unchanged while collapsing
   loaded speed (15 → 23 failures); 0.05 makes four joints' lag explode to 292–414 ms, which is
   stiction stalling the joint. Also checked at 0.3 Hz where the joint creeps: identical. The
   *physics* is real (the robot's own lag rises +16 to +21 ms at smaller amplitude) — the sim just
   reproduces +1 of it.
3. **Raising the feedback lag moves phase the WRONG WAY.** Re-deriving it at 0.8 Hz took
   `r_hip_r_thigh` from 42.4 to **23.8 ms** and blew loaded speed to 27.4 rad/s: staler feedback makes
   the loop see a larger error for longer, saturate, and arrive EARLIER. That is what the 2026-07-28
   fitted model's 2–6× lags were really buying — amplitude, not lag.

## The two hip rolls are a real, separate finding — carry it into Stage D

`r_hip_r_thigh` and `l_hip_l_thigh` are singled out by four independent measurements, all agreeing:

| | loaded speed | gear lash | robot gain @0.8 Hz | lag rise at smaller amplitude, 0.3 Hz |
|---|---|---|---|---|
| `r_hip_r_thigh` | **4.57** | **0.0666** (largest of ten) | 0.879 | **+16.4 ms** |
| `l_hip_l_thigh` | **3.90** (slowest) | 0.0260 | 0.872 | **+20.7 ms** |
| the other eight | 4.94–8.33 | 0.019–0.043 | 0.93–0.99 | ≤ +4.7 ms |

Slowest, lowest gain, most lag, most amplitude-dependent — and they are exactly the axes a lateral
catch-step is made of. Modelled as a lower per-joint loop bandwidth (gain 20), which is what the same
servo does under a heavier load; these two carry the whole leg's weight laterally when hung.

**Gear lash was tested as the explanation and refuted**: `--backlash_scale 0` removes it entirely and
moves the sim's lag by only 4.3 / 1.4 ms. It cannot hold a dwell in this loop because the feedback
reads the real post-lash position, so the error keeps integrating and the reference clears 2×lash at
once.

Also unresolved and unmeasurable without new hardware: T11 marks where a joint stops following its
own motor, so a shortfall against the hard mechanical stop — a **torque** problem, not geometry —
is invisible in it. `saturation_effort` / `effort_limit` / `torque_derate_range` remain guesses. One
detached servo, a lever arm and a kitchen scale would settle all three.

## Gate flags added this session

`--rom_limits` · `--rig_latency` · `--uniform_dead_time` · `--uniform_servo_deadband` ·
`--joint_friction` · `--backlash_scale` · `--fb_lag_at_solo_hz` · `--servo_gain` · `--dump_step`

Every experiment in `TRACK2_LOG.md` is one of these, reproducible in a single command. `--dump_step
<joint>` prints the individual step traces before pooling, which is how the one contaminated joint
(`l_ankle_l_foot`, overshoot at small amplitude producing a speed above the model's own slew cap) was
diagnosed rather than guessed at.

---

# 2026-08-05 — Stage B: four of the eight failures are not model error

**Gate unchanged at 8** in the shipped config — nothing is adopted, `servo_accel_rad_s2` defaults
to 0 and `--speed_large` is a flag. Full working in `TRACK2_LOG.md` under this date.

## What was found

**`loaded_speed_rad_s` is a median of an amplitude-dependent quantity, and the sim uses it as a
hard slew cap.** Re-deriving the robot's own P1 traces per commanded amplitude (same analyser,
different pooling) shows every joint's traverse rate rising 3–5× from a 15° step to a 90° one —
`r_ankle_r_foot` runs 2.27 rad/s at 15° and 10.02 at 90°. Each joint's published median therefore
reports its own trace mix, and the mixes differ: `r_thigh_r_knee`'s 2.11 is essentially its 15°
number (8 traces at 15°, 3 at 90°). Frozen in `bench_sysid.STEP_SPEED_BY_AMP_RAD_S`.

**The two sides were not pooling over the same amplitudes.** The T11 range of motion marks the
60°/90° steps unusable on six joints, so the sim's median is taken over the small steps only while
the robot's still contains its large ones. That alone is most of `r_ankle_r_foot`'s −33 %.
`--dump_step_amp` prints the sim's side of the table.

Read like for like the eight are three different things: three joints already match at every
amplitude; `r_thigh_r_knee`'s +57 % is a pooling artifact (−7 % at 15°, +38 % at 90°); five joints
are genuinely too slow at every amplitude, and they are exactly the five with the lowest published
medians — capped below what the machine demonstrably does.

**One structural contradiction, now named:** the robot's 0.8 Hz phase implies a loop bandwidth near
37 1/s, its step traverse implies ~10 1/s. No single first-order `servo_gain` is both, which is why
the 2026-07-30 sweep could buy one criterion only by spending the other. The rise is a linear ramp
whose slope grows as ~√distance — an acceleration bound. Added as `hifi.servo_accel_rad_s2`; it is
invisible at 0.8 Hz (that sweep needs ~5 rad/s²), and the runs confirm SOLO gain/lag/rest do not
move.

## Measured

Each lever alone is worse than baseline; together 8 → 6. `--servo_accel` 30/50/80 → 19/14/9,
`--speed_large` → 9, **`--speed_large --servo_accel 120` → 6**, at 200 → 7.

Three of those six are the criterion arguing with itself — loaded speed scored against a pooled
median the sim no longer uses. Against the large-amplitude reference all three pass and the count
is **3**.

## What the next agent must decide (operator's call, do not adopt unilaterally)

1. Cap at the large-amplitude rate and score loaded speed there too — cheap, coherent.
2. Score `t90` and loaded speed **per amplitude** against `STEP_SPEED_BY_AMP_RAD_S`, dropping the
   pooled comparison. More information, removes the ROM mismatch at the root. **Recommended.**
3. Adopt neither and record that four of the eight are known not to be model error.

This is the same class of decision as SOLO-vs-SWING and sine-lag-vs-dead-time, both of which the
operator made explicitly.

## Regardless of which wins

The sim is optimistic at **small** amplitude on the one joint where it is optimistic at all, and a
walking gait is made of small joint moves. Pooled scalars average that regime together with 90°
steps the policy will never command.

## New flags

`--servo_accel` · `--speed_large` · `--dump_step_amp`

Verified: bench + ROM tables match their sources, `--build` and `--hifi` smoke green,
`plen_issac/` untouched, nothing committed.

---

# 2026-08-05 (cont.) — options 2 and 1 ADOPTED. Gate reads 22 on a new scale.

Operator decided per-amplitude criterion first, large-amplitude cap second. Both shipped.
Working in `TRACK2_LOG.md` under this date.

**The count changed meaning.** 22 is not comparable to the old 8: the step criterion is now scored
cell by cell (25 cells judged, 10 skipped for range of motion, 1 held back as too thin), where the
pooled form had two criteria per joint. `--speed_pooled` reproduces the old cap for A/B and reads
30, so the adopted cap is worth 8 criteria.

**Acceleration bound NOT adopted.** Worse at 80/120/160 (33/28/24), and its own fit refuses it:
`a = v²/A` scatters 27–115 % within a joint and 9 of 10 joints want their lowest `a` at 15°. The
flag stays.

## The one finding that matters now

Of the 22: four `t90` (three at 15°) and **seventeen SPEED failures, all at 15°/30°, all sim too
fast** (+21 % to +179 %). The pooled median hid every one of them.

It is not a rate defect, it is a **travel** defect. On a 15° command the sim completes the full
0.263 rad; the robot reaches 11.0–12.5° (73–83 %). The servo error deadband explains ~4.6 % of a
15° move, the robot shows ~18 %. Because `speed = 0.8·travel/(t90−t10)`, a sim that finishes the
move while the robot stops short reads as "too fast" even where the timing agrees — which is
exactly the observed split (t90 mostly passes, speed mostly fails). It is also why the
acceleration bound could not help: a rate lever aimed at a travel defect.

**Next experiment, do this first: joint friction.** Rejected on 2026-07-30, but that test ran
against the old, too-low caps where it collapsed loaded speed. The caps now have headroom, and
gravity droop plus stiction on a hung limb is the obvious source of a shortfall that grows as the
move gets smaller. Re-run `--joint_friction` against the per-amplitude criterion.

## Weakest numbers in the adopted model, in order

1. `r_hip_r_thigh` (7.35) and `l_hip_l_thigh` (6.06) caps — no 90° bench data at all, and
   `l_hip_l_thigh`'s 60° rests on three traces. These are the two hip rolls Stage D's lateral
   catch-step is made of. **One bench sweep at 60–90° on CH1 and CH7 settles them.**
2. `r_thigh_r_knee` — intermittent pot; its speed cells gate nothing and its `t90` cells are the
   weakest of the ten.
3. `saturation_effort` / `effort_limit` / `torque_derate_range` — still guesses, still one
   detached servo, a lever arm and a kitchen scale away.

## New flags

`--servo_accel` · `--speed_pooled` · `--dump_step_amp` (plus `--dump_step` from before)

Verified: bench + ROM tables match their sources, `--build` and `--hifi` smoke green,
`plen_issac/` untouched, nothing committed.

---

# 2026-08-05 (cont. 2) — joint friction re-tested and rejected again; the real lead is elsewhere

Sweep against the per-amplitude criterion (control = 22 fails): 0.005 → 21, 0.010 → 26,
0.020 → 32, 0.035 → 37. Friction does buy small-amplitude speed (16 → 10 of those failures) but
costs `t90` about twice as fast (4 → 15). **Not adopted; `joint_friction` stays 0.**

It fails for the same structural reason the acceleration bound did: PhysX Coulomb friction is flat
in amplitude, the defect is not. A flat lever against a sloped defect just drags the whole traverse.

## The lead

The robot's shortfall is a roughly **constant angle**, 2.4–5.8° at every amplitude — not a
proportion. That is **deadband + lash**, and the measured values add up (0.26–1.74° deadband plus
1.1–3.8° lash = 1.7–5.7°). So the parameters may be right and **the sim is cancelling them**: the
loop's feedback is load-side, so it drives until the REAL position is inside the deadband and
finishes a 15° step with a shortfall of zero. Same mechanism already recorded for lash on
2026-07-30.

Two candidates, neither decidable from here:

1. The effective deadband on a moving arrival is larger than the static P4 staircase found.
2. The servo stops driving on arrival and the limb sags back within the deadband uncorrected —
   which would be **specific to the hung bench posture** and inverted or absent when weight-bearing.

**STRUCK 2026-08-05 by capture P9 — see the section below. Both candidates are refuted, and (2) is
refuted with its sign inverted: weight-bearing makes the shortfall 1.68–1.95× WORSE, not smaller.
The effect is largest in the posture the robot walks in. Do not exclude it.**

## The one capture that separates them

Same step protocol, recording FINAL STEADY-STATE position against command, in two postures: hung
and weight-bearing. Add it to `PROMPT_MOTOR_DATA.md`. Needs hands on the robot.

---

# 2026-08-05 (cont. 3) — P9: it is TORQUE, and this gate cannot measure it

**Capture P9 came back the same day** (`plen_servo_traces_p9.jsonl`, track1 worktree; report
`plen_p9_report.md`). It answers the question and refutes both of my candidates.

| what the handoff predicted | measured |
|---|---|
| same in both postures ⇒ enlarge the effective deadband | **NO** |
| smaller/reversed weight-bearing ⇒ rig artefact, exclude it | **NO — sign inverted** |
| grows with amplitude in both ⇒ torque | **YES** |

Weight-bearing makes the shortfall **1.68×** (`r_ankle_r_foot`) and **1.95×** (`l_thigh_l_knee`)
**worse**. Median completion: hung 0.923 / 0.821, weight-bearing **0.813 / 0.566** — the latter
with individual samples at −0.16, i.e. the load driving the joint backwards. The effect is largest
in the posture the robot walks in, so the "exclude it as a hanging artefact" plan was backwards.

Frozen as `bench_sysid.P9_SHORTFALL_DEG`; the gate prints its own shortfall next to both P9 rows as
a **diagnostic**. Which posture the criterion should compare against is a criterion decision and
therefore yours — the gate gates on neither.

## Do NOT do these

* **Do not enlarge `servo_error_deadband_rad` or `backlash_rad`** to close the residual. A fixed
  angular term is posture- and amplitude-independent; the defect is neither. It would over-correct
  15° and still under-correct 90°.
* **Do not read `sat frac` as "torque never binds"** — it is measured in the SWING phase, not the
  step phase.

## The torque sweep, and why it settled nothing

`--effort_scale` (new) scales `saturation_effort` / `effort_limit` / `effort_limit_sim` together.
1.0 / 0.5 / 0.3 / 0.2 give **cell-for-cell identical** results (22 fails); 0.05 and 0.02 collapse
(36 and 62, speed reading 49 rad/s — the limb dropping, not a servo saturating). There is no window
between "no effect" and "falls over".

That is structural: the gate hangs a 356 g robot, so a joint's only load is its own limb. **This
protocol cannot demand enough torque for the parameter to matter.** P9's hung rows cannot settle it
either — `r_ankle_r_foot`'s 4.66° at 90° is the joint on its mechanical stop (total travel 83.6°),
the very cell the criterion already SKIPs.

## Consequence — this is now the critical path

`saturation_effort` (0.19), `effort_limit` (0.18), `torque_derate_range` (0.8, 1.0) are guesses;
P9 proves they are the dominant term; and **no sim-side sweep can determine them**. One detached
MG90S, a lever arm and a kitchen scale gives stall torque and the torque–speed line. It is no
longer the cheap optional measurement — it is the only route.

Second priority, also bench: P9 ran **two channels of ten**. The other eight have no
weight-bearing data.

## Hardware hazards P9 surfaced (track1 side, but they will bite anyone)

* **The PCA9685's logic supply is on the SERVO rail** on this machine — cut servo power and I2C
  goes `mode1=255` instantly. `HARDWARE_UNOQ.md` mandates 3.3 V VCC and that is **not in effect**;
  the module's `VCC`–`V+` solder bridge is the likely cause, and it must come off — a 5 V bus kills
  the MPU6050.
* **`arduino-app-cli app start` recreates the container**, silently discarding calibration written
  to the container HOME. The first P9 batch produced `adc2deg: []` and all-None angles **with no
  error anywhere**. Now on a bind mount. App running ≠ calibration survived; check
  `restored N calibrated channels` or `/api/fit?ch=5`.

---

# 2026-08-05 (cont. 4) — MG90S datasheet reconciled; it confirms rather than changes

Operator asked to look up the published MG90S spec and assume this robot's servos match it.
**The torque numbers did not move, because they already were the datasheet.**

| | 4.8 V | 6.0 V |
|---|---|---|
| stall torque | 1.8 kgf·cm = 0.1765 N·m | 2.2 kgf·cm = 0.2157 N·m |
| no-load speed | 0.10 s/60° = 10.47 rad/s | 0.08 s/60° = 13.09 rad/s |

* `effort_limit` 0.18 — already cited as the 4.8 V figure. Unchanged.
* `saturation_effort` 0.19 — sits between the two voltages, right for a 5 V rail. Unchanged.
* `torque_derate_range` (0.8, 1.0) — **independently confirmed**: stall torque ∝ volts, the rail
  sags a measured 19 %, so 4.05 V/5.0 V gives 0.1489/0.1831 = **0.81**. Unchanged.
* `velocity_limit` **11.0 → 10.47** — the only change; 11.0 had no source.

## The torque budget, which is the useful part

From the URDF's own mass (356 g → 3.49 N), a leg joint reaches **stall** when the supported centre
of mass is **50.6 mm** horizontally from its axis — **42.7 mm** once the rail sags. The leg chain
hip-to-foot is ~133 mm, so **a third of a leg length of offset stalls a leg joint.**

That is P9 in closed form: weight-bearing shortfall 1.68–1.95× hung, `l_thigh_l_knee` completion
0.566 with samples running backwards. **These servos are marginal for weight-bearing** — and
Stage D's lateral catch-step creates that offset on purpose. Budget for it in the reward and the
command range rather than being surprised by it on the floor.

Cross-check that closes the loop on the whole session: the fastest large-amplitude traverse ever
measured is 10.02 rad/s = **96 % of no-load speed**, i.e. near-zero torque. That is exactly why
`--effort_scale` 1.0 → 0.2 changed nothing — the hung bench never loads the servo.

## Cost

Gate 22 → 23. The extra criterion is `r_ankle_r_foot@30deg: t90 −21 %`, previously −19 %. **No cell
went good → bad**; that cell already failed on speed, so it merely gained a second criterion.
Revert `velocity_limit` to 11.0 if you prefer the count over the source.

## Still not settled

The datasheet is a new part, statically loaded, on a stiff supply; these are dismantled and share a
sagging rail. The lever-arm + kitchen-scale measurement remains the only thing that settles it —
but it now has a prior to test (**expect 0.15–0.18 N·m**) instead of an unknown order of magnitude.

## Incidental fix

`real_urdf/plen_real.urdf` was **not well-formed XML** — two comments contained `--`, which XML 1.0
forbids. Isaac's importer tolerates it; strict parsers reject the file outright, and this file is
the source the USD is converted from. Fixed and verified.

---

# 2026-08-05 (cont. 5) — stall torque MEASURED at 0.18 N·m. Suspect eliminated, not residual closed.

Operator ran the lever-arm measurement: **~0.18 N·m, uniform across the servos tested** — the
datasheet's 4.8 V figure, and exactly what `effort_limit` already carried. Nothing moves
numerically; the field's status moves from guess to measurement, and that **eliminates a suspect**.

⚠ **Assumption to confirm**: taken on a bench supply, not through the robot's own rail. If it was
measured through the loaded rail, the 19 % sag is already inside the 0.18 and
`torque_derate_range` (0.8, 1.0) double-counts it — collapse that to (1.0, 1.0) if so.

## What was learned by putting the feet on the ground

`--pin_air 0.16` (standing height, feet on floor, base pinned) makes the leg a closed chain against
the world. A shortfall **appears and grows steeply with amplitude** — `l_thigh_l_knee` goes from
−1.40° hung to **+89.54°**, speed from 8.71 to 0.64 rad/s. So **the sim's torque path is live and
does bind once loaded**; the hung criterion simply never exercises it. That is what `--effort_scale`
could not answer.

**Do not read this as reproducing P9.** A pinned base plus ground contact is a *rigid jam*, not
weight-bearing — the joint fights a kinematically fixed world instead of carrying a movable mass,
and it overshoots P9's measured 7.96° by an order of magnitude.

## Recommendation

Reproducing P9 needs a **free-standing** posture (unpinned, foot loaded, body carrying its own
weight). That is a different harness from this gate — and it is much closer to what Stage C must
build anyway. **Test it there; do not bolt a third posture onto the actuator gate**, whose job is to
reproduce a hung bench.

## Trap

`sat frac` reads 0.00 in every run above, including the ones that visibly jammed — it is computed in
the SWING phase, not the step phase. **It is not a torque diagnostic.** Reading it as one gives the
opposite of the truth.

## Model status

| term | status |
|---|---|
| dead time, loaded speed, lash, servo deadband, feedback lag, ROM | measured |
| `saturation_effort` / `effort_limit` | **measured 2026-08-05** |
| `torque_derate_range` | datasheet × measured rail sag (0.81); confirm the assumption above |
| `armature`, `joint_friction_range` | **the only outright guesses left** |

Remaining sim/real gap, hung: **15–30° amplitude, sim too fast** — median speed error +46 % at 15°,
+31 % at 30°, against +1.5 % at 60°. Timing is fine throughout (t90 median |dev| 9.7 %).

---

# 2026-08-06 — `feedback_lag_s` was a double count. Gate 23 → 13, with ten fewer fitted numbers.

**Adopted** (operator decision): `hifi.servo_gain` 30 → **40** on every joint,
`bench_sysid.FEEDBACK_LAG_SCALE` = **0.0**, `SERVO_GAIN` **emptied**.

## Why

`feedback_lag_s` was `sine_total_lag(0.8 Hz) − step_dead_time` — a subtraction that charges all the
robot's phase to a transport delay and none to the servo loop. The loop is first-order and
contributes its own phase (33 ms at gain 30). Measured delay 38.6 ms + loop phase already meets or
exceeds every joint's measured sine total of 53–64 ms, so there was **no budget** for a transport
lag on top.

It survived the phase criterion because two errors cancelled — the excess loop phase against the
lag's own "arrive early" effect. **That cancellation fails for a step**: a 15° move takes ~35 ms
while the lag was 25 ms, so the loop ran effectively open for most of it. That was the
small-amplitude over-speed.

**Checked the alternative the operator raised** (is the upstream delay just too long?): no. The
model's 38.6 ms IS the robot's measured median, and at the new config the sim reads 42–54 ms
(tight) against 32.6–66.7 (scattered) before. The delay chain is the most accurate part of the model.

## What it bought

| | old (g30, lag×1) | **new (g40, lag 0)** |
|---|---|---|
| criteria failed | 23 | **13** |
| `t90` cells outside 20 % | 5 of 25 | **1 of 25** |
| `t90` median abs dev | 9.7 % | **6.5 %** |
| speed cells outside 20 % | 17 of 24 | **11 of 24** |
| speed median abs dev | 32.2 % | **19.8 %** |
| worst speed error | +178 % | **+98 %** |
| solo gain / solo lag failures | 0 / 1 | 0 / 1 |
| **fitted numbers** | **10** | **0** |

## The hip-roll override is gone, and the sweep says that is right

| global gain | total | thigh/hip-roll cells | lag failures there |
|---|---|---|---|
| **40** | **13** | **4** | **0** |
| 30 | 26 | 8 | 3 |
| 20 (old override) | 52 | 20 | 4 |

At 20 those joints are **too slow** (speed −33 % / −40 %, lag 95–103 ms vs the robot's 63–80). The
2026-07-30 override was compensating for the fitted lag. The four measurements behind it are still
real but were read at an operating point that no longer exists — **re-derive before reinstating**.

## Honest residual

This shrinks the model's internal contradiction, it does not remove it. **Phase alone wants gain
~55** (at 55 the lag criterion passes 10 of 10); **the step response wants ~34–40**. One
first-order loop cannot serve both — a structural limit, now visible instead of papered over.

Remaining 13: 11 speed cells (all small amplitude, sim still too fast), 1 `t90`
(`l_thigh_l_knee@15°`), 1 solo lag (`l_ankle_l_foot`). **`l_thigh_l_knee` is the worst single joint.**

---

# 2026-08-06 (cont.) — second order rejected from existing data; `FREQ_FIT` adopted

**Neither the second-order loop nor soft-start needed bench time.** The 0.3–4.0 Hz sweep was already
frozen; fitting first vs second order to gain AND phase settles it: **9 of 10 joints improve by 0 %**
and their second-order fits come back overdamped (ζ 2.45–3.00, ωn 119–218), which is a first-order
system with an extra symbol. Only `l_ankle_l_foot` is genuinely second order. **The servo is first
order — do not build a second-order loop.**

## The correction that matters

The fit's real payload is the **pure delay, which is 17.0–37.5 ms per joint, not the uniform 38.6**
the model was using. `l_thigh_l_knee` was carrying ~21 ms of delay it does not have, and the gain
had to run high to still meet the phase — **that is why its step was too fast.**

**A good part of the "structural contradiction between step and phase" I recorded earlier was an
artefact of that uniform dead time.** With the delay fitted per joint, the frequency-fitted gains
and the step-implied gains agree within 0.74–1.59 (mean 1.19) — two noisy estimates of one quantity.

This revisits 2026-07-30's uniform-dead-time decision, correctly: that decision judged
**step-derived** per-joint values, which genuinely were not repeatable. These come from eight
frequencies fitted jointly.

## Adopted

`bench_sysid.FREQ_FIT` now supplies **both** the loop gain and the command dead time, per joint.
`--no_freq_fit` restores the old global-gain + uniform-delay for A/B.

| | old | **new** |
|---|---|---|
| criteria failed | 13 | **13** |
| speed cells out | 11 | **5** |
| speed median dev | 19.8 % | **13.5 %** |
| **speed cells sim FASTER** | **18 / 24** | **9 / 24** |
| t90 cells out | 1 | 7 (**all positive — sim slower, conservative**) |

Same count, better model: the **one-way "sim too fast" bias is gone**. That bias is the one that
teaches a policy its joints keep up better than they do.

## What is left

5 speed cells (both directions now), 7 t90 cells (all at small amplitude, all conservative), 1 solo
lag. `armature` and `joint_friction_range` are the only outright guesses left in the model.

---

# 2026-08-06 — STAGE B CLOSED. 11 criteria, zero fitted numbers, residual at the bench's noise floor.

Operator closed Stage B after accepting the model and scaling the criterion to the reference's own
precision.

## The criterion change, and why it is not "loosening until it passes"

Per-cell repeat scatter of the **robot's own** measurements (robust σ over each cell's repeats,
same analyser as the reference medians), frozen as `bench_sysid.CELL_SCATTER`:

| amplitude | median t90 scatter | median **speed** scatter |
|---|---|---|
| 15° | 14.8 % | **25.9 %** |
| 30° | 8.4 % | 19.8 % |
| 60° | 7.4 % | 14.7 % |
| 90° | 7.4 % | **10.9 %** |

The 90° figure reproduces the bench report's own pooled "within-joint 10.9 %" exactly — the
cross-check, and the reason this was invisible: that pooled number was dominated by large amplitudes.

**At 15° the reference's speed scatter is 25.9 %, wider than the ±20 % band it was scored against.**
Rerunning the bench would have failed those cells as often as the sim did. The criterion is now
`tolerance = max(TOL_FRAC, that cell's scatter)` — it only ever relaxes, and only where the
reference cannot tell the difference.

## Final state

| | value |
|---|---|
| criteria failed | **11** (per-amplitude scale, 25 cells — **not comparable to the old pooled 8**) |
| speed cells outside tolerance | 4 of 24, median abs dev **13.6 %** |
| t90 cells outside tolerance | 6 of 25, median abs dev **10.3 %** |
| speed cells where sim is faster | 9 of 24 (was 18 — the one-way bias is gone) |
| solo gain / solo lag | 10 of 10 / 9 of 10 |
| **fitted numbers in the model** | **0** |
| outright guesses left | `armature`, `joint_friction_range` |

All eleven are at 15–30°, both directions. 60° and 90° are clean. `r_shin_r_ankle` owns five of
them and is the worst joint in the model.

## Levers tested and REJECTED — do not re-litigate

global acceleration bound · joint friction · torque scaling (`--effort_scale`, and the hung gate
cannot load the joint anyway) · second-order loop (rejected from the frequency sweep: 9 of 10
joints improve 0 %) · bench's 50 Hz command rate · deadband ×1.5/×2.0 · lash ×1.5 · per-joint gain
from the step alone (trades speed for lag, total unchanged)

## What actually worked, in order

1. **Per-amplitude criterion** — the pooled medians were comparing two different amplitude mixtures
2. **Large-amplitude slew cap** — a cap must be fitted where it binds
3. **`feedback_lag_s` = 0** — it double-counted the loop's own first-order phase
4. **`FREQ_FIT`** — gain *and* per-joint dead time from one joint fit to the 0.3–4.0 Hz sweep
5. **Scatter-scaled tolerance** — stop reporting verdicts the data cannot support

## The one measurement that could still move it

**15° only, ten joints, hung, many more repeats than the current 8–16.** One amplitude, no new rig.
Worth doing **only if Stage C or D proves sensitive to small-amplitude fidelity** — there is no
evidence yet that it is. Fitting below the current residual would be fitting bench noise, which this
project has already been burned by twice.

## Next: Stage C (reward rewrite). Stage D needs GPU and the operator's go.
