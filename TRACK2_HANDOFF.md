# Track 2 handoff — current state, 2026-08-06

**This file states where things stand. It is not a journal.** Every experiment, every rejected
hypothesis and the derivation of every number is in `TRACK2_LOG.md`, dated. The day-by-day handoff
this replaces is archived at `docs/track2/archive/TRACK2_HANDOFF_stageB_journal_2026-08-06.md` —
read it only if you need to know *how* a number was arrived at and the log is not enough.

`TRACK2_PLAN.md` is the runbook and comes first. `TRACK2_SIM2REAL.md` (repo root, deliberately) is
the measured-robot data and must be read before anything touches the physical machine.

---

## Status

| stage | state |
|---|---|
| **A** — docs, purge, four fixes | ✅ **DONE**. `SMOKE PASSED` (`--build` and `--hifi`) |
| **B** — actuator fidelity | ✅ **CLOSED 2026-08-06**. Gate 11, zero fitted numbers, residual at the bench's own noise floor |
| **C** — reward rewrite | ⬜ next. Brief in `NEXT_AGENT_PROMPT.md`, spec in `TRACK2_PLAN.md` §Stage C |
| **D–F** | not started. D is the first stage needing the GPU |

Dimensions are **action 16 / obs 72 / state 132**. **Every checkpoint from before 2026-07-30 is
void** — dimensions, semantics, the robot model and the joint limits have all changed since.

Committed on branch `worktree-track2`; nothing pushed. `git -C ../track1 status` is clean.

## Standing rules that have each cost a session

`PYTHONPATH=$PWD/source/PLEN_ISSAC` before anything · `python -u` for every Isaac script · no GPU
training without explicit operator go · never two Isaac apps at once · additive only (no edits to
`tasks/direct/plen_issac/` or non-`track2_*` scripts) · 4096 envs for training, 1024 hits a false
plateau · **the GUI and the operator's eyes are the verdict, never the scalars** — this has
overturned a scalar-based "pass" three times · **Isaac may hang in teardown after a Python
exception**, holding the GPU and looking identical to "still running": wrap runs in `timeout` and
grep the log for `^Traceback` before believing an exit code.

---

## What Stage A did

Deleted, not disabled: the Walk_Forward reference table, `_sample_ref`, the residual action space,
the gait clock and its 2 obs slots, RSI, the imitation reward, the reference-deviation termination,
`rew_joint_positions`, `rew_hip_yaw`, `rew_arm_posture`, `_standing_mask` + stand deadbands, and the
whole `push_step` / recovery-forgiveness machinery. **The action is now the joint target itself**:
`target = default + action_scale * action`.

Forced consequences: `contact_state`, `swing_contact` and `feet_clearance` were clock-defined and
died with it; `stance_feet_slip` survived re-gated on **actual** contact; the two privileged slots
that held the clock's target-contact flags now carry per-foot air time, which is the only reason the
state width is still 132.

Four fixes: the push-curriculum divisor (83×, which alone invalidated all four D15 runs),
`PLEN_CFG_HIFI` (was loading the main line's old walled USD), the recovery window's unit, and both
elbows → `type="fixed"`. `entropy_coef` 0.0007 → 0.00075.

---

## The actuator model as it stands

```
policy action (16)
  → target = default + action_scale·action        0.25 rad legs / 0.15 arms
  → quantize                                       0.0043 rad  (PCA9685 pulse grid, = 0.25°)
  → zero-order hold                                zoh_period_steps 1  (firmware 100 Hz)
  → drop-out gate                                  5e-4/step, bursts of 3–7 steps
  → transport delay ring buffer                    26–42 ms per episode (bench runs pinned to 5)
  → EMA                                            α 0.6 at 1 kHz, τ ≈ 2.5 ms — OUR filter; the
                                                   robot runs the same one, it is not servo physics
  → SERVO LOOP, per joint:
        e   = cmd(t − dead) − q(t − feedback_lag)  dead 17.0–37.5 ms; feedback_lag = 0
        e   = deadzone(e, servo_error_deadband)    0.0045–0.0303 rad (0.26–1.74°)
        ref += clamp(gain·e, ±max_speed)·dt        gain 20.5–37.8; max_speed 3.90–10.02 rad/s
  → backlash PLAY operator (with memory)           0.019–0.067 rad (1.1–3.8°)
  → PhysX DCMotor                                  PD 20 / 0.05, armature 2e-5,
                                                   torque–speed line 0.19 stall / 10.47 no-load,
                                                   effort cap 0.18, derate (0.8, 1.0)
```

Overshoot is a **consequence** of the loop structure, not an assertion.

### Provenance of every number

| status | terms |
|---|---|
| **measured on this robot** | dead time & gain (`FREQ_FIT`, joint fit to the 0.3–4.0 Hz sweep) · slew cap (`LARGE_AMP_SPEED_RAD_S`) · gear lash · servo deadband · joint limits (T11) · **stall torque 0.18 N·m** (lever arm + scale, 2026-08-05, bench supply, little unit-to-unit spread) · transport delay · quantization · EMA (from the shipped firmware) |
| **derived from measurement** | `torque_derate_range` (0.8 = the voltage ratio implied by the measured 19 % rail sag) · the median cap standing in for the six uninstrumented joints |
| **datasheet** | `velocity_limit` 10.47 (0.10 s/60° @ 4.8 V) · `saturation_effort` 0.19 |
| **still an outright guess** | **`armature` (2e-5) and `joint_friction_range` — the only two left** |
| **fitted to a residual** | **none. Zero.** |

---

## Stage B result

```bash
python -u scripts/track2_actuator_gate.py --headless --num_envs 64      # reads 11
```

Gate: **11 criteria failed**, per-amplitude scale — 25 cells judged, 10 skipped for range of motion,
1 held back as too thin.

| | value |
|---|---|
| speed cells outside tolerance | 4 of 24, median abs dev **13.6 %** |
| t90 cells outside tolerance | 6 of 25, median abs dev **10.3 %** |
| speed cells where sim is faster | 9 of 24 — **the one-way bias is gone** (was 18) |
| solo gain / solo lag | **10 of 10** / 9 of 10 |
| rest quiet | 16 of 16 |

**The count is NOT comparable to any figure quoted before 2026-08-05.** The criterion was rewritten
twice: from pooled medians to per-cell (joint × amplitude), then from a flat ±20 % to
`max(20 %, that cell's own robot-side repeat scatter)`.

All eleven sit at 15–30° amplitude, both directions. 60° and 90° are clean. `r_shin_r_ankle` owns
five of them and is the worst joint in the model.

**The residual is at the reference's noise floor.** The robot's own repeat scatter is 25.9 % on
speed at 15° (10.9 % at 90°, which reproduces the bench report's pooled figure exactly). Fitting
below that is fitting bench noise — this project has been burned by exactly that twice.

### Levers tested and REJECTED — do not re-litigate

global acceleration bound · joint friction (buys small-amplitude speed, costs `t90` twice as fast) ·
torque scaling (`--effort_scale` 1.0 → 0.2 changes nothing; the hung gate structurally cannot load
the joint) · **second-order servo loop** (rejected from the frequency sweep: 9 of 10 joints improve
0 %, their fits come back overdamped, ζ 2.45–3.00) · the bench's own 50 Hz command rate · servo
deadband ×1.5/×2.0 · gear lash ×1.5 · per-joint gain from the step alone (trades speed for lag,
total unchanged) · enlarging deadband or lash to chase the P9 shortfall

### What actually worked, in order

1. **Per-amplitude criterion** — the pooled medians compared two different amplitude mixtures
2. **Large-amplitude slew cap** — a cap must be fitted where it binds, not averaged with amplitudes
   where it never does
3. **`FEEDBACK_LAG_SCALE = 0`** — the fitted lag double-counted the loop's own first-order phase, and
   survived the criterion only because its "arrive early" effect cancelled the excess
4. **`FREQ_FIT`** — gain *and* per-joint dead time from one joint fit; the pure delay is 17–37.5 ms,
   not the uniform 38.6 that was in use, and that false delay was what forced the gain high
5. **Scatter-scaled tolerance** — stop returning verdicts the reference cannot support

---

## The habit that found four separate defects

**Before treating a residual as a model error, ask whether the two numbers being compared are the
same measurement.** Four times this session they were not, and each looked exactly like "the model
is wrong":

1. Sim and robot `t90` medians pooled over **different amplitude sets** (range of motion silently
   dropped 60/90° on six joints)
2. `loaded_speed` was a **median across amplitudes** applied as a hard slew cap
3. `feedback_lag_s` **double-counted** the loop's own phase
4. A flat ±20 % band **narrower than the reference's own repeat scatter** at 15°

Stage C carries the same hazard everywhere a reward term meets a threshold.

---

## Open against the real robot — needs hands, cannot be done from here

**P9 (2026-08-05) established that the steady-state shortfall is TORQUE**, and that it is
**1.68–1.95× worse weight-bearing than hung**. The gate hangs the robot, so everything Stage B
validated is the *easier* posture; a standing or catch-step task is the harder one. Quantitatively:
a leg joint stalls when the supported CoM is **43–51 mm** from its axis, and the leg is **133 mm**
long. Budget for the servos being marginal, not comfortable.

### Bench work still worth doing, in value order

1. **P9 on the other eight channels** — only CH5 and CH8 were run.
2. **A 15°-only step sweep with many more repeats** than the current 8–16. The only measurement that
   could move the remaining residual — but do it **only if Stage C or D proves sensitive to
   small-amplitude fidelity**. There is no evidence yet that it is.
3. **Hand-measure the mechanical stops** on the joints whose measured travel exceeds their URDF
   range, then re-run the conversion in `TRACK2_PLAN.md` §2:

   | joint | URDF total range | robot pos span | over by |
   |---|---|---|---|
   | `l_knee_l_shin` | 1.200 | **1.641** | **+0.441 rad (137 %)** |
   | `l_ankle_l_foot` | 1.200 | 1.358 | +0.158 (113 %) |
   | `r_knee_r_shin` | 1.200 | 1.284 | +0.084 (107 %) |

   Several joints are also **badly asymmetric about the default pose**, halving the usable symmetric
   swing — `r_knee_r_shin` and `l_knee_l_shin` allow 0.600 rad against robot command spans of 1.001
   and 1.132. Both knees and the left foot roll are exactly the joints a lateral catch-step needs.
   The hip roll was fixed this way already (one-sided 0.15 rad → symmetric ±0.55) and that single
   wall had pinned `lateral_step_m` at 0.009–0.015 m across four training runs.

### Hardware hazards, both still live (track1 side, but they bite anyone)

* **The PCA9685's logic supply is on the SERVO rail** on this machine — cut servo power and I2C goes
  `mode1=255` instantly. `HARDWARE_UNOQ.md` mandates 3.3 V VCC and that is **not in effect**; the
  module's `VCC`–`V+` solder bridge is the likely cause and must come off, because a 5 V bus kills
  the MPU6050.
* **`arduino-app-cli app start` recreates the container**, silently discarding calibration written to
  the container HOME. App running ≠ calibration survived — check `restored N calibrated channels`
  or `/api/fit?ch=5`.

---

## Files this work owns

```
TRACK2_PLAN.md              runbook. Stage A DONE, Stage B CLOSED
TRACK2_LOG.md               dated journal — every experiment, including the rejected ones
TRACK2_SIM2REAL.md          measured robot data (kept at the root deliberately)
NEXT_AGENT_PROMPT.md        the Stage C brief, paste-ready
PROMPT_MOTOR_DATA.md        bench-capture briefs, including P9
source/.../plen_track2/
  bench_sysid.py            all measured tables + FREQ_FIT, CELL_SCATTER, P9_SHORTFALL_DEG
  actuators_hifi.py         servo loop, play-operator backlash, drop-out, MG90S parameters
  plen_track2_env.py        the purge, the servo chain, the IMU model
  plen_track2_env_cfg.py    16/72/132, IMU model fields, curriculum divisor fix
  assets_track2.py          PLEN_CFG_HIFI, DCMotor actuator groups
  real_urdf/plen_real.urdf  elbows fixed, hip-roll ±0.55, well-formed XML since 2026-08-06
scripts/
  track2_smoke.py               Stage A gate — 99 checks
  track2_actuator_gate.py       Stage B gate, policy-free, plus every experiment flag
  track2_bench_table.py         re-derives the frozen tables from their sources, no Isaac needed
  track2_residual_ab_probe.py   joint_stats / pin_air / hip_roll_limit
  track2_push_recovery_probe.py Stage D acceptance probe (its D15 baselines are VOID)
```

`usd_real/*.usd` is gitignored on purpose — it is generated from `plen_real.urdf`, which is tracked.
Regenerate with the conversion command in `TRACK2_PLAN.md` §2.

## Gate flags

`--dump_step` · `--dump_step_amp` · `--speed_pooled` · `--servo_accel` · `--effort_scale` ·
`--joint_friction` · `--fb_lag_scale` · `--gain_from_step` · `--no_freq_fit` · `--deadband_scale` ·
`--zoh_period` · `--backlash_scale` · `--rom_limits` · `--rig_latency` · `--uniform_dead_time` ·
`--uniform_servo_deadband` · `--fb_lag_at_solo_hz` · `--servo_gain` · `--gain_sweep` · `--lag_sweep` ·
`--solo_hz` · `--skip_hf` · `--randomized` · `--gui` · `--step_hold_s`

Every experiment in `TRACK2_LOG.md` is reproducible in one command because of these. Keep the
property: **add a flag, do not edit a constant, and change what ships only when the measurement says
to.**

## Before reporting anything done

```bash
python -u scripts/track2_bench_table.py
python -u scripts/track2_smoke.py --build          # then again with --hifi
python -u scripts/track2_actuator_gate.py --headless --num_envs 64      # must read 11
git status --short -- source/PLEN_ISSAC/PLEN_ISSAC/tasks/direct/plen_issac   # must be empty
```
