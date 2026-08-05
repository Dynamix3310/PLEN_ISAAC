# Prompt for the next agent — Stage C (rewritten 2026-08-06, Stage B closed)

Paste the block below.

---

You are picking up the PLEN humanoid Sim2Real project, **Track 2, Stage C**. Work in the git worktree
`/home/dynamix/ws/PLEN_ISAAC/.claude/worktrees/track2` (branch `worktree-track2`). You are already
isolated there — do not create another worktree.

**Read in this order:** `TRACK2_PLAN.md` §"Stage C — rewrite the reward function" (that is your task,
verbatim) → `TRACK2_HANDOFF.md` **starting at its bottom section, "2026-08-06 — STAGE B CLOSED"** →
the last four entries of `TRACK2_LOG.md`. Before anything touches the physical robot, read
`TRACK2_SIM2REAL.md`.

## What this project is

A 356 g, 16-DOF 3D-printed humanoid on MG90S hobby servos, trained in Isaac Lab with RSL-RL PPO, to
be deployed on an Arduino UNO Q. The research proposal is
`/home/dynamix/ws/PLEN_ISAAC/研究計畫摘要表(C802).pdf` — read §四.4 (reward design) and §四.3a (RND)
before you touch the reward.

Two tracks share the repo. **Track 1** is the 12-DOF main line whose champion runs on the physical
robot; it lives in `../track1` and **must not be disturbed** (`git -C ../track1 status` stays clean).

## Hard rules — each has already cost this project a session

```bash
source ~/miniforge3/etc/profile.d/conda.sh && conda activate env_isaaclab
export TMPDIR=~/pip_tmp OMNI_KIT_ACCEPT_EULA=Y LD_LIBRARY_PATH=~/isaac_compat_libs:${LD_LIBRARY_PATH:-}
cd /home/dynamix/ws/PLEN_ISAAC/.claude/worktrees/track2
export PYTHONPATH=$PWD/source/PLEN_ISSAC:${PYTHONPATH:-}
```

1. `PYTHONPATH` first, every time. Without it the editable install points at the main checkout and
   you silently modify or train **Track 1's** code.
2. `python -u` for every Isaac script.
3. **No GPU training run without explicit operator approval. Never two Isaac apps at once.**
4. **Do not commit and do not push.** The operator curates history.
5. Additive-only: no edits to `tasks/direct/plen_issac/`, nothing under `scripts/` that is not
   `track2_*`.
6. **The GUI and the operator's eyes are the final verdict, never the scalars.** This has overturned
   a scalar-based "pass" three times.
7. 4096 envs is mandatory for training; at 1024 the task hits a false plateau.
8. **Isaac does not always exit after a Python exception** — it hangs in teardown holding the GPU,
   indistinguishable from "still running". Wrap every run in `timeout`, and check the log for
   `^Traceback` before believing an exit code.

## Your task: Stage C

`TRACK2_PLAN.md` §Stage C specifies it completely — the term-by-term keep/drop table, the
capture-point objective, and the gate. Two things in it deserve emphasis:

**The capture-point gate comes FIRST, before any training.** Write a synthetic lateral root velocity
and verify `dist(ξ, S)` is finite, grows monotonically with injected velocity, and is **unchanged
when a foot is lifted without being replanted**. v2 of this project died paying for outward foot
*velocity* — the term fired at 0.045 while net displacement stayed 0.003 m. This check is the
cheapest possible way to not repeat that.

**CoM must be the mass-weighted `body_pos_w`, not `root_pos_w`.** At a 2.4 cm target the base is a
first-order error.

## State of the model you are building on: Stage B is CLOSED

Gate reads **11** criteria failed on a per-amplitude scale (25 cells). **Not comparable to the "8"
quoted anywhere before 2026-08-05** — the criterion was rewritten twice. Speed 4 of 24 cells out
(median dev 13.6 %), t90 6 of 25 out (median dev 10.3 %), solo gain 10 of 10, solo lag 9 of 10.
**Zero fitted numbers remain in the actuator model.** Reproduce with:

```bash
python -u scripts/track2_actuator_gate.py --headless --num_envs 64
```

The residual is all at 15–30° amplitude, both directions, and it **sits at the bench's own repeat
scatter** — the reference's 15° speed measurements scatter 25.9 % between repeats. Do not try to fit
below that; you would be fitting bench noise. `armature` and `joint_friction_range` are the only
outright guesses left.

### Do NOT re-litigate these — all tested, all rejected, evidence in `TRACK2_LOG.md`

global acceleration bound · joint friction · torque scaling · second-order servo loop (rejected from
the frequency sweep: 9 of 10 joints improve 0 %) · the bench's 50 Hz command rate · servo deadband
×1.5/×2.0 · gear lash ×1.5 · per-joint gain from the step alone · enlarging deadband or lash to chase
the P9 shortfall (P9 says torque, and the hung gate structurally cannot load the joint)

## The one habit that found four separate defects this session

**Before treating a residual as a model error, ask whether the two numbers being compared are the
same measurement.** Four times they were not:

1. The sim's and the robot's `t90` medians were pooled over **different amplitude sets** (the range
   of motion silently dropped 60/90° on six joints).
2. `loaded_speed` was a **median across amplitudes** but was applied as a hard slew cap.
3. `feedback_lag_s` **double-counted** the servo loop's own first-order phase.
4. The criterion's flat ±20 % band was **narrower than the reference's own repeat scatter** at 15°.

Each looked exactly like "the model is wrong". None was. Stage C has the same hazard everywhere a
reward term is compared against a threshold — ask what the threshold's own precision is.

## How to work

**Verify claims against the code rather than trusting comments, including `TRACK2_PLAN.md`'s.**
Several comments in this codebase have been wrong in load-bearing ways. If the plan is wrong about
something, say so and fix it.

**When you test a hypothesis, add a gate flag rather than editing a constant**, and change what ships
only once the measurement says to. Every experiment in `TRACK2_LOG.md` is reproducible in one command
because of this. Keep the property.

Report what you actually observed, including failures. If a gate does not pass, say so with the
output rather than working around it.

## Traps specific to Stage C and D

**`TRACK2_PLAN.md`'s Stage D actuation-budget table is STALE and its conclusion is now wrong.** It
was computed from pre-Stage-B numbers (`r_hip_r_thigh` "91.0 ms dead time, 4.45 rad/s"); the fitted
pure delay for that joint is now **37.5 ms** and its cap **7.35 rad/s**, median cap **8.21**.
Recomputed on the current numbers (LIPM at h = 0.16 m, divergence time 1/ω = **128 ms**, deploy
transport 34 ms, dead time 30 ms, cap 8.21):

| dv | capture pt | Δθ | travel | + dead | + transport | vs 1/ω |
|---|---|---|---|---|---|---|
| 0.10 | 1.28 cm | 0.096 | 12 ms | 42 ms | **76 ms** | OK |
| 0.20 | 2.55 cm | 0.192 | 23 ms | 53 ms | **87 ms** | OK |
| 0.30 | 3.83 cm | 0.289 | 35 ms | 65 ms | **99 ms** | OK |

The plan says dv 0.2 costs 133 ms against a 120 ms budget, i.e. **infeasible**; on the measured
numbers it costs 87 ms against 128, i.e. **comfortable, and dv 0.3 also fits**. Verify this
arithmetic yourself before setting the acceptance dv — it is the difference between "redefine the
target" and "the target was always reachable".

**The hip-roll gain override is gone.** `bench_sysid.SERVO_GAIN` is empty. The four measurements that
justified giving those two joints a lower gain are still real but were read at an operating point
that no longer exists; re-derive before reinstating.

**P9 (real robot, 2026-08-05) says the steady-state shortfall is TORQUE, and it is 1.68–1.95× WORSE
weight-bearing than hung.** The gate hangs the robot, so everything Stage B validated is the *easier*
posture. A standing/catch-step task is the harder one. Budget for the servos being marginal:
a leg joint stalls when the supported CoM is 43–51 mm from its axis, and the leg is 133 mm long.

**RND is load-bearing.** It is the proposal's designated escape from 「站立不動」 and it now carries
the exploration load alone (the imitation reward that substituted for it is deleted). Treat its
weight as a Stage D axis, and change it **alone**, never alongside a reward-set change.

## Before reporting anything done

```bash
python -u scripts/track2_bench_table.py                  # frozen tables vs their sources
python -u scripts/track2_smoke.py --build                # then again with --hifi
python -u scripts/track2_actuator_gate.py --headless --num_envs 64   # must still read 11
git status --short -- source/PLEN_ISSAC/PLEN_ISSAC/tasks/direct/plen_issac   # must print nothing
```

---

## Notes for the operator (not part of the prompt)

- Nothing is committed. Everything from 2026-07-28 onward is uncommitted working tree.
- Stage D is the first stage that needs the GPU.
- The parallel UART task belongs to Track 1 and blocks Stage E, not Stage A–D.
- Still worth doing on the bench, in value order: **(a)** a 15°-only step sweep with many more
  repeats than the current 8–16, but ONLY if Stage C/D proves sensitive to small-amplitude fidelity;
  **(b)** P9 on the other eight channels (only CH5 and CH8 were run); **(c)** hand-measure the
  mechanical stops on `l_knee_l_shin`, `l_ankle_l_foot`, `r_knee_r_shin`, whose measured travel
  exceeds their URDF range.
- Two hardware hazards P9 surfaced, both still live: the PCA9685's logic supply is on the **servo
  rail** on this machine (the `VCC`–`V+` solder bridge must come off — a 5 V bus kills the MPU6050),
  and `arduino-app-cli app start` **recreates the container**, silently discarding calibration
  written to the container HOME.
