# Track 2 — the ordered runbook. READ THIS FIRST; you should need no other file.

**Version 2, written 2026-07-28.** Supersedes v1 (archived at `docs/track2/archive/TRACK2_PLAN_v1.md`).
v1's phase plan (T2-P0..P7) is **void** — see "Why v2 exists" below.

Work the stages **in order**. Each has a gate that must pass before the next begins. `TRACK2_LOG.md` is
the dated journal: every deviation from this file gets an entry there, and this file is edited only to
record a decision, never to rewrite history.

---

## 0. Operating rules — violating any of these has already cost this project a session

```bash
source ~/miniforge3/etc/profile.d/conda.sh && conda activate env_isaaclab
export TMPDIR=~/pip_tmp OMNI_KIT_ACCEPT_EULA=Y LD_LIBRARY_PATH=~/isaac_compat_libs:$LD_LIBRARY_PATH
cd /home/dynamix/ws/PLEN_ISAAC/.claude/worktrees/track2
export PYTHONPATH=$PWD/source/PLEN_ISSAC:$PYTHONPATH   # REQUIRED. The editable install points at the
                                                       # MAIN checkout; without this you silently
                                                       # train main-line code and never find out.
```

1. **`python -u` for every Isaac script.** Buffered stdout is swallowed at teardown, so a silent exit 0
   looks exactly like a silent failure.
2. **The GUI is the verdict, not the scalars.** This has overturned a scalar-based "pass" three times
   (v6–v9, Phase 7, and `model_3999` whose scalars all improved while the gait got worse). Every
   training stage ends with a non-headless run on `DISPLAY=:0` and the operator's verdict recorded
   **verbatim** in `TRACK2_LOG.md`.
3. **No GPU run without explicit operator go, and never two Isaac apps at once.** An Isaac app is
   ~3–4 GB; a 4096-env run holds ~4.7 GB of an 8 GB card. Running two has twice killed a session.
4. **Do not commit, do not push.** The operator curates history.
5. **4096 envs is mandatory for training.** At 1024 the task hits a false plateau; this cost a whole
   6000-iteration run.
6. **Additive-only.** Zero edits to `tasks/direct/plen_issac/`, or to anything under `scripts/` that is
   not a `track2_*` file. Track 2 lives in `tasks/direct/plen_track2/` and owns `real_urdf/`,
   `usd_real/`.
7. **Never `--resume` across a dimension or semantics change.**
8. **`--checkpoint` takes an ABSOLUTE PATH**, and `--load_run` is ignored entirely when it is given.
9. **The GUI runs at 0.18× real time** (headless too). Do not compare speed by eye without converting;
   use `--video` to play back at true rate.
10. `scripts/list_envs.py` cannot list PLEN ids (it filters on `"Template-"`). Use
    `scripts/track2_smoke.py`.

> **MERGE HAZARD.** Stage A1 archives the main line's stale root `.md` files into
> `docs/track2/archive/mainline_snapshot_2026-07-21/`. That move exists **only on branch
> `worktree-track2`**, and Track 1 is using `HANDOFF.md` and `PLAN.md` at the repo root *right now*.
> Merging this branch into `master` as-is would delete those paths from master. **Restore them before
> any merge, or merge selectively.**

---

## 1. Why v2 exists

The original research proposal (`研究計畫摘要表(C802).pdf`, §三.1) **predicted this project's failure
and prescribed the fix**:

> 由於此類低成本馬達存在顯著的齒輪背隙與控制死區，若單純依賴域隨機化來覆蓋這些高度非線性的物理誤差，
> 往往迫使策略為了避免跌倒而變得極度保守，導致機器人出現**原地踏步或顫抖**等無效動作，無法產生足夠的
> 動量來驅動機械結構。

All three symptoms are present and documented: the twitch (settled 2026-07-27 as the policy's own
output — it reproduces in sim with *ideal* actuators), the planted-feet shuffle that defeated every
pure-RL run, and "stiffen and ride it out" instead of a catch-step.

The proposal's two answers were an **actuator network** (§四.1b — an MLP trained on real
command-vs-response data, inserted between the ideal PD command and the applied torque; Hwangbo et al.
2019) and **RND intrinsic reward** (§四.3a — explicitly to escape the 「站立不動」 local optimum and to
encourage 抬腳跨越/大幅度擺臂). **The actuator net was never built.** RND *is* configured and active
(weight 0.3).

What was built instead, when pure RL failed, was a **workaround layer**: an open-loop reference gait
table, a residual action space, and a weight-8.0 gait-imitation reward. It produced forward walking,
but it papered over the actuator gap rather than closing it. The operator's own diagnosis:

> 訓練起來的 policy 影響很小，等於基本都是靠預設步態在走。他才無法學會跨步平衡。

A policy that only perturbs a fixed clock never has to *author* a step, so it cannot author a
catch-step either.

### Two independent bugs found 2026-07-27/28

**(a) The hip-roll wall.** The URDF capped abduction at 0.15 rad (8.6°) per leg — the direction a
lateral catch-step is made of — while the real joints travel ±0.6 rad (hand-measured, both stops) and
the policy commanded +0.714/−0.749. Both joints sat *at* the limit under full torque (0.180 Nm = the
effort limit) **100 % of every step**.

Capture-point arithmetic (mass 356 g, CoM 0.1419 m above the sole, ω = √(g/h) = 8.32 rad/s, hip-roll
axis to sole 0.1055 m):

| push dv | capture point needed | reach @ 0.15 rad | reach @ 0.55 rad |
|---|---|---|---|
| 0.20 m/s | 2.41 cm | **1.58 cm** | 5.51 cm |
| 0.30 m/s | 3.61 cm | **1.58 cm** | 5.51 cm |
| 0.35 m/s | 4.21 cm | **1.58 cm** | 5.51 cm |

**Fixed** — see §2.

**(b) The push curriculum never left its floor.** `plen_track2_env.py:466` divides
`common_step_counter` (which increments once per *policy step*) by `max_episode_length` (2000) where
the intended divisor is `num_steps_per_env` (24). **83× slow.** At 4000 PPO iterations the curriculum
scale is 0.317, so the dv peak actually applied was **0.111 m/s** while the acceptance probe pushed at
**0.2–0.3**. All four failed D15 runs were trained on a shove 2–3× smaller than the one they were
graded on. This also explains why v3's "lower the impulse" changed nothing — it moved 0.111 → 0.095.

**Consequence: the four D15 catch-step conclusions in the archived docs are VOID**, as are the
baselines `survival 0.828 / 0.719 / 0.625` and `lateral_step_m 0.0094–0.0120`. Do not compare against
them.

**The robot model is settled.** URDF, USD and the physical machine now agree, operator-verified by eye.
Do not spend time re-validating geometry.

> **PARTLY OVERTAKEN 2026-07-29 — by measurement, not by eye.** The bench's travel table
> (`bench_sysid.MEASURED_HALF_TRAVEL_RAD`) disagrees with the URDF on six joints, in both
> directions: the knees (±0.280) and ankle-foots (±0.380) are **2.3× and 1.9× tighter than the
> machine**, and the two hip rolls' adopted ±0.55 is **~20 % beyond what the servo actually
> reaches** (±0.464 / ±0.421, measured as where travel stops growing with the command). Nobody
> should re-measure geometry *by eye* — that part stands. But these are instrumented numbers and
> they have consequences: the tight joints cannot reproduce the bench's own step amplitudes, so
> four Stage B criteria are BLOCKED rather than judged, and the loose hip rolls mean the sim is
> stronger than the machine on exactly the axis the lateral catch-step uses. Fixing either needs a
> URDF edit **and a USD reconversion**; left undone deliberately.
>
> **SUPERSEDED AND SETTLED 2026-07-30 — T11, all sixteen axes** (`plen_rom_limits.json`, a
> **commanded-angle** measurement: no potentiometer, no ADC fit, so it does not carry the discount
> (1d) had to apply to the pot survey). The URDF is tighter than the machine on **all twelve leg
> joints**, by up to 0.77 rad. Worse, the hip rolls are not tight, they are **on the wrong side**:
> the URDF gives `r_hip_r_thigh` −0.15..+1.50 where the machine does **−0.524..+0.436**, and
> `l_hip_l_thigh` −1.50..+0.15 where the machine does **−0.436..+0.698**. The hip yaws, modelled
> symmetric ±1.57, are asymmetric on the machine and in opposite directions left to right. T11 also
> confirms the adopted ±0.55 hip roll is more than the machine has on three of its four ends.
>
> **No USD reconversion needed.** Applied at runtime as `cfg.rom_limit_override`
> (`"suggested"` = training, keeps T11's 0.05 rad margin; `"measured"` = the gate, reproduces the
> bench's own amplitudes; `None` = the old URDF). Tables live in `bench_sysid`
> (`MEASURED_TRAVEL_RAD`, `COMMAND_REACHABLE_RAD`, `ROM_REACH_RAD`, `ROM_LIMIT_RAD`,
> `ROM_PULSE_CLIPPED`, `ROM_SIGN_UNVERIFIED`). **All sixteen axes since 2026-07-30**, when the
> operator verified the four arm signs on the machine (all +1). Neither written table is the raw
> travel: several joints move further than the deploy path can **command** them (`r_knee_r_shin`
> travels to −2.18 rad, bottoms out at −1.5708 as a command), and a sim allowed the raw travel is
> stronger than the machine on something the robot can never be asked to do. `track2_bench_table`
> diffs the frozen tables against the JSON; `track2_smoke --build` checks the limits landed on the
> right joints **by name**. **CHANGES CHECKPOINT SEMANTICS** — a policy trained against the old
> walls balances against them.

---

## 2. Already done (2026-07-27/28, uncommitted, CPU-smoke green)

- **`source/PLEN_ISSAC/real_urdf/plen_real.urdf`** — Track-2-only robot description. `meshes` is a
  symlink to `../urdf/meshes` so the STLs are shared, not duplicated. Two changes, both on
  `r_hip_r_thigh` / `l_hip_l_thigh`: the servo box lowered **4 mm** (operator-measured; verified by FK
  diff — exactly 14 links from thigh down move −4.00 mm, x/y unchanged) and limits → symmetric
  **±0.55 rad**. The file header documents both.
- **`source/PLEN_ISSAC/usd_real/plen/plen.usd`** — converted via `scripts/tools/convert_urdf.py` with
  settings **identical** to the main line's `config.yaml` (verified by diff; only paths differ).
  Command used:
  ```bash
  python -u scripts/tools/convert_urdf.py $PWD/source/PLEN_ISSAC/real_urdf/plen_real.urdf \
      $PWD/source/PLEN_ISSAC/usd_real/plen/plen.usd \
      --joint-stiffness 2.0 --joint-damping 0.1 --headless
  ```
- **`assets_track2.py`** — `PLEN_CFG` points at the new USD; spawn z 0.16 → **0.164** (the lowered hip
  takes the sole 4 mm further down, so the old spawn would start the feet ~1 mm inside the ground).
- **`scripts/track2_smoke.py`** — isolation guard: Track 2's USD must differ from the main line's, the
  main line must still be `usd/plen/plen.usd`, spawn height must compensate. It caught a real path bug
  (`parents[5]` vs `parents[4]`) on its first run.
- **Probes** — `--joint_stats` and `--hip_roll_limit` added to `track2_residual_ab_probe.py`;
  `--hip_roll_limit` added to `track2_push_recovery_probe.py`.

Measured effect of the fix (same frozen checkpoint, **no retraining**):

| hip roll | before | after |
|---|---|---|
| `pos span` r / l | 0.404 / 0.392 | **0.805 / 0.793** |
| `sat frac` r / l | 1.00 / 1.00 | **0.31 / 0.55** |
| `|tau|mean` r / l | 0.1800 / 0.1800 | **0.079 / 0.123** |

Push survival collapsed 0.77 → 0.06, which is **expected** — the old policy balanced against the fake
wall — and is why everything must be retrained from scratch.

**Track 1 is untouched** and still uses `usd/plen/plen.usd`; its champion is on the physical robot.

---

## 3. Stage sequence

| stage | what | GPU? | gate |
|---|---|---|---|
| **A** | Docs consolidation, code purge, the two bug fixes, elbows fixed in URDF | no | ✅ **DONE 2026-07-28** — `SMOKE PASSED`, 93 checks, 16/72/132 |
| **B** | Actuator model **measured** from bench data (nothing is fitted any more) | no | 🔶 **2026-07-30 FINAL: 8 fail, 0 blocked** (from 23 at baseline). Solo gain 10/10 (bias +0.042), solo lag 9/10, rest 16/16. Adopted: T11 joint limits, uniform dead time, 5 ms rig latency, `servo_gain` 30 with hip rolls 20. Residual is four `t90` + two loaded speed + one lag — a STEP question, not a latency one. Friction, feedback lag and gear lash were each tested and rejected; see `TRACK2_LOG.md` |
| **C** | Reward function rewritten for standing balance | no | CPU assertions on every term |
| **D** | Train standing balance + lateral catch-step | **yes** | capture-point metrics + **GUI verdict** |
| **E** | Hardware validation, ending in first floor contact | no | operator's eye; blocked on UART |
| **F** | Walking | **yes** | GUI verdict |
| **∥** | UART downlink tail (track1 task, start now) | no | 3 min soak, `max_cmd_gap_ms` ≤ 50 |

---

## Stage A — consolidate, purge, fix

### A1. Documentation

Archive with `git mv` (history preserved — this is a snapshot, not a deletion):

| destination | files |
|---|---|
| `docs/track2/archive/` | `TRACK2_HANDOFF.md`, `TRACK2_SIM2REAL.md`, `TRACK2_PHASE1_DESIGN.md`, `TRACK2_PHASE2_DESIGN.md`, `TRACK2_CATCHSTEP_BRIEF.md` (v1 of this file is already there) |
| `docs/track2/archive/mainline_snapshot_2026-07-21/` | `HANDOFF.md`, `PLAN.md`, `PHASE7_DESIGN.md`, `PHASE8_DESIGN.md`, `PHASE8_PLAN.md`, `NOTES_INSTALL.md`, `GUI_GUIDE.md` |

Two deliberate exceptions: **`TRACK2_LOG.md` stays live** at the root (it is the dated journal — append
an entry marking the four D15 conclusions void and pointing here); **`README.md` stays** (repo front
door). Re-read the MERGE HAZARD in §0 before doing the second row.

**Gate:** `ls *.md` shows only `TRACK2_PLAN.md`, `TRACK2_LOG.md`, `README.md`; `git log --follow` still
reaches every archived file's history; `git -C ../track1 status` unchanged.

> **As executed, 2026-07-28.** Two corrections to this section:
> 1. Every file in the FIRST row is **untracked**, so `git mv` refuses them — they were moved with a
>    plain `mv`. `git log --follow` therefore only applies to the mainline-snapshot row, which was a
>    real `git mv` and whose history is intact (checked on `PLAN.md`). Track 1 status: unchanged.
> 2. A fourth root `.md` remains: **`NEXT_AGENT_PROMPT.md`**, the operator's own handoff-prompt file,
>    deliberately left in place. It is a live working file, not a superseded design document, and
>    filing it under `archive/` would be wrong. The gate's spirit — no stale design docs at the root
>    — holds.

### A2. Code purge — delete, do not disable

Leaving dead paths behind is how the next agent re-enables one by accident.

| remove | where |
|---|---|
| reference gait table, `_sample_ref`, `_build_gait_ref_table`, the `motions/` JSON dependency | `plen_track2_env.py:239-430` |
| `residual_mode`, `probe_zero_action`, `probe_zero_ref`, `_ref_amp_eff`, `amp`/`amp_eff`, `ref_amp_ramp_s` | env + cfg |
| RSI reset path (it spawns *on the reference*, which no longer exists) | `env.py:1151-1196` |
| gait clock (`_gait_phase`, its 2 sin/cos obs slots), `gait_cycle_time_s` | env + cfg + obs |
| `rew_gait_imitation`, `rew_joint_positions` (scored vs the reference), `rew_hip_yaw` (referenced to it), `rew_arm_posture`, `imitation_*`, the `ref_deviation` termination | env + cfg |
| `push_stand_recovery_amp`, `rew_push_step`, `rew_push_step_vel`, `push_step_outward_deadzone`, the `push_ok` forgiveness machinery | env + cfg |
| `_standing_mask` | env |
| `scripts/track2_arm_fk_probe.py`; the `--mode A/B` and `--arm_amp` paths of `track2_residual_ab_probe.py` | scripts |

**Keep:** the joint-list plumbing and the `CTRL_JOINT_NAMES` order contract; the delay / EMA / backlash
chain (Stage B replaces its *contents*, not its position); IMU and contact sensors; the push impulse
event; `--pin_air` and `--joint_stats`; the smoke gate and its isolation guard.

**Dimensions after the purge:** action **16**, observation **72** (3 cmd + 9 torso IMU + 3×16 joint +
12 foot IMU — the gait clock's 2 slots are gone), privileged 60 (28 fixed + 2×16), state **132**.
Update the three literals at `plen_track2_env_cfg.py:140-142` and the per-block constants at
`track2_smoke.py:82-89`; the smoke gate re-derives the joint-count part from the name lists
automatically.

> **As executed, 2026-07-28 — two things this list did not say, both forced by it:**
>
> 1. **The clock takes three more reward terms with it.** `rew_contact_state`, `rew_swing_contact`
>    and `rew_feet_clearance` are all defined against the clock's *target*-contact pattern, so they
>    cannot survive its deletion; `_target_contact_flags` is gone with them. `stance_feet_slip`
>    survives, re-gated on **actual** contact — strictly more correct (a foot really touching and
>    sliding is dragging, whatever a phase would have predicted), and the form Stage C keeps.
>    `feet_air_time` and `foot_placement` are not clock-derived and were left alone.
> 2. **The privileged block only stays at 28 fixed because of a substitution.** Two of those 28 were
>    the clock's target-contact flags. Rather than let the state width fall to 130 (contradicting
>    this plan) or freeze a constant into the critic's input, that slot now carries **each foot's
>    current air time [s]** — real privileged information for a balance task, same width.
> 3. Also deleted, not in the list but reference-derived: `rew_hip_yaw` (scored against the
>    reference's pelvic yaw) and the `knee_abs_err` telemetry. **`rew_hip_yaw` was the only guard
>    against the ±90° hip-yaw foot-splay exploit** — if that shape reappears in a Stage D GUI
>    verdict, re-add it scored against the DEFAULT pose, never against a reference.

### A3. Fixes

- **Curriculum divisor** (`env.py:466`): divide by `num_steps_per_env`, not `max_episode_length`. Log
  `Curriculum/push_scale` alongside `mean_cmd_scale` and assert it in the smoke gate.
- **`PLEN_CFG_HIFI` is broken** (`assets_track2.py:97-102`): it re-derives from the main line's
  `_PLEN_CFG` and overrides only `actuators` — no `spawn=`, no `init_state=` — so
  `PLEN-Track2-Flat-HiFi-v0` still loads the **old walled USD** and spawns at 0.16. Give it the same
  treatment as `PLEN_CFG`, and extend the isolation guard to cover it (it currently checks `PLEN_CFG`
  only).
- **Recovery window**: `push_recovery_window_steps = 25` carries a comment claiming "0.5 s at 50 Hz".
  The env runs at **100 Hz** (`decimation 10` × `sim.dt 1/1000`), so it is really 0.25 s. Derive
  whatever survives from Stage B's fitted dead time + rise time and log its length in seconds.

  > **Done, partly deferred.** Confirmed 100 Hz and 0.25 s; the comment is corrected and the length
  > is logged every reset as `Curriculum/push_window_s` (with `Curriculum/push_scale` beside it —
  > the divisor bug hid for four runs because that number was never plotted). The window's only
  > remaining job is the **privileged push observation**, since A2 deleted every reward and
  > termination it used to gate. The value stays 25 steps for now — a defensible bracket on the
  > bench numbers (dead time 40.5–96.3 ms + t90 120–197 ms) — and **Stage B re-derives it** from the
  > fitted response.
- **Elbows → fixed joints.** *(Done. One consumer the plan did not name: the main line's
  `PLEN_ARM_ACTUATOR_CFG.joint_names_expr` lists all six arm joints, and an actuator group whose
  expression cannot be resolved **aborts articulation setup** — so Track 2 now owns
  `PLEN_TRACK2_ARM_JOINT_NAMES` (4 joints) in `assets_track2.py`, and the gate asserts the cfg's
  `ARM_JOINT_NAMES` matches it. The forearm links survive the conversion, gate-checked.)*
  In `real_urdf/plen_real.urdf` change `re_servo_r_elbow` and
  `le_servo_l_elbow` to `type="fixed"` (drop `<limit>`/`<axis>`), re-run the conversion command from
  §2, and confirm the new USD. Operator decision: the two elbows are physically present but **unwired**
  and must be **completely immobile** so they cannot confound training. Fixed joints guarantee that
  with no gains to tune and no drift; the forearm's mass and inertia are still simulated
  (`merge_fixed_joints=false`), so only the compliance is idealised. `find_joints` will no longer
  return them — check every consumer of the joint-name lists.
- `entropy_coef` 0.0007 → **0.00075** (= 0.001 × 12/16). Arithmetic only; this parameter is solved and
  was never the limiter.
- **`ema_alpha` discrepancy**: the code has **0.6**; the proposal §四.5b specifies **0.8** (per
  Katayama, `q_cmd(t) = 0.8·q_cmd(t−1) + 0.2·a(t)`). Reconcile deliberately and record which won — it
  changes the command the servo actually receives.

  > **RECONCILED 2026-07-28 — 0.6 wins, 0.8 is not adopted.** They are different filters, not two
  > spellings of one: the proposal applies α once per **50 Hz** control step (τ ≈ 90 ms), the code
  > applies α=0.6 **ten times per policy step** at 1 kHz (0.6¹⁰ = 0.006 retention per 10 ms step,
  > τ ≈ 2 ms — about 45× faster). 0.6 stays because **the shipped robot runs exactly this chain**:
  > `deploy/plen_champion/pi5_run.py` (`ema_substeps=10`) and `deploy/HARDWARE_UNOQ.md`'s MCU rule
  > 「EMA 命令鏈（α=0.6，10 子步）要在 MCU 上重現」. Every bench number Stage B fits — the
  > `pos/cmd = 1.19` target included — was measured **through that chain**, so adopting 0.8 would put
  > the sim at odds with the machine that produced the data. If the gear-protection argument for a
  > slower filter is revisited: change the robot first, then re-collect the bench sweep, then the sim.

### A4. Gate

```bash
timeout 900 python -u scripts/track2_smoke.py --build --hifi --num_envs 4 --steps 200 --device cpu
```

Must assert: dims 16/72/132 auto-derived; `robot.num_joints == 16` and neither elbow name resolves;
HiFi isolation (USD path + spawn z); `_push_curriculum_scale` equals its analytic expectation; and a
grep-based check that **no symbol from the A2 purge list still resolves**, so a half-finished deletion
fails the gate rather than lurking.

> **PASSED 2026-07-28: `SMOKE PASSED — all checks green`, 93 checks, 0 failures.** Notes for whoever
> touches this gate next:
> - `--hifi` **skips the plain `--build` branch** (`if args_cli.build and not ... and not args_cli.hifi`),
>   so the single command in this section would have run the new articulation and curriculum
>   assertions on neither env. They are now in `robot_shape_checks()` / `push_curriculum_checks()`
>   and called from **both** branches. `--build` alone was re-run separately: 81 checks, 0 failures.
> - The purge scan **tokenizes** the sources and skips comments and strings, so the deliberate
>   "this was deleted and why" notes in the env and cfg do not trip it. It also fails on any
>   reference to `46_Walk_Forward` — the reference table's one external dependency.
> - `push_curriculum_steps_per_iter` (new cfg field, = 24) is what the divisor fix divides by; the
>   gate asserts it equals `PPORunnerCfg.num_steps_per_env`, since the env cannot import the agent
>   cfg without a circular import. **Change one and the gate fails until you change the other.**
> - Zero-action rollout: 0 terminations over 2 s on both envs — the robot stands at the default pose
>   with no policy at all.

---

## Stage B — the actuator network (proposal §四.1b)

The sim's chain — backlash deadband → slew limit → implicit PD — **can only lag**. Mean `pos/cmd` is
**0.77 in sim** against **1.19 measured on the robot**: real servos overshoot and ring on arrival, and
nothing in the current model can. Hand-tuning `armature`/damping to fake this is guesswork; the
proposal specifies the right answer and the bench data exists.

### Bench system-ID — the training data (T9, ten instrumented leg joints)

| joint | dead time ms | loaded speed rad/s | backlash rad | t10 ms | t90 ms |
|---|---|---|---|---|---|
| r_hip_r_thigh | 91.0 | 4.45 | 0.0547 | 5.3 | 163.5 |
| r_thigh_r_knee | 66.6 | 7.04 | 0.0468 | 20.2 | 130.0 |
| r_knee_r_shin | 73.7 | 6.05 | 0.0388 | 12.4 | 135.6 |
| r_shin_r_ankle | 63.8 | 5.65 | 0.0686 | 60.5 | 196.9 |
| r_ankle_r_foot | 63.4 | 9.13 | 0.0307 | 49.8 | 136.8 |
| l_hip_l_thigh | 84.7 | 4.69 | 0.0321 | 1.2 | 140.0 |
| l_thigh_l_knee | 56.7 | 5.17 | 0.0489 | 5.3 | 136.7 |
| l_knee_l_shin | 41.7 | 5.99 | 0.0345 | 5.4 | 142.7 |
| l_shin_l_ankle | 96.3 | 6.88 | 0.0372 | 16.8 | 120.1 |
| l_ankle_l_foot | 40.5 | 7.59 | 0.0260 | 69.1 | 174.8 |
| **range** | **40.5–96.3** | **4.45–9.13** | **0.026–0.069** | **1.2–69.1** | **120–197** |
| sim assumes | (delay model) | **10.47 no-load** | **0.0262** | — | — |

Source: the `sysid` block of each channel in `plen_pot_calibration.json`.

**These are fixed individual differences, not noise.** The sim draws every joint from one distribution
per env, so the policy can never learn "the right hip roll is always the slowest one". Condition the
net on a joint embedding (or train per-joint heads) and randomise around each joint's own centre,
spread ≈±40 % so the policy learns a tendency rather than one serial number. The 6 uninstrumented
joints (2 hip yaws + 4 shoulders) take the median with a **wider** spread, marked in code as guesses.

**Model:** an MLP mapping a short history of (position error, joint velocity, command) to applied
torque, inserted where the PD output is computed. It learns the response *shape* — dead time,
acceleration, and the arrival overshoot — instead of us asserting it. If the raw command/response
traces from the 2026-07-27 hung-up run were kept via `/api/obsrec`, use them; they are richer than the
summary statistics. Otherwise collect a fresh bench sweep — no GPU needed.

> **CORRECTION, 2026-07-28 — this paragraph's method is not available on this robot.** The textbook
> actuator net is supervised on *measured torque*: state history in, applied torque out. **This robot
> cannot produce that label** — no torque sensor, no current sense, and §1 of the archived
> SIM2REAL doc already lists output torque, stall torque, working current and rail sag as never
> measured. Fresh bench traces would give better *kinematic* references but still could not supervise
> a torque-output MLP. The fit therefore runs through the **closed loop against kinematic targets**
> either way, and fresh data is an improvement to that fit, not a precondition for it.
> No raw traces survive in any case: `plen_pot_calibration.json` holds summary statistics only, and
> the `/api/obsrec` capture was not kept.
>
> **What was built instead** (see `TRACK2_LOG.md` 2026-07-28): the servo's own closed loop — a rate
> command proportional to a dead-time-delayed position error, saturating at the joint's measured
> loaded speed, with the servo's position deadband and the gear lash as a play operator. Overshoot
> is then a *consequence* of the feedback lag rather than an assertion, which is the same property
> this paragraph wanted from the net. One free parameter per joint (`feedback_lag_s`), fitted against
> each joint's own measured `pos/cmd`; everything else in the model is measured. An MLP can distill
> this later if the proposal's letter matters, but it would be distilling a fitted model, not
> learning from data — say so if it is done.

### Also fix, from measured numbers

| field | from | to | why |
|---|---|---|---|
| `zoh_period_steps` | 2 (50 Hz) | **1** | firmware went to 100 Hz on 2026-07-27, all 12 channels written every tick |
| `quantization_rad` | 0.01 | **0.0043** | PCA9685 LSB at 100 Hz |
| `deadband_rad` | 0.0262 | **0.038** | bench median |
| transport delay | uniform 0–10 ms, drawn **once per episode** | per-step drop-out process resampled **within** the episode | the robot runs 26–42 ms with 74–111 ms spikes a few times a minute, and a spike is a **frame that did not arrive** (last command holds) — not a longer delay |
| `noise_imu_accel` | 4.0 m/s² uniform | the real noise floor | the current noise alone exceeds the robot's entire observed variation on that axis |
| torso/foot accel | Isaac's 1 ms velocity difference | **44 Hz low-pass, then clip ±2 g** | sim spans −80.5..125.1 m/s² where the robot spans 8.84..11.98; three of four foot-accel axes are already railed *while hung up* |
| foot gyro | — | clip at ±1000 °/s (17.45 rad/s) | measured peak 15.8 rad/s hung up — ~10 % headroom. Do **not** widen to ±2000; that means recalibration |
| `projected_gravity` noise | ±0.06 | **leave alone** | robot is ±0.006; sim being ~10× dirtier is the safe direction |

The delay change is a **model-structure** change, not a range change, and it is the one most likely to
reproduce the operator's 「走不完整」.

### Gate — policy-free

Stage A voids every checkpoint, so the gate must not need one. Drive the joints open-loop with a
recorded or synthetic command stream, hung at `--pin_air 0.30`, and compare against the robot:

| metric | now | target (measured) |
|---|---|---|
| ~~mean `pos/cmd`~~ | 0.77 | ~~**1.19 ± 0.10**~~ — **demoted to a diagnostic 2026-07-30, see below** |
| **solo gain, per joint** | — | **within 0.15 of the P2 sine sweep** ← THE criterion |
| **solo gain, mean bias** | — | **within ±0.10** — catches a systematic tracking bias |
| rest σ, every joint | 14° limit cycle | ≤ **0.0066 rad** (P6: the joints do not buzz) |
| `sat frac`, every joint | 1.00 on hip rolls | ≤ 0.50 |
| **solo total lag, per joint** | — | **within 20 % of `SINE_LAG_MS` at 0.8 Hz** ← replaced per-joint dead time |
| t90, loaded speed, per joint | — | within 20 % of the table above |
| ~~dead time, per joint~~ | — | ~~within 20 %~~ — diagnostic only; its own repeatability is worse than the tolerance |

**Trap:** `--pin_air 0.16` is **not hung up** — 0.16 m is standing height and the feet stay on the
floor. Use **0.30**.

**Limit of this gate, state it plainly:** everything here is measured **hung up**. Ground friction,
foot contact and rail sag under load remain unmeasured until the robot lands. Stage B's gate is
**necessary, not sufficient**.

> ### CORRECTION 2026-07-29 — the bench round landed, and it disputes this gate's own target
>
> Full detail in `TRACK2_LOG.md` (2026-07-29). Four things this section gets wrong now:
>
> **1. Nothing in the servo model is fitted any more.** `feedback_lag_s` was the one fitted number;
> it is measured two independent ways (step overshoot/arrival-speed, and the phase slope of a
> 0.3–4 Hz sine sweep), which agree within 3–24 % on eight of ten joints. Per joint it is
> `sine_total_lag_s − dead_time_s`. `servo_deadband_rad` is measured per joint too (0.0045–0.0185,
> median 0.0120) where this plan's model had one global 0.017 rad datasheet assumption.
>
> **2. `mean pos/cmd = 1.19 ± 0.10` is measuring the wrong thing, and the robot says so itself.**
> That number comes from the 2026-07-27 capture where a policy drove the **whole body at once** on
> a compliant harness. The 2026-07-29 sweep drove **one joint at a time** at ±30 ° — a *larger*
> amplitude than most gait spans — and measured a gain of **≤ 0.99 on every joint at every
> frequency**. A single MG90S on this robot does not overshoot; whatever pushes `pos/cmd` above 1
> during a gait is a whole-body effect a rigidly pinned sim cannot reproduce. The 2026-07-28 model
> hit 1.251 only by fitting per-joint lags 2–6× the measured ones, i.e. by putting a whole-body
> effect inside the actuator. **Recommendation: read this gate on the SOLO phase and demote 1.19 to
> a diagnostic.** Not done — it changes a gate criterion, so it is the operator's call, and the gate
> still reports FAILED on it.
>
> **3. Three of the numbers in the table above are superseded**, and one row was a modelling error:
> `deadband_rad` 0.038 → **0.0330**, `max_speed_rad_s` 6.023 → **6.560**, `servo_error_deadband_rad`
> 0.017 → **0.0120** (all measured medians). The error: the env subtracted the **deployment**
> transport midpoint (34 ms) from each bench dead time, but the bench rig is not the walk downlink —
> it is one RPC to the MCU. It now subtracts `BENCH_RIG_LATENCY_S = 10 ms`. **Total dead time in
> training therefore rises from ~40 ms to ~56–72 ms**, matching this plan's own control-loop budget,
> and it eats into the Stage D catch-step margin against 1/ω = 120 ms.
>
> **4. The gate is no longer one experiment.** It runs REST (against the robot's 30 s stationary
> hold — the joints do **not** buzz, and the sim's old limit cycle is what corrupted 2026-07-28's
> step numbers), STEP (the bench's own 4-amplitude × 2-direction protocol, one joint at a time,
> pooled by median — `t9_trace_report.py`'s `t90` is absolute and *contains* the dead time, which
> the old gate subtracted), SWING (whole-body, the 1.19 regime) and SOLO (one joint per env, the P2
> regime). A criterion that cannot be compared like-for-like is reported **BLOCKED**, never passed:
> six are, all traceable to the URDF-vs-machine travel disagreement in §1.
>
> ### OPERATOR DECISIONS 2026-07-30
>
> **1. SOLO is the criterion; `pos/cmd` is a diagnostic.** Adopted. The gate prints `pos/cmd` under
> `[DIAG]` and gates on the solo gain: ±0.15 per joint, plus ±0.10 on the mean bias so a systematic
> offset cannot hide behind eight individually-passing joints. The gate now also FAILS if the SOLO
> phase was skipped (`--num_envs < 16` or a sweep active) rather than passing quietly.
>
> **1b. The per-joint step dead time is replaced by the SINE TOTAL LAG** (operator, 2026-07-30).
> Measured in sim from the phase of the SOLO sweep's fundamental — same estimator as the report, no
> fitting. Read at **0.8 Hz**, *not* at the report's headline `≥1.5 Hz` median: at the P2 amplitude
> the peak commanded rate is 5.9 rad/s at 1.8 Hz against loaded speeds of 3.90–8.33, so the high
> rows are slew-saturated and their phase measures the speed cap. `bench_sysid.SINE_LAG_MS` carries
> the robot's lag per frequency for this reason.
>
> **It found a structural gap the amplitude criteria could not see.** The sim runs ~15–20 ms short
> of the robot's phase while matching its step response, and no `servo_gain` value fixes both:
> 60 → 8 fails (all lag), 45 → 6, 30 → 7 (lag improves, `t90` and loaded speed break). The real
> servo arrives as fast as the sim on a big step yet lags more on a small slow one — the signature
> of **friction**, which P8 bounded from below (six of ten joints did not move at all when limp) and
> which the sim guesses at `joint_friction_range = (0.003, 0.02)`. Recommended order: adopt uniform
> dead time (it alone pulls the sim's lag spread from 15.7–98.4 into 46–75 and halves the gain bias,
> with fewer parameters), then raise friction, and only then consider fitting the gain. Nothing
> adopted — both are gate flags (`--uniform_dead_time`, `--servo_gain`).
>
> **2. ~~The operator is re-measuring all sixteen axes' travel by hand.~~ DONE 2026-07-30** —
> `plen_rom_limits.json` / `.md`, T11, 16/16 axes, applied at runtime via `cfg.rom_limit_override`
> (see §1's SUPERSEDED note and `TRACK2_LOG.md`). It took **BLOCKED from 6 to 3** and, by unblocking
> 8 previously unjudgeable `t90`/loaded-speed criteria of which 6 fail, took the gate from 8 fails
> to 14. That is exposure, not regression: the old URDF was hiding them.
>
> One caveat carried forward, because T11 cannot see it: the app marks where a joint **stops
> following its command under its own motor**, so a shortfall against the hard mechanical stop —
> which would be a **torque** problem, not a geometry one — is not distinguishable in this data.
> `saturation_effort` / `effort_limit` / `torque_derate_range` remain guesses. One detached servo, a
> lever arm and a kitchen scale would settle it.
>
> **NEW BENCH TASK, and the only way to clear the last 3 BLOCKED criteria: re-sweep CH1, CH5 and
> CH7 at ±0.40 rad.** The P2 sine sweep used one amplitude, ±0.524 rad, for every channel, and T11
> shows those three joints only reach ±0.436 / ±0.489 / ±0.436. Their published gains (0.83 / 0.98 /
> 0.86) are **clipped commands, not tracking ratios** — clip alone predicts 0.83 / 0.93 / 0.83. No
> sim change can fix a measurement that ran into a stop.
>
> ### DECISION TABLE — every option against the current code, measured 2026-07-30 after T11
>
> Baseline = what ships today: `servo_gain` 60, **per-joint** dead time, **per-joint** servo
> deadband, joint friction **0** (the NOMINAL gate deletes the DR term and the USD's value is 0).
> All rows are one gate command, 64 envs, `--skip_hf`.
>
> **RESOLVED 2026-07-30 — three changes ADOPTED, gate 15 → 9, zero blocked.** Shipping now:
> `BENCH_RIG_LATENCY_S` **0.005** (settled from the two firmwares: the sysid rig runs 50 Hz PWM
> = median 10 ms of phase delay inside every published dead time, the deployed robot runs 100 Hz
> = 5 ms, and the sim models neither — so 5 ms comes off, not 10); **uniform command dead time**;
> `servo_gain` **30** globally and **20** on the two hip rolls (`bench_sysid.SERVO_GAIN`).
> Solo gain passes on all ten joints (bias +0.042), solo lag on nine, rest on sixteen; the
> residual 8 failures are four `t90`, two loaded speed and one lag. Details in
> `TRACK2_LOG.md`. The table below is the evidence those decisions were taken on and is kept as the
> record — its "current code" row is the pre-adoption state.
>
> All rows re-measured against the CLEAN re-swept reference rows (2026-07-30), **0 BLOCKED**.
>
> | # | option | fails | of which lag | gain bias | verdict |
> |---|---|---|---|---|---|
> | 0 | **current code** | **15** | 8 | +0.076 | — |
> | A | `--uniform_dead_time` | 14 | 8 | +0.078 | **adopt** |
> | R | `--rig_latency 0` | 13 | 7 | +0.079 | **settle this FIRST** |
> | A+C | `--uniform_dead_time --servo_gain 45` | 11 | 5 | +0.056 | after A and R |
> | **A+R** | `--uniform_dead_time --rig_latency 0` | **9** | 4 | +0.077 | **best free config** |
> | **A+R+C** | the above `--servo_gain 45` | **7** | **2** | +0.057 | best measured |
> | D | `--uniform_servo_deadband` | 16 | — | — | **reject** |
> | B | `--joint_friction 0.02` | **23** | 8 | +0.082 | **reject as a lever** |
> | B | `--joint_friction 0.05` | **31** | 8 | +0.278 | **reject** |
>
> **R — `BENCH_RIG_LATENCY_S` is the one parameter in the actuator model that is neither measured nor
> gated, and it is mine.** 0.010 s is my estimate (half a PWM frame at the bench rig's 50 Hz), and it
> is subtracted from every measured dead time before it becomes the sim's command delay. If the
> report's onset search already times from the MCU's command instant, the PWM frame is part of the
> servo's real dead time on the deploy path too and subtracting it double-counts. **Worth 5 of the 8
> lag failures when combined with A.** Settle it by reading `t9_trace_report.py`'s onset search — no
> robot time needed.
>
> **A (uniform dead time) is free**, and it is what lets a uniform +10 ms land evenly. The per-joint
> spread it removes is not signal: the same two hip rolls' measured dead time moved −51 and −59 ms
> between two sweeps of the same machine and the ordering inverted, and the report's own variance
> decomposition says per-joint lag identity is not separable from repeat noise.
>
> **C (fit `servo_gain`) still trades phase for step response** and must come last. After A and R the
> residual is concentrated in **two joints** rather than spread over eight — which is a different
> problem and may not want a global gain at all.
>
> **B is REJECTED as a lever, and the mechanism is CONFIRMED anyway.** The gate had never modelled
> friction (NOMINAL deletes `joint_parameters`; the USD's value is 0), so every earlier number was a
> frictionless joint. Pinning it: 0.02 leaves the lag essentially unchanged while collapsing loaded
> speed; 0.05 makes four joints' lag explode to 292–414 ms, which is stiction STALLING the joint, not
> adding phase. Also checked at 0.3 Hz, where the joint creeps: friction 0 vs 0.02 gives **identical**
> lag. Coulomb friction is a torque offset, and at 0.8 Hz / ±0.524 rad the joint peaks at 2.6 rad/s,
> far above breakaway. The operator's re-sweep independently confirms the PHYSICS is real — lag rises
> +16.4 / +4.7 / +20.7 ms at 0.3 Hz when the amplitude drops — but the sim reproduces only +1.1 / +2.2
> / +0.9 of it, and friction accounts for at most +0.7.
>
> **Also rejected: raising the feedback lag — it moves phase the WRONG WAY.** Re-deriving it at 0.8 Hz
> took `r_hip_r_thigh` from 42.4 to **23.8 ms** and blew loaded speed to 27.4 rad/s: staler feedback
> makes the loop see a larger error for longer, saturate, and arrive EARLIER. That is also what the
> 2026-07-28 fitted model's 2–6× lags were really buying — amplitude, not lag.
>
> **The residual is now two joints, not a scalar.** `r_hip_r_thigh` and `l_hip_l_thigh` are the only
> surviving lag failures at A+R+C, the only gain outlier, and the two with the huge
> amplitude-dependence. They are the axes carrying the most lateral gravity load on the harness, and
> the two Stage D's catch-step is made of. Treat it as a per-joint load/compliance property, not a
> global parameter.
>
> **Still no sim substitute:** `saturation_effort` / `effort_limit` / `torque_derate_range` need one
> detached servo on a lever arm with a kitchen scale.
>
> **Standing at the gate (2026-07-30, FINAL): 8 failed, ZERO blocked** — 1 sine-lag, 4 `t90`, 2 loaded speed. Solo gain passes on all ten. Both hip-roll phase failures were closed by the per-joint loop bandwidth in `bench_sysid.SERVO_GAIN`; gear lash was tested as the explanation first and refuted (`--backlash_scale 0` moves the lag by only 4.3 / 1.4 ms). Was 15 failed before the three changes were adopted; the superseded reading below described 8 sine-lag, 6
> `t90`/loaded-speed. Solo gain passes on all seven comparable joints; rest passes on all sixteen.
> The `t90` errors go **both ways** (sim slower on two knees, faster on two other joints), so they
> are not one scalar being wrong. The 3 blocked are the clipped P2 sweep above, not a sim question.
>
> *(Superseded reading, kept for the trail: before T11 the gate read 3 failed / 6 blocked, then
> 8 failed / 6 blocked once the criterion moved to the sine total lag.)*
>
> The three failures are per-joint dead time, +17 / −6 / +7 ms. The backlash-traversal explanation
> from 2026-07-29 was **tested and refuted** (it fixes one joint, doubles the error on one that is
> already too fast, and breaks seven that pass — see `TRACK2_LOG.md`). What they most likely are:
> noise. The same two joints' measured dead time moved **−51 and −59 ms** between the 2026-07-26 and
> 2026-07-29 sweeps of the same machine, and the joint ordering inverted; the report attributes that
> to the estimator. A ±20 % per-joint tolerance is therefore tighter than the quantity's own
> repeatability. **Open recommendation:** relax that criterion, or gate on the sine total lag
> (53–64 ms, near-uniform, two agreeing estimators) instead of the per-joint step dead time.

---

## Stage C — rewrite the reward function

Start from the proposal §四.4, which contains **no imitation term** — the reference gait was never part
of the design.

| proposal term | for the standing task |
|---|---|
| `r_lin = exp(−1000·(v_xy − v_cmd)²)`, w 1.5 | keep — at `v_cmd = 0` it *is* "stay put" |
| `r_ang = exp(−50·(ω_z − ω_cmd)²)`, w 1.0 | keep |
| base posture `g²_xy`, w −5.0 | keep — the core upright term |
| feet air time `T_air`, w 1.0 | **drop** — a 0.12 s catch-step scores *negative* against a 0.2 s threshold |
| foot lift `z_swing` | **not re-targeted** (2026-08-06) — Stage A already deleted `feet_clearance` outright, so there is nothing to re-target and this would be a NEW term. A standing robot should not lift its feet; `r_cp` already pays for PLANTING a foot outward, which requires lifting it; and a lift bonus is a second, farmable carrot of the shape v2 died on. Reconsider only if Stage D shows a foot dragging — and then gate it on actual contact, never on a phase |
| action rate `(a_t − a_{t−1})²` | keep — hardware protection, explicitly for gear/heat survival |
| action smoothness `(a_t − 2a_{t−1} + a_{t−2})²` | keep |

Keep the safety/geometry penalties that are not reference-derived: `feet_distance`, `knee_distance`,
`foot_knee_distance`, `stance_feet_slip`, `base_height`, `lin_vel_penalty`, `ang_vel_penalty`,
`joint_velocities/accelerations/torques`, `alive`, `termination`.

### The capture-point objective — never tried on this project

```
h     = CoM height above the support plane        (recomputed each step, not a constant)
omega = sqrt(g / h)
xi    = CoM_xy + v_CoM_xy / omega                 (instantaneous capture point)
S     = convex hull of the feet CURRENTLY IN CONTACT
r_cp  = -k * dist(xi, S)                          (dense; no window, no deadzone)
```

CoM must be the mass-weighted **`body_com_pos_w`**, not `root_pos_w` — at a 2.4 cm target the base
is a first-order error. **Corrected 2026-08-06:** this used to say `body_pos_w`, which in this
IsaacLab is an alias for `body_link_pos_w`, the link FRAME ORIGIN — every link's own centre of mass
is offset from it, so mass-weighting link origins is not the CoM either. Measured, base and CoM are
**17.0 mm** apart. Velocity needs no correction: `body_lin_vel_w` is already `body_com_lin_vel_w`.

**`S` has AREA.** Using the two foot origins as points makes it a zero-width segment and discards
the sole's own 41 × 63 mm, i.e. ±31.4 mm of lateral support — the same order of error, on the same
target. Each contacting foot contributes its four sole corners. The two sole boxes are **mirrored in
their own link frames** (`l_foot` x = +9.25 mm, `r_foot` x = −9.25 mm, because the two ankle joints
hand their child link different frame conventions); one shared constant is an 18.5 mm error on the
right foot.

Three properties, each aimed at a specific past failure:

- **No deadzone.** v1 died because its 0.035 m deadzone sat above the 0.012 m step the policy achieved,
  so the median env saw no gradient.
- **Cannot be farmed by fast foot motion.** v2 died paying for outward foot *velocity*: the term fired
  at 0.045 while net displacement stayed 0.003 m. Here a foot in the air contributes **nothing** to
  `S`; only a foot *in contact* shrinks the distance. Waving a foot pays zero.
- **Self-zeroes at rest**, so it is not a permanent negative offset.

### RND is load-bearing now

RND is configured and active (weight 0.3) and is the proposal's designated escape from 「站立不動」.
It was effectively substituted for by the imitation reward; with that gone it carries the exploration
load alone. Treat its weight as a **Stage D experiment axis** — but change it *alone*, never alongside
a reward-set change.

### Gate — DONE 2026-08-06, `scripts/track2_capture_point_gate.py`, 35/35

```bash
python -u scripts/track2_capture_point_gate.py                        # 28 checks, seconds, no Isaac
python -u scripts/track2_capture_point_gate.py --isaac --num_envs 64  # 35 checks
```

Every purged term's episode sum is exactly 0 over a 200-step rollout, and **before anything else**
the anti-farming check on synthetic input: `dist(ξ, S)` finite, monotone in the injected velocity,
and **unchanged when a foot is lifted without being replanted** — 21 airborne placements out to
30 cm, spread `0.000e+00 m`; planting the same foot pays 40.7 mm. That is v2's failure mode
reproduced and priced at exactly zero.

`capture_point.py` has **no Isaac imports**, which is why the argument is checked by construction
rather than inferred from a training curve. Monotonicity is structural: `ξ` is affine in the injected
velocity, so the support-function gaps are affine and their max is convex.

The gate also **re-derives the sole geometry from `plen_real.urdf`** — the same bargain `bench_sysid`
has with the bench report — and **measures `h` at the standing pose**, which is what corrected the
Stage D budget below.

---

## Stage D — train standing balance with a lateral catch-step

New additive gym id `PLEN-Track2-Stand-v0`. Commands pinned to zero; the push impulse event drives the
task. 4096 envs, from scratch, `entropy_coef` 0.00075.

`velocity_range` and the curriculum are set **after** the A3 counter fix, and **the acceptance dv must
never exceed the maximum trained dv** — that is exactly the mistake the broken counter caused, and
repeating it would waste a fifth run.

**Actuation budget — REWRITTEN 2026-08-06 against measured numbers. dv is the wrong knob.**

Reproduce the whole table with `python -u scripts/track2_capture_point_gate.py --isaac`, which
prints it from `bench_sysid` and measures `h` itself.

`h` is the **CoM** height, measured at the standing pose: **0.1450 m**. (`base_height_target = 0.16`
is the BASE, and the base sits 17.0 mm above the CoM — using it gives 1/ω = 128 ms, which is wrong.)
So ω = 8.225 rad/s and **1/ω = 121.6 ms**. Deploy transport is 34 ms.

| dv | capture pt | Δθ | `l_hip_l_thigh` t90 + transport | `r_hip_r_thigh` t90 + transport |
|---|---|---|---|---|
| 0.10 | 1.22 cm | 5.2° | 91.0 + 34 = **125.0 ms** | 101.5 + 34 = **135.5 ms** |
| 0.20 | 2.43 cm | 10.5° | **125.0 ms** | **135.5 ms** |
| 0.30 | 3.65 cm | 15.9° | **125.0 ms** | **135.5 ms** |

`STEP_T90_BY_AMP_MS` is command-instant to 90 % of travel and **already contains the dead time**, so
this is ONE measured number rather than two composed ones. Do **not** compose `Δθ/cap + dead +
transport` instead: the only cap available is `LARGE_AMP_SPEED_RAD_S`, measured at 60–90° where a cap
binds, and these steps are 5–16° where it does not. `bench_sysid` says so itself — *"a cap should be
fitted where a cap BINDS, not averaged with amplitudes where it never does."* Composing it that way
is what produced this table's previous version, and a "dv 0.2 costs 133 ms" verdict.

**The t90 column does not move between dv 0.10 and dv 0.30.** All three steps are ≤16°, so all land
in the same 15° cell. The budget is a fixed **125.0 ms latency floor** against 121.6 ms, and
shrinking dv buys none of it back. What moves it is **latency**: transport (the UART downlink tail,
already blocking Stage E) and the servo's own dead time. Redefining the target for a smaller dv band
does not help — there is no dv band where this closes.

Two qualifications, both printed by the gate:

* **1/ω is a divergence time constant, not a cliff.** Overrunning it means the step must be bigger,
  not that the robot has fallen. Read "OVER" as "the one-time-constant reading does not fit".
* **The sub-15° rows are extrapolated** — the bench never stepped below 15°, so those t90 values are
  an upper bound of unknown tightness. A **sub-15° step sweep** is the cheap measurement that would
  settle whether the floor is flat all the way down. One amplitude, no new rig.

`r_hip_r_thigh` is still the joint to watch, but with its Stage B numbers: **37.5 ms fitted pure
delay** and 7.35 rad/s at 60°, not the 91.0 ms / 4.45 rad/s this table used to quote.

### Acceptance

**REVISED 2026-08-07 — the dv in this table was wrong and the criterion asked for a non-optimal
behaviour.** At dv 0.2 the capture point stays inside the support polygon (measured half-width
46.7 mm against a 24 mm excursion), so `dist(ξ, S)` is identically 0 and standing firm is CORRECT;
demanding a 24 mm step there is demanding a worse policy. **A step is only required above
`dv_stand` = 0.409 m/s**, and only reachable below `dv_step` ≈ 0.56. Acceptance must be stated at a
dv inside that window — `velocity_range` is now ±0.50 for exactly this reason. `lateral_step_m` has
still never been measured on any checkpoint; do that before closing Stage D.

| metric | pass |
|---|---|
| `lateral_step_m` | ≥ the ξ excursion **for a dv inside 0.41–0.56**, not at dv 0.2 |
| `foot − CoM` lateral at plant | ≥ the ξ offset for that dv. **The probe currently reports `foot − base`, a different quantity** (`track2_push_recovery_probe.py:98-104`) — report both frames |
| time from impulse to swing-foot plant | ≤ the budget above |
| `sat frac` on both hip rolls during recovery | ≤ 0.5 — back at 1.0 means a *new* wall |
| survival | re-baselined, reported **with survivor counts** (an average over 5 of 64 is weak evidence and must look weak) |
| **GUI** | operator verdict, verbatim into `TRACK2_LOG.md`. The only test that counts |

**MEASURED 2026-08-07, and two of those rows are asking the wrong question.**
`scripts/track2_step_timing.py` produced the first `lateral_step_m` this project has ever had, on all
three latency variants, binned by planar |dv| and time-aligned to the impulse. In the 0.409–0.56
band: **14.0 / 16.0 / 19.8 mm** of step and a plant at **160 / 140 / 130 ms** for 34 / 17 / 0 ms of
transport, with hip-roll `sat frac` 0.00 everywhere. Full table in `TRACK2_LOG.md`.

* **Row 1 compares two origins.** The step is measured from where the foot started; the ξ excursion
  is measured from the CoM, and the support polygon already reaches 47–63 mm from the CoM *before*
  the step. A step shorter than the excursion can still recapture ξ, so `lateral_step_m ≥ excursion`
  is stricter than the physics. Use **`dist(ξ, S)`** — the quantity the reward optimises — or the
  signed **support-edge-minus-ξ margin at the plant**, both of which the script reports.
* **Row 3 is not survivable-vs-fatal.** At zero transport the plant lands at 130 ms against that
  variant's own 91.0 ms floor — 43 % over — and the policy still survives 94 % of one-second push
  windows. `1/ω` is a divergence time constant, and this table's own text says so.
* **Read `dist(ξ, S)` recapture with care**: "100 % of survivors got ξ back inside" is nearly
  tautological, because an env that does not recapture ξ falls and falling ends the event. The
  informative parts are the peak excursion and the comparison across variants.
* **Survival must say which survival.** The step-timing script reports survival PER 1-SECOND WINDOW
  AFTER ONE PUSH (63 / 92 / 94 %); the training logs report it per EPISODE over many pushes
  (8 / 23 / 47 %). Not the same measurement.

---

## Stage E — hardware validation

Blocking prerequisites, in order:

1. **UART soak ≤ 50 ms** (see the parallel track).
2. **Arm channel map and signs verified by eye**, T7-jog style. Never done, and unverifiable any other
   way — no arm has a potentiometer, and `plen_pot_calibration.json` carries `policy_joint_name: null`
   and an untested `sign: 1` for CH12–15. Confirm ±0.15 rad around the defaults (84° / 105° / 10° /
   165°) stays inside `CMD_CLAMP_DECI 900` and the 600–2400 µs window — two of those sit near a travel
   end.
3. **5 V rail measured under load** — the number that sets `torque_derate_range`, currently a guess at
   (0.8, 1.0). A meter on the servo 5 V terminal while moving is thirty seconds. (Do **not** use the
   `rail` telemetry field: mux C12 was never wired and its reading is harness crosstalk.)
4. **Deploy contract v3** written by a **new** `scripts/track2_dump_ref.py`. `scripts/rsl_rl/play.py`
   is a main-line file and off-limits, and its `--dump_ref` writes a 12-wide file from the main line's
   joint list.
5. **Sim-vs-robot re-comparison** — repeat the 25 s hung-up capture and confirm sim now reads ~1.19
   where the robot reads ~1.19. **This is the direct, measured-vs-measured test of whether Stage B
   worked**, and it costs one hung-up run.

Then the first ground contact as its own gated step. Order that worked for the walk test: servo power
OFF for the reflash → verify `raw_len` → `blockers []`, tick, uplink rate → servo power on → pots read
3500–10500 counts (0–6 counts on all ten means the 5 V rail is dead, **not** a pot fault) →
hand-wiggle every joint and watch the counts move (a static reading proves nothing) → zero command →
hold until `gravity` settles to (~0, ~0, −1) → operator confirms posture → harness slackened, not
removed → manual push. Operator present, hand on the power, UI STOP visible.

The push is uninstrumented — there is no way to measure dv on the robot — so **the hardware acceptance
is qualitative: the operator's eye.** Record on the floor what has never been measured: friction
behaviour, foot contact, and a fresh in-loop `/api/obsrec` capture (the existing one is hung-up only,
and torso gyro z was *wider* on the robot than in sim precisely because a hung robot can spin freely).

### DECISION RECORD — 2026-09-04: first ground contact happened, out of the prescribed order

**Ground contact was taken with prerequisite 1 (UART soak ≤ 50 ms) UNMET, deliberately.** During a
264 s continuous run `max_cmd_gap_ms` climbed 71 → 100 against the 150 ms watchdog with
**`watchdog_trips` 0 and `overruns` 7**. The tail is still unfixed and still on the list, but it did
not block ground contact, and holding the robot off the floor for it would have cost the finding
below. Prerequisites 2, 3 and 5 also remain unmet.

The policy on the robot was **Track 3 (no potentiometer input), not the Track 2 champion**, with the
potentiometer scan switched off entirely (`ovs=0`, new `potScanOn` firmware flag).

```
hands-off time-to-fall, four valid trials   0.40 / 4.41 / 7.09 / 9.43 s, median 5.75 s
Track 2 champion, same metric               under 5 s, eyes-verified as driven
=> a tie on the robot, and a tie in simulation as well (99.3/99.0 vs 97.7/99.5, and the
   between-arm gap is smaller than the control's own seed-to-seed spread)
```

**Operator's verdict, which is the acceptance criterion this stage names:**

> 在模擬中跨步時機器人會有一段時間是懸空的,但目前實體機器人是沒看到這事發生,雙腳基本上都是地上。
> 確實有左右腳輪流嘗試往前 or 往後跨步,但馬達速度很快,很像在溜冰時為了不跌倒快速左右腳輪替前後,
> 但終究會跌倒。也有可能是腳底材質是 PETG,沒有足夠的摩擦力給他支撐。

**The swing foot never clears the ground.** Two symptoms with two different causes — a foot that will
not lift is an actuator problem, a foot that slides is a friction problem, and no floor is slippery
enough to prevent a lift. Full treatment in `TRACK2_SIM2REAL.md` §1c.

**Still not done, and now the first job of the next session:** the in-loop `/api/obsrec` capture this
stage asks for. Take it as **commanded joint angle against potentiometer-measured angle**, and compute
lag and steady-state error — that is the direct test of whether the swing joints can keep up. It needs
`ovs=1`, which is safe here because Track 3's observation contains no joint block, so scanning changes
nothing the policy sees. Friction behaviour is likewise still unmeasured; sim randomises ground
friction over static 0.4–1.0 / dynamic 0.3–0.9 while PETG on a typical floor is roughly 0.3–0.45.

Evidence: `logs/stages/2026-09-04_track3_first_standing/`,
`logs/stages/2026-09-04_potscan_off_ab/`. Journal: `TRACK2_LOG.md`, 2026-08-21 → 2026-09-04.

---

## Stage F — walking

Warm-start from Stage D; dims match by construction. What changes is **cfg only**: the command
distribution opens up and the walking terms come back.

**The open bet, say it out loud in the log.** Pure-RL walking failed on this robot before (`60e892c`:
*"Stage-2 milestone: FORWARD WALKING via residual action space (v10)"* — every earlier run converged to
a planted-feet shuffle). The wager is that it failed because of the actuator gap the proposal named,
and that RND plus a faithful actuator net is the combination the proposal intended and that was never
actually tried together. **If Stage F stalls in the same shuffle, the reference gait is the fallback,
not a failure of the plan.**

Re-derive `feet_air_time_threshold` against the Stage-B actuator — 0.2 s may be wrong for a servo with
65 ms of dead time. Baselines: 12-DOF `mean_cmd_scale` peaks ~0.82 and ends 0.759, so **0.85 is not
reachable**; 0.78+ is baseline-class. Cap iterations ~700 past a warm start — **`--max_iterations` is
ADDITIVE on a resume, not absolute**.

**Unreconciled target speed:** the proposal targets **≥5 cm/s**; `TRACK2_PLAN.md` v1 targets 2–3 cm/s.
Decide and record which stands.

---

## Parallel track (no GPU) — the UART downlink tail

On the critical path for Stage E. Downlink gaps climb **74 ms at 25 s → 111 ms at 3 min** against a
150 ms watchdog, while the measured fall-rate cliff is **50–70 ms** (70 ms = broken gait, 90 ms =
walking backwards). A 16-joint downlink packet also grows from 53 bytes to roughly 60–67.

Fix is DMA receive or a FIFO threshold on the Zephyr UART. **Do not re-try** in-tick draining (measured
worse: gaps 7 → 23) or skipping the NOTIFY write_mutex (no difference). **Pass:** three-minute soak
with `max_cmd_gap_ms` never above 50.

---

## Reference data — measured on the robot, for comparison during retraining

All hung up. **The robot HAS been on the ground since 2026-09-04 (see the Stage E decision record),
but no reference capture was taken there yet** — the ground-truth numbers below are still hung-up
only, and the first job next session is the in-loop command-vs-measured capture on the floor.
Full detail in
`docs/track2/archive/TRACK2_SIM2REAL.md` §6.

**Control loop budget (walking):** policy 99 steps/s · ONNX inference 2.2–2.9 ms · sensor frame age
6–12 ms · MCU tick 8.3–8.6 ms · uplink 91–96 frames/s · command period 10 ms · PWM quantization ≤10 ms
· **transport total 26–42 ms**, tail 74 → 111 ms.

**Sensors:** pot noise floor 18–26 counts ≈ **0.006–0.008 rad**. Joint velocity has **no sensor** — it
is host-side differentiated and filtered from the pots, and an existing ablation showed that
substituting commands for joint velocity alone makes the robot walk backwards with ×150 falls. IMU
ranges are **settled**: accel ±2 g; gyro ±250 °/s torso, ±1000 °/s feet. Sim's `lin_acc_b` **includes
gravity**; the exported ONNX **contains the observation normalizer**, so the board feeds raw physical
units.

**Observation distribution, robot vs sim (p0.1..p99.9):**

| field | robot | sim |
|---|---|---|
| torso gravity z | −1.000 .. −0.994 | −1.041 .. −0.911 |
| torso gyro z | −2.50 .. 2.54 | −1.7 .. 1.6 |
| torso accel z | **8.84 .. 11.98** | **−80.5 .. 125.1** |
| foot accel | **pinned at ±19.613 (±2 g)** | right foot y to ±1513 (217 g) |

**Policy sensitivity to torso tilt** (`grav_x` → p2 command): +0.539→+0.860, +0.219→+0.636,
+0.105→+0.564, −0.224→+0.280. At `grav_x ≈ 0` the robot commands **+0.564** and sim upright commands
**+0.575** — the policy itself agrees across the boundary. Reproduce with
`scripts/rsl_rl/grav_tilt_sensitivity.py`; a large slope change after retraining means the behaviour
changed and is worth understanding.

Torso IMU is physically mounted **11.17° off**, already compensated host-side. Re-measure if the module
is ever moved.

---

## What NOT to do

- Do not evaluate the push probe above the maximum trained dv — that is the curriculum bug in a
  different costume.
- Do not compare anything to survival 0.828 / 0.719 / 0.625 or `lateral_step_m` 0.0094–0.0120. Void.
- Do not re-validate the robot geometry. URDF, USD and the machine agree; the operator confirmed it.
- Do not hand-tune `armature`/damping to fake overshoot. That is what the actuator net is for.
- Do not disable dead code instead of deleting it.
- Do not change the RND weight and the reward set in the same run.
- Do not re-tune `entropy_coef` beyond the 12/16 arithmetic. It is solved and was never the limiter.
- Do not treat a hung-up `pos/cmd` match as ground validation.
- Do not reduce `projected_gravity` noise, or widen foot gyros to ±2000 °/s (that means recalibration).
- Do not rebuild terrain, distillation or the TCN student before a policy has stood on the ground.
- Do not re-litigate, each already measured and dead: in-tick draining; skipping the NOTIFY
  write_mutex; backlash-alone or servo-speed-alone sweeps (both survive 2.8× and 1 rad/s); PWM
  frequency as a cause of the twitch (it is the policy's own output); the `rail` telemetry field
  (harness crosstalk).
- Do not run two Isaac apps. Do not commit or push.

### DECISION RECORD — 2026-09-04 evening: the acceptance metric was measuring the wrong thing

**`push_recovery_window_steps = 25` means every "survival %" this plan has quoted is
"did not fall within 0.25 s of a push", not "stood".** A robot that takes a shove, holds a quarter
second and topples two seconds later scored that push as survived. `n` in those tables counts push
events, not episodes.

Found by the operator watching the GUI ("我看 GUI 他常常跌倒啊"), not by any number — the third
time this project has been rescued that way, and the reason the rule in Stage 0 says the GUI and
the operator's eyes outrank every scalar.

**What this invalidates, and what it does not:**

* **Invalid:** any statement of the sim2real gap built on "sim survives 99 %" against the robot's
  hands-off seconds. The two are not the same measurement.
* **Invalid:** the 2026-09-04 friction sweep's conclusion. Its three conditions (trained
  randomisation, PETG 0.45/0.40, PETG 0.30/0.25) all read 99.2-99.5 % ALL and 100.0 % at
  `dv<=0.28`, but that is evidence the metric cannot see friction, not evidence friction is
  irrelevant.
* **Still valid:** every A/B in this plan that compared two arms *under the same metric*. A rank
  ordering between two policies measured the same way survives the metric being narrow. What does
  not survive is reading any of those percentages as "how long it stands".

**The metric is not being replaced, it is being supplemented.** Push-survival at 25 steps is a fine
question ("does a shove knock it straight over") and every historical comparison used it
consistently. Two additions:

* `scripts/track2_standtime.py` — no pushes at all, run to termination, report the distribution of
  seconds-to-fall. This is the number that belongs beside the robot's hands-off trials, and it had
  never been measured.
* `track2_survival_probe.py --window N` — the same push survival with a longer verdict window.
  `--window 300` is a 3 s verdict. **Numbers at different windows are not comparable**; the script
  says so when the window is overridden.

**Reference data, robot, 2026-09-04**, valid hands-off trials at `ovs=0`, no disturbance,
`cmd_gaps_over_wd = 0`:

```
0.40  1.41  1.59  1.91  2.77  4.41  7.09  9.43  10.02      median 2.77 s
```

Two properties of that list are themselves unexplained and should not be smoothed over: it spans
**25x**, and the trials that started straightest fell fastest. Simulation shows no comparable
variance, which means there is a randomness source in the real machine that is not modelled.

### DECISION RECORD — 2026-09-04 evening: Stage E's actuator-fidelity question is CLOSED

Stage B left this open in `actuators_hifi.py`: the sim applies the right stall torque, so either it
never demands enough torque to notice, or something other than stall torque limits the real machine.
Stage B could only measure top speed on a single large sweep (96 % of no-load) and could not
separate the two.

Measured on 2026-09-04 with one analysis on both sides — command angle against achieved angle at
100 Hz, scored by the same code:

```
                        gain (achieved / commanded)      lag
robot, hung, unloaded   0.744 and 0.795                  100 ms
robot, standing, loaded 0.684                            110 ms
sim,   standing, loaded 0.501                            100 ms
```

**Like for like, the simulation's actuator is the more pessimistic one and the lag matches.** No
retrain is justified on actuator fidelity, and Stage E should not queue one. The tooling
(`deploy/track3_trackrec_patch.py`, `deploy/track3_track_capture.py`,
`scripts/track2_track_sim.py`) is committed and re-runnable when the hardware changes.

Also closed: the "swing foot never clears the ground" gap that
`TRACK2_SIM2REAL.md` §1c named as highest priority on the morning of the same day. Measured over
1920 robot-seconds, the sim's own Stand policy lifts a foot a **median of 1.2 mm for 55 ms** and
clears 10 mm on 6.9 % of lift-offs. It does not take visible airborne steps either, so the robot
keeping both feet down is not a deviation. §1c is marked RETRACTED.

**Prerequisite still unmet, unchanged from the morning record:** the UART soak is not at
<= 50 ms; `max_cmd_gap_ms` reached 102 ms during a capture (self-inflicted, since fixed) and 90 ms
during the record 10.02 s trial, against a 150 ms watchdog.



### DECISION RECORD — 2026-09-05: COM offset is the first modelled cause of a hands-off fall

Two measurements settle the shape of the gap that the 2026-09-04 metric correction re-opened.

**Reference, default conditions, no pushes at all** (`track2_standtime.py`): 512 envs x 60 s =
30720 robot-seconds, **0 falls**, all 1536 episodes reached the 20 s cap. The sim does not fall on
its own. The robot's median hands-off trial is 2.77 s. That is the gap, stated in comparable units
for the first time.

**Window sensitivity, same policy and conditions:** ALL 99.2 % at a 0.25 s verdict window versus
**80.1 % at 3 s**. Direct empirical confirmation that the historical percentages measured
push-rejection, not standing.

**COM sweep at a 3 s window, with the forward direction as the control:**

```
判定窗一律 3 秒（--window 300），model_2499，2048 envs，PLEN-Track3-Stand-NoPot-v0
                              ALL              dv<=0.28（幾乎沒推，等同實機放手）
基準  重心隨機化 ±1cm        80.1%  n=10042    100.0%  n=2263
重心前移 2cm ← 對照組        83.0%  n=9730      98.3%  n=2216
重心後移 2cm（電池包方向）   62.5%  n=11159     90.1%  n=2414
重心後移 3cm                 45.2%  n=12591     64.9%  n=2812
```

**The control is what makes this a result rather than a distribution-violation truism.** Forward
2 cm is statistically indistinguishable from the randomised baseline despite being equally far
outside the trained +-1 cm range. Backward 2 cm is not. The failure is direction-specific, so the
cause is not "the COM left the trained set" but the backward direction itself -- consistent with the
support polygon being longer in front of the ankle than behind it (plausible, not yet verified).

`dv<=0.28` -- the band whose impulses are near zero, i.e. the sim's closest analogue to a hands-off
robot -- had been pinned at 100.0 % through every condition tried to date, including friction at
0.30/0.25 and the widened verdict window. **COM back 3 cm is the first condition to break it
(64.9 %).**

**Operator evidence the same night, not yet quantified:** a counterweight added to the front of the
real robot increased standing time "a lot". Seconds to be measured 2026-09-05. Direction agrees with
the sim; magnitude is unknown and no gap size may be computed from it until measured.

**Two remedies, decision deferred until that number exists:** ballast or moving the battery pack
(fast, same-day, leaves the distribution violation in place), versus widening the COM randomisation
range past the real offset and retraining (4096 envs, but deployment stops depending on ballast).
Track 2's walking gait moves the COM dynamically, so the second is likely mandatory there
regardless of what Track 3 needs.


### DECISION RECORD — 2026-09-05: dose-response on `rew_joint_velocities`, running

Operator's observation on the real machine: the feet skitter like ice-skating rather than taking
steps, and that jitter is a plausible source of the shaking. What is wanted is a fast but
**non-repeating** step, not a high-frequency tremor in place.

The reward ledger says the penalty that would price that behaviour is effectively free. From the
control run's final episode rewards: `joint_velocities` costs **-0.0093 against an alive stream of
+1.0741 -- 0.9 %**, while `joint_accelerations` costs -0.1789 and `stance_feet_slip` -0.3606. The
policy pays almost nothing for moving its joints fast.

**Design: one knob, two doses, and a zero-dose control that already exists.**

```
control (do not re-run)  rew_joint_velocities = -5.0e-4   2026-09-02_11-18-13/model_2499.pt
arm A   jv20x                                   -1.0e-2   20x
arm B   jv50x                                   -2.5e-2   50x
```

All three differ in exactly one number: same task (`PLEN-Track3-Stand-NoPot-v0`), same 4096 envs,
same seed 0, same 2500 iterations. Applied as a Hydra override, so **no code changed and no existing
checkpoint changes meaning**; the override was verified in the run's own `params/env.yaml`.

A dose-response on one knob rather than two different knobs, because lesson 5 of this plan is that an
A/B without a control reads backwards. Two doses plus a zero point answer both "does it help" and
"does it overshoot"; two confounded knobs answer neither.

**Dose sizing:** held behaviour constant, 20x would cost 0.186 and 50x 0.465 -- 17 % and 43 % of the
alive stream. 43 % is deliberately at the edge where a penalty starts deleting behaviour rather than
shaping it (`rew_lean_bias` pays 43 %; `rew_base_rotation = -60` straightened the torso by deleting
the catch step). If arm B collapses, that is itself the answer.

**Acceptance, in order:** GUI first, always. Then `n_touchdown` (control 11.57 per episode) should
fall -- **but falling to zero is a failure, not a success**, because it means the policy stopped
stepping to catch itself. Then `stance_feet_slip` (-0.3606). **`alive` and `termination` must be read
alongside**: less jitter but shorter standing is a loss. Finally `track2_standtime.py --push-scale 0`
and `track2_survival_probe.py --window 300` on all three points, against the control's 30720
robot-seconds with zero falls and ALL 80.1 %.

**If both arms lose**, the knob is wrong rather than the direction: move to
`rew_action_smoothness` (second difference, which prices oscillation without pricing net travel --
conceptually much closer to "fast but non-repeating"). Control value -0.004 costing -0.0742; start
at -0.02. It is not queued only because the 10-hour GPU grant fits two runs at 703 iterations/hour.
