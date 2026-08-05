# Track 2 running journal

Companion to `TRACK2_PLAN.md` (the plan is append-only after approval; this file is the running
record). One dated entry per session or per notable event. Every deviation from the plan gets an
entry here plus a one-line edit marker in the relevant design doc (plan, cross-phase risk
register).

Conventions:

- **Dates are absolute** (YYYY-MM-DD), never "yesterday"/"last run".
- Every training run gets: launch command, log path, run dir, gate readings at the stated
  iteration marks, final checkpoint path, and the **user's GUI verdict verbatim**.
- Machine facts (VRAM, timings) are marked dated -- they go stale.

---

## 2026-07-20 -- T2-P0 scaffold verified + gate script written

**State found at session start.** The `plen_track2` package already existed in the worktree,
untracked (created 2026-07-19, same session that committed `TRACK2_PLAN.md` @ `97a28e2`):
`__init__.py`, `plen_track2_env.py`, `plen_track2_env_cfg.py`, `assets_track2.py`, `agents/`,
`mdp/`. `TRACK2_LOG.md` (this file) and the gate script were missing.

**Clone-fidelity audit (D1).** Diffed every Track 2 file against its `plen_issac` original:

| File | Verdict |
|---|---|
| `plen_track2_env.py` | Code-identical to `plen_issac_env.py`; only comment trimming (tuning-history prose dropped) and `from ..plen_issac.actuators import apply_mg90s_proxy` (shared bit imported, not copied -- D1). |
| `plen_track2_env_cfg.py` | Every numeric constant identical. The only cfg constants present in `plen_issac_env_cfg.py` and absent here (`cmd_curriculum_frozen=True`, `cmd_curriculum_init=0.89`, `student_history_len=50`) belong to the main line's Distill/StudentFT **subclasses**, which have no Track 2 counterpart yet (stubs). |
| `agents/rsl_rl_ppo_cfg.py` | Hyperparameters identical (incl. `entropy_coef=0.002`, RND weight 0.3); comment trimming only. |
| `mdp/events.py` | Identical apart from docstring renames. |
| `assets_track2.py` | `PLEN_CFG.replace()` no-op passthrough, as specified for T2-P0. |

So `PLEN-Track2-Flat-v0` is a genuine behavioral clone of `PLEN-Flat-Direct-v0` at 12 DOF.

**Plan correction #1 -- the stated T2-P0 gate command does not work.**
`TRACK2_PLAN.md` (T2-P0 gate, and the verification block at the end) says
`python scripts/list_envs.py | grep Track2`. That script filters the gym registry on
`"Template-" in task_spec.id`, so it never prints **any** PLEN id, Track 2 or main line. It cannot
serve as the registration gate.

Replacement: **`scripts/track2_smoke.py`** (new file, additive -- no main-line script touched). It
launches the app headless and checks:

1. all four `PLEN-Track2-*` ids present in `gym.registry` (auto-discovery, no registry edit);
2. `action_space` equals the count of controlled joints from the cfg's own joint-name lists;
3. `observation_space` equals the obs-block sum `3 + 2 + 9 + 3*ndof + 12` (blocks written out
   individually so a dim error says *which* block is wrong);
4. `state_space` equals policy obs + privileged block, privileged = `28 + 2*ndof + height-scan`
   (the 28 fixed = root_lin_vel 3, gravity 3, push force 3, push torque 3, feet forces 6, contact
   flags 2, target-contact flags 2, added mass 1, COM disp 3, friction 1, restitution 1 --
   **counted from `_get_observations`, and note friction is 1-wide, not 2** as a plan-adjacent
   reading of recon fact #7 might suggest);
5. the three unimplemented cfgs still raise `NotImplementedError`;
6. `--build` (optional): instantiates the env on CPU, steps it, asserts the live obs/action tensor
   widths match the cfg and that obs/rewards stay finite.

These assertions are dimension-*derived*, not hardcoded -- they are written to stay valid through
T2-P1's 18-DOF bump (D5) and T2-P3's height scan.

**Gate result (2026-07-20, CPU, headless).** Checks 1-5: **all PASS** --
`action_space=12, legs=12, arms=0`; `observation_space=62` = expected 62;
`state_space=114` = expected 114 (priv=52). `--build` result: see next entry.

**Ops notes (dated 2026-07-20).**
- `python -u` is **required** for these scripts: with buffered stdout the Isaac app teardown
  swallows all `print` output (a plain run of `list_envs.py`/`track2_smoke.py` exits 0 printing
  nothing, which reads exactly like a silent failure).
- GPU is **occupied by the main line**: pid 16017, `train.py --task PLEN-Flat-StudentFT-v0
  --num_envs 1024 --max_iterations 4000 --resume --load_run 00_init` @ 4882 MiB of 8188 MiB. Per
  isolation contract #7, no Track 2 GPU run may start until that finishes and the user approves.
  All Track 2 work this session is CPU-only.

**Isolation check.** `git status` in the main checkout and in the `stage1-reward-rebalance`
worktree: untouched. Zero edits to any existing file; Track 2 remains additive-only.

---

## 2026-07-20 -- T2-P1 code complete (18 DOF), CPU-gated, NOT yet trained

All code for T2-P1 is in place and passes the smoke gate. **No GPU run has been launched** (the
main line owns the GPU; a launch also needs user go per session etiquette #5).

**What changed (all inside `plen_track2/`, still zero edits to main-line files).**

*D3 -- arm actuators* (`assets_track2.py`): the arm group is `.replace()`d from the main line's
lock-them-stiff gains (stiffness 50.0, damping 1.0) to the leg gains (20.0 / 0.05); effort and
velocity limits were already leg-identical. No URDF/USD change -- the arm joints were always
revolute and always simulated.

*D2 -- frozen action order*: `CTRL_JOINT_NAMES = LEG_JOINT_NAMES + ARM_JOINT_NAMES`, legs first.
`find_joints(..., preserve_order=True)` pins the articulation lookup to that order, and the smoke
test asserts the live env order equals the list -- this is the `deploy_ref.npz` v2 contract, so it
must never be reordered. Legs occupying `[0:12]` is what lets every leg-only consumer just slice.

*D5 -- dims*: action 18, policy obs 80 (`3 + 2 + 9 + 3*18 + 12`), privileged 64
(`28 + 2*18`), state 144. All three re-derived and asserted by `scripts/track2_smoke.py`, not
hardcoded by hand.

*D4 -- arm reference and authority*:
- Per-joint action scale replaces the scalar: legs 0.25 rad, arms 0.15 rad (`_action_scale_vec`,
  shape `(1, 18)`).
- The reference table is now `(160, 18)`. The arm columns are **synthesized from the legs**: each
  shoulder-pitch joint tracks the OPPOSITE-side hip-pitch column, mean-removed and renormalized to
  `ref_arm_swing_amp = 0.12` rad. Deriving it from the leg column instead of writing a fresh
  sinusoid makes the counter-swing exactly anti-phase to the same-side hip *by construction*, and
  keeps it anti-phase after `ref_sagittal_gain` / ankle-push-off reshaping (a hand-placed sinusoid
  would drift out of phase with the shaped leg reference). Smoke asserts |corr| > 0.95 against the
  source column; measured **-0.999** on both sides. Shoulder roll and elbow keep reference 0.
- Arm posture penalty `rew_arm_posture = -0.5`, quadratic.
- The joint-space penalties (position / velocity / acceleration / torque) now cover all 18 joints;
  an unpenalized arm is free angular momentum, i.e. the windmilling mode D4 warns about.
- The imitation reward and the reference-deviation termination stay **legs-only** (`[:, :12]`):
  the arm reference is our own construction, not PLEN2 ground truth, so scoring it would let the
  policy trade real gait fidelity for tracking something we invented -- and an arm must never be
  able to kill an episode.
- RSI now places all 18 joints on the reference, so a mid-gait start begins with the counter-swing
  already in phase.
- Arm gains are included in the actuator-gain DR (they are real servos now).

**Plan deviation #1 (D4, deliberate).** D4's letter says the arm posture penalty is "quadratic
from default". Implemented as quadratic **from the arm reference** (= default + amp-scaled
counter-swing) instead, mirroring how the legs' `rew_joint_positions` scores `|q - ref|` rather
than `|q - default|`. Scoring from default would have the penalty actively fight the counter-swing
we just added -- at weight -0.5 against a 0.12 rad swing that is a standing cost the policy can
only avoid by not swinging. D4's literal form is one flag away: `arm_posture_vs_default = True`,
which is also fallback rung 1 (with `ref_arm_swing_amp = 0.0`, `rew_arm_posture = -1.0`).

**Plan correction #2 -- arm-swing signs are MEASURED, not assumed.** The two shoulder-pitch axes
are mirror-opposite in the URDF (the same convention trap that forced the legs' two-pass FK
calibration), and the shoulder-vs-hip axis relationship is not derivable on paper. New probe
`scripts/track2_arm_fk_probe.py` holds the base static, writes each joint to +-0.12 rad, and reads
the hand/foot displacement along the torso's forward axis:

| joint | probe body | d(forward)/dq [m/rad] |
|---|---|---|
| `torso_r_shoulder` | `r_hand` | **+0.0742** |
| `torso_l_shoulder` | `l_hand` | **-0.0742** |
| `r_thigh_r_knee` (right hip pitch) | `r_foot` | **+0.0764** |
| `l_thigh_l_knee` (left hip pitch) | `l_foot` | **-0.0768** |

Each shoulder is axis-opposite to the hip it is driven from, so `ref_arm_swing_sign = (-1.0, -1.0)`
(order: right shoulder, left shoulder). This fixes the direction in *joint* space; whether it reads
as natural counter-swing is still the GUI verdict's call at the end of T2-P1. Re-run the probe
after any URDF or USD-conversion change. (Probe ops note: it prints its table and then hangs in
`simulation_app.close()`; run it under `timeout` and read the captured output.)

**Gate result (2026-07-20, CPU, headless, `--build --num_envs 4 --steps 5`): all 24 checks PASS.**
Live tensors `policy (4, 80)`, `critic (4, 144)`; controlled-joint order equals the D2 contract
list; reference table `(160, 18)`; arm reference confined to the shoulder-pitch columns at peak
0.12 rad; obs and rewards finite.

**Zero-action executability A/B (CPU, 8 envs x 800 steps = 8.0 s, same flags both sides).**
Zero action in residual mode means "track the reference open-loop", so this measures whether the
18-DOF reference is still executable, not how good any policy is.

| env | terminations |
|---|---|
| `PLEN-Track2-Flat-v0` (18 DOF, arms swinging) | **41** |
| `PLEN-Flat-Direct-v0` (12 DOF, main line) — control | **31** |

Same order of magnitude; both fall repeatedly, which is expected for an open-loop reference with
no balance corrections (that is exactly what the policy is trained to add). The ~30% gap is *not*
decisive at 8 envs and one seed, and it is **not** grounds to pre-emptively pull the D4 fallback --
but it is the number to re-read if the +300 gate shows arm destabilization. Run the control with
`scripts/track2_smoke.py --baseline` (own process: one simulation context per process).
Per the standing project rule, no velocity figure is quoted from these rollouts -- falling
contaminates them; only survival counts are used.

**Design doc**: `TRACK2_PHASE1_DESIGN.md` written (skeleton per `PHASE7_DESIGN.md`).

**Not done / next session.**
1. **GPU run, needs user go AND a free GPU**: from this worktree, with PYTHONPATH prepended,
   `python -u scripts/rsl_rl/train.py --task PLEN-Track2-Flat-v0 --headless --device cuda
   --num_envs 1024 --max_iterations 6000 --seed 0`, then verify `params/env.yaml` in the fresh run
   dir shows `action_space: 18` before trusting a single iteration (isolation contract #5).
   Gates: +300 alive-dominant / no NaN / `mean_cmd_scale` off its floor; +1500 reward rising,
   cmd_scale > 0.6; final cmd_scale >= 0.85 then GUI verdict (arms swing subtly, no windmilling).

---

## 2026-07-21 -- T2-P2 code complete (high-fidelity MG90S, D6), CPU-gated, NOT trained

T2-P1 was NOT launched this session: the GPU was busy with the main line the whole time
(`PLEN-Flat-StudentFT-v0 --resume`, pid 93987 then 113048), and isolation contract #7 forbids a
Track 2 GPU run alongside it. So this session built the next phase's code instead.

**Pre-flight re-check (2026-07-21, CPU).** `scripts/track2_smoke.py --build --num_envs 4 --steps 5`
on `PLEN-Track2-Flat-v0`: **24/24 PASS**, live tensors `policy (4, 80)` / `critic (4, 144)`, joint
order still equal to the D2 contract. T2-P1 code is unchanged and still green.

**What was built (D6).** All inside `plen_track2/`; still zero edits to any main-line file.

| File | Change |
|---|---|
| `actuators_hifi.py` (new) | `MG90S_PARAMS` -- the single source of truth D6 asks for, so Phase 5b's bench system-ID is a one-file swap. Plus `quantize_targets`, `apply_zero_order_hold`, and `apply_mg90s_backlash` (the shared proxy's operator with a per-env deadband TENSOR; the shared file is imported elsewhere and never edited). |
| `assets_track2.py` | `PLEN_CFG_HIFI`: `DCMotorCfg` for all 18 joints (saturation 0.19 / cap 0.18 / no-load 11.0 rad/s, armature 2e-5), replacing the implicit clip-at-effort-limit model. `effort_limit_sim` set to the saturation value so the SIM never binds tighter than the actuator model. |
| `plen_track2_env_cfg.py` | `mg90s_hifi` flag (OFF on `PlenTrack2EnvCfg`) + `hifi: Mg90sHiFiCfg`; new `HiFiEventCfg` (joint-friction DR + torque-derate DR on top of the T2-P1 set) and `PlenTrack2HiFiEnvCfg` (hi-fi asset, delay 0-30 ms). |
| `plen_track2_env.py` | Command path: quantize -> 50 Hz zero-order hold (per-env frame phase) before the delay/EMA chain; per-env randomized backlash downstream. Reset seeds the servo register with the (quantized) spawn pose. All of it behind `if self.cfg.mg90s_hifi`, so the T2-P1 path is byte-identical. |
| `mdp/events.py` | `randomize_torque_derate` -- battery sag on the DC motor's continuous torque cap, with the corner velocity recomputed; snapshots the nominal cap so repeated resets cannot compound the derate to zero. Stock `randomize_actuator_gains` covers stiffness/damping only. |
| `scripts/track2_smoke.py` | `--hifi` mode: 29 checks (see below) + a shared `[PROBE:*]` ringing line. |

**Plan deviation #2 -- a 5th task ID.** `TRACK2_PLAN.md` lists 4 task IDs; T2-P2 adds
`PLEN-Track2-Flat-HiFi-v0` rather than flipping a flag on `PLEN-Track2-Flat-v0`. Reason: a flag
flip would silently redefine what the T2-P1 id means, so the T2-P1 result would stop being
reproducible the moment T2-P2 landed. Dims are identical either way, which is what keeps D5's
warm-start legal.

**Plan deviation #3 -- joint-friction units.** D6 specifies joint friction DR as (0.003, 0.02) Nm.
Isaac Lab's `randomize_joint_parameters` sets PhysX's *unitless* joint friction coefficient, not a
torque. The numeric range is kept and reinterpreted as that coefficient; Phase 5b's bench data is
what makes it physical either way. Noted in `MG90S_PARAMS.joint_friction_range`'s docstring.

**Design decision -- privileged obs deliberately NOT extended.** Torque derate / joint friction /
deadband are not added to the critic block, so T2-P2 keeps action 18 / obs 80 / state 144 and can
warm-start from the T2-P1 checkpoint (D5's one sanctioned exception). Adding a privileged slot
would forfeit that; it can be revisited if the sag DR proves unlearnable blind.

**Gate result (2026-07-21, CPU, headless, `--hifi --num_envs 8 --steps 60`): 29/29 PASS.**
Dims identical to T2-P1; `mg90s_hifi` off on the T2-P1 cfg; both actuator groups `DCMotor`, 18/18
joints covered, armature 2e-5 in the sim, stall > continuous cap; derate in (0.8, 1.0) and still in
range after repeated resets; per-env deadband in (0.5, 1.5) x nominal; <= 1 command update per 2
policy steps (+1 per reset) and never frozen; every commanded angle on the 0.01 rad grid on every
step; obs/rewards finite.

Two checks were tightened after they failed for the right reason -- worth recording, since both
were real seams rather than test noise:
1. *Quantization* initially failed because RSI reset seeded the servo register with an off-grid
   spawn pose. Fixed in the env (the register can only hold a value the driver can express), not
   in the test.
2. *Zero-order hold* initially failed at 21 updates against a 20-update budget: a reset legitimately
   re-seeds the register. The budget is now `ceil(steps/period) + resets`.

**NOT DONE -- ringing probe (T2-P2's pre-GPU kill-condition gate).** Explicit PD at dt=1 ms can
ring where the implicit solver did not. Both sides (8 envs x 800 steps, zero action) were launched
IN PARALLEL on CPU and the machine ran out of resources -- killed before printing. **Machine facts
(dated 2026-07-21): disk 95% full (4.4 GB free on `/`), RAM 14 GB total with the main-line 1024-env
run holding ~9 GB.** An Isaac CPU app is ~3-4 GB, so two at once does not fit. Re-run them ONE AT A
TIME:
```bash
python -u scripts/track2_smoke.py --build --num_envs 8 --steps 800 --device cpu   # T2-P1 side
python -u scripts/track2_smoke.py --hifi  --num_envs 8 --steps 800 --device cpu   # T2-P2 side
```
and compare the two `[PROBE:*]` lines. A hi-fi peak |joint_vel| far above the T2-P1 peak is the
ringing signature -> halve `MG90S_PARAMS.damping` and re-probe BEFORE burning GPU hours. Do not
touch `stiffness` first (see the empirical note in `plen_issac/assets/plen.py`).

**Disk pressure (dated 2026-07-21) -- not acted on, needs the user's call.** `/` is at 95%, and the
live main-line run keeps writing 5.7 MB checkpoints. Largest: `miniforge3` 21 GB (Isaac, untouchable),
`stage1-reward-rebalance/logs` 9.2 GB (`plen_teacher` 6.8 GB, `plen_student_ft` 1.8 GB, `plen_student`
0.6 GB), `~/.cache` 4.2 GB (Isaac shader cache, regenerates). Most of `plen_teacher` is dead runs
from 2026-07-10..17; the champions to keep are teacher v13 `2026-07-17_21-28-46/model_8400.pt`,
student v2 `2026-07-18_21-53-41/model_1799.pt`, FT v3 `2026-07-20_03-03-32/model_1800.pt`.
No deletion performed -- these are the user's experiment history.

**Isolation check.** `git status` in the main checkout and in the `stage1-reward-rebalance`
worktree: untouched. Track 2 remains additive-only.

**Next session.** 1) free disk / wait for the main-line run to end; 2) run the two ringing probes
one at a time; 3) with user go + free GPU, launch T2-P1 (`PLEN-Track2-Flat-v0`, 6000 iters) --
T2-P2 warm-starts from ITS final checkpoint, so T2-P1 must train first.

---

## 2026-07-21 -- housekeeping: cache cleared, champion archived, GPU launch deferred (user directive)

Not a Track 2 code change; recorded here because it changes the machine facts the next session
inherits.

**Cache cleared (user go).** Deleted `~/.cache/pip` (3.0 GB), `~/.cache/tracker3` (714 MB),
`~/.cache/thumbnails` (25 MB) -- all regenerate on demand. Disk `/` went **95% -> 88%, 4.4 GB ->
9.7 GB free**. `~/.cache/ov` (386 MB, Isaac shader cache) was deliberately NOT cleared: a
main-line GPU run was live and using it. Clear it later if more room is needed -- the only cost is
a slower next Isaac start.

**Champion archived** to `PLEN_ISAAC/logs/stages/phase8_student_ft_v3/` (169 MB), following the
existing archive convention (whole run dir + `params/` + `exported/` + `git/` + a `README.md`, and
an index entry in `logs/stages/README.md`). Source: `plen_student_ft/2026-07-20_03-03-32` in the
`stage1-reward-rebalance` worktree; champion checkpoint `model_1800.pt`; code commit `7b72cac`.
**Copied, not moved** -- that is what the convention says ("copied here so successful-stage progress
survives worktree cleanup") and it keeps every existing `--resume`/`--load_run` path working.
Its two upstream runs (teacher v13 `model_8400.pt`, student v2 `model_1799.pt`) are still
unarchived and exist only in that worktree's `logs/`. While there, the index entry for
`stage2_walking_v2` (archived 2026-07-17, never indexed) was filled in.

Nothing was deleted from `logs/rsl_rl` -- the dead `plen_teacher` runs (~4-5 GB of 2026-07-10..17
experiments) are still there, untouched, pending a separate user call.

**GPU: deferred by user directive.** T2-P1 is NOT launched this session ("run gpu later"). Nothing
about the code changes as a result -- when the GPU frees up, the launch recipe in
`TRACK2_HANDOFF.md` Sec. 2 is still exactly right.

**No commit** (user directive; user curates history manually). Everything Track 2 remains untracked
on branch `worktree-track2`.

---

## 2026-07-21 -- D15 decided (chat only, NO code changed): push DR must become an impulse

User proposal: raise `push_robot.force_range` in `plen_track2_env_cfg.py:103` from ±0.2 N to
±0.5–0.9 N so the policy learns **stepping recovery**. Discussed, and the answer changed on reading
the implementation. Nothing was edited — this entry + `TRACK2_PLAN.md` §Amendments A1 are the
whole deliverable of that discussion.

**Why the naive raise fails.** `mdp/events.py:108 push_robot_and_track` applies a *persistent*
external force ("holds until the next resample", 2–5 s). A constant force is a side-wind, not a
push: its optimal response is a static lean. Raising it teaches leaning harder, never stepping.

**Why 0.9 N specifically is dangerous as a sustained value.** The robot is **0.36 kg** (mass-model
correction, `plen_issac_env_cfg.py:27-31`), not the ~1.5 kg the original USD reported. 0.9 N is
therefore 2.5 m/s² = **0.25 g** held for seconds ≈ a permanent 14° side-slope, stacked on top of
T2-P3's 5–15° terrain. Reference points: main line runs 0.1 N, Track 2 already runs 0.2 N
(0.057 g), the paper's Table IV value is 0.3 N.

**But 0.9 N is a good *impulse* peak.** Δv = F·Δt/m ⇒ 0.9 N × 0.08 s = 0.2 m/s on 0.36 kg. So the
user's number survives — as a peak inside a short hold window, not as a 2–5 s bias.

**Decision (full text in `TRACK2_PLAN.md` §Amendments A1, owner phase T2-P4)**: (1) make the
disturbance transient — velocity impulse Δv 0.10→0.35 m/s preferred, or a bounded 0.05–0.15 s force
hold; (2) keep `_push_force_b`/`_push_torque_b` 3-wide and **zero them when the push ends** — same
width means no dim change and no forced from-scratch retrain; (3) curriculum-ramp the peak
0.2→0.6 N-equivalent, 0.9 only in the distribution tail; (4) relax foot-placement/lateral/symmetry
penalties and the ref-deviation termination during the push +0.5 s, or the catch-step gets punished.

**Acceptance evidence is a foot placement, not a reward curve**: after a lateral impulse the next
foot placement must move outward in the push direction within ~1 s. Torso tilt with an unchanged
stride = still leaning = decision failed.

**Scheduling**: T2-P4, deliberately *not* before T2-P1/T2-P2 — changing the DR distribution now
would confound the 18-DOF baseline and the MG90S A/B, both magnitude-sensitive.

---

## 2026-07-21 -- T2-P1 FIRST GPU RUN (18 DOF, flat) -- final gate FAILED, plateau at cmd_scale 0.43

Run: `logs/rsl_rl/plen_teacher/2026-07-21_17-26-43`, `PLEN-Track2-Flat-v0`, 1024 envs, 6000 iters,
seed 0, 10622 s (2.95 h) on the 8 GB card (2954 MiB peak). Launched after the CPU smoke re-passed
(`SMOKE PASSED -- all checks green`); `params/env.yaml` verified `action_space: 18,
observation_space: 80, state_space: 144` -- not stale main-line code.

**Result: final gate FAILED.** `Curriculum/mean_cmd_scale` ended at **0.430** (gate: >= 0.85).
The curve rises then flattens hard:

| iter | 500 | 1000 | 1500 | 2000 | 2500 | 3000 | 4000 | 5000 | 5999 |
|---|---|---|---|---|---|---|---|---|---|
| cmd_scale | 0.068 | 0.118 | 0.212 | 0.314 | 0.368 | 0.407 | 0.425 | 0.439 | 0.430 |

Iters 3000->6000 bought +0.023. Mean episode length never exceeded ~460 and ended at 302.

**The arms are not the cause.** `Episode_Reward/arm_posture` stayed in [-0.03, -0.015] all run --
the leash never pulled hard -- and `arm_swing_abs` *collapsed* on its own (0.069 @1500 -> 0.019
@3000 -> 0.040 @5999) against a 0.12 rad reference. The policy chose to hold the arms still. So the
D4 fallback ladder (which assumes the arm reward is destabilizing training) targets a mechanism
that did not fire here; running ladder step 1 would mostly formalize what the policy already did.

### Two comparison traps hit during this run -- do not repeat

1. **Never compare iteration-wise against the 12-DOF baseline.** The from-scratch 12-DOF teacher
   ran **4096 envs**; the handoff's T2 launch
   recipe is **1024**. Iteration-for-iteration the baseline sees 4x the samples. Aligned by
   env-steps (T2 iter N ~ baseline iter N/4), T2 was *ahead* through 73.7M steps:

   | env-steps | base12 iter / cmd_scale | T2 iter / cmd_scale |
   |---|---|---|
   | 12.3M | 125 / 0.050 | 500 / 0.068 |
   | 36.9M | 375 / 0.091 | 1500 / 0.212 |
   | 49.2M | 500 / 0.121 | 2000 / 0.314 |
   | 73.7M | 750 / 0.218 | 3000 / **0.407** |

   A kill decision was nearly taken at iter 3000 on the invalid iteration-wise read. It was wrong
   then; the run still failed later, but for the plateau, not for being behind.
   **`TRACK2_HANDOFF.md` Sec. 3's gate numbers (+1500 => cmd_scale > 0.6) are calibrated on the
   4096-env baseline while Sec. 2 launches 1024 envs -- the two sections contradict each other.**
   Either restate the gates in env-steps or launch at 4096 envs.

2. **The arm actuator gains are NOT a regression.** `diff`ing the two `env.yaml`s shows the second
   actuator group at `stiffness 50.0 / damping 1.0` (baseline) vs `20.0 / 0.05` (T2). That group is
   the arms, which the main line locked stiff at the zero pose because they were undriven; T2
   drives them, so it re-`replace()`s them to the leg gains. Deliberate, documented in
   `assets_track2.py`. **Both runs' leg gains are identical (20.0 / 0.05).**

### Doc bug found

`TRACK2_HANDOFF.md` Sec. 3's play command passes `--checkpoint model_<N>.pt`. `play.py:158` feeds
`--checkpoint` straight to `retrieve_file_path()`, so a bare filename raises
`FileNotFoundError: Unable to find the file: model_5999.pt`. Pass the **absolute path**, and note
`--load_run` is ignored entirely when `--checkpoint` is given.

### Open question for the next attempt (not yet decided)

Plateau at ~0.43 with short episodes = the policy is trading survival against command tracking and
finding no better operating point. Candidates, cheapest first: (a) raise `num_envs` to 4096 to
match the baseline's batch (the one known difference from a config that *did* reach 0.89); (b)
inspect `cmd_curriculum_up`/`_down` (1.25 / 0.9) -- with a high termination rate the down-steps may
be cancelling the up-steps; (c) only then the D4 ladder. GUI verdict on `model_5999.pt` pending.

## 2026-07-22 -- OPEN QUESTION (user-raised): is the residual action space hiding a policy that never learned to walk?

User's concern, verbatim in intent: *residual training is faster, but the robot may not have fully
learned to "walk"* -- it may be riding the open-loop reference. Recorded here for a decision
**before T2-P3**; no code changed, `residual_mode` stays `True` for T2-P1/T2-P2.

**Why residual is here at all.** `plen_track2_env_cfg.py:288`, inherited from the main line's v10
milestone (`60e892c`, "FORWARD WALKING via residual action space"). Target =
`default + amp_eff*ref(phase) + action_scale*action` (legs `action_scale` 0.25 rad, arms 0.15).
Learning absolute joint targets from scratch never produced forward travel on this robot; residual
is what unlocked it. Dropping it is not a free choice.

**Evidence from T2-P1 that the concern is real, not hypothetical:**
1. *The policy leans on the reference and stops contributing.* `arm_swing_abs` decayed 0.069 @1500
   -> 0.019 @3000 against a 0.12 rad reference: the arm residual went to ~nothing and the arms sat
   whereever the (weak) reference put them -- exactly the GUI verdict "both arms frozen pointing
   left-rear, no swing". Same shape on the legs: `feet_clearance` peaked at 0.0024 (12-DOF baseline
   0.0227), i.e. foot lift is whatever the reference supplies, and the GUI verdict was "stiff
   joints, no clear foot lift".
2. *The ceiling is the reference's quality.* With +-0.25 rad of authority the policy cannot change
   stride length, step frequency, or contact timing -- only nudge around a fixed trajectory.
3. *Phase is clock-driven, not state-driven* -- the load-bearing objection. Real gait recovery
   needs phase modulation (delay swing, land early) in response to the body's actual state. A clock
   reference ignores the body and the residual cannot re-time it. **This is the wall T2-P3 (5-15
   deg slopes) and D15 (push -> catch-step) will hit**: pushed, the robot leans instead of stepping,
   which is precisely the static-lean failure D15 was written to avoid.

**Cheap decisive measurement -- no retraining, two `play.py` runs on the v2 checkpoint:**
- **A**: force `action = 0`, run the reference alone. If it still walks about as well, the policy
  learned little and the gait is effectively open-loop playback.
- **B**: set `ref_arm_swing_amp = 0` and drive the leg reference amplitude to 0, leaving only the
  policy. If it collapses immediately, the gait is entirely the reference's.
The A/B gap is the amount the policy actually contributes. This is the one missing number.

**Remedies, cheapest first (choose after A/B):** (1) raise `action_scale` to give the policy more
authority; (2) curriculum-decay the reference amplitude during training -- ride first, then let go,
so the late policy walks nearly unaided; (3) make phase state-driven, advanced by contact events
rather than a fixed clock -- the real fix, the most invasive, and it touches the `deploy_ref.npz`
v2 contract, so it needs its own decision.

**Scheduling**: keep residual for T2-P1/T2-P2 -- those phases exist to establish the 18-DOF
baseline and the MG90S A/B, and swapping the action space mid-track destroys comparability (v2 is
mid-run and healthy: cmd_scale 0.629 @1500, already past v1's entire 6000-iter final of 0.430).
**Run the A/B probes when v2 finishes, and decide before T2-P3 starts.**

### Where the 12-DOF baseline log actually lives (2026-07-22)

The worktree copy (`stage1-reward-rebalance/logs/rsl_rl/plen_teacher/2026-07-16_23-18-37`) was
deleted with that worktree. **The run survives, archived, at
`PLEN_ISAAC/logs/stages/stage2_walking_v2/`** -- verified identical (`Curriculum/mean_cmd_scale`
@1500 = 0.768, @5999 = 0.759, steps 0..5999, started 2026-07-16 23:18). Use that path for every
future A/B; do not re-derive the baseline.

Do NOT confuse it with `logs/stages/phase8_student_ft_v3/` (@1500 = 0.890) -- that is the champion
`model_1800.pt` fine-tune, not a from-scratch teacher, and it is not a valid baseline for T2.

v2 vs that baseline at the same iteration and the same 4096 envs: **0.633 vs 0.768 @1500** -- a
0.135 gap on a robot with 6 more actuated joints, i.e. a plausible difficulty penalty, not the dead
0.43 plateau v1 hit at 1024 envs.

### Baseline stdout log, and what its filename reveals (2026-07-22)

The 12-DOF baseline exists in two archived forms -- neither is inside a worktree, so neither can be
lost to a worktree deletion:
- tfevents: `PLEN_ISAAC/logs/stages/stage2_walking_v2/`
- per-iteration stdout: `~/isaac_logs/train_v10_residual.log` (6000 iterations, `mean_cmd_scale`
  0.7682 @1500 and 0.7593 final -- identical to the tfevents, so they are the same run)

`~/isaac_logs/` holds 159 run logs going back to v9, including every `play_*_verdict.log`. Use them
before re-deriving anything.

**The filename settles a scope question about the residual concern above**: the 12-DOF baseline was
itself a *residual* run (v10). So "the policy may be riding the reference instead of walking" is
**not a Track 2 regression introduced by the 18-DOF work** -- it is a property of the whole main
line from v10 onward, including the project champion `phase8_student_ft_v3/model_1800.pt`. That
widens the stakes of the A/B probes: if the policy contribution turns out to be small, the finding
applies to the shipped champion too, not just to T2.

## 2026-07-22 -- T2-P1 v2 (4096 envs, rew_arm_posture -3.0): batch size confirmed as v1's blocker; run stopped at 4505 for monotone decline

Run `logs/rsl_rl/plen_teacher/2026-07-21_21-53-07`, 4096 envs, seed 0, `rew_arm_posture` -0.5 ->
-3.0, everything else identical to v1. Stopped by hand at iter 4505 (of 6000) after 2500 iterations
of unbroken decline. Peak checkpoint: **`model_2650.pt`**.

**Finding 1 -- v1's 0.43 plateau was the batch size, not the 18-DOF task.** v2 passed v1's entire
6000-iteration final (`cmd_scale` 0.430) by iteration ~1300, and peaked at **0.700 @2200**. Against
the 12-DOF baseline (`logs/stages/stage2_walking_v2`, also 4096 envs) at matched iterations:
0.633 vs 0.768 @1500, 0.686 vs 0.808 @3000. A ~0.12 gap on a robot with 6 more actuated joints is a
difficulty penalty, not a broken configuration. **Any future T2 run must use 4096 envs**; 1024 is
below whatever batch this task needs and produces a false plateau.

**Finding 2 -- the run degrades after ~iter 2200, and it is real degradation, not a curriculum
tradeoff.** `cmd_scale` itself *falls* (0.700 @2200 -> 0.639 @4500) while every other signal falls
with it -- episode length 869 -> 405, alive 1.65 -> 0.77, lin_vel_tracking 0.74 -> 0.34,
termination -1.14 -> -1.32. Commands were getting *easier* and the policy still got worse, so this
is not "harder task, lower score". The 12-DOF baseline shows no such collapse (0.795 @4500).
Cause not yet diagnosed. Candidates: entropy collapse / policy-noise decay, or the arm penalty at
-3.0 slowly winning against the gait terms late in training. **Do not simply rerun to 6000.**

**Finding 3 -- the arm leash at -3.0 helped but did not hold.** `arm_posture` reached -0.108 @2000
(v1: -0.016) so the term is now doing real work, but `arm_swing_abs` still decayed 0.042 @2000 ->
0.016 @4500 against the 0.12 rad reference. The policy pays the (now 6x larger) penalty rather than
emit arm residual. Raising the weight further is unlikely to be the answer.

**Finding 4 -- foot clearance is untouched by any of this.** `feet_clearance` stayed at ~0.001 for
the whole run (v1: same; 12-DOF baseline: 0.007-0.016). Batch size did not move it and the arm
leash is irrelevant to it. Foot lift is supplied by the reference, not learned -- the same
mechanism as the arms, and direct support for the residual-action-space concern logged above.

Peak-checkpoint selection used `cmd_scale * mean_episode_length` over saved (every-50) checkpoints:
2650 and 2550 tie at the top; 2650 chosen for the best `lin_vel_tracking` (0.806) and `alive`
(1.774) of the entire run. GUI verdict on `model_2650.pt` pending.

### GUI verdict on model_2650 (2026-07-22): half stand still, half fall

User verdict: "half stand still, half fall over immediately". Diagnosis of the two halves:
- **Stand-still half is BY DESIGN, not failure.** `_reset_idx` samples command vx from
  `sample_uniform(0.0, 0.05)` (`plen_track2_env.py:995`), lower bound zero. ~Half the envs draw
  vx < `stand_cmd_deadband_lin` (0.005) and are commanded to STAND -- standing still is correct
  for them. Inherited main-line behavior (the 2-3 cm/s target makes walk speeds tiny, stand
  fraction large).
- **Walk-commanded half falls = the real failure.** Even at the peak checkpoint the walk policy
  cannot hold a gait. This is near the *best* the run ever was and it still falls. model_2650 is
  not a usable gait.

Net: v2 fixed the batch-size plateau (Finding 1) but never produced a robust walker, and degraded
after 2200 (Finding 2). The 18-DOF policy on the residual clock reference fails the GUI test.
Decision needed before more GPU.

## 2026-07-22 -- RESIDUAL A/B PROBE RESULT: the concern is REFUTED, keep the residual action space

New tooling (both additive, eval-only): cfg flags `probe_zero_action` / `probe_zero_ref`
(default False, read in `_pre_physics_step` residual branch), and `scripts/track2_residual_ab_probe.py`
(forces every env to a fixed forward command so the number is about walking, not the standing half;
reports survival + forward travel). Matrix: v1 peak `model_4300.pt` and v2 peak `model_2650.pt`,
each in full / A (reference only, action=0) / B (policy only, amp_eff=0); 64 envs, 600 steps (12 s),
push DR off to isolate.

| ckpt | mode | survival | survivor_fwd_travel_m | all_fwd_travel_m |
|---|---|---|---|---|
| v1_4300 | full            | 0.375 | 0.143 | 0.048 |
| v1_4300 | A (ref only)     | **0.000** | -- | 0.0007 |
| v1_4300 | B (policy only)  | 0.203 | 0.024 | 0.009 |
| v2_2650 | full            | 0.484 | 0.145 | 0.066 |
| v2_2650 | A (ref only)     | **0.000** | -- | 0.0007 |
| v2_2650 | B (policy only)  | 0.016 | 0.038 | -0.001 |

**Decisive: mode A (open-loop reference, policy zeroed) = 0% survival for BOTH checkpoints, forward
travel ~0.0007 m.** The clock reference on its own cannot even stand -- it falls immediately. So the
gait is NOT open-loop reference playback: the policy is doing load-bearing balance/stabilization
work, exactly what a residual controller is supposed to do. The user's "did it really learn to walk,
or is it riding the reference?" concern is **refuted by data**.

Reading the trio: neither component walks alone (A falls instantly; B, the policy driven
out-of-distribution with its expected feedforward removed, holds some balance -- v1 20%, v2 1.6% --
but barely travels), and only `full` walks (survivors ~0.14 m in 12 s). Mutual dependence = the
healthy residual case. **Decision: keep `residual_mode = True` through T2-P3.** The phase-driven
clock is not disqualified by this probe; if T2-P3 slopes / D15 pushes later expose a phase-timing
wall, revisit state-driven phase then, with evidence, not now.

**What the probe does NOT excuse -- the real, still-open problems (all gait-quality / robustness,
addressable by reward+training, not by changing the action space):**
1. Low robustness: `full` survival only 37-48% even with push OFF.
2. Poor speed tracking: commanded 0.04 m/s, survivors made ~0.14 m / 12 s ~ 0.012 m/s.
3. Weak foot lift / arm swing: `feet_clearance` ~0.001 the whole run -- the "walk" is a shuffle,
   not clean stepping. Foot lift comes from the reference, and the reference's own lift is shallow.
4. The post-iter-2200 training degradation (Finding 2 above) is still undiagnosed.

Note the probe also incidentally shows v2 >= v1 on the thing that matters (full survival 0.484 vs
0.375, forward travel 0.066 vs 0.048 all-env), consistent with the 4096-env batch helping.

### Reference-target sanity check (2026-07-22): the residual target IS correct; arms look frozen because the POLICY cancels the reference, not because the reference is wrong

User asked to watch the pure reference in the air (base pinned, policy zeroed) to confirm the
residual drives the right joints. Added `--gui` and `--pin_air <h>` to the probe (pins every base
at height h each step via `write_root_pose_to_sim`, killing the falling artifact). Then dumped
`_gait_ref_table` peak-to-peak per control joint over a full gait cycle:

- Legs: hips 17-22 deg, **knees 48-60 deg**, ankles 28-41 deg -- large, clearly visible stepping.
- Arms: `torso_r_shoulder` 11.5 deg, `torso_l_shoulder` 11.7 deg (the ~0.12 rad counter-swing).
  `r_shoulder_rs_servo`, `re_servo_r_elbow`, `l_shoulder_ls_servo`, `le_servo_l_elbow` = **0.0 deg**
  -- shoulder-roll and elbow carry NO reference, by design (only shoulder-pitch counter-swing was
  synthesized; see 2026-07-20 arm-reference note).

**Conclusions:**
1. The residual target is correct -- shoulder-pitch is the driven arm joint and it does carry the
   11 deg counter-swing; the zero-motion elbows/roll are intended, not a mapping bug.
2. "Arms don't move" in normal play has two compounding causes, neither an architecture fault:
   (a) shoulder 11 deg next to knee 60 deg is ~5x smaller, so it reads as static beside the legs;
   (b) the trained policy actively CANCELS the shoulder swing -- `arm_swing_abs` decayed to
   ~0.016 rad (0.9 deg), i.e. the policy spends residual to flatten the 11 deg reference swing. The
   -3.0 posture leash still loses to whatever the policy gains by holding the arms still.
Consistent with the A/B result: the reference is sound, the open-loop gait is real (legs), and the
remaining arm/foot deficiencies are training/reward problems, not action-space problems.

### Runtime confirmation the arms DO move (2026-07-22) -- user reported "hands completely still"

User watched the pinned mode-A GUI and reported zero arm motion. Measured it at RUNTIME (not just
the table) to settle it: pinned in air (0.30 m), mode A (action=0), forced fwd cmd, 400 steps, 4
envs, push off. Results:
- `amp_eff` = 1.000 constant (ramp completed, no gating), gait phase sweeps 0..1, **total_dones=0**
  (pinning did NOT cause reset flicker -- the earlier "resets stall the ramp" worry is disproved).
- shoulder_r TARGET p2p = 11.5 deg; shoulder_r ACTUAL joint_pos p2p = **9.9 deg**; knee ACTUAL 46.7.
So the shoulders physically swing ~9.9 deg -- the reference drives them correctly and the servo
tracks. "Completely still" is a **visibility** issue: 9.9 deg shoulder-pitch on PLEN's short arm
moves the hand ~1 cm, easy to miss next to the 46 deg knee swing. Residual target + reference
mapping + servo tracking all confirmed correct three ways now (table dump, runtime target, runtime
actual joint angle).

Added `--arm_amp` to the probe (eval-only override of `ref_arm_swing_amp`, does not touch training)
so the counter-swing can be shown at e.g. 0.5 rad for an unmistakable visual. Actionable follow-up
(training param, not architecture): the nominal 0.12 rad arm swing may simply be too small to be
worth the leg-distraction -- consider raising `ref_arm_swing_amp` if visible arm swing is a goal,
but that is cosmetic vs the real robustness/foot-lift problems.

## 2026-07-22/23 -- ROOT CAUSE of the v2 collapse: entropy_coef too high for 18 actions. v3 launched.

### Foot lift is learnable with the CURRENT rewards -- do not hand-tune the clearance shaping

Measured the reference's own foot lift (base pinned at the nominal 0.16 m standing height, mode A,
policy zeroed): swing foot rises **21.3 mm -> 31.2 mm, i.e. 9.9 mm of lift**. Against
`feet_clearance_min` 22 mm / `target` 40 mm that caps the reference's own peak `lift_frac` at 0.51,
and the cycle-average far lower -- which is exactly the ~0.001-0.002 `feet_clearance` reward v1/v2
achieved. **The Track2 policy is achieving precisely the reference's own lift and nothing more.**

Crucially, every reference and clearance parameter is IDENTICAL to the 12-DOF baseline
(`ref_sagittal_gain` 1.4, `ref_ankle_pushoff` 0.15, `feet_clearance_min` 0.022, `target` 0.04,
`rew_feet_clearance` 0.5, `action_scale` 0.25) -- verified against
`logs/stages/stage2_walking_v2/params/env.yaml`. The baseline reached `feet_clearance` 0.011-0.023,
i.e. its policy learned to lift the foot to near the 40 mm target, far above the reference's 9.9 mm.
**Same reference, same reward, same weights -> the baseline learned to lift and Track2 did not.**
So foot lift is learnable as specified; the clearance shaping is not the bug. Do not retune it.

### The bug: Policy/mean_noise_std DIVERGED, and entropy_coef is why

| iter | 500 | 1500 | 2500 | 4500 |
|---|---|---|---|---|
| base12 `Policy/mean_noise_std` | 0.151 | 0.123 | 0.114 | **0.0996** (decaying, healthy) |
| v2 18-DOF                      | 0.266 | 0.306 | 0.342 | **0.4497** (GROWING) |

`Loss/entropy` confirms it: base12 -8.1 -> -15.1 (entropy falling, policy sharpening); v2 -2.15 ->
-1.99 and *rising* after 2500. The v2 policy got progressively MORE random. At noise_std 0.45 with
`action_scale` 0.25 rad, every joint carries ~+-0.11 rad of random jitter -- which alone destroys
balance and makes precise foot placement unlearnable. This single mechanism explains all three GUI
symptoms (falls, no foot lift, arms not swinging) and the post-2200 monotone decline.

**Cause: `entropy_coef = 0.002` in `agents/rsl_rl_ppo_cfg.py` vs the baseline's 0.001** -- and
Track2 has 18 actions vs 12. A diagonal-Gaussian entropy sums over dimensions, so the total entropy
pressure was ~3x the baseline (2x coefficient * 1.5x dims). The entropy bonus out-earned the reward,
so PPO maximized randomness instead of performance. This is also why 12 DOF never showed it.

**Fix applied: `entropy_coef = 0.0007`** (= 0.001 * 12/18, matching the baseline's proven
per-dimension pressure).

### v3 launched (2026-07-23)

`logs/rsl_rl/plen_teacher/2026-07-23_17-46-59`, 4096 envs, 6000 iters, seed 0. Three changes vs v2:
1. `entropy_coef` 0.002 -> **0.0007** (the root-cause fix).
2. `ref_arm_swing_amp` 0.12 -> **0.3** (user instruction; the 0.12 swing was correct but only ~9.9
   deg at the shoulder and read as "arms not moving"). **This exceeds D12's 0.15 rad naturalness
   gate -- the gate must be re-stated or this re-lowered before D12 is signed off.**
3. `rew_arm_posture` stays -3.0.
Verified in the run's own params: `entropy_coef: 0.0007`, `ref_arm_swing_amp: 0.3`, dims 18/80/144.

**Primary gate for v3 is `Policy/mean_noise_std`, not reward**: it must DECAY like the baseline's.
If it is still climbing by ~iter 1000, entropy is still too strong -- drop to 0.0003 and restart
rather than waiting out the run. Secondary: `feet_clearance` should climb toward the baseline's
0.008-0.016 by iter 1500-2000 if the fix is right (it is the signal that was most suppressed).

## 2026-07-23 -- v3 result: the entropy fix cured the training pathology but did NOT improve walking

Run `logs/rsl_rl/plen_teacher/2026-07-23_17-46-59` (4096 envs, `entropy_coef` 0.0007,
`ref_arm_swing_amp` 0.3). Stopped by hand at ~iter 4000 of 6000: peaked at **iter 1800** and had
been declining for 2000 iterations. Peak checkpoint `model_1800.pt`.

### What the fix DID achieve (all real, all confirmed)

`Policy/mean_noise_std` no longer diverges: v2 went 0.266 -> 0.450 (climbing); v3 went 0.361 -> a
stable **0.125-0.134** and tracked the baseline's shape (baseline 0.0996). `Loss/entropy` fell to
-12.9 by iter 1000, past the baseline's -10.4. The post-2200 collapse is gone in the form it took in
v2: at iters 2500->3000, where v2 fell across the board, v3 *rose* (ep 688->716, alive 1.20->1.32,
lin_vel 0.54->0.61). Peak-vs-peak at identical `cmd_scale` 0.694 (v3@1800 vs v2@2650):

| metric | v2@2650 | v3@1800 |
|---|---|---|
| episode length | 846 | **905** |
| feet_clearance | 0.0016 | **0.0028** (1.75x) |
| stance_feet_slip | -0.207 | **-0.128** |
| **noise_std** | 0.352 | **0.134** (2.6x less action jitter) |
| alive | 1.774 | 1.658 |
| lin_vel_tracking | 0.806 | 0.763 |

So v3 is a much cleaner, far less jittery policy -- which matters for on-robot deployment -- and it
reached its peak 850 iterations earlier.

### What it did NOT achieve -- the decisive metric did not move

A/B probe, same protocol as before (64 envs, 600 steps, push off, forced fwd command):

| ckpt | mode | survival | survivor_fwd_travel_m |
|---|---|---|---|
| v2_2650 | full | 0.484 | 0.145 |
| **v3_1800** | **full** | **0.469** | **0.141** |
| v3_1800 | A (ref only) | 0.000 | -- |
| v3_1800 | B (policy only) | **0.078** (v2: 0.016) | 0.032 |

**Walking performance is unchanged within noise.** Survival ~47%, ~0.14 m in 12 s (0.012 m/s against
a commanded 0.04 m/s -- 29% of command). The only outcome that improved is mode B (policy-alone
balance, 0.016 -> 0.078), consistent with the lower noise.

### Conclusion for the next attempt

Entropy was a genuine bug (v2's noise divergence was pathological) and fixing it was worth doing,
but **it was not the thing holding walking performance back**. The 18-DOF task plateaus near
survival ~47% / 0.14 m per 12 s regardless. v3 also still declines after its peak (more slowly than
v2, and without noise divergence), so a second, distinct degradation mechanism remains undiagnosed.
Do NOT attribute the remaining gap to entropy, and do not spend another run re-tuning `entropy_coef`.
Foot clearance improved 1.75x but is still ~1/4 of the baseline's, so it tracks overall gait quality
rather than being independently fixable by its own reward weight (which is identical to the
baseline's anyway).

## 2026-07-23/24 -- T2-P1 GUI PASS, and D15 (push impulse) implemented and launched

### T2-P1 verdict: PASS

GUI on `model_1800.pt` under a **full-speed walk command** (probe `--gui --mode full --cmd_vx 0.04`,
`cmd_scale` frozen at 1.0, no stand fraction). User verdict: *"arms swing, feet lift, gait is
acceptable"*. T2-P1 is therefore signed off on its GUI gate.

Note on why the earlier stock `play.py` looked worse: `play.py` uses the env defaults, so commands
are `cmd_scale(0.75) * U(0, 0.05)` = **U(0, 0.0375) m/s**, ~13% of envs land inside
`stand_cmd_deadband_lin` and are commanded to stand, and most of the rest walk far below target
speed. The probe's forced `cmd_vx = 0.04` is the stricter, more informative view.

### D15 implemented (plan A1), NOT as a force increase

User asked to "add more challenge, e.g. a bigger push". Implemented A1's actual decision instead of
raising `force_range`, for the reason A1 records: the old `push_robot_and_track` held its force for
the entire 2-5 s interval, which is a constant side-wind, and the optimal response to a constant
force is a static lean -- a bigger number would only train a better leaner. On 0.36 kg, 0.9 N held
is 0.25 g ~ a permanent 14 deg side-slope; but 0.9 N x 0.08 s is dv ~ 0.2 m/s, so the user's number
survives as an impulse peak.

All four A1 items landed:
1. **Transient impulse.** New `mdp/events.py:push_robot_impulse` steps the base velocity once
   (planar `dv` peak 0.35 m/s, yaw kick 0.6 rad/s) and is then over, so recovery requires a step.
   `push_robot` now points at it.
2. **Privileged obs stays 3-wide and decays.** The impulse reuses the `_push_force_b` slots to
   report `dv`; `_tick_push_windows` zeroes them when the window expires, so the teacher never reads
   a disturbance that has ended. **State stays 144 -> warm-start stays legal.**
3. **Curriculum.** `push_curriculum_start` 0.3 -> 1.0 over `push_curriculum_iters` 2000, so a gait
   forms before the hard shoves arrive.
4. **Recovery forgiveness.** For `push_recovery_window_steps` 25 (= 0.5 s @ 50 Hz) after an impulse,
   the stride-SHAPE penalties (`foot_placement`, `feet_distance`, `knee_distance`,
   `foot_knee_distance`, `hip_yaw`) are zeroed and the **reference-deviation termination is
   suppressed**. `tilted`/`torso_contact` are NOT forgiven -- falling still ends the episode, so
   recovery must actually work. Resets clear the window and the push obs together.

CPU smoke green (dims still 18/80/144).

### Run launched (warm-start, user-approved)

`logs/rsl_rl/plen_teacher/2026-07-24_00-55-20`, 4096 envs, `--resume` from
`2026-07-23_17-46-59/model_1800.pt`, continuing at iter 1834 -> 5800. Warm-start is the sanctioned
exception: only the disturbance model changed, dims are identical (verified in the run's own
`params/env.yaml`, which also records `push_curriculum_start: 0.3`, `push_curriculum_iters: 2000`,
`push_recovery_window_steps: 25`).

**Acceptance is NOT a reward curve** (A1 is explicit): after a lateral impulse, the next foot
placement must move OUTWARD in the push direction within ~1 s. Torso tilt with an unchanged stride
= still leaning = D15 failed. A probe for this still needs writing before the run is judged.

## 2026-07-24 -- T2-P4 push-impulse run DONE. D15 acceptance: PASS (modest).

Run `logs/rsl_rl/plen_teacher/2026-07-24_00-55-20` finished, 16679 s (~4.6 h), warm-started from
v3 `model_1800`. Peak (post-curriculum-full, iter>=3834): **`model_4650.pt`** (cmd 0.783, eplen 1077).

### Training was healthy at full impulse -- and revealed the old persistent push was itself a drag

As the impulse curriculum ramped 0.3->1.0 (iters 1834->3834), scalars ROSE far above v3 and past the
12-DOF baseline: at iter 2200 (curriculum ~40%) cmd_scale 0.940 (baseline best 0.819), eplen 1256,
alive 2.47, **feet_clearance 0.0194 -- 6.9x v3's 0.0028 and above the baseline's 0.0160**. This
solved the foot-lift problem that three prior runs could not touch. Once the impulse reached full
magnitude (iter 3834+) scalars settled into a stable band (cmd 0.75-0.81, eplen ~1000, feet_clear
0.019-0.038, noise_std ~0.15 flat) -- difficulty-cost wobble, NOT the v2/v3 post-peak collapse.

**Inference: the old `push_robot_and_track` persistent 0.2 N side-wind was itself suppressing the
gait** (0.2 N / 0.36 kg = 0.057 g = permanently walking on a 3.3 deg side-slope). Replacing it with
an occasional impulse -- most timesteps now undisturbed -- let the gait open up. This is the likely
source of v2/v3's undiagnosed "second degradation" and the stubborn foot-lift ceiling: not entropy,
not the residual architecture, but a constant bias force the policy was always fighting.

### D15 acceptance probe (A1's kinematic test, NOT reward curves)

`scripts/track2_push_recovery_probe.py` applies a controlled lateral base-frame impulse to a
steady-walking robot (DR push off) and measures the outward foot placement + torso lean over 3 s.
64 envs, D15-before (v3 `model_1800`) vs D15-after (`model_4650`):

| ckpt | dv [m/s] | survival | lateral_step_m | torso_lean_deg | settle_s |
|---|---|---|---|---|---|
| pre  v3_1800 | 0.2 | 0.719 | 0.0094 | 9.18 | 0.16 |
| **post 4650**| 0.2 | **0.828** | **0.0120** | 11.12 | **0.12** |
| pre  v3_1800 | 0.3 | 0.422 | 0.0080 | 9.44 | 0.18 |
| **post 4650**| 0.3 | **0.609** | **0.0092** | 10.90 | **0.12** |

**Verdict: PASS, modestly.** Survival to a shove rose sharply (0.72->0.83 at dv 0.2; 0.42->0.61 at
the harder dv 0.3 -- the gap widens with push strength, the right sign). The A1 core metric,
outward foot placement, rose +28% (0.0094->0.0120) and faster settling (0.16->0.12 s). A1's bar is
"the next foot placement moves outward AND lean is not merely larger": the foot DID move outward,
but torso lean also grew slightly (9.2->11.1 deg), so the recovery is a **step + somewhat larger
lean**, not a pure catch-step. Direction correct, magnitude moderate: lateral_step ~12 mm is a
gentle adjustment, though on a 0.36 kg / 2-3 cm/s robot that is a real response. GUI verdict on
`model_4650` pending.

Open follow-ups if a stronger catch-step is wanted (do NOT do these before the user decides):
- lower `push_recovery_window_steps` so forgiveness is tighter, forcing a quicker on-reference
  recovery; or raise it if the step is being cut short.
- add a small reward for lateral foot displacement during the window (currently recovery is only
  un-penalized, never rewarded -- so the policy has no positive pull toward a bigger step).

### GUI verdict on model_4650: FAIL -- "still hasn't learned; some fall while standing, some fall while walking, NO catch-step"

House rule: the GUI is the verdict, not the scalars. The earlier "PASS (modest)" reading of the
probe is **withdrawn** -- +28% on a 12 mm outward step is real in the statistics and invisible in
the behaviour, and the user saw no catch-step at all. D15 is NOT satisfied.

**Three diagnosed causes, all three fixed (code done, CPU-gated, NOT trained):**

1. **Forgiveness paid nothing.** The window only zeroed the stride-SHAPE penalties, but a catch-step
   still costs `action_rate`/`action_smoothness`/`joint_velocities`/`joint_accelerations` -- none of
   which were forgiven -- and earned nothing back. The cheapest recovery was therefore to stiffen
   and lean, exactly what happened. Fix: those four effort terms are now forgiven in-window too,
   **and** a new reward `push_step` pays for the outward foot displacement (`rew_push_step` 40.0,
   `push_step_outward_deadzone` 0.035 m so ordinary walking cannot farm it). The reward now
   optimises A1's own acceptance metric instead of merely permitting it.

2. **Standing envs were architecturally unable to step.** `_standing_mask()` freezes the gait phase
   and `amp = |cmd_vx|/imitation_full_speed = 0`, so a stand-commanded robot's target collapses to
   `default + action_scale*action`: it had to invent a whole catch-step from +-0.25 rad of residual
   with no phase clock. That is precisely the GUI's "some fall while standing". Fix: inside a
   recovery window the phase freeze is suspended and amp is floored at
   `push_stand_recovery_amp = 0.6`, so standing envs get the same stepping machinery walking envs
   have, for the 0.5 s they need it. (amp is only ever raised, never lowered -- walking envs are
   untouched.)

3. **The impulse may still be small enough to ride out by leaning.** Not changed yet -- deliberately
   left alone so the reward fix can be evaluated on its own. If catch-steps still do not appear,
   raise `velocity_range` 0.35 -> 0.6 m/s *after* confirming the reward change works, not together
   with it.

CPU smoke green after all three edits. **Nothing has been trained with these changes.**

## 2026-07-24 -- T2-P4 catch-step fix TRAINED. GUI verdict: FAIL again ("沒有接步，直接倒").

The three-part fix (effort-term forgiveness + `push_step` reward + standing-env stepping) was trained
and judged. **D15 is still not satisfied**: survival on undisturbed walking clearly improved, but a
real, visible lateral push still knocks the robot over with no catch-step.

### Run

`logs/rsl_rl/plen_teacher/2026-07-24_13-23-42`, 4096 envs, warm-start (`--resume`) from
`2026-07-24_00-55-20/model_4650.pt`, `--max_iterations 4000` (iters 4650 -> 8650), 16689 s (4:37).
Run's own `params/env.yaml` verified before judging: action 18 / obs 80 / state 144,
`rew_push_step 40.0`, `push_stand_recovery_amp 0.6`, `push_step_outward_deadzone 0.035`,
`push_recovery_window_steps 25`, `velocity_range` held at +-0.35 (the deliberate hold).

### The reward fix DID engage -- the deadzone gradient is alive, but it is a weak lever

`Episode_Reward/push_step` lifted off exactly 0.0 -> peak **0.0032 at iter 5000**, proving the
`push_step` term fires and the 0.035 m deadzone is not a dead gradient. But it never grew past that;
it settled to ~0.0013 -- i.e. the policy barely clears the deadzone and gets no strong pull toward a
bigger step. Foot clearance was excellent throughout (0.05-0.11).

### Hard late-decay -- 4000 iters was far too many; the useful window was ~350 iters

Everything peaked ~iter 4900-5000 then declined **monotonically** to the end (a v2/v3-style decay):
`mean_cmd_scale` 0.934 -> 0.633, eplen 1737 -> 485, `push_step` 0.0030 -> 0.0006. **The final
`model_8649` is the worst checkpoint -- do NOT use it.** Peak checkpoints: `model_4900`
(cmd 0.934, eplen 1737, push_step 0.0030) and `model_5000` (push_step peak 0.0032, cmd 0.925).
Lesson: cap `--max_iterations` near ~500 past the warm-start point, or add early-stop on cmd_scale.

### Probe (A1 kinematic test) -- FAIL by the 0.03 m bar, ~same as the rejected model_4650

| ckpt | dv | survival | lateral_step_m | torso_lean_deg |
|---|---|---|---|---|
| model_5000 | 0.2 | 0.828 | 0.0103 | 11.44 |
| model_5000 | 0.3 | 0.391 | 0.0128 | 11.16 |
| model_4900 | 0.2 | 0.812 | 0.0137 | 11.58 |
| model_4900 | 0.3 | 0.281 | 0.0132 | 10.85 |

`lateral_step_m` ~0.010-0.014 m across the whole peak region -- far under the ~0.03 m bar and
essentially identical to the GUI-failed `model_4650` (0.012). The probe's built-in "PASS shape" line
only compares to the weak pre-D15 baseline; the handoff's absolute 0.03 m bar governs, and it fails.

### GUI -- two verdicts, and why the first one was misleading

1. **Undisturbed walk (`play.py`, model_4900).** User: *"看起來不錯誒，有明顯的抬腳走，加上手臂也有
   正確擺，只是有時候會穿過到腳，4速度感覺還行，會走歪而已。"* Then user asked *"現在如何推機器人？
   看起來沒有在推的感覺"* -- the key catch: `play.py`'s env push is `push_robot_impulse`, a **one-step
   transient velocity kick**, so it is essentially invisible; the user was judging only undisturbed
   gait. The gait itself is genuinely good (foot-lift, arm-swing) and notably NO falling -- a real
   improvement over model_4650's "站著也倒、走著也倒". Two separate gait defects the user flagged:
   **self-collision ("穿過到腳")** and **heading drift ("走歪")**.
2. **Visible controlled push (`track2_push_recovery_probe.py --gui`, dv 0.3, 16 envs, synchronized
   kick).** This is the honest catch-step view. User verdict: **"沒有接步，直接倒"** (no catch-step,
   falls straight down). This is the definitive D15 verdict.

**D15 = FAIL.** Improvement is real on the SURVIVAL/standing axis (the standing-env stepping fix +
forgiveness stopped the fall-fest), but the actual catch-step behaviour is still absent, and within
the trained regime (dv 0.3 <= trained +-0.35) a visible push topples it.

### GPU incident (logged for honesty)

A **main-line** job `scripts/rsl_rl/hipyaw_dropfb_ablation.py --task PLEN-Flat-StudentFT-v0`
(pid 339984, 128 envs headless) was found running on the GPU -- it had started ~16 min before this
training and **coexisted with the full 4096-env run for 4.6 h without an OOM or PhysX clash** (empirical
counter-point to "never two Isaac apps", at least for a tiny headless job + one big run). It blocked
the GUI probe, though; the user could not identify the owner and **explicitly authorized stopping it
once**. Stopped cleanly via SIGINT. No other Isaac app was ever run concurrently by this session.

### Where this leaves D15 (for the next AI -- do NOT auto-run, user decides)

The plan's contingency (`velocity_range` 0.35 -> 0.6) was gated on "after confirming the reward change
works". The reward change **engaged but did not deliver a catch-step** -- so a bigger impulse alone is
unlikely to fix it and may just topple faster. The diagnosis is now: **the `push_step` reward is too
weak a lever** (policy sits just past the 0.035 m deadzone). Candidate next moves, singly:
- raise `rew_push_step` well above 40.0 and/or shrink `push_step_outward_deadzone` below 0.035 so the
  outward-step gradient dominates the in-window trade-off;
- shorten `push_recovery_window_steps` (tighter forgiveness -> forces a quicker committed step) OR
  reward lateral foot *velocity* during the window, not just displacement;
- only then, if the step is real but survival is low, raise `velocity_range` to +-0.6;
- and independently: cap `--max_iterations` ~500 past warm-start to avoid the late-decay that buried
  the useful checkpoints this run.

## 2026-07-25 -- D15 v2 (foot-velocity reward) + v3 (lower impulse) BOTH GUI-FAILED. Reward-shaping is exhausted.

Two more runs, each a single-axis change, both judged by the user on the visible-push GUI. **Neither
produced a catch-step; push survival actually REGRESSED across the three runs.** Conclusion: the
catch-step is not a reward-tuning problem. Handing off for a structural rethink (see the agent brief
`TRACK2_CATCHSTEP_BRIEF.md`).

### v2 -- reward the outward foot VELOCITY (not just displacement)

Diagnosis going in: the displacement term earns ~0 because its 0.035 m deadzone is wider than the
~0.012 m step the policy takes, so the median env sees no gradient, and the deadzone can't be lowered
(a normal stance foot would farm it). Fix: added `rew_push_step_vel = 20.0` paying for outward foot
velocity along the push direction inside the window -- gradient from the first frame of a swing, a
stiff stance (foot vel ~0) earns nothing. Code: `plen_track2_env.py` (vel projected onto push dir via
the base axes), cfg, and `_episode_sums`. CPU smoke green.

Run `2026-07-24_19-32-28`, 4096 envs, warm-start from v1 `model_4900`, `--max_iterations 700`
(-> 5600; the cap worked -- **no late-decay**, cmd stayed 0.90-0.93 the whole run). `push_step_vel`
lifted 0.0 -> ~0.04-0.05 (fired strongly, ~13x the old displacement term). BUT `push_step`
(displacement) stayed ~0.003 -- **the velocity was being farmed by fast foot motion with no net
outward displacement.** Probe (peak ckpts):

| ckpt | dv | survival | lateral_step_m |
|---|---|---|---|
| model_5150 | 0.2 | 0.688 | 0.0112 |
| model_5150 | 0.3 | 0.281 | 0.0152 |
| model_5550 | 0.2 | 0.719 | 0.0132 |
| model_5550 | 0.3 | 0.312 | 0.0153 |

GUI (`model_5550`, visible dv 0.3): user **"一樣一推就倒沒有要救的感覺"** (same, one push and it falls,
no sense of trying to recover) -- FAIL. User's new hypothesis: **"感覺可以力道小一點點點點，不要降太多"**
-- the impulse may be above the recoverable envelope, so the robot falls before a step can form.

### v3 -- lower the impulse a little (user's hypothesis)

Single-axis change: `velocity_range` +-0.35 -> **+-0.30** (~15%, kept inside A1's 0.10-0.35 band),
`push_step_vel` retained. CPU smoke green. Run `2026-07-24_23-21-44`, warm-start from v2 `model_5150`,
`--max_iterations 700` (-> 5850), no late-decay (cmd 0.88-0.92). Probe:

| ckpt | dv | survival | lateral_step_m |
|---|---|---|---|
| model_5450 | 0.2 | 0.625 | 0.0099 |
| model_5450 | 0.25 | 0.406 | 0.0110 |
| model_5450 | 0.3 | 0.281 | 0.0152 |
| model_5400 | 0.2 | 0.594 | 0.0086 |

Lowering the impulse improved **nothing** -- `lateral_step_m` still ~0.009-0.015 m, and survival did
not rise. GUI (`model_5450`, visible dv 0.25): user **"還是無"** (still none) -- FAIL.

### The pattern that kills reward-shaping as the approach

- `lateral_step_m` is pinned at **~0.009-0.015 m** and `torso_lean_deg` at **~12 deg** across ALL FIVE
  probe configs of v1/v2/v3, over three different reward/impulse settings. The recovery is always the
  same "stiffen + ~12 mm weight-shift + ride it out", never a catch-step.
- **Push survival at dv 0.2 REGRESSED monotonically: v1 `model_4900` 0.828 -> v2 `model_5550` 0.719
  -> v3 `model_5450` 0.625.** Chasing the velocity reward through successive warm-starts made the
  policy LESS able to survive a shove -- evidence the `push_step_vel` term is actively trading away
  stability for farmable foot-swing motion.
- Undisturbed gait remains good throughout (foot-lift, arm-swing, no falling while walking) -- the
  regression is specific to the disturbance response.

**Verdict: three single-axis reward/impulse variants all failed; the catch-step behaviour never
emerges and stability is now regressing. Reward-shaping within the current formulation is exhausted.**
The next move is structural, not another coefficient. A self-contained brief for a fresh agent to
redesign the approach is in `TRACK2_CATCHSTEP_BRIEF.md`.

### Checkpoints / housekeeping

- v1 best = `2026-07-24_13-23-42/model_4900.pt` (best push survival of the three, but GUI-failed).
- v2 best = `2026-07-24_19-32-28/model_5150.pt`. v3 best = `2026-07-24_23-21-44/model_5450.pt`.
- The `push_step_vel` reward and the `velocity_range` +-0.30 change are IN THE CODE as of this entry
  (untracked, not committed). A structural redesign may want to revert `push_step_vel` first, given
  the survival regression above.
- `--max_iterations` is ADDITIVE on top of the resumed iteration (resume at N, `--max_iterations K`
  -> stops at N+K), NOT an absolute target. The ~700-iter cap reliably avoided the late-decay that
  ruined v1.

## 2026-07-28 -- STAGE A (TRACK2_PLAN.md v2): docs archived, reference/residual layer PURGED, four fixes. Gate green.

Stage A executed end to end. `SMOKE PASSED -- all checks green`, **93 checks / 0 failures** on
`--build --hifi`, and **81 / 0** on `--build` alone. CPU only; no GPU run, no commit, no push.
Dimensions are now **action 16 / obs 72 / state 132**.

### A1 -- documentation

Root `.md` reduced to `TRACK2_PLAN.md`, `TRACK2_LOG.md`, `README.md` (+ `NEXT_AGENT_PROMPT.md`, the
operator's live handoff file, deliberately left -- it is not a superseded design doc).
`docs/track2/archive/` now holds the five Track 2 documents; `docs/track2/archive/mainline_snapshot_2026-07-21/`
holds the seven main-line ones. **Correction to the plan:** the Track 2 five are all *untracked*, so
`git mv` refuses them -- plain `mv`. Only the main-line row is a real rename; its history is intact
(`git log --follow -- PLAN.md` reaches `dd1bfec`). `git -C ../track1 status` clean.
**The MERGE HAZARD in the plan's §0 is now live:** `HANDOFF.md` and `PLAN.md` no longer exist at the
root of this branch and Track 1 is using them on master.

### A2 -- the purge (deleted, not disabled)

Gone from `plen_track2_env.py` / `_cfg.py`: the Walk_Forward keyframe table and `_sample_ref`, the
residual action space and its A/B probe flags, the gait clock (and its 2 obs slots), RSI, the
gait-imitation reward, the reference-deviation termination, `rew_joint_positions`, `rew_hip_yaw`,
`rew_arm_posture`, `_standing_mask` and the stand deadbands, `push_stand_recovery_amp`,
`rew_push_step`, `rew_push_step_vel`, `push_step_outward_deadzone`, and the whole `push_ok`
forgiveness machinery. `scripts/track2_arm_fk_probe.py` deleted; the `--mode A/B` and `--arm_amp`
paths stripped from `track2_residual_ab_probe.py` (its `--joint_stats` / `--pin_air` /
`--hip_roll_limit` survive -- that script is how Stage B's gate gets read).

The action is now simply `target = default + action_scale * action`.

**Three consequences the plan's list did not anticipate, all forced by the clock's removal:**

1. `rew_contact_state`, `rew_swing_contact` and `rew_feet_clearance` are defined against the clock's
   TARGET contact pattern, so they died with it (`_target_contact_flags` too). `stance_feet_slip`
   survived, re-gated on **actual** contact -- strictly more correct and the form Stage C keeps.
   `feet_air_time` and `foot_placement` are not clock-derived; untouched.
2. Two of the "28 fixed" privileged slots WERE the target-contact flags. To keep state at the
   documented 132 without freezing a constant into the critic's input, that slot now carries **each
   foot's current air time [s]** -- genuine privileged information for a balance task.
3. `rew_hip_yaw` was the only guard against the +-90 deg hip-yaw foot-splay exploit. It is gone with
   its reference. **If that shape returns in a Stage D GUI verdict, re-add it scored against the
   DEFAULT pose, never a reference.** Noted in the env docstring too.

### A3 -- the four fixes

* **Curriculum divisor.** `common_step_counter / max_episode_length` (2000) -> `/ push_curriculum_steps_per_iter`
  (24, a new cfg field). 83x. New `Curriculum/push_scale` and `Curriculum/push_window_s` logs, because
  the bug survived four runs precisely by never being plotted. The gate asserts the field equals
  `PPORunnerCfg.num_steps_per_env` (the env cannot import the agent cfg -- circular).
* **`PLEN_CFG_HIFI`.** Was `_PLEN_CFG.replace(actuators=...)` -- re-derived from the MAIN LINE with no
  `spawn=` / `init_state=`, so `PLEN-Track2-Flat-HiFi-v0` was silently running the **old walled USD at
  the old 0.16 spawn** while its sibling task ran the corrected robot. Now derived from Track 2's own
  `PLEN_CFG`; the isolation guard covers **both** configs and both are checked live.
* **Recovery window.** 100 Hz confirmed (`decimation 10` x `sim.dt 1/1000`); 25 steps is 0.25 s, not
  the 0.5 s the comment claimed. Value retained for now (brackets the bench dead time + t90), Stage B
  re-derives it. Its only surviving job is the privileged push obs.
* **Elbows fixed.** `re_servo_r_elbow` / `le_servo_l_elbow` -> `type="fixed"` in
  `real_urdf/plen_real.urdf`, USD re-converted with the exact §2 command (settings verified identical).
  Extra consumer the plan did not name: the main line's `PLEN_ARM_ACTUATOR_CFG` names all six arm
  joints, and an unresolvable `joint_names_expr` **aborts articulation setup** -- Track 2 now owns
  `PLEN_TRACK2_ARM_JOINT_NAMES` (4). Gate-verified: `robot.num_joints == 16`, neither elbow resolves,
  and both forearm links are still simulated (`merge_fixed_joints: false`).
* `entropy_coef` 0.0007 -> **0.00075** (= 0.001 x 12/16). Arithmetic only.

### `ema_alpha` -- reconciled, and 0.6 WINS

The proposal §四.5b eq. (3)/(4) specifies `q_cmd(t) = 0.8*q_cmd(t-1) + 0.2*a(t)` applied once per
**50 Hz** control step (tau ~ 90 ms). The code applies alpha=0.6 **ten times per policy step** at
1 kHz: 0.6^10 = 0.006 retention per 10 ms step, tau ~ 2 ms -- **~45x faster, a genuinely different
filter**. 0.6 is kept because the SHIPPED ROBOT runs exactly this chain (`pi5_run.py`
`ema_substeps=10`; `HARDWARE_UNOQ.md`: 「EMA 命令鏈（α=0.6，10 子步）要在 MCU 上重現」), and **every
bench number Stage B fits, including the `pos/cmd = 1.19` target, was measured through it**. Adopting
0.8 would put the sim at odds with the machine that produced the data. Order of operations if it is
ever revisited: robot first, then re-collect the bench sweep, then the sim.

### A4 -- the gate

`timeout 900 python -u scripts/track2_smoke.py --build --hifi --num_envs 4 --steps 200 --device cpu`
-> `SMOKE PASSED`. New assertions: 16/72/132 re-derived from the joint lists; `robot.num_joints == 16`
with neither elbow resolvable and both forearms present; isolation on **both** robot configs (USD path
+ spawn z + no elbow in any actuator group); `_push_curriculum_scale` == analytic expectation
(0.302902 after 200 steps = 8.29 iterations -- and it MOVES, which the old code effectively did not);
recovery-window unit; and a purge scan that **tokenizes** the sources (comments and strings skipped,
so the deliberate "this was deleted" notes do not self-trip) over 32 cfg fields + 11 env attributes,
plus any reference to `46_Walk_Forward`.

**Trap found in the gate itself:** `--hifi` skips the plain `--build` branch, so the plan's single
command would have run the new articulation/curriculum checks on neither env. They now live in
`robot_shape_checks()` / `push_curriculum_checks()` and run in both branches.

Zero-action rollout: **0 terminations over 2 s on both envs** -- with the residual layer gone, zero
action means "hold the default pose", and the robot stands.

### For the next agent

* Stage B is next and needs **no GPU**. Do not start it without the operator's go.
* **Every checkpoint is void.** Dimensions, semantics and the robot all changed.
* `scripts/rsl_rl/play.py --dump_ref` will now raise `RuntimeError` on a Track 2 env (it guards on
  `hasattr(env, "_gait_ref_table")`). That is correct and expected -- plain `play.py` still works for
  the GUI verdict; the Stage E deploy contract needs the new `scripts/track2_dump_ref.py`.
* The deployed controller still publishes a gait clock and a stand deadband. Both are gone from the
  observation -- the deploy contract v3 must drop them.

### VOID -- the four D15 catch-step conclusions

Stated explicitly here because the entries above this one still read as if they were valid. The push
curriculum divided by the wrong constant (83x too slow), so at 4000 iterations the peak dv actually
applied was **0.111 m/s** while the acceptance probe pushed at **0.2-0.3**. **All four D15 runs were
graded on a shove 2-3x larger than the one they were ever trained on.** Their conclusions are VOID,
and so are the baselines `survival 0.828 / 0.719 / 0.625` and `lateral_step_m 0.0094-0.0120` -- do
not compare anything against them. This also explains why v3's "lower the impulse" changed nothing:
it moved 0.111 to 0.095. `scripts/track2_push_recovery_probe.py` now says so in its docstring and in
its PASS line, and the Stage D bar is absolute (`lateral_step_m >= 0.024 m` at dv 0.2).
See `TRACK2_PLAN.md` §1(b).

## 2026-07-28 (cont.) -- STAGE B, PART 1: measured corrections applied, servo loop built, gate NOT yet passed

Stage B was started on the operator's go. CPU only, no GPU, no commit, no push. The Stage A smoke
gate stays green throughout (**99 checks / 0 failures** after the Stage B changes).

### The data question, answered before anything was built

`plen_pot_calibration.json` carries **summary statistics only** -- ten instrumented leg joints, each
with dead time / loaded speed / backlash / t10 / t90. The underlying samples (`rise.n = 207` of them)
were never stored, and no `/api/obsrec` trace from the 2026-07-27 hung-up run survives. So the plan's
first option ("use the raw traces, they are richer") is not available.

**More important, and it changes the method:** the textbook actuator net (Hwangbo et al., and the
proposal §四.1b) is supervised on *measured torque* -- state history in, applied torque out. **This
robot cannot produce that label.** There is no torque sensor, no current sense, and the foot is a
rigid 3D print with nowhere to put one; TRACK2_SIM2REAL §1 already lists output torque, stall torque,
working current and rail sag as never measured. A fresh bench sweep would give better *kinematic*
reference traces, but it still could not supervise a torque-output MLP. So the fit has to run through
the closed loop against KINEMATIC targets either way, and fresh data is an improvement to that fit,
not a precondition for it. Recorded here because the plan's Stage B text assumes otherwise.

### Applied from measurement (no fitting involved)

| field | was | now | source |
|---|---|---|---|
| `zoh_period_steps` | 2 (50 Hz) | **1** | firmware went to 100 Hz on 2026-07-27 |
| `quantization_rad` | 0.01 | **0.0043** | PCA9685 LSB at 100 Hz |
| `deadband_rad` | 0.0262 | **0.038** | bench median. The old value happened to equal the SMALLEST measured joint (0.0260), i.e. every joint had the best gearbox on the robot |
| `max_speed_rad_s` | 10.47 | **6.023** | 10.47 was the datasheet NO-LOAD speed; loaded median is 6.023 |
| transport delay | U(0, 30) ms per episode | **U(26, 42) ms per episode + a drop-out burst process resampled WITHIN the episode** | measured 26-42 ms with 74-111 ms spikes; a spike is a frame that never arrived, not a longer pipe |
| `noise_imu_accel` | 4.0 m/s^2 | **0.2** | the robot's ENTIRE torso-accel span while hung is 3.14 m/s^2; the old noise alone exceeded it |
| accel path | raw 1 ms velocity difference | **44 Hz low-pass at 1 kHz, then clip +-2 g** | sim spanned -80.5..125.1 (and 217 g on a foot axis) against a part that filters and rails |
| gyros | unclipped | **clip +-250 deg/s torso, +-1000 deg/s feet** | the configured sensor ranges |
| `projected_gravity` noise | +-0.05 | **unchanged, deliberately** | robot is +-0.006; sim ~10x dirtier is the safe direction |
| backlash + speed | one scalar, one scale per env | **per JOINT, around each joint's own measured centre, +-40 % (+-70 % for the six uninstrumented)** | fixed individual differences, not noise |

New module `bench_sysid.py` freezes the per-joint table; `scripts/track2_bench_table.py` re-derives it
from the JSON and names any drifted field (it immediately caught a 0.0012 vs 0.00125 rounding).

### New: the Stage B gate, policy-free

`scripts/track2_actuator_gate.py`. Two phases, hung at `--pin_air 0.30`: a SWING phase driving each
joint with the amplitude the ROBOT was actually driven with on 2026-07-27 (so the `pos/cmd` columns
are comparable), and a STEP phase reading dead time / t10 / t90 / traverse speed the way the bench
read them -- including the motion threshold, set to the potentiometer's own noise floor.

**Baseline, measured before any actuator change but after the corrections above: mean `pos/cmd`
0.904** (it was 0.77 before Stage B), dead time a flat **30.0 ms on every joint** -- i.e. pure
transport, with no per-joint variation and no servo dead time in the model at all -- and `sat frac`
0.00 everywhere (the hip-roll wall really is gone).

### The mechanism that was missing, and three wrong turns on the way to it

The old chain could not overshoot **structurally**: EMA -> slew-limit a reference straight at the
command -> PhysX PD. A reference that only ever moves TOWARD the command cannot pass it. Replaced by
the servo's own closed loop -- rate command proportional to a dead-time-delayed error, saturating at
the joint's measured loaded speed -- so overshoot is a CONSEQUENCE (the loop keeps driving for the
lag after the joint has arrived) rather than an assertion. Three failures worth recording:

1. **Backlash as an incremental deadband froze every joint solid** (`pos span` 0.000 x16). The loop
   advances its reference by at most `6 rad/s * 1 ms = 0.006 rad` per substep, a sixth of the 0.038
   deadband, so every increment was swallowed. Backlash must be a PLAY OPERATOR with memory
   (`out = clamp(prev, in - db, in + db)`), not a per-step subtraction.
2. **Feeding the loop its own post-lash output deadlocked it** (`pos span` 0.000 again): the output
   cannot move until the reference passes the deadband, and the reference was re-derived from the
   stalled output every substep. The motor-side reference and the output-side position are two
   states.
3. **`servo_gain` is not the overshoot knob.** Sweeping it 60 -> 520 1/s moved `pos/cmd` by < 0.1 on
   every joint: a saturated loop's overshoot is `speed x feedback lag`, and the gain only sets how
   sharply it decelerates at the very end. The knob is the FEEDBACK LAG, and it is neither the
   command dead time (measured; input-side) nor a multiple of it -- tying the two together gave every
   slow joint a floor of overshoot it could not come down from (`l_shin_l_ankle` read 2.10 against a
   measured 1.17 at zero extra lag).

### The rest-oscillation finding

With the feedback lag fitted, the model developed a **permanent limit cycle at rest** of amplitude
~`speed x lag` -- 0.25 rad (14 deg) on `r_thigh_r_knee`. The robot does not shake by 14 degrees, so
the model was wrong, not merely imprecise. The missing element is the servo's own **position
deadband** (~1 deg, the "deadband width" on any hobby-servo datasheet): inside it the error amplifier
commands nothing. Adding it killed the rest oscillation and, notably, made the STEP-phase dead-time
readings snap into agreement (60/65, 90/91, 90/74, 60/64, 90/85, 100/96, 50/41 ms sim/robot).

### Where the gate stands -- NOT passed, and why

| metric | before Stage B | now | target |
|---|---|---|---|
| mean `pos/cmd` (10 instrumented joints) | 0.77 | **1.127** | 1.19 +- 0.10 (inside) |
| `sat frac`, every joint | 1.00 on hip rolls | **0.00** | <= 0.50 (pass) |
| dead time, per joint | flat 30 ms, no variation | tracks the measured value on most joints | within 20 % (mixed) |
| t90 / traverse speed | - | **three joints unphysical** | within 20 % (fail) |

**The open problem, stated honestly.** The per-joint feedback lags were fitted BEFORE the servo
deadband existed, so they are stale: the deadband suppressed the overshoot on the joints with small
lags (six of them now read ~1.00 against targets 1.11-1.28) while the three with the largest lags
(0.036-0.044 s: `r_thigh_r_knee`, `r_ankle_r_foot`, `l_knee_l_shin`) still ring hard enough to make
their step measurements meaningless (t90 0-60 ms, traverse speed 15-40 rad/s against a loop that
saturates at 6-9). There is a real tension there and it may be structural: **on the joints needing
the largest overshoot, the lag that reproduces the SWING amplitude destroys the STEP response.**

Next move is a re-fit of `feedback_lag_s` WITH the deadband in place -- one sweep round of
`track2_actuator_gate.py --lag_sweep` plus one verification run, ~15 minutes of CPU -- and, if the
tension survives that, a second free parameter (most likely a per-joint deadband, since the deadband
is what trades rest-quiet against overshoot). Do NOT reach for `armature` or `damping`: the plan
forbids faking the overshoot that way, and the mechanism above is the honest version.

### For whoever picks this up

* `scripts/track2_actuator_gate.py` is the tool. `--lag_sweep a,b,c` with `--num_envs` equal to the
  number of values runs every candidate in parallel under an identical command stream and prints the
  per-joint fit table directly.
* `r_shin_r_ankle` measures 0.91 on the robot -- it UNDERSHOOTS -- and the model cannot go below
  ~1.00 with the loop saturated. It takes zero lag and is the one joint whose direction the model
  does not reproduce.
* The gate is HUNG UP. Ground friction, foot contact and rail sag stay unmeasured until the robot
  lands. Passing it is necessary, not sufficient.
* Two joints (`r_knee_r_shin`, `l_ankle_l_foot`) cannot be driven at the robot's own command span in
  sim: the URDF limits clip them to 0.559 and 0.757 rad against the robot's 1.001 and 1.234. Either
  the robot exceeds its URDF limits or those limits are wrong. Worth a look before Stage D, and NOT
  the same question as the hip-roll wall, which is fixed.

## 2026-07-28 (cont.) -- STAGE B re-fit: pos/cmd now matches the robot joint by joint; step-phase criteria still fail

Re-fitted `feedback_lag_s` **with the servo position deadband in place** (the first fit predated it
and was invalidated by it). One 8-env sweep 0.024-0.056 s under an identical command stream, then a
verification run. Also corrected the gate's own STEP protocol -- see below.

### pos/cmd, sim vs robot, after the re-fit

| joint | sim | robot | fitted lag [s] |
|---|---|---|---|
| r_hip_r_thigh | 1.16 | 1.11 | 0.034 |
| r_thigh_r_knee | 1.29 | 1.30 | 0.036 |
| r_knee_r_shin | 1.31 | 1.28 | 0.034 |
| r_shin_r_ankle | 1.02 | **0.91** | 0.024 (floor) |
| r_ankle_r_foot | 1.64 | 1.65 | 0.045 |
| l_hip_l_thigh | 1.21 | 1.22 | 0.035 |
| l_thigh_l_knee | 1.17 | 1.15 | 0.033 |
| l_knee_l_shin | 1.42 | 1.45 | 0.047 |
| l_shin_l_ankle | 1.12 | 1.17 | 0.032 |
| l_ankle_l_foot | 1.15 | 1.10 | 0.033 |
| **mean** | **1.251** | 1.19 | -- |

**Nine of ten joints land within 0.05 of their measured value, and the mean (1.251) is inside the
1.19 +- 0.10 gate.** Before Stage B the mean was 0.77 and no joint exceeded 1.0. `sat frac` is 0.00
on every joint. `r_shin_r_ankle` is the one joint whose DIRECTION the model cannot reproduce: the
robot undershoots (0.91) and a saturated loop cannot go below ~1.00, so it takes the floor lag.

### A protocol error in the gate, found and fixed

The bench swept with `fast_slew 600` deg/s -- it **ramped** the command, it did not jump it (the
`fast_slew` field is in every `sysid` block of `plen_pot_calibration.json`). The gate's STEP phase was
commanding an instantaneous jump, i.e. measuring a different experiment and reading back a t90 and a
traverse speed that were never comparable with the bench's. Fixed: `--step_slew_deg_s`, default 600.

### Still failing, and the diagnosis

The step-phase criteria (dead time / t90 / traverse speed within 20 %) still fail on the joints with
the largest fitted lag: readings like `t90 0-30 ms` and `traverse speed 24-81 rad/s` against a loop
that saturates at 6-9 rad/s are not physical, so **the measurement is contaminated, not the model
merely wrong**. The contamination has a cause worth stating: those joints still show a residual
oscillation at rest, so the gate's noise-band threshold (measured over the settle window, as a bench
operator would) inflates and the 10 %/90 % crossings land in the wrong place.

That residual is the same limit cycle the servo deadband was added to kill -- reduced, not
eliminated, on the joints whose lag is 33-47 ms. Two candidate next moves, in order:

1. **Measure the step phase from a fresh reset instead of after the swing phase**, so nothing is
   ringing when it starts. Cheap, and it settles whether this is measurement or model.
2. If the residual survives that, open a **per-joint position deadband** (currently one global
   0.017 rad). The deadband is precisely what trades rest-quiet against overshoot, so a joint that
   needs 47 ms of lag to hit its swing amplitude may simply need a wider one.

Do NOT reach for `armature` or `damping`.

### Note on the fitted parameter, restated

`feedback_lag_s` is FITTED, not measured -- it is the one number in the servo model that is not
traceable to a bench figure. `PROMPT_MOTOR_DATA.md` (repo root) is a self-contained brief for
collecting the raw traces that would replace it with a measurement, along with the torque numbers
that are currently unbacked guesses.

### 2026-07-28 -- `PROMPT_MOTOR_DATA.md` revised after operator review

The first draft asked for traces but did not say which sim guess each capture was supposed to
retire, so three of my own derived/assumed numbers had no capture at all. Rewritten as a table keyed
**one row per unbacked sim parameter**. Added: minimum-motion staircase (measures
`servo_error_deadband_rad`, currently a 1 deg datasheet-class assumption and load-bearing -- it is
what stops the servo loop limit-cycling at rest); repeatability sweeps (measure within-joint vs
between-joint variance, which is what `BENCH_SPREAD` +-40 %/+-70 % is guessing at); a 3-minute
downlink gap-distribution soak (measures `transport_delay_range_ms` and the drop-out burst process,
both of which are arithmetic rather than measurement today, and the same run the UART-tail task
needs); and a servo-power-off free-decay capture (`armature`, `joint_friction_range`, both pure
guesses, and it needs no servo power at all).

**Operator decision: the 5 V rail-under-load measurement is dropped from this round.** Recorded in
the prompt with its consequence -- `torque_derate_range = (0.8, 1.0)` stays a guess, and Stage E
still lists the rail measurement as a blocking prerequisite before first ground contact. Deferred,
not cancelled. The rail also stays in the prompt's SAFETY section, where "all ten pots read 0-6
counts means the rail is dead, not the pots" is a different thing entirely.

## 2026-07-29 -- STAGE B on MEASURED data: the fit is gone, and the robot contradicts the gate's own target

The 2026-07-29 bench round (`plen_servo_traces.jsonl`, 1624 raw traces, `plen_motor_data_report.md`)
landed. Every servo parameter in the sim is now traceable to a measurement, `feedback_lag_s`
included -- it was the one fitted number in the whole model. CPU only, no GPU, nothing committed.

Gate score, same command each time (`--num_envs 16 --device cpu`):

| run | fails | blocked | character of the failures |
|---|---|---|---|
| baseline (2026-07-28 fitted model, re-run today to confirm) | 23 | -- | unphysical: dead time -10 ms, traverse speed 81 rad/s |
| measured parameters in | 13 | -- | all physical, all within ~30 % |
| + three protocol/model corrections below | **4** | **6** | see "what still fails" |

Stage A smoke stayed green throughout: **99 checks, 0 failures** on `--build --hifi`, and the plain
`--build` branch passes separately.

### The finding that matters most: the robot answers this question two different ways

The gate's headline target is mean `pos/cmd` **1.19**, from the 2026-07-27 hung capture where a
policy drove the whole body at once. The 2026-07-29 round contains a **controlled** version of the
same measurement -- P2, one joint driven at +-30 deg (60 deg peak to peak, LARGER than most of the
gait spans), every other joint parked, 0.3-4 Hz:

**the single-joint gain is <= 0.99 on every joint at every frequency.** It never exceeds 1.

Both numbers are the same robot, hung the same way, on the same rig. So `pos/cmd > 1` is not a
property of an MG90S on this machine; it is something the whole-body regime does. The most likely
mechanism is that the robot hangs from a compliant harness and its limbs back-drive each other
through the gear lash, which the sim's rigidly pinned base cannot reproduce and arguably should not.

This matters because the 2026-07-28 model reached 1.251 by giving each joint a FITTED feedback lag
of 24-47 ms -- 2-6x the now-measured 0-30 ms. That reproduced a whole-body number by making every
joint overshoot on its own, i.e. by putting a whole-body effect inside the actuator. The gate now
measures both regimes (a SOLO phase, one joint per env) so that trade cannot be made silently again.

With measured lags the sim reads **solo 0.98-1.08 against the robot's 0.90-0.99** (8 of 10 joints
within 0.15, the other two not comparable -- see below) and **whole-body 1.005 against 1.19**.

**Recommendation, and it is the operator's call because it changes a gate criterion, not code:**
read Stage B on the SOLO comparison and demote mean `pos/cmd` 1.19 to a diagnostic. The solo number
is a controlled experiment with a known amplitude, a known frequency and one moving part; 1.19 is an
uncontrolled by-product of a policy run on a swinging harness. **I have not changed the criterion.**
The gate still fails on it and is reported as failing.

### Three corrections that were not parameter values

1. **The env was subtracting the wrong latency.** Each bench dead time is end-to-end, so the env
   subtracted the deployment transport midpoint (34 ms) to get the servo's own share. But the bench
   rig is not the walk downlink: it issues one RPC straight to the MCU, while the 26-42 ms belongs to
   the 100 Hz UART bridge the parallel track is trying to shrink. With the re-measured dead times
   (25-62 ms) that wrong subtraction floored half the joints at zero. Now it subtracts
   `BENCH_RIG_LATENCY_S = 0.010` (a half PWM frame at the rig's 50 Hz -- the one nameable component;
   the MCU tick sits in the same budget and is not separable, so each servo dead time is an upper
   bound). **Consequence for training: total dead time in sim rises from ~40 ms to ~56-72 ms**, which
   is what the plan's own control-loop budget says the robot has, and it eats directly into the
   Stage D catch-step margin against 1/omega = 120 ms.

2. **`t90` was being compared across two different definitions and two different experiments.**
   Reading `t9_trace_report.py::_step_metrics`: its `t90` is an ABSOLUTE trace time from the command
   instant, so it CONTAINS the dead time -- the gate was subtracting it. And its published figure is
   a MEDIAN POOLED OVER FOUR AMPLITUDES (15/30/60/90 deg) and both directions, driven ONE JOINT AT A
   TIME, so a single 60 deg all-joints step was scored against a number no experiment produced. The
   gate now runs the whole 4x2 protocol per joint (one joint per env) and pools it the same way,
   including the report's own exclusion of range-limited traces.

3. **The step phase was still measuring its own ring-down.** Even after moving REST/STEP ahead of
   SWING, parking for 0.4 s before a 90 deg step is not enough time to arrive, and the recording
   started while the joint was still moving -- `l_ankle_l_foot` read a dead time of **1.3 ms**. Park
   settle is now 0.8 s and the onset threshold is built from the pre-step park window at 3 sigma,
   which is what the bench estimator does.

### Applied from measurement

`feedback_lag_s` **measured, not fitted** (sine total lag minus step dead time, per joint; two
independent estimators agree within 3-24 % on eight of ten). Dead time, backlash, t90 and loaded
speed re-measured. `servo_deadband_rad` **measured per joint** (0.0045-0.0185, median 0.0120) where
the sim had one global datasheet-class 0.017. Scalar fallbacks moved with the medians:
`deadband_rad` 0.038 -> 0.0330, `max_speed_rad_s` 6.023 -> 6.560.

Two report findings deliberately NOT averaged away and carried into the table: CH2's loaded speed is
contaminated by an intermittent potentiometer (bad wiper/mux contact, ~50x attenuation for 1 min
43 s) so it keeps its 2026-07-26 value and the joint wants resoldering; CH10's step- and
sine-derived lags disagree by 39 % and its derived feedback lag floors at 0.

`scripts/track2_bench_table.py` now re-derives the frozen table from the 2026-07-29 report instead of
`plen_pot_calibration.json` (deliberately not re-exported by that run, so it is a 2026-07-26
artefact). It verifies all ten joints including the derived-lag arithmetic: **BENCH TABLE MATCHES**.

### The rest-oscillation prediction was tested and is dead

P6 held every joint still for 30 s: within-window sigma 0.0049-0.0066 rad, which IS the documented
pot noise floor, and creep 0.0007-0.0018 rad. **The joints do not buzz.** The sim's servo loop is
capable of a permanent limit cycle -- it had a 14 deg one before the deadband, and a residual on the
high-lag joints after -- so this is now a gate criterion, not a footnote. Sim rest sigma is
**0.00000-0.00034 rad** on all sixteen joints. The limit cycle is gone, and with it the
contamination that made 2026-07-28's step numbers meaningless.

### The URDF disputes the machine, in both directions

The gate now prints URDF headroom against measured travel, because the URDF silently decides which
bench amplitudes are reproducible and then the comparison stops being like-for-like:

| joint | URDF | robot achieved | |
|---|---|---|---|
| `r_knee_r_shin` / `l_knee_l_shin` | +-0.280 | >= +-0.633 / +-0.714 | **URDF 2.3x too tight** |
| `r_ankle_r_foot` / `l_ankle_l_foot` | +-0.380 | >= +-0.730 / +-0.729 | **URDF 1.9x too tight** |
| `r_hip_r_thigh` / `l_hip_l_thigh` | +-0.530 | +-0.464 / +-0.421 (servo end) | **sim stronger than the machine** |

The knee/ankle rows are lower bounds -- the joint tracked the command all the way to the largest
amplitude the bench asked for, so nobody knows how much further it goes. Those four joints cannot run
the 60 or 90 deg bench steps in sim at all, so their `t90` and loaded speed are BLOCKED, not failed.

The hip-roll row is the one that should worry Stage D. Those two joints stop tracking at 48-53 deg
when commanded 90, so **the +-0.55 rad Stage A adopted is about 20 % beyond what the servo actually
reaches**, and the sim's hip roll does reach it. That is the exact axis a lateral catch-step is made
of. The capture-point arithmetic still closes at the measured reach (0.1055 * sin(0.464) = 4.68 cm
against 4.21 cm needed at dv 0.35), so this is a margin problem, not a wall -- but the margin is
thinner than the plan's table says. `TRACK2_PLAN.md` says the robot model is settled and not to
re-validate geometry; on this point the measurement disputes it, and I have not touched the URDF
because that needs a USD reconversion and is the operator's call.

**It also invalidates the two hip-roll SOLO comparisons on the ROBOT side**: P2 swept every channel
at the same +-30 deg = +-0.524 rad, which is more than those joints reach, so their published gains
(0.83 / 0.86) are clipped commands rather than tracking ratios -- 0.464/0.524 = 0.886 accounts for
most of it. Marked BLOCKED for that reason, not scored.

### What still fails, honestly

```
GATE FAILED -- 4 criterion/criteria:
  - mean pos/cmd 1.005 outside 1.19 +- 0.10
  - r_hip_r_thigh: dead time 57.2 vs 40.1 (>20 %)
  - l_hip_l_thigh: dead time 19.3 vs 25.5 (>20 %)
  - l_ankle_l_foot: dead time 38.4 vs 31.0 (>20 %)
```

The `pos/cmd` line is the target dispute above. The three dead-time misses are +17 / -6 / +7 ms on
ten joints, and the plausible mechanism for the positive ones is that a reversal must traverse
2 x backlash before the output moves -- `r_hip_r_thigh` has the largest lash in the set (0.0666 rad)
and the slowest measured speed (4.57 rad/s), which is 29 ms of traverse on its own. Subtracting a
lash-traversal term from each servo's dead time would probably close it, and I did not do it: it is
another derived correction on top of three, and it deserves its own decision.

**Not measurable, restated:** `saturation_effort` 0.19 Nm, `effort_limit` 0.18 Nm and
`torque_derate_range` (0.8, 1.0) remain guesses -- no torque sensor, no current sense, `rail` is
harness crosstalk. The cheapest fix is in the report: a lever arm and a kitchen scale on one
DETACHED servo. That would also settle whether the sim's hip roll being stronger than the machine is
the torque number or the joint limit.

Also unchanged and still true: this gate is HUNG UP. Ground friction, foot contact and rail sag stay
unmeasured until the robot lands. Passing it is necessary, not sufficient.

## 2026-07-30 -- OPERATOR DECISION: SOLO is the Stage B criterion. Travel re-measurement handed back.

Two decisions taken by the operator on the 2026-07-29 evidence:

1. **The gate is read on SOLO.** Mean `pos/cmd` 1.19 is demoted to a printed diagnostic and passes
   or fails nothing. Reason on record: the robot answers the same question two ways, and only the
   single-joint sweep is a controlled experiment (known amplitude, known frequency, one moving
   part). The whole-body 1.19 came from a policy run on a compliant harness, and the 2026-07-28
   model only reached it by fitting per-joint feedback lags 2-6x the measured values -- i.e. by
   putting a whole-body coupling effect inside the actuator.
2. **The operator is re-measuring the actual travel of all sixteen axes by hand.** The URDF is not
   being touched until those numbers land.

### What changed in the code

`SOLO_GAIN_TOL` 0.15 per joint stays, and a new `SOLO_MEAN_TOL` 0.10 gates the MEAN across the
comparable joints -- the successor to `mean pos/cmd 1.19 +- 0.10`. A per-joint tolerance alone cannot
see a systematic bias: eight joints each 0.14 high would all pass individually while the whole model
tracked better than the machine. The gate also now FAILS if the SOLO phase did not run at all
(`--num_envs < 16`, or a sweep is active), because a silent skip would leave nothing testing the
actuator's amplitude response.

`MEASURED_HALF_TRAVEL_RAD` is restructured for the incoming numbers: per-entry SERVO END vs LOWER
BOUND labels, unknown joints simply absent, and a note stating what the re-measurement must record.
**Both quantities per joint, because the difference decides which sim parameter is wrong:** the hard
mechanical stop (joint moved by hand, servo limp -- drop the PCA9685 OE, do NOT cut the 5 V rail,
the potentiometer is the servo's own and dies with it) is what the URDF limit should equal; the
angle the servo can reach under power against the limb's weight is a TORQUE question, and a shortfall
there is not fixable by editing the URDF.

### Gate after the switch

```
GATE FAILED -- 3 criterion/criteria:
  - r_hip_r_thigh: dead time 57.2 vs 40.1 (>20 %)
  - l_hip_l_thigh: dead time 19.3 vs 25.5 (>20 %)
  - l_ankle_l_foot: dead time 38.4 vs 31.0 (>20 %)
```

SOLO passes on all eight comparable joints, mean 1.01 against the robot's 0.95, **bias +0.058**
inside +-0.10 -- the sim tracks slightly better than the machine, which is the direction to expect
while the hip-roll torque numbers are still guesses. Six criteria remain BLOCKED on the URDF-vs-
machine travel disagreement and are waiting on the operator's measurement. Rest passes on all
sixteen joints; every comparable step criterion passes.

### The backlash-traversal hypothesis for the dead-time trio: tested and REFUTED

Last entry proposed it: the bench parks then reverses, so its end-to-end dead time contains a
2 x backlash traversal that the sim then simulates a second time. Arithmetic settles it without
burning a run (`2*backlash/loaded_speed` per joint):

| joint | lash traversal | current error | error if subtracted |
|---|---|---|---|
| `r_hip_r_thigh` | 29.1 ms | +17.1 | **-12.0** |
| `l_hip_l_thigh` | 13.3 ms | -6.2 | **-19.5** |
| `l_ankle_l_foot` | 5.8 ms | +7.4 | **+1.6** |
| seven joints that currently PASS | 5.8-13.3 ms | 0 | **-7.7 to -13.3, all newly failing** |

It fixes one joint, doubles the error on a joint that is already too FAST (subtracting can only hurt
there), and breaks seven that pass. **Not adopted.** The `l_hip_l_thigh` row is decisive on its own
and needs no simulation to see.

### What the three remaining misses probably are, and why I did not chase them

They are +17 / -6 / +7 ms. The data's own view of how repeatable a per-joint dead time is:

| joint | 2026-07-26 | 2026-07-29 | change |
|---|---|---|---|
| `r_hip_r_thigh` | 91.0 ms | 40.1 ms | **-51** |
| `l_hip_l_thigh` | 84.7 ms | 25.5 ms | **-59** |

Same robot, same rig, same hung-up condition -- the report attributes it to the estimator and says
so plainly, and the joint ORDERING changed completely between sweeps (`r_hip_r_thigh` went from the
slowest joint in the set to a middling one). Meanwhile the variance decomposition found feedback lag
per-joint identity NOT separable from repeat noise at all, and the sine sweep found total lag nearly
uniform at 53-64 ms across every joint.

So a +-20 % per-joint tolerance is tighter than the quantity's own demonstrated repeatability, and
tuning three joints to close 17 ms would be fitting estimator noise. **Recommendation, not applied:**
either relax the dead-time criterion to what the data supports, or gate on the sine total lag
(53-64 ms, near-uniform, two estimators agreeing) instead of the per-joint step dead time. Left for
the operator, same as the criterion change above -- it is a gate decision, not a code fix.

## 2026-07-30 (cont.) -- criterion switched to the SINE TOTAL LAG, and it immediately found something

Operator decision: replace the per-joint step dead time with the sine sweep's total lag. Done. The
switch paid for itself in one run -- the new criterion sees a model gap the old ones structurally
could not.

### How the lag is measured in sim

The SOLO phase already drives one joint per env with a sinusoid, so the same sweep now also yields
the PHASE of the fundamental: for `x = A sin(wt + phi)`, `sum(x cos wt) ~ A sin phi` and
`sum(x sin wt) ~ A cos phi`, so `phi = atan2(c, s)` and `lag = -(phi_pos - phi_cmd) / (2 pi f)`.
Same estimator as `t9_trace_report.py`, no fitting. The DC term is removed first -- these joints
swing about a non-zero default pose and a mean offset rotates the fundamental's phase.

### First attempt was wrong, and the failure was diagnostic

Gating on the report's headline number -- the median over its `>= 1.5 Hz` rows -- read **22-107 ms
in sim against the robot's tight 53-64**, and the sim's per-joint value tracked its loaded speed
almost monotonically. That is the signature of saturation, not of latency: at the P2 amplitude of
+-0.524 rad the peak commanded rate is `2 pi f A` = **5.9 rad/s at 1.8 Hz and 13.2 rad/s at 4 Hz**,
against measured loaded speeds of 3.90-8.33. From 1.8 Hz up, both sides are slew-limited and the
phase is set by the speed cap.

Nothing saturates below ~1.18 Hz, so the criterion is read at **0.8 Hz** -- the same sweep the gain
criterion uses. `bench_sysid.SINE_LAG_MS` now carries the robot's lag PER FREQUENCY (extracted from
the report's per-channel tables) instead of only the high-frequency median. The high-frequency rows
are kept as a printed diagnostic: they are the only measurement that tests the rate cap where it
binds, and they show the robot saturating more gently than a hard rate limit does.

### What the criterion found

At 0.8 Hz the sim reads **15.6-81.1 ms against the robot's 48.9-76.4** -- systematically SHORT, and
far more spread out. Two separate problems, and the gate can now see both:

**1. `servo_gain` was never fitted to anything.** It has sat at 60 1/s since it was introduced,
because the 2026-07-28 sweep found it moved `pos/cmd` by <0.1 and concluded it was "not the knob".
That was true of the AMPLITUDE and false of the PHASE: at a non-saturating amplitude the loop is
first-order and the gain is exactly its bandwidth. `--gain_sweep` now runs a per-joint grid
(env `g * n_j + j`), so one 64-env run fits it against the measured phase.

**2. The per-joint dead-time spread is noise, and it is what makes the sim's lag spread too wide.**
The sim's spread comes from `dead_time_s` (25-62 ms per joint); the robot's measured total lag is
near-uniform. The report's own variance decomposition already said per-joint lag identity is not
separable from repeat noise, and the two sweeps of the same machine disagree by -51 and -59 ms on
the hip rolls. `--uniform_dead_time` tests it directly.

### The trade-off, measured -- and no parameter value closes it

| configuration | lag fails | t90 / speed fails | total |
|---|---|---|---|
| `servo_gain` 60, per-joint dead time (**current code**) | 8 | 0 | **8** |
| `servo_gain` 45, uniform dead time | 5 | 1 | **6** |
| `servo_gain` 30, uniform dead time | 4 | 3 | **7** |

Uniform dead time is a clear win on its own: it pulls the sim's lag spread from 15.7-98.4 into
46-75 against the robot's 48.9-76.4, and it improves the solo-gain bias from +0.059 to +0.027 --
with FEWER parameters, not more.

The gain, though, is a see-saw. Lowering it buys phase and pays for it in step response: at 30 the
lag failures drop to 4 but `t90` fails on two joints and loaded speed on a third. **No value
satisfies both**, and that is a statement about model STRUCTURE, not about a number: the real servo
arrives as fast as the sim does on a large step, yet carries ~15-20 ms more phase lag on a small
slow sinusoid. A pure dead time plus a rate-saturated loop cannot do both.

**The physically-motivated candidate, and the bench already bounded it: joint friction.** Stiction
costs proportionally more time when a joint is creeping through a small slow excursion than when it
is traversing a large fast step -- exactly the asymmetry above. P8 measured that **six of ten joints
did not move at all when the servo went limp**, i.e. static friction exceeds the gravity torque at
that pose, and the report says the sim's `joint_friction_range = (0.003, 0.02)` may be too low. The
robot's own low-frequency rows corroborate it: lag rises to 65-89 ms at 0.3 Hz, where the joint is
creeping slowest.

**Nothing adopted.** The code still ships `servo_gain` 60 and per-joint dead times; both experiments
are gate flags (`--servo_gain`, `--uniform_dead_time`), reproducible in one command. Three things
want an operator decision, in the order I would take them:

1. Adopt **uniform dead time** -- evidence-backed, fewer parameters, better on both metrics.
2. Raise **`joint_friction_range`** toward what P8 bounds, and re-measure the phase before touching
   the gain. This is the candidate that explains the residual instead of trading it around.
3. Only then fit `servo_gain`, if anything is left.

---

## 2026-07-30 (cont.) -- T11 RANGE OF MOTION applied: the URDF was wrong on all twelve leg joints

The operator's re-measurement arrived as `plen_rom_limits.json` / `.md` (T11 range-of-motion app,
2026-07-29T17:30). It is a **commanded-angle** measurement -- no potentiometer, no ADC fit -- so it
does not carry the discount TRACK2_SIM2REAL.md (1d) had to apply to the pot-derived survey, where
only two of ten channels were believable. Sixteen of sixteen axes complete.

### What it says

The URDF is **tighter than the machine on every one of the twelve leg joints**, by up to 0.77 rad
(`r_ankle_r_foot` lower), 0.67 (`r_knee_r_shin` lower), 0.63 (`l_ankle_l_foot` upper). But the
headline is not the tightness -- it is that **two joints are not tight, they are on the wrong side**:

| joint | URDF | machine (T11) |
|---|---|---|
| `r_hip_r_thigh` | -0.15 .. +1.50 | **-0.524 .. +0.436** |
| `l_hip_l_thigh` | -1.50 .. +0.15 | **-0.436 .. +0.698** |
| `rb_servo_r_hip` | -1.57 .. +1.57 | -1.309 .. +0.960 |
| `lb_servo_l_hip` | -1.57 .. +1.57 | -0.524 .. +1.833 |

The URDF gives the right hip roll 1.50 rad of travel in the direction the machine can only do 0.436,
and 0.15 where the machine does 0.524. That is not a scale error, it is a misplaced range, on the
axis a lateral catch-step is made of. The hip YAWS, modelled as symmetric +-1.57, are strongly
asymmetric on the machine and in opposite directions left to right.

T11 also independently confirms the 2026-07-29 P1 finding it was supposed to test: the training
asset's symmetric +-0.55 rad hip roll is **more than the machine has** on three of its four ends.

### Applied

`bench_sysid.MEASURED_TRAVEL_RAD` (raw travel, 16 axes), `ROM_LIMIT_RAD` (travel minus T11's 0.05
rad margin, intersected with the command path's clamps -- 12 legs only), `ROM_PULSE_CLIPPED` (which
ends are LOWER BOUNDS because the 600-2400 us pulse window ran out first), `ROM_SIGN_UNVERIFIED`
(the four arm channels). `MEASURED_HALF_TRAVEL_RAD` is now DERIVED as `min(|lo|, hi)` rather than
hand-entered, so it cannot drift from the table it summarises.

New cfg `rom_limit_override`: `"suggested"` (training default, keeps the safety margin),
`"measured"` (the gate, which has to reproduce the bench's own amplitudes), or `None`.
`scripts/track2_bench_table.py` now diffs the frozen ROM table against its JSON the same way it
already diffs the bench table, and `track2_smoke.py --build` checks the limits landed on the right
joints **by name** -- `find_joints` does not promise query order and these are per-joint values.

**The arms are deliberately not written.** T11 CH12-15's channel-to-joint map and sign were taken by
inspection and never verified on the robot; a wrong sign swaps which end is which. Their
`urdf_too_tight_rad` is ~0 anyway.

### What it changed at the gate

**BLOCKED: 6 -> 3.** All three survivors are the same thing, and none of them is fixable in sim:
the robot's own P2 sine sweep drove +-0.524 rad into `r_hip_r_thigh` (+-0.436 reachable),
`l_hip_l_thigh` (+-0.436) and `r_ankle_r_foot` (+-0.489). Their published gains 0.83 / 0.86 / 0.98
are **clipped commands, not tracking ratios** -- clip alone predicts 0.83 / 0.83 / 0.93, which is
0.83 and 0.83 on the nose. **To clear these, re-sweep CH1, CH5 and CH7 at an amplitude they can
actually reach (+-0.40 rad).** That is a bench task, not a sim task.

**GATE FAILED -- 14 (was 8).** That is not a regression: unblocking added 8 previously unjudgeable
`t90`/loaded-speed criteria and 6 of them fail. The old URDF had been hiding them. The 8 sine-lag
failures are unchanged, as expected -- limits do not move phase at 0.8 Hz.

The `t90` errors go **both ways** -- sim slower on `r_thigh_r_knee` (141 vs 98) and `l_thigh_l_knee`
(174 vs 129), faster on `r_ankle_r_foot` (106 vs 134) and `l_knee_l_shin` (96 vs 133). A
mixed-direction error is not one scalar being wrong.

### Two gate defects found and fixed while doing this

1. **The safety margin was reading as a modelling error.** `head_lo/head_hi` already hold back 0.02
   rad, and T11's margin is 0.05; the sum was exactly enough to make the 90 deg step unrunnable on
   three joints, and the gate reported NOT COMPARABLE for a reason that was entirely our own safety
   factor. The gate now takes the `"measured"` table and allows the guard band as tolerance.
2. **A step that ENDS on a mechanical stop is a stop-collision test, not a step response.**
   `l_ankle_l_foot` travels -0.524..+1.484, so the 60 deg step parked it 0.02 rad off its own hard
   stop; the bounce collapsed t10->t90 and the gate read **16.1 rad/s out of a servo whose slew cap
   was pinned at 6.61**. Amplitudes must now clear the travel by the same guard. This fixed
   `r_shin_r_ankle` (200.5 -> 153.6 against 152.5, now PASSES) and `l_shin_l_ankle` (178.5 -> 143.9
   against 136.9, now PASSES).

### One joint is still contaminated, and it is characterised, not guessed

`l_ankle_l_foot` still reports 16.1 rad/s against a 6.61 cap. New `--dump_step` prints the traces
before pooling, and they show why: at 15 deg the two directions travel **0.160 and 0.518 rad on a
0.262 rad command**. The joint overshoots and rings, and because the pooled medians are taken field
by field, one contaminated trace can set the median speed while another sets the median t90 --
producing an arithmetically impossible pair.

Tested, not assumed: new `--uniform_servo_deadband` gives every joint the median 0.0120 rad instead
of its own (`l_ankle_l_foot` owns the smallest of the ten, 0.0045). It **largely cleans that joint's
traces** -- travel goes to 0.251/0.295 against the 0.262 command, and six of eight traces sit
exactly on the 6.61 cap -- but it **breaks `l_hip_l_thigh`** (t90 and loaded speed both fail) and
the total goes 14 -> 16. Another see-saw. Not adopted.

I also had the cause wrong at first and am correcting it here: this is **not** the same thing as the
joint's rest residual. `l_ankle_l_foot`'s REST sigma (0.00135, p2p 0.00436 -- three decades above
the eight joints that read 0.00000) is **identical** across both deadband settings, so it is a slow
settle from the spawn pose, not a deadband-driven limit cycle.

### Nothing adopted from any experiment

Shipping: `servo_gain` 60, per-joint dead times, per-joint servo deadbands, and now the T11 limits
(`rom_limit_override="suggested"` for training, `"measured"` for the gate). Every experiment is a
flag: `--servo_gain`, `--uniform_dead_time`, `--uniform_servo_deadband`, `--rom_limits`,
`--dump_step`.

The operator decision list is unchanged and still in this order -- T11 did not touch any of it,
because joint limits do not move phase:

1. Adopt **uniform dead time**.
2. Raise **`joint_friction_range`** toward what P8 bounds, and re-measure the phase.
3. Only then fit `servo_gain`.

Plus one new bench task, which is the only way to clear the last 3 BLOCKED criteria:
**re-sweep CH1 / CH5 / CH7 at +-0.40 rad.**

### 2026-07-30 (cont.) -- arm signs verified, and a hole I left in the gate

The operator verified T11 CH12-15 on the machine: **all four signs read +1**, which is what the JSON
had assumed by inspection. `ROM_SIGN_UNVERIFIED` is now empty (kept as a live, checked concept, not
deleted) and `ROM_LIMIT_RAD` carries all sixteen axes. The arm changes are small -- the largest is
`l_shoulder_ls_servo`'s upper end, 0.15 -> 0.037.

Closing a hole from the previous entry: `"measured"` wrote the RAW travel, and several joints move
further than the deploy path can **command** them -- `r_knee_r_shin` travels to -2.18 rad but
bottoms out at -1.5708 as a command (MCU +-90 deg), `r_shoulder_rs_servo` reaches +2.97 against
+1.5708. A sim holding the raw travel is stronger than the machine in a way the policy would exploit
and the robot could never reproduce. New `COMMAND_REACHABLE_RAD` (from the JSON, checked by
`track2_bench_table`) and derived `ROM_REACH_RAD = travel intersected with it`; the mode is now
`"reachable"`, and `MEASURED_HALF_TRAVEL_RAD` derives from it too. Gate result unchanged at
**14 fail / 3 blocked** -- the clamp only binds where the gate never drove.

Also fixed: the TRAVEL comparison flagged **all sixteen rows** as SIM TIGHTER. `lo_room` is signed
and was being compared against a magnitude. It now compares magnitudes, against `ROM_REACH_RAD`, and
marks separately where the command path rather than the mechanism is the binding constraint.

### 2026-07-30 (cont.) -- the ±0.40 rad re-sweep ran, and it refutes the clip explanation

The bench task the previous entry called "the only way to clear the last 3 BLOCKED criteria" is
**done on the machine**: CH1 / CH5 / CH7 re-swept at ±0.400 rad (±22.9°), same rig, same eight
frequencies 0.3–4 Hz, one joint at a time, body hung up. Driver
`deploy/unoq_bringup/t9_resweep_amp040.py` in the **track1** worktree; 24 new P2 captures appended to
`plen_servo_traces.jsonl` at the repo root (1678 lines now, P2 = 160, `cmd.amp_deg = 22.9`); full write-up in
`plen_motor_data_report.md` §12. No reflash and no servo-power cycle were needed — the app was
already flashed and its four files md5-matched the worktree.

**The result is not what the plan predicted.** Gain at 0.8 Hz, clipped ±0.524 → clean ±0.400:

| ch | joint | ±0.524 | ±0.400 | Δ | plan's clip-alone prediction |
|---|---|---|---|---|---|
| 1 | `r_hip_r_thigh` | 0.831 | **0.879** | +0.048 | 0.83 |
| 5 | `r_ankle_r_foot` | 0.978 | **0.981** | +0.003 | 0.93 |
| 7 | `l_hip_l_thigh` | 0.865 | **0.872** | +0.007 | 0.83 |

CH5 and CH7 move by less than the sweep's own repeat spread (CH7's two ±0.524 repeats differ by
0.016 at 0.8 Hz), so **their published gains were real tracking ratios, not clipped commands**. Only
CH1 moves meaningfully, and by a quarter of what the clip argument predicted.

Why the prediction was wrong, so it is not repeated: `reach / amp` predicts the loss of a **peak**,
while the gain estimator is a least-squares projection onto the **fundamental** — shaving the tips
off a sinusoid barely moves it. And the travel is asymmetric about the origin on all three joints
(CH1 −0.52..+0.44, CH7 −0.44..+0.70, CH5 −1.87..+0.49), so only the nearer end could clip at all:
one half-cycle, not both.

**Standing conclusion for the gate:** the two hip rolls really do track only 0.87–0.88 where the
knees/shins/ankles track 0.93–0.99. That is a servo/load property to be reproduced, not an artifact
to be discounted — and it is the same two joints Stage D's lateral catch-step depends on.

**Bonus, independent support for option B (friction).** Amplitude was the only variable, nothing is
slew-saturated at 0.8 Hz on either amplitude, and every joint lags MORE at the smaller amplitude:
+3.6 ms (CH1), +2.0 (CH5), +2.3 (CH7). A pure dead-time-plus-lag servo would be amplitude-independent
here. Three for three, in the direction stiction predicts. Measure, not inference — have it in hand
before bisecting `--joint_friction`.

Also: `t9_trace_report.py`'s P2 block now groups by **(channel, commanded amplitude)** instead of by
channel, and takes `--rom plen_rom_limits.json` to label each group CLIPPED / inside travel. Without
that split the new sweep would have been pooled with the clipped one and averaged away the very thing
it was run to separate.

**NOT DONE, deliberately — the operator scoped this session to the re-sweep only ("只要±0.40 rad
重掃"). Next agent's first job, and it is now a pure sim/desk task:**

1. `bench_sysid.SINE_GAIN` / `SINE_LAG_MS`: replace the three joints' rows with §12's ±0.400 tables.
2. `SINE_AMP_RAD` (0.5236) is **global** and both the gate's SOLO drive and its clip test read it.
   It needs to become per-joint (0.400 for these three, 0.5236 elsewhere) or the sim will be driven
   at an amplitude the robot's new numbers were not measured at.
3. Then drop the clip-based BLOCKED branch in `track2_actuator_gate.py` for these three joints —
   the measurement is no longer clipped, so they become pass/fail. Expect CH1 to be the interesting
   one: 0.879 against a sim that currently reads its solo gain from a clipped 0.83.
4. Re-run the gate (needs GPU go) and record whether 3 BLOCKED / 14 fail moves.

---

## 2026-07-30 (cont.) -- B TESTED AND REFUTED as the lever; BLOCKED goes to ZERO; the real lever was my own unmeasured constant

### B: joint friction. Tested, refuted as the 30 ms lever, confirmed as a real 2-4 ms effect.

The gate had never modelled friction at all -- NOMINAL deletes the `joint_parameters` DR term and the
USD's joint friction is 0, so **every gate number before today was a frictionless joint.** New
`--joint_friction` pins it (lo == hi, still one robot, not a draw).

| friction [N m] | fails | what happened |
|---|---|---|
| 0 (shipped) | 15 | — |
| 0.02 (top of the cfg's guess) | **23** | lag essentially UNCHANGED (42.2 vs 42.4, 81.1 vs 81.1, 15.7 vs 15.7); loaded speed collapses (`r_thigh_r_knee` 7.0 -> 4.4) |
| 0.05 | **31** | four joints' lag explodes to 292-414 ms -- that is stiction STALLING the joint, not adding phase; gain bias +0.278 |

No monotone useful region. Coulomb friction is a torque offset; at 0.8 Hz and +-0.524 rad the joint
peaks at 2.6 rad/s, far above breakaway, so it subtracts torque (slows the traverse) rather than
delaying onset. I also ran the criterion at **0.3 Hz** in case the effect only shows where the joint
creeps: friction 0 vs 0.02 gave **identical** lag (59.0/58.6, 27.4/26.7, 20.5/22.6).

### The operator's re-sweep settled the amplitude question, and it supports the MECHANISM

CH1/CH5/CH7 re-swept at +-0.400 rad. Two results, both in `bench_sysid.SINE_GAIN_CLIPPED`'s docstring:

1. **The clip explanation was wrong on two of three joints.** `r_ankle_r_foot` +0.003 and
   `l_hip_l_thigh` +0.007 moved less than the sweep's own repeat spread; only `r_hip_r_thigh` moved
   (+0.048, a quarter of the predicted 0.83 -> reach/amp). The prediction failed because the
   estimator projects onto the fundamental, which a shaved peak barely moves, and all three travels
   are asymmetric so only one half-cycle could clip. **The two hip rolls genuinely track 0.87-0.88
   where everything else tracks 0.93-0.99** -- a real property of those two axes, which are exactly
   the ones Stage D's lateral catch-step is made of.
2. **The lag is amplitude-dependent, and the dependence grows as frequency falls** -- +16.4 / +4.7 /
   +20.7 ms at 0.3 Hz, +3.6 / +2.0 / +2.3 at 0.8 Hz, ~0 at 1.8 Hz. Amplitude was the only variable
   and nothing saturates at or below 0.8 Hz. Pure dead time plus feedback lag is
   amplitude-INDEPENDENT and cannot do that. Stiction can.

**Can the sim reproduce it? Measured, 2x2 at 0.3 Hz** (sim lag increase from +-0.524 to +-0.400, ms):

| joint | sim, friction 0 | sim, friction 0.02 | robot |
|---|---|---|---|
| `r_hip_r_thigh` | +1.1 | +1.2 | **+16.4** |
| `r_ankle_r_foot` | +2.2 | +2.9 | +4.7 |
| `l_hip_l_thigh` | +0.9 | +1.0 | **+20.7** |

Right direction, right mechanism, **fourteen times too small on the two hip rolls** -- and friction
contributes only +0.1 to +0.7 of it. So: the operator's reading of the physics is correct and the
model cannot deliver it at any friction value that does not wreck everything else.

### BLOCKED: 3 -> 0

Every one of the ten instrumented joints is now judged on both criteria, at the amplitude its own
reference row was swept at (`SINE_SWEEP_AMP_RAD`, honoured by the gate's SOLO phase -- driving the
sim at a different amplitude than the robot would fold the amplitude-dependence into the residual).
Solo gain passes on **9 of 10**; the exception is `l_hip_l_thigh` (1.02 vs 0.87).

### The actual lever was a number I made up

`BENCH_RIG_LATENCY_S = 0.010` is subtracted from every measured dead time before it becomes the sim's
command delay. **It is my own estimate -- half a PWM frame at the bench rig's 50 Hz -- not a
measurement.** If the report's onset search already times from the MCU's command instant, the PWM
frame is part of the servo's real dead time on the deploy path too and subtracting it double-counts.
New `--rig_latency` makes it a knob. It is worth more than any other single change:

| configuration | fails | of which lag | gain bias |
|---|---|---|---|
| current code | **15** | 8 | +0.076 |
| A `--uniform_dead_time` | 14 | 8 | +0.078 |
| `--rig_latency 0` | 13 | 7 | +0.079 |
| B `--joint_friction 0.02` | 23 | 8 | +0.082 |
| A + C `--servo_gain 45` | 11 | 5 | +0.056 |
| **A + `--rig_latency 0`** | **9** | 4 | +0.077 |
| **A + `--rig_latency 0` + C 45** | **7** | **2** | +0.057 |

**The two surviving lag failures are the two hip rolls** -- the same two joints the re-sweep singles
out on gain (0.87-0.88) and on amplitude-dependence (+16 to +21 ms). Gain, lag and
amplitude-dependence all point at the same two axes, so what is missing is not a global model
parameter: it is a load-dependent property of the two joints that carry the most lateral gravity load
when the robot hangs.

Bug found and fixed while doing this: `--rig_latency` combined with `--uniform_dead_time` was
silently overwritten by the latter, making the pair indistinguishable from `--uniform_dead_time`
alone (it hardcoded `BENCH_RIG_LATENCY_S`). The 11-fail row above was measured before that fix and is
correct as `A + C` with the rig latency still at 10 ms.

### Nothing adopted

Shipping is unchanged: `servo_gain` 60, per-joint dead times, per-joint deadbands, rig latency 0.010,
friction left to the DR term. New flags: `--joint_friction`, `--rig_latency`, `--fb_lag_at_solo_hz`.

**Ordered recommendation, revised by the measurements:**

1. **Settle `BENCH_RIG_LATENCY_S` from the report's own estimator, not from my arithmetic.** It is
   worth 5 of the 8 remaining failures when combined with A, and it is the only parameter in the
   whole actuator model that is neither measured nor gated. Read `t9_trace_report.py`'s onset search
   and decide whether the 10 ms is already inside the published dead times.
2. **Adopt A (uniform dead time)** -- still free, and it is what lets a uniform +10 ms land evenly.
3. **Only then C.** At gain 45 it is worth a further 2 failures, but it still trades phase for step
   response, and after (1) and (2) the residual is concentrated in two joints rather than spread over
   eight -- which is a different problem and may not want a global gain at all.
4. **Rejected:** B as a lever (23 fails at the cfg's own upper bound, 31 at 0.05, no phase effect at
   either frequency), D uniform deadband (16), and raising feedback lag -- which **moves phase the
   WRONG WAY**: re-deriving it at 0.8 Hz took `r_hip_r_thigh` from 42.4 to **23.8 ms** and blew loaded
   speed to 27.4 rad/s, because staler feedback makes the loop see a larger error longer, saturate,
   and arrive EARLIER. That also retroactively explains the 2026-07-28 fitted model: its 2-6x lags
   were buying amplitude, not lag.

---

## 2026-07-30 (cont.) -- ADOPTED. Gate 15 -> 9, zero blocked. Three changes, one of them settled from firmware.

Operator: "照你覺得最有可能符合真實的狀況去修". Three changes, in the order the evidence supports.

### 1. `BENCH_RIG_LATENCY_S` 0.010 -> 0.005 -- settled from the firmware, not estimated

This was the one parameter in the actuator model that was neither measured nor gated, and it was
mine. Verified in code rather than assumed:

* `t9_trace_report.py` -- **"The capture starts AT the command instant"**, and `dead_s` comes
  straight off that trace clock. So everything between command and pulse edge is INSIDE the
  published dead time.
* `t9_pot_app/sketch.ino` (the sysid rig) -- **`#define PWM_HZ 50`**. A PCA9685 duty change takes
  effect at the next pulse edge: uniform 0-20 ms, **median 10 ms**.
* `t10_walk_app/sketch.ino` (the deployed robot) -- **`PWM_HZ_DEFAULT 100`**. Same delay, half the
  size: **median 5 ms**.
* The sim models neither. `zoh_period_steps = 1` latches every policy step, contributing nothing.

So the correct subtraction is `10 (bench PWM) - 5 (deploy PWM) = 5 ms`, not 10. Taking the full 10
made every joint 5 ms quicker than the robot can ever be, on top of a deficit already 20-45 ms in the
same direction. Still folded in rather than modelled: the deploy PWM phase is 0-10 ms of JITTER, not
a constant 5.

### 2. Command dead time is now UNIFORM (`hifi.servo_dead_time_uniform = True`)

Every joint takes `MEDIAN_DEAD_TIME_S`. The per-joint spread (25.5-62.2 ms) does not survive
re-measurement -- the two hip rolls moved -51 and -59 ms between two sweeps of the same machine with
their ordering inverted, and the report's own variance decomposition says per-joint lag identity is
not separable from repeat noise. This is a claim about THIS quantity only; the servo error deadband
and the hip rolls' gain are per-joint and real, and `--uniform_servo_deadband` (tested, 16 fails)
stays rejected.

### 3. `servo_gain` 60 -> 30 -- determined from the phase criterion

It had never been fitted to anything. The 2026-07-28 conclusion that it was "not the knob" (a
60 -> 520 sweep moved `pos/cmd` < 0.1) is true of AMPLITUDE and false of PHASE: below saturation the
loop is first-order and this gain is its bandwidth. Measured on the corrected base:

| gain | fails | of which lag | solo-gain bias |
|---|---|---|---|
| 60 | 14 | 7 | +0.078 |
| 40 | 9 | 4 | +0.052 |
| **30** | **9** | **3** | **+0.043** |
| 20 | 19 | 7 (overshot -- now too SLOW) | — |

30 and 40 tie on count. 30 wins on both criteria the operator designated, and its residual errs
toward MORE lag than the robot -- the safe direction, because a sim with too little lag teaches a
policy tighter feedback than the hardware supports, and that is the failure that lands on the floor.

### Where it stands

**GATE: 9 failed, 0 blocked** (from 23 at the Stage B baseline, 15 this morning).

* solo gain: **10 of 10 pass**, bias +0.043 (best recorded)
* solo lag: 7 of 10 pass
* rest: 16 of 16 pass
* remaining: 3 lag (`r_hip_r_thigh` 61.2/80.0, `l_hip_l_thigh` 49.1/63.4, `l_shin_l_ankle`
  75.4/62.8), 4 `t90`, 2 loaded speed

**Two of the three surviving lag failures are the hip rolls**, and that is now a coherent finding
rather than a loose end: they are also the only joints whose measured gain is 0.87-0.88 against
0.93-0.99 everywhere else, and the only ones whose lag jumps +16 to +21 ms when the amplitude drops
(sim reproduces +1). Gain, lag and amplitude-dependence all single out the same two axes -- the ones
carrying the most lateral gravity load on the harness, and the ones Stage D's catch-step is made of.
That is a per-joint load/compliance property, not a global parameter, and no global knob will close
it.

Verified: bench + ROM tables match their sources, `--build` and `--hifi` smoke both green,
`plen_issac/` untouched. Not committed.

---

## 2026-07-30 (cont.) -- HIP ROLLS FIXED. Gate 8 failed / 0 blocked. Session end.

Operator: fix the two hip rolls' phase lag first, skip the rest if awkward. Done -- both now pass.

### Gear lash was the obvious candidate and it is REFUTED

Lash is the one term that could give lag, reduced gain and amplitude dependence at once, and
`r_hip_r_thigh` owns the largest of the ten (0.0666 rad). Measured with the new `--backlash_scale 0`:
removing it entirely moves the sim's lag by **4.3 ms** (61.2 -> 56.9) and **1.4 ms** (49.1 -> 47.7).

Why it cannot work in this loop: the servo's feedback reads the REAL, post-lash joint position
(correct -- the MG90S pot is load-side), so during a lash dwell the error keeps integrating and the
reference clears 2*lash almost immediately. The sim's lash-driven amplitude dependence is +1.1 / +0.9
ms against the robot's +16.4 / +20.7.

### What it actually is: per-joint loop bandwidth

`bench_sysid.SERVO_GAIN` -- the two hip rolls take **20 1/s**, everything else the global 30. Four
independent measurements single out the same two joints in the same direction:

| | loaded speed | gear lash | robot gain | lag rise at smaller amplitude, 0.3 Hz |
|---|---|---|---|---|
| `r_hip_r_thigh` | **4.57** | **0.0666** (largest) | 0.879 | **+16.4 ms** |
| `l_hip_l_thigh` | **3.90** (slowest) | 0.0260 | 0.872 | **+20.7 ms** |
| other eight | 4.94-8.33 | 0.019-0.043 | 0.93-0.99 | <= +4.7 ms |

Slowest, lowest gain, most lag, most amplitude-dependent. Lower closed-loop BANDWIDTH gives lower
gain and more phase together -- one parameter, two independent observations agreeing on it -- and
lower bandwidth is what the same servo does under a heavier load. These two carry the whole leg's
weight laterally on the hung harness, and they are the axes Stage D's catch-step is made of.

Result at 20: `r_hip_r_thigh` **80.5 vs 80.0**, `l_hip_l_thigh` **66.7 vs 63.4** -- both pass, and
both solo gains stay inside tolerance.

### Standing at the gate: 8 failed, 0 blocked

From 23 at the Stage B baseline. Solo gain **10 of 10**, bias **+0.042** (best recorded). Solo lag
**9 of 10** -- the only survivor is `l_shin_l_ankle` (75.4 vs 62.8, sim too SLOW, the safe
direction). Rest 16 of 16.

Remaining 7: four `t90` (`r_hip_r_thigh` 150.8/118.0, `r_thigh_r_knee` 153.0/97.6, `r_ankle_r_foot`
90.5/134.2, `l_hip_l_thigh` 149.3/113.6, `l_thigh_l_knee` 197.7/129.0), two loaded speed
(`r_knee_r_shin` 6.0/7.7, `l_shin_l_ankle` 4.9/6.5), one lag. **Cost of the hip-roll fix, stated
plainly:** `l_hip_l_thigh`'s `t90` was passing at gain 30 and now fails, and `r_hip_r_thigh`'s got
worse (143.8 -> 150.8). Net -1 failure. The operator asked for the phase and accepted the trade.

`t90` is a *step* measurement and its errors go both ways (three joints too slow, one too fast), so it
is not one scalar being wrong. It is the natural next thing to look at, and it is not a latency
question.

### Final adopted state of the actuator model

Everything measured except one global number, and that one is now determined from the phase criterion:

| term | value | source |
|---|---|---|
| command dead time | 38.6 ms, **uniform** | bench median; per-joint spread is repeat noise |
| bench rig latency removed | **5 ms** | 50 Hz sysid PWM minus 100 Hz deploy PWM, both read from firmware |
| loaded speed | per joint, 3.90-8.33 | bench |
| gear lash | per joint, 0.019-0.067 | bench |
| servo error deadband | per joint, 0.0045-0.0303 | bench P4 staircase |
| feedback lag | per joint, 0-30 ms | sine total minus step dead time |
| `servo_gain` | **30**, hip rolls **20** | phase criterion (the only observable that sees it) |
| joint limits | T11, 16 axes | commanded-angle ROM measurement |
| joint friction | 0 (DR term only) | tested and rejected as a lever |

Verified: bench + ROM tables match their sources, `--build` and `--hifi` smoke green,
`plen_issac/` untouched, nothing committed.

## 2026-08-05 -- `loaded_speed` IS NOT A CONSTANT. The gate was scoring two different measurements against each other.

Started from the handoff's item 1: `t90` and loaded speed, "a STEP question rather than a latency
one", errors going both ways so not one scalar. Both halves of that turn out to be true, and the
reason is the same for both.

### `--dump_step` on the one joint that was too FAST

`r_ankle_r_foot`, the only `t90` failure in the optimistic direction (90.5 vs 134.2):

```
    amp  dir  use     cmd  travel    dead     t10     t90   speed
     15   +1    1   0.262   0.263    34.3    42.0    75.2    6.33
     30   +1    1   0.524   0.524    32.8    45.8   106.0    6.96
     60   +1    0   0.935   0.959    32.5    52.6   160.1    7.14
     90   +1    0   0.935   0.957    32.5    52.9   160.2    7.13
```

`use 0` on 60 and 90: the T11 range of motion cannot run those steps, so the sim's pooled median is
the median of 15 and 30 deg only -- exactly 90.5. The robot's 134.2 is a median over 15/30/60/90.
Same name, different measurement. Note also that the sim's "90 deg" row is a 53.6 deg move
(`cmd 0.935` on both), so it is not a second data point either.

### Re-deriving the robot's own numbers PER AMPLITUDE

`t9_trace_report.analyse_step` re-run over `plen_servo_traces.jsonl` grouped by
`amp_deg_requested` instead of pooled (same analyser, same travel-ratio filter, only the pooling
differs). Every instrumented joint:

| joint | 15 | 30 | 60 | 90 | published median |
|---|---|---|---|---|---|
| `r_ankle_r_foot` t90 ms | 115.7 | 115.0 | 148.6 | 189.4 | 134.2 |
| `r_ankle_r_foot` speed | **2.27** | 5.56 | 8.44 | **10.02** | 7.14 |
| `l_hip_l_thigh` speed | 2.86 | 5.35 | 6.06 | -- | **3.90** |
| `r_thigh_r_knee` speed | 1.74 | -- | -- | 8.27 | **2.11** |

The traverse rate rises 3-5x from a 15 deg step to a 90 deg one on every joint. The published
`loaded_speed_rad_s` is a median over each joint's own trace mix, and the mixes are not the same:
`r_thigh_r_knee` has 8 usable traces at 15 deg and 3 at 90, so its 2.11 is essentially its 15 deg
number, while `l_knee_l_shin` has 10 at each amplitude and its 8.33 sits mid-range.

Frozen into `bench_sysid.STEP_SPEED_BY_AMP_RAD_S` with the reasoning; the gate's `--dump_step_amp`
prints the sim's side of the same table.

### What that does to the eight failures

Read like for like, the eight are three different things:

* **Three joints already match** at every amplitude and were never the problem
  (`l_knee_l_shin` -13..+11 %, `l_ankle_l_foot` -4..+9 %, `r_knee_r_shin` +5..+22 %).
* **`r_thigh_r_knee`'s +57 % is a pooling artifact.** Matched: -7 % at 15 deg, +38 % at 90.
* **Five joints are genuinely too slow at EVERY amplitude** -- `r_hip_r_thigh` (+26..+53),
  `l_hip_l_thigh` (+32..+88), `l_thigh_l_knee` (+22..+79), `r_shin_r_ankle` (+17..+26),
  `l_shin_l_ankle` (+14..+39). These are exactly the five lowest published medians (3.90-6.51),
  and `max_speed_rad_s` is applied as a HARD CAP: `l_hip_l_thigh` is pinned at 3.90 where the
  machine demonstrably does 6.06.
* **`r_ankle_r_foot` is too fast at 15 deg only** (-35 %), and fine at 30 and 60.

### The structural contradiction, and the term that resolves it

The robot's 0.8 Hz phase implies a loop bandwidth near 37 1/s; its step traverse implies ~10 1/s.
No single first-order `servo_gain` is both, which is why the 2026-07-30 gain sweep could improve
one criterion only by spending the other. The rise is a LINEAR ramp whose slope grows as roughly
sqrt of the distance (raw trace, `r_ankle_r_foot` 15 deg: 5.5 / 16.5 / 22.0 / 17.1 ms per quarter)
-- an acceleration bound, not a rate bound and not a first-order lag. An acceleration bound is also
invisible at 0.8 Hz (that sweep needs ~5 rad/s^2), so the two observables stop competing.

Added as `hifi.servo_accel_rad_s2` (default 0 = off) inside the servo loop, after the speed clamp,
with the loop's velocity carried in `env._servo_rate`. Disabled is stored as `+inf` so the clamp is
a branch-free no-op and no per-substep device sync is needed to ask whether any env has it on.

### Measured. Each lever ALONE makes it worse; that is the point.

| run | fails |
|---|---|
| baseline (reproduces 2026-07-30) | **8** |
| `--servo_accel 30` | 19 |
| `--servo_accel 50` | 14 |
| `--servo_accel 80` | 9 |
| `--speed_large` | 9 |
| `--speed_large --servo_accel 80` | 9 |
| **`--speed_large --servo_accel 120`** | **6** |
| `--speed_large --servo_accel 200` | 7 |

The accel bound alone only ever slows things down, and five joints were already too slow -- so it
fixes `r_ankle_r_foot` (that `t90` failure disappears at 80) and breaks four others. Raising the
caps alone makes the small-amplitude overshoot worse. Together they are the 8 -> 6.

SOLO is untouched by either: solo gain per joint is identical to three decimals
(0.980 0.954 0.978 ... both runs), lag still fails only `l_shin_l_ankle`, rest still 16 of 16.
That is the acceleration bound being invisible at 0.8 Hz, as predicted before the run.

### NOT ADOPTED -- this needs an operator decision, and it is the same decision twice made before

`--speed_large` changes a parameter the gate also SCORES AGAINST, so three of the six remaining
failures are the criterion arguing with itself: `r_shin_r_ankle` 6.5 vs 5.0, `l_hip_l_thigh` 4.9
vs 3.9, `l_thigh_l_knee` 7.8 vs 4.9 -- all "sim now too FAST" against a pooled median the sim no
longer uses. Scored against the large-amplitude reference instead they are -16 %, -19 % and -10 %,
i.e. all three pass, and the count would be **3**: `r_thigh_r_knee` t90 (the pooling artifact),
`l_thigh_l_knee` t90 (+32 %), `l_shin_l_ankle` lag (unchanged, and in the safe direction).

But that is a restatement of a criterion, which on this project is the operator's call -- SOLO vs
SWING and sine-total-lag vs step dead time both were. The honest options:

1. **Cap at the large-amplitude rate and score loaded speed there too.** Coherent, and defensible:
   a cap should be fitted where it binds. Costs: the target stops matching the published bench
   column, so `track2_bench_table.py` needs a second reference row.
2. **Score `t90` and loaded speed PER AMPLITUDE** against `STEP_SPEED_BY_AMP_RAD_S`, dropping the
   pooled comparison entirely. Strictly more information and it removes the range-of-motion
   mismatch at the root, but it is a bigger change to the gate and raises the criterion count.
3. **Leave the pooled criterion and do not adopt either lever.** Then the 8 stands, and it should
   be recorded that four of the eight are known not to be model error.

My recommendation is 2, with 1 as the cheap version. Nothing is adopted in the shipped config:
`servo_accel_rad_s2` defaults to 0 and `--speed_large` is a flag, so a plain gate run still
reproduces the 8.

### One thing this changes regardless of which option wins

The sim is optimistic at SMALL amplitude on the one joint where it is optimistic at all, and a
walking gait is made of small joint moves. Pooled scalars average that regime together with 90 deg
steps the policy will never command. Whichever criterion is adopted, the amplitudes near the gait's
own working range are the ones that matter for transfer.

Verified: bench + ROM tables match their sources, `--build` and `--hifi` smoke green,
`plen_issac/` untouched, nothing committed.

### Option 2 scored for real, so the choice is not made on a guess

`t90` re-scored per amplitude against the per-amplitude robot table, +-20 % band, cells the sim
cannot run (`use 0`) SKIPPED rather than failed:

| | comparable cells | outside +-20 % | skipped as not-the-same-experiment |
|---|---|---|---|
| baseline | 26 | **15** | 10 |
| `--speed_large --servo_accel 200` | 26 | **7** | 10 |

Two things this settles that the pooled count could not:

1. **The pooled median is hiding ten genuine mismatches.** The shipped gate reports 5 `t90`
   failures; per amplitude there are 15. `r_knee_r_shin` (+22 % at 60), `r_shin_r_ankle` (+26 / +23
   at 30 and 60) and `l_shin_l_ankle` (+25 / +39 at 15 and 60) all PASS the pooled criterion today
   while being outside the band at every amplitude they can be compared at.
2. **And inventing one.** `r_ankle_r_foot`'s pooled -33 % is a single real cell (15 deg, -35 %);
   its 60 and 90 rows are a 53.6 deg move and are not comparable to the robot's at all.

After the two levers, **six of the seven residual cells are at 15 deg** (`r_hip_r_thigh` +28,
`r_ankle_r_foot` -28, `l_hip_l_thigh` +20, `l_thigh_l_knee` +60, `l_shin_l_ankle` +39; plus
`l_shin_l_ankle` +28 at 60 and `r_thigh_r_knee` +28 at 90 on 3 robot traces). The residual is a
SMALL-AMPLITUDE problem, which is the regime a gait actually uses.

It also shows why a GLOBAL accel is the wrong final form: going 120 -> 200 took `r_ankle_r_foot`'s
15 deg cell from -35 % to -28 % while pushing `l_shin_l_ankle`'s from +25 % to +39 %. One bound
cannot serve a joint that is too fast and one that is too slow. Per-joint accel, fitted from each
joint's own amplitude-to-rate slope in `STEP_SPEED_BY_AMP_RAD_S`, is the form the data supports --
and that fit only becomes possible once the criterion is stated per amplitude.

Caveat on the cells, stated so nobody over-reads them: this scores `t90` only (loaded speed per
amplitude would be a second set), and two cells rest on 3 robot traces each (`r_thigh_r_knee` at
90 deg, `l_hip_l_thigh` at 60 deg). A minimum-n rule is needed before these become gate criteria.

## 2026-08-05 (cont.) -- OPERATOR DECISION: option 2 then option 1. Both ADOPTED. The criterion now sees what the median was hiding.

Operator: "先二再一". Per-amplitude criterion first, then the large-amplitude cap. Both are in.

### What shipped

**Option 2 -- the step criterion is now per amplitude.** `t90` and traverse speed are scored cell
by cell (joint x amplitude) against `bench_sysid.STEP_T90_BY_AMP_MS` / `STEP_SPEED_BY_AMP_RAD_S`.
Three outcomes that are NOT failures, each printed rather than swallowed:

* **SKIP** -- the sim's range of motion cannot run that step, so the two moved different distances
  and are not the same experiment. 10 cells. The old whole-joint `urdf_blocks` BLOCK is gone with
  the pooled medians: a range limit now costs exactly the cells it prevents.
* **DIAG only, too thin** -- fewer than `MIN_ROBOT_TRACES` (5) robot traces behind the cell.
  1 cell. Without this the per-amplitude criterion would trade the median's bias for thin-cell
  variance.
* **DIAG only, contaminated** -- `CONTAMINATED_SPEED_JOINTS`. `r_thigh_r_knee` is CH2, the
  intermittent pot; `BENCH` already discards its 2026-07-29 speed and the per-amplitude table
  inherits the same fault. Caught by its own gate output: a `+243 %` cell that is a wiring
  problem, not a model one. Its `t90` cells are kept, as the pooled table keeps its 97.6 ms.

**Option 1 -- the slew cap is each joint's large-amplitude rate.** `_bench_speed` now comes from
`bench_sysid.adopted_speed_vector()`; `--speed_pooled` restores the old median for A/B.

### Measured, 64 envs

| run | fails |
|---|---|
| `--speed_pooled` (old cap, new criterion) | 30 |
| **adopted (both options)** | **22** |
| adopted + `--servo_accel` 80 / 120 / 160 | 33 / 28 / 24 |

25 cells judged, 10 skipped, 1 thin. The count is NOT comparable to the pre-2026-08-05 "8": each
cell carries up to two criteria and there are 25 of them, where the pooled form had 2 per joint.

The cap is worth 8 criteria. **The acceleration bound is not adopted** -- worse at every value
tried, and its own fit says why: `a = v^2/A` per joint scatters 27-115 % WITHIN a joint, and on 9
of 10 joints the 15 deg cell wants the lowest `a` of all. Small amplitude is slower than a rate
bound AND slower than an acceleration bound predict. The flag stays for the next attempt.

### What the criterion exposed, and it is one thing

Of the 22: **four `t90`** (three of them at 15 deg) and **seventeen SPEED, every one at 15 or 30
deg, every one sim TOO FAST** (+21 % to +179 %), plus the unchanged `l_shin_l_ankle` total lag.

The pooled median hid all seventeen. The mechanism is not rate at all -- it is TRAVEL:

```
15 deg command: sim travels 0.263 rad (100 % of command)
                robot travels 11.0-12.5 deg (73-83 %)
```

The robot has a large steady-state shortfall on small steps and the sim has none. The servo error
deadband (0.012 rad) accounts for ~4.6 % of a 15 deg move; the robot shows ~18 %. Since
`speed = 0.8 * travel / (t90 - t10)`, a sim that completes the full move while the robot stops
short reads as "too fast" even where the timing matches -- which is exactly the pattern: `t90`
mostly passes, speed mostly fails.

**This is why the acceleration bound could not work.** It is a rate lever aimed at a travel defect.

### Next experiment, named

Joint friction. It was "tested and rejected as a lever" on 2026-07-30 -- but that test ran against
the OLD, too-low caps, where 0.02 N.m collapsed loaded speed and made things worse. With the caps
now at the large-amplitude rates there is headroom that did not exist then, and gravity droop plus
stiction on a hung limb is the obvious source of an 18 % shortfall that scales with how small the
move is. Re-run `--joint_friction` against the per-amplitude criterion before anything else.

### One more thing this session broke and fixed

`track2_smoke.py --hifi` failed after option 1 landed: its per-joint DR check still centred on
`BENCH[...].loaded_speed_rad_s`, so it was validating a draw against a centre nothing used any
more. Fixed by giving the value ONE definition, `bench_sysid.adopted_speed_vector()`, read by the
env, the gate and the smoke test alike. The check earned its keep -- it caught a live divergence
the same hour it appeared.

Verified: bench + ROM tables match their sources, `--build` and `--hifi` smoke green,
`plen_issac/` untouched, nothing committed.

## 2026-08-05 (cont.) -- JOINT FRICTION RE-TESTED against the per-amplitude criterion. Rejected again, and now for a stated reason.

The 2026-07-30 rejection ran against the old, too-low caps, where friction collapsed loaded speed.
With the caps at the large-amplitude rates there is headroom that did not exist then, so it was
worth re-running. It still loses, but the shape of the loss is the useful part.

| friction [N.m] | total fails | small-amp SPEED fails (15/30 deg) | t90 fails |
|---|---|---|---|
| 0 (control) | **22** | 16 | 4 |
| 0.005 | 21 | 15 | 4 |
| 0.010 | 26 | 13 | 8 |
| 0.020 | 32 | **10** | 15 |
| 0.035 | 37 | 11 | 19 |

Friction DOES buy small-amplitude speed -- 16 failures down to 10 -- so the mechanism is real. It
just costs `t90` about twice as fast as it buys, and the net is worse at every value above 0.005.

**Why it cannot work, and it is the same shape of error as the acceleration bound.** PhysX Coulomb
friction is a force that does not depend on amplitude; the defect DOES. A flat lever against a
sloped defect can only drag the whole traverse down. The accel bound was a rate lever aimed at a
travel defect; friction is a torque lever that is flat where the defect is not.

### The lead this run actually produced

The robot's shortfall is not proportional, it is a roughly CONSTANT ANGLE:

```
r_ankle_r_foot:  15 deg -> 12.3 (short 2.7)   30 -> 27.6 (short 2.4)   60 -> 57.6 (short 2.4)
```

Across the ten joints the shortfall runs 2.4-5.8 deg at every amplitude. A fixed angular shortfall
is DEADBAND PLUS LASH, not friction -- and the measured values add up: servo deadband 0.26-1.74 deg
plus gear lash 1.1-3.8 deg = 1.7-5.7 deg, against an observed 2.4-5.8.

So the parameters may already be right and **the sim is cancelling them**. This is the mechanism
already recorded on 2026-07-30 for lash -- "the feedback reads the real, post-lash joint position,
so the error keeps integrating and the reference clears 2*lash almost immediately" -- and the same
argument erases the deadband: the loop drives until the REAL position is inside it, so the sim
finishes a 15 deg step at 0.263 rad on a 0.262 rad command, a shortfall of zero.

The real machine's loop does not do that. Two candidates, both measurable on the bench and neither
decidable from here:

1. The effective deadband under a moving arrival is larger than the P4 staircase found. P4 walked
   the command up in static rungs; a joint arriving with momentum and then hunting is a different
   regime.
2. The servo stops driving on arrival and the limb then sags back within the deadband, which the
   servo does not correct. This produces a fixed angular shortfall AND would be specific to the
   HUNG bench posture -- inverted, or absent, when the leg is weight-bearing.

**If (2) is what is happening, some part of those 17 speed failures is a property of the test rig
and must not be modelled into the walking robot.** That changes whether the residual should be
"fixed" at all, so it is worth the bench time to separate.

### What to measure next, and it is one capture

Same step protocol, but record the FINAL STEADY-STATE position against the command, in two
postures: hung (as now) and weight-bearing. The difference between them separates candidate 2 from
candidate 1 outright. `PROMPT_MOTOR_DATA.md` is the place to add it.

Nothing adopted from this run: `joint_friction` stays 0 and remains a DR term only.

Verified: gate control run reproduces 22, `plen_issac/` untouched, nothing committed.

## 2026-08-05 (cont.) -- P9 CAME BACK. My rig hypothesis was wrong, with the sign inverted. It is TORQUE.

The capture requested in `PROMPT_MOTOR_DATA.md` ran on the real robot the same day
(`plen_servo_traces_p9.jsonl`, 342 traces + 342 steady-state points, two channels, two postures).
It answers the question and it does not answer it the way I guessed.

### The prediction table, scored

| what I wrote | measured |
|---|---|
| same in both postures => it is the servo, enlarge the effective deadband | **NO** |
| smaller or reversed when weight-bearing => rig artefact, DO NOT MODEL IT | **NO, and backwards** |
| grows with amplitude in both => torque | **YES** |

Weight-bearing makes the shortfall **1.68x** (`r_ankle_r_foot`) and **1.95x** (`l_thigh_l_knee`)
WORSE, and it grows with amplitude in both postures. Median `completion`: hung 0.923 / 0.821,
weight-bearing **0.813 / 0.566** -- and `l_thigh_l_knee` bearing weight has individual samples at
**-0.16**, i.e. the load drives it backwards.

**The "exclude it as a hanging artefact" plan I wrote into this log and the handoff was exactly
backwards and is now struck.** The effect is larger in the posture the robot walks in. Anyone
reading the 2026-08-05 (cont. 2) entry should read this one with it.

### What it means for the model

A fixed angular deadband plus lash is posture-independent and amplitude-independent by
construction, so it cannot produce either observation. Running out of torque produces both.
Consequences:

* **Do NOT enlarge `servo_error_deadband_rad` or `backlash_rad` to close the gate.** That was the
  obvious next move and P9 rules it out: it would over-correct small amplitudes and still
  under-correct large ones.
* `saturation_effort` (0.19), `effort_limit` (0.18) and `torque_derate_range` (0.8, 1.0) are the
  gap. They have been "guesses, worth measuring some day" since Stage B began. **P9 puts them on
  the critical path.** A lever arm and a kitchen scale on one detached MG90S still settles all
  three, and it is now the cheapest thing standing between Stage B and a defensible model.
* The gate hangs the robot (`--pin_air 0.30`) and the sim completes ~1.00 where the hung robot
  manages 0.923 -- so the sim is short even in the EASIER posture. Whether the criterion should
  compare against the hung rows or the weight-bearing ones is a criterion decision, i.e. the
  operator's; the gate now prints both next to its own number and gates on neither.

Frozen as `bench_sysid.P9_SHORTFALL_DEG` with the caveats the capture itself states (two channels
only; `short deg` and `completion` differ by a lash term and are not one ratio apart).

### Testable now, without new hardware

`--effort_scale` scales `saturation_effort` / `effort_limit` / `effort_limit_sim` together. If
torque is really the missing term, some scale should reproduce the hung shortfall AND its growth
with amplitude -- which is the discriminating property, because unlike friction (flat in amplitude)
and unlike the acceleration bound (a rate lever), a torque limit binds harder the further and
faster the joint is asked to go. Sweep recorded below.

### Two operational hazards from the capture day, both ours to inherit

* **The PCA9685's logic supply is actually on the servo rail** on this machine -- kill servo power
  and I2C goes `mode1=255` immediately. `HARDWARE_UNOQ.md` requires VCC on 3.3 V and that is NOT in
  effect; the module's `VCC`-`V+` solder bridge is the likely cause. It must come off: a 5 V bus
  kills the MPU6050.
* **`arduino-app-cli app start` recreates the container**, so calibration state written to the
  container HOME disappears silently -- the first P9 batch produced `adc2deg: []` and all-None
  angles with no error anywhere. Now written to a bind mount. **App running does not mean
  calibration survived**; check `restored N calibrated channels` or `/api/fit?ch=5`.

### The torque hypothesis cannot be tested in this gate, and that is a property of the protocol

P9 says torque. `--effort_scale` was added to ask what value reproduces it. Swept:

| effort scale | fails | sat frac | what actually happened |
|---|---|---|---|
| 1.00 (0.19 N.m) | 22 | 0.00 | -- |
| 0.50 | 22 | 0.00 | **identical, cell for cell** |
| 0.30 | 22 | 0.00 | identical |
| 0.20 (0.038 N.m) | 22 | 0.00 | identical; shortfall moved +0.39 -> +0.20 deg at 15 deg and nowhere else |
| 0.05 | 36 | 0.00 | **collapsed** -- speed reads 49.6 rad/s, shortfall +34 / -26 deg |
| 0.02 | 62 | 0.00 | worse |

Between "makes no difference at all" and "the limb can no longer hold itself up" there is no window.
That is not a tuning failure, it is the protocol: the gate hangs a 356 g robot by the torso
(`--pin_air 0.30`), so the only load on a joint is its own limb's weight. Torque is either
irrelevant or catastrophic, with nothing in between, and the 0.05/0.02 rows are the limb dropping
rather than a servo running out of authority.

Note `sat frac` reads 0.00 throughout even where the step traces have visibly collapsed -- it is
measured in the SWING phase, not the step phase, so it is not the diagnostic for this question.
Worth knowing before someone else reads it as "torque never binds".

**And P9's hung rows cannot settle it either.** `r_ankle_r_foot` reaches only 83.6 deg of total
travel (bench MECHANICAL TRAVEL table), so its 4.66 deg shortfall at a 90 deg command is the joint
on its mechanical stop -- which is exactly the cell the per-amplitude criterion already SKIPs. The
discriminating evidence for torque is the WEIGHT-BEARING rows (1.68x / 1.95x), and the gate does
not run that posture.

### Where this leaves Stage B

Three separately-established facts, none of which contradict each other:

1. **P9's verdict stands**: the shortfall is torque, it is worse under load, and it is not a rig
   artefact. Do not enlarge the deadband or the lash to chase it.
2. **`saturation_effort` / `effort_limit` / `torque_derate_range` are the gap**, and they are still
   guesses.
3. **No sim-side sweep can determine them**, because the gate's hung protocol cannot demand enough
   torque to make them matter. The lever arm and the kitchen scale on one detached MG90S is not the
   cheap option any more -- it is the only one.

The gate is left at 22 with `--effort_scale` defaulting to 1.0. Nothing about torque is adopted.

Verified: bench + ROM tables match their sources, `--build` and `--hifi` smoke green,
`plen_issac/` untouched, nothing committed.

## 2026-08-05 (cont.) -- MG90S datasheet looked up. The numbers did not move, because they already WERE the datasheet.

Operator: look up the MG90S torque spec and assume this robot's servos match it.

### What the published part says

| | 4.8 V | 6.0 V |
|---|---|---|
| stall torque | 1.8 kgf.cm = **0.1765 N.m** | 2.2 kgf.cm = **0.2157 N.m** |
| no-load speed | 0.10 s/60 deg = **10.47 rad/s** | 0.08 s/60 deg = 13.09 rad/s |
| stall current | ~700 mA (sources quote 400-700) | |
| dead band | 1 us (TowerPro); other sources say 5 us | |

Sources: components101, TowerPro's own product page and datasheet PDF, Adafruit 1143.

### The result is a confirmation, not a change -- say so rather than booking it as progress

* `effort_limit` 0.18 was ALREADY documented as "MG90S datasheet ~1.8 kgf.cm @4.8 V". It is 0.1765.
* `saturation_effort` 0.19 sits between the 4.8 V and 6.0 V figures, which is right for a 5 V rail
  (datasheet interpolated at 5.0 V = 0.1831).
* `torque_derate_range` (0.8, 1.0) is **independently confirmed from a different direction**: stall
  torque scales with volts, the 5 V rail is measured to sag 19 %, so 4.05 V gives
  1.8 x (4.05/4.8) = 0.1489 against 0.1831 at nominal -- a ratio of **0.81**. The 0.8 lower bound
  is that number. Left alone.
* Only `velocity_limit` moved, **11.0 -> 10.47**. 11.0 had no source; 10.47 is 0.10 s/60 deg exactly.

### What the datasheet DOES buy: a torque budget for this robot

From the URDF's own mass (356 g, weight 3.49 N):

| operating point | stall torque | CoM offset at which a leg joint STALLS |
|---|---|---|
| 4.8 V datasheet | 0.1765 | **50.6 mm** |
| 5.0 V nominal | 0.1831 | 52.4 mm |
| **4.05 V (rail sagged 19 %)** | **0.1489** | **42.7 mm** |

The leg chain hip-to-foot is ~133 mm, so roughly a THIRD of a leg length of horizontal offset
stalls a leg joint. That is the quantitative form of P9: weight-bearing shortfall 1.68-1.95x hung,
`l_thigh_l_knee` completion 0.566 with samples running backwards. **The servo is marginal for
weight-bearing, not comfortable** -- and a lateral catch-step creates that offset deliberately.

One cross-check that ties the whole session together: the fastest large-amplitude traverse ever
measured on this robot is 10.02 rad/s = **96 % of the no-load speed**. A servo at 96 % of no-load
is delivering almost no torque. That is why `--effort_scale` 1.0 -> 0.2 changed nothing: the hung
bench does not load the servo, and it never could.

### Cost of the one change, stated plainly

Gate 22 -> 23. The added criterion is `r_ankle_r_foot@30deg: t90 -21 %`, which sat at -19 % before
and crossed the line. **No cell went from good to bad** -- that cell already failed on speed
(+66 %), so an already-failing cell gained a second failing criterion. Kept, because a sourced
10.47 beats an unsourced 11.0 and the cost is bookkeeping. Revert to 11.0 if the operator prefers
the count.

### What this does NOT do

The datasheet is a new part, statically loaded, on a stiff supply. These servos have been
dismantled to bring the wiper leads out and share a rail that sags 19 %. `saturation_effort`,
`effort_limit` and `torque_derate_range` are now SOURCED rather than invented, but they are still
not measurements of these units, and `armature` / `joint_friction_range` remain guesses outright.
The lever arm and kitchen scale still settles it -- with the difference that it now has a prior to
test (expect 0.15-0.18 N.m) instead of an unknown order of magnitude.

### Incidental: `plen_real.urdf` was not well-formed XML

Two comments contained `--`, which XML 1.0 forbids inside a comment. Isaac's URDF importer tolerates
it; `xml.etree` and any strict tool reject the file outright -- and this file is the SOURCE the USD
is converted from. Fixed (the `--` became `;`), verified it now parses. Found only because the
torque budget needed the link masses.

Verified: bench + ROM tables match their sources, `--build` and `--hifi` smoke green,
`plen_issac/` untouched, nothing committed.

## 2026-08-05 (cont.) -- STALL TORQUE MEASURED (0.18 N.m). It confirms the value and eliminates a suspect.

Operator ran the lever-arm measurement: **~0.18 N.m, uniform across the servos tested.** That is the
datasheet's 4.8 V figure (0.1765) and it is what `effort_limit` already carried. The longest-standing
admitted guess in the actuator model is now a measurement.

Assumption flagged in the code, correct it if wrong: taken on a bench supply, not through the
robot's own rail. If it was measured through the loaded rail it already contains the 19 % sag and
`torque_derate_range` would double-count -- that range should then collapse to (1.0, 1.0).

**What it eliminates.** The sim already applies the right stall torque, so its failure to reproduce
the robot's steady-state shortfall is NOT a wrong torque number. Two candidates survive: the sim
never demands enough torque to notice, or something other than stall torque limits the real machine
under load (dynamic rail collapse -- 12 servos x 700 mA stall is 8.4 A -- or gearbox efficiency
falling off under load, neither of which is in the model).

### Testing the first candidate: put the feet on the ground

`--pin_air 0.16` is standing height with the feet on the floor, and the base is written back to its
pinned pose every substep, so the leg becomes a closed chain against the world. A joint that moves
must push the ground. Result, against the hung reference:

| joint | amp | shortfall HUNG (sim) | shortfall GROUND (sim) | P9 robot, weight-bearing |
|---|---|---|---|---|
| `l_thigh_l_knee` | 30 | -0.99 | +0.49 | 3.58 |
| `l_thigh_l_knee` | 60 | -1.35 | **+27.67** | 3.48 |
| `l_thigh_l_knee` | 90 | -1.40 | **+89.54** | 7.96 |
| `r_ankle_r_foot` | 30 | +0.34 | +7.44 | 2.18 |
| `r_ankle_r_foot` | 60 | -0.89 | **+35.45** | 3.35 |

Speed collapses with it (`l_thigh_l_knee` at 90 deg: 8.71 -> **0.64** rad/s, -93 %).

**So the torque chain in the sim is live and does bind once the joint is actually loaded** -- the
hung criterion simply never exercises it. That answers the question that `--effort_scale` could not.

**But this is NOT weight-bearing and must not be read as reproducing P9.** A pinned base plus a foot
on the floor is a RIGID JAM: the joint is fighting a kinematically fixed world, not carrying a mass
that can move. A 90 deg knee command in that configuration is impossible to satisfy at all, which is
why the sim overshoots P9's number by roughly an order of magnitude (89.5 deg against 7.96). P9's
robot stood freely; its body could move.

### Where that leaves the model

* Stall torque: **measured, correct, not the problem.**
* The torque path in the sim: **works, but is never exercised by the hung criterion.**
* Reproducing P9 in sim needs a FREE-STANDING posture -- unpinned, foot on the ground, body carrying
  its own weight. That is a different harness from this gate, and it is much closer to what Stage C
  already has to build. **Recommend testing it there rather than bolting a third posture onto the
  actuator gate**, whose whole job is to reproduce a hung bench.
* `sat frac` reads 0.00 in every one of these runs including the ones that visibly jammed. It is
  computed in the SWING phase, not the step phase. **It is not the diagnostic for torque** and
  anyone reading it as one will conclude the opposite of the truth.

### Still open, and now short

`armature` (2e-5) and `joint_friction_range` are the only outright guesses left in the actuator
model. The remaining sim/real gap is 15-30 deg amplitude, sim too fast, hung -- median speed error
+46 % at 15 deg and +31 % at 30 deg, against +1.5 % at 60 deg. Timing is fine throughout (t90 median
|dev| 9.7 %).

No parameter changed in this entry. `effort_limit` stays 0.18 because that is what was measured.

## 2026-08-06 -- `feedback_lag_s` WAS A DOUBLE COUNT. Removing it and raising the gain: 23 -> 13, with ten fewer fitted numbers.

Operator: stay hung (the P9 physical data is a hung capture, so the sim must be measured hung too),
and keep working on the gap. The ground-contact experiment is discarded -- the operator's own read
of it, "the foot is just jammed, that is why it cannot move", matches the diagnosis.

### The arithmetic that started it

`feedback_lag_s` was derived as `sine_total_lag(0.8 Hz) - step_dead_time`. That subtraction charges
ALL of the robot's observed phase to a transport delay and NONE of it to the servo loop -- but the
loop is first-order with gain `servo_gain`, so it contributes its own phase at 0.8 Hz. Charged
properly:

| joint | robot sine total | dead time | loop phase @g=30 | sum | room left for a transport lag |
|---|---|---|---|---|---|
| `r_ankle_r_foot` | 55.1 | 33.6 | 33.0 | 66.6 | **-11.5** |
| `l_hip_l_thigh` | 55.8 | 33.6 | 49.0 (g=20) | 82.6 | **-26.8** |
| all ten | 53.4-63.6 | 33.6 | 33.0-49.0 | 66.6-82.6 | **-5.1 to -26.8** |

Every joint is already over budget before any transport lag is added, yet the model carried 0-30 ms
of it on top. The reason this survived the phase criterion is that TWO errors cancelled there: the
excess loop phase was offset by the fitted lag's own "arrive early" effect (documented 2026-07-30 --
staler feedback keeps the error large, so the loop drives harder and arrives sooner). **They do not
cancel in a step**: when a 15 deg move takes ~35 ms and the lag is 25 ms, the loop runs effectively
open for most of the move. That is exactly where the sim was too fast.

### Measured (new flag `--fb_lag_scale`, per-joint measured lags scaled by one factor, SOLO on)

| config | total | speed @15/30 | t90 | solo lag | solo gain |
|---|---|---|---|---|---|
| gain 30, lag x1.0 (SHIPPED) | 23 | 16 | 5 | 1 | 0 |
| gain 30, lag x0.5 | 20 | 8 | 8 | 3 | -- |
| gain 30, lag x0 | 33 | 10 | 12 | 10 | -- |
| gain 34, lag 0 | 15 | **5** | 5 | 4 | 0 |
| gain 37, lag 0 | 14 | 10 | 2 | 1 | 0 |
| **gain 40, lag 0** | **13** | 10 | **1** | **1** | **0** |
| gain 43, lag 0 | 16 | 13 | 1 | 1 | 0 |
| gain 45, lag 0 | 16 | 13 | 1 | 1 | -- |
| gain 55, lag 0 | 18 | 16 | 1 | 0 | -- |

Scaling the lag alone helps (16 -> 8 small-amplitude speed failures) but costs `t90` and lag; the
lag is not purely fake, and at x0 with the OLD gain everything collapses. Raising the gain to pay
for the removed lag is what makes it work, and 40 is the minimum.

### What the proposal actually buys

| | shipped (g30, lag x1) | proposed (g40, lag 0) |
|---|---|---|
| criteria failed | 23 | **13** |
| `t90` median abs dev | 9.7 % | **6.5 %** |
| `t90` cells outside 20 % | 5 of 25 | **1 of 25** |
| speed median abs dev | 32.2 % | **19.8 %** |
| speed cells outside 20 % | 17 of 24 | **11 of 24** |
| worst speed error | +178 % | **+98 %** |
| solo gain failures | 0 | 0 |
| solo lag failures | 1 | 1 |
| FITTED numbers in the model | 10 (one lag per joint) | **0** |

Every axis improves, nothing regresses, and it DELETES ten fitted per-joint values. The phase is
then explained entirely by two measured quantities (dead time) and one determined one (`servo_gain`)
rather than by a fitted delay cancelling an excess.

### NOT ADOPTED -- this overturns an operator decision and needs yours

`servo_gain = 30` was determined by the operator's own phase criterion on 2026-07-30, and the two
hip rolls were given 20. This proposal says 40 uniformly with `feedback_lag_s` zeroed. It is better
on every measured axis, but it contradicts a recorded decision, so the shipped config is untouched:
still gain 30 (hip rolls 20) and lag x1.0, still 23.

One sub-question left if it is adopted: `--servo_gain` overrides EVERY joint including the two hip
rolls, so the 13 was measured with them at 40 too. `l_hip_l_thigh` then fails nothing at all and
`r_hip_r_thigh` fails one cell, so a uniform 40 looks right -- but the four independent measurements
that singled those two out (slowest, lowest gain, most lag, most amplitude-dependent) were taken at
the old operating point and should be re-read at the new one before the 20 is deleted for good.

### ADOPTED 2026-08-06 (operator: "如果是真的就套用全關節 40、feedback_lag_s 歸零，同時測一下thigh")

Before adopting, the operator asked the right question: **is it a double count, or is the upstream
delay simply too long?** They are separable and the answer is the former.

The model's pure command delay is transport 5 ms + dead time 33.6 ms = **38.6 ms**, which IS the
robot's measured median step dead time -- it was set to the measurement, not guessed. What the sim
then reads back:

| config | sim step dead time, ten instrumented joints |
|---|---|
| gain 30, lag x1.0 | 32.6 - 66.7 ms, **scattered** |
| **gain 40, lag 0** | **42.0 - 54.1 ms, tight around 43** |

Against the robot's 38.6 median, the adopted config is +4 ms (~11 %) and its spread collapses. The
delay chain is the most accurate part of the model, so it cannot be carrying the excess phase --
which leaves the loop (physically required, gain is finite) and the fitted lag (no budget). Double
count confirmed.

Applied: `hifi.servo_gain` 30 -> **40**; `bench_sysid.FEEDBACK_LAG_SCALE` = **0.0** (the measured
`feedback_lag_s` values stay in `BENCH` as the record of what the subtraction produced, the model
just stops using them); `SERVO_GAIN` **emptied** (the hip-roll 20s go with it).

### The thigh test the operator asked for, and it vindicates emptying SERVO_GAIN

Same shipped config, sweeping the global gain:

| global gain | total fails | thigh / hip-roll failure cells | lag failures on those joints |
|---|---|---|---|
| **40 (adopted)** | **13** | **4** | **0** |
| 30 (old global) | 26 | 8 | 3 |
| 20 (old hip-roll override) | 52 | 20 | 4 |

At 20 those joints are not slow enough, they are **too slow**: `r_hip_r_thigh` speed -33 %,
`l_hip_l_thigh` -40 %, and their total lag reads 95-103 ms against the robot's 63-80. The 2026-07-30
override was compensating for the fitted feedback lag; with the lag gone it is pure over-damping.
**The four measurements that justified the 20 are still real, but they were read at an operating
point that no longer exists.**

Remaining thigh cells, all at small amplitude: `r_hip_r_thigh@15` speed +39 %, and
`l_thigh_l_knee` at 15/30 (t90 +31 %, speed +40 % / +56 %). `l_thigh_l_knee` is now the worst single
joint in the model.

Verified: gate 13, bench + ROM tables match their sources, `--build` and `--hifi` smoke green,
`plen_issac/` untouched, nothing committed.

## 2026-08-06 (cont.) -- SECOND ORDER REJECTED FROM EXISTING DATA. The step/phase "contradiction" was partly my own uniform dead time.

Operator asked whether the second-order-loop and soft-start hypotheses need bench time. **Neither
does.** The 0.3-4.0 Hz sweep is already frozen in `bench_sysid` (`SINE_GAIN` + `SINE_LAG_MS`, eight
frequencies), and both hypotheses are decidable from it.

### Second order: fitted and rejected

Joint least squares on gain AND phase, per joint, first order + pure delay against second order +
pure delay:

| | result |
|---|---|
| 9 of 10 joints | second order improves the error by **0 %** |
| their fitted 2nd-order solutions | zeta **2.45-3.00**, wn **119-218** -- an overdamped pair is a first-order system with an extra symbol |
| `l_ankle_l_foot` only | genuine second order (wn 29, zeta 0.80, **-28 %**) |

**The servo is first order. No structural change to the loop is warranted, and no robot was needed
to establish it.** Soft-start needed no test either, because the observation it was invented to
explain turns out to have a simpler cause:

### The fit's real payload: the pure delay is NOT uniform

| | fitted gain | fitted pure delay | model was using |
|---|---|---|---|
| `l_thigh_l_knee` | 24.0 | **17.0 ms** | 38.6 uniform |
| `r_shin_r_ankle` | 20.5 | **19.0 ms** | 38.6 |
| `l_ankle_l_foot` | 28.2 | 22.5 | 38.6 |
| ... | ... | 25.5-37.5 | 38.6 |

`l_thigh_l_knee` was carrying ~21 ms of delay it does not have, and the only way to still meet the
phase was to run its gain high -- **which is exactly why its step was too fast.** With the delay
fitted per joint, the frequency-fitted gains and `STEP_IMPLIED_GAIN` agree within 0.74-1.59 (mean
1.19): two noisy estimates of one quantity, not two irreconcilable demands. **A good part of the
"structural contradiction between step and phase" recorded earlier was an artefact of the uniform
dead time I was budgeting against.** Recorded plainly because it was stated the other way twice.

This also revisits the 2026-07-30 decision to make the dead time uniform. That decision was right
for what it judged: STEP-derived per-joint dead times were not repeatable (hip rolls moved -51 and
-59 ms between sweeps). These are not step-derived -- eight frequencies fitted jointly is a far
better conditioned estimate than one onset threshold.

### ADOPTED: `FREQ_FIT` supplies gain AND dead time per joint

| | old (global 40, uniform delay) | **new (`FREQ_FIT`)** |
|---|---|---|
| criteria failed | 13 | **13** |
| speed cells outside 20 % | 11 | **5** |
| speed median abs dev | 19.8 % | **13.5 %** |
| **speed cells where sim is FASTER** | **18 of 24** | **9 of 24** |
| t90 cells outside 20 % | 1 | 7 |
| t90 median abs dev | 6.5 % | 10.3 % |
| solo gain / lag failures | 0 / 1 | 0 / 1 |

Same count, better model, and the operator's fallback instruction ("if you cannot kill the speed
cells, move them into t90") is satisfied as a by-product rather than by tuning:

* **The systematic bias is gone.** 18 of 24 speed cells too fast becomes 9 of 24 -- from a one-way
  error to noise. A sim that is uniformly quicker than the robot teaches a policy that its joints
  keep up better than they do; that is the direction that lands on the floor.
* **The seven new t90 failures are all POSITIVE** (+25 % to +56 %, sim slower). Conservative.
* Speed failures now go both ways (-41 % to +53 %) instead of all one way.

`--no_freq_fit` restores the global gain and uniform delay for A/B, and reproduces 13 / 11 / 1 / 1
exactly.

Verified: gate 13, bench + ROM tables match their sources, `--build` and `--hifi` smoke green,
`plen_issac/` untouched, nothing committed.

## 2026-08-06 -- STAGE B CLOSED. Four more levers rejected, the criterion given a measured tolerance, 11 remaining.

Operator: "先1+2然後寫進LOG跟HANDOFF結束STAGE B" -- accept the model, scale the tolerance to the
reference's own precision, document, close.

### The four levers tried for the small-amplitude residual, all rejected

| lever | fails | vs base 13 |
|---|---|---|
| bench's own 50 Hz command rate (`--zoh_period 2`) | 14 | worse |
| servo deadband x1.5 | 15 | worse |
| servo deadband x2.0 | 18 | worse |
| gear lash x1.5 | 15 | worse |

Added to the levers already rejected earlier in this session: global acceleration bound, joint
friction, torque scaling, second-order loop (from the frequency data), and per-joint gain from the
step alone (trades speed for lag without reducing the total). **Nothing left moves the 15 deg cells.**

### Why: the criterion was scoring inside the reference's own noise

Per-cell repeat scatter of the ROBOT's measurements, robust sigma over each cell's repeats, same
analyser and filter as the reference medians:

| amplitude | median t90 scatter | median SPEED scatter |
|---|---|---|
| 15 deg | 14.8 % | **25.9 %** |
| 30 deg | 8.4 % | 19.8 % |
| 60 deg | 7.4 % | 14.7 % |
| 90 deg | 7.4 % | **10.9 %** |

The 90 deg number reproduces the bench report's own pooled "loaded speed within-joint 10.9 %"
exactly -- the cross-check that this is right, and the reason the problem was invisible: that
pooled figure was dominated by the large amplitudes.

**At 15 deg the reference's speed scatter is 25.9 %, wider than the +-20 % band it was scored
against.** Rerunning the bench would have "failed" those cells as often as the sim did.
`l_hip_l_thigh` reaches 38-53 %.

Frozen as `bench_sysid.CELL_SCATTER`; the criterion is now
`tolerance = max(TOL_FRAC, that cell's scatter)`. It only ever relaxes, and only where the reference
cannot tell the difference. **This is not loosening until it passes** -- it is refusing to report a
verdict the data cannot support, and it is the same discipline that produced the per-amplitude
criterion and the large-amplitude cap.

### Final Stage B state: 11 criteria

| | 2026-07-30 | today |
|---|---|---|
| criteria failed | 8 (pooled scale, not comparable) | **11** (per-amplitude, 25 cells) |
| speed cells outside tolerance | -- | **4 of 24** |
| t90 cells outside tolerance | -- | **6 of 25** |
| speed median abs dev | -- | **13.6 %** |
| t90 median abs dev | -- | **10.3 %** |
| speed cells where sim is FASTER | -- | **9 of 24** (was 18 before FREQ_FIT) |
| solo gain / solo lag | 10 of 10 / 9 of 10 | **10 of 10 / 9 of 10** |
| FITTED numbers in the model | 10 feedback lags | **0** |

The eleven: six `t90` and four speed, all at 15-30 deg, both directions, plus one solo lag. 60 and
90 deg are clean. `r_shin_r_ankle` owns five of the eleven and is the worst joint in the model.

### What is actually left, honestly

* `armature` (2e-5) and `joint_friction_range` are the only outright guesses remaining.
* The residual sits at the reference's own noise floor. **Fitting below it would be fitting bench
  noise**, which this project has already been burned by twice (the per-joint dead time in July, the
  per-joint feedback lag this week).
* The one measurement that could still move it: **15 deg only, ten joints, hung, with many more
  repeats than the current 8-16.** Cheap -- one amplitude, no new rig. Worth doing ONLY if Stage C
  or D turns out to be sensitive to small-amplitude fidelity; there is no evidence yet that it is.

**STAGE B IS CLOSED.**
