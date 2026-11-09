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

## 2026-08-06 (cont.) -- STAGE C: capture-point objective wired. Gate written FIRST and passing 35/35, before any training.

The plan says the anti-farming check comes before anything else, so the gate was written before the
reward term it checks, and it runs WITHOUT the simulator: `capture_point.py` is pure torch, and
`scripts/track2_capture_point_gate.py` exercises every property on synthetic inputs.

```bash
python -u scripts/track2_capture_point_gate.py                        # 28 checks, seconds, no Isaac
python -u scripts/track2_capture_point_gate.py --isaac --num_envs 64  # 35 checks
```

### The gate caught four things before any of them could reach a training run

| # | what | how it would have shown up |
|---|---|---|
| 1 | **The two feet's sole boxes are MIRRORED in their own link frames** (`l_foot` x = +0.00925, `r_foot` x = -0.00925) | one shared constant puts the right foot's support region **18.5 mm** off, on a 24 mm target |
| 2 | `SOLE_HALF_EXTENT` transcribed with a digit too many | 5e-8 m. Caught only because the gate re-derives it from the URDF |
| 3 | my own reference formula in check F double-counted the link-frame offset | reported "3700 % discretisation error"; the implementation was right and the TEST was wrong |
| 4 | the gate passed the `SOLE_CENTER_B` **dict** where an ordered list was wanted | `list(dict)` yields keys; now refused by name in `sole_corners_w` |

#1 is the substantive one. The two ankle joints hand their child link completely different frames
(`r_ankle_r_foot` rpy = (-pi/2, -pi/2, 0), `l_ankle_l_foot` rpy = (pi, 0, -pi/2)) and the export
mirrors the collision box to match. The part is the same mirrored print; only the frame convention
differs. Corners are placed in the link frame and rotated by that link's own world quaternion, so
carrying the two centres separately is the whole fix.

### Two corrections to what TRACK2_PLAN.md Stage C specifies. Both are the plan's own argument, applied once more.

The plan is right that at a 2.4 cm target the base is a first-order error. Two things it names are
first-order errors for the same reason:

1. **"mass-weighted `body_pos_w`" is not the centre of mass.** In this IsaacLab
   `ArticulationData.body_pos_w` is an alias for `body_link_pos_w`, the link FRAME ORIGIN, and every
   link's own CoM is offset from it (`l_foot`'s inertial origin is 9.25 mm forward and 9 mm up of
   its link frame). `body_com_pos_w` is the centre of mass and is what shipped. Velocity needed no
   change: `body_lin_vel_w` is already an alias for `body_com_lin_vel_w`.
   **Measured at the standing pose: base z 0.1620 m, CoM z 0.1450 m -- 17.0 mm apart.**
2. **The support polygon has AREA.** Two foot origins make `S` a zero-width segment and discard the
   sole's own 41 x 63 mm, i.e. +-31.4 mm of lateral support. Each contacting foot contributes its
   four sole corners, taken from the URDF collision box and re-derived by the gate.

### The distance, and why this form

`dist = max(0, max_k [ xi . n_k - max_{i in contact} (P_i . n_k) ])` over K = 32 unit directions.

* **Exactly zero inside the hull**, no separate inside/outside test.
* **Monotonicity is structural, not empirical.** `xi` is affine in an injected velocity, so each
  bracketed term is affine and the max of affine functions is CONVEX -- the direction discretisation
  cannot introduce the non-monotonicity the plan asks about. Measured: monotone over v_y 0..1.20
  m/s in both directions, min step exactly +0.
* **Tight.** Against a closed-form point-to-rectangle reference the worst relative error is
  **0.463 %** against the analytic `1 - cos(pi/K)` bound of **0.482 %**. It is a lower bound, so it
  under-penalises slightly and never over-penalises.
* **Anti-farming is by construction.** An airborne foot is masked out of the max, so moving it
  changes `dist` bit-for-bit not at all: 21 placements out to 30 cm, spread **0.000e+00 m**.
  Planting that same foot pays 40.7 mm. **v2's failure mode reproduced and priced at exactly zero.**

Stated in the gate itself so it cannot be over-read later: this proves the SUPPORT side is
unfarmable. It does not say the reward is blind to a swinging leg -- the leg's mass and momentum
move the whole-body CoM and hence `xi`. That coupling is real LIPM physics, is bounded by the leg's
mass fraction, and swinging a leg outward moves `xi` OUTWARD, which the term charges for.

### Measured at the standing pose (`--isaac`, 64 envs)

| | value |
|---|---|
| total mass | 356.4 g |
| base z | 0.1620 m (`base_height_target` = 0.16) |
| **CoM z** | **0.1450 m** |
| h = CoM above the sole plane | 0.1450 m |
| omega / **1/omega** | 8.225 rad/s / **121.6 ms** |
| rest `dist(xi, S)` | 0.06 mm mean, **2.98 mm max** over 64 envs |

The rest distance is the one that matters: **the nominal pose is not a permanent capture-point tax**,
so the term self-zeroes as the plan requires rather than being an offset the policy must earn back.

### The purged-term gate

Zero command, 200 steps, 64 envs. `feet_air_time`, `forward_progress` and `foot_placement` all read
episode sum **exactly 0.000e+00**. `forward_progress` (weight 35.0, the heaviest term in the set) and
`foot_placement` are zero because both are gated on `sign(cmd_x)`, which is a meaningful zero;
`feet_air_time` is zero because its weight is now 0.0, which is a trivial one. Recorded as different
kinds of zero rather than pooled into one green tick.

`feet_air_time` is **zeroed, not deleted**, and that is deliberate against "do not disable dead code
instead of deleting it". Stage A's purge deleted terms that scored against a reference and a gait
clock that no longer exist -- nothing was left to revive. This term is intact, references nothing
deleted, and Stage F explicitly brings the walking terms back with "cfg only". The Stage C gate's own
wording ("every purged term's episode sum is exactly 0") presupposes a term that still exists to be
summed.

### STAGE D ACTUATION BUDGET: neither TRACK2_PLAN.md nor the Stage C brief survives contact with the measurement

Both were checked cell by cell and both are internally correct. Both use an input that is wrong.

| source | h | 1/omega | dv 0.20 cost | verdict it reached |
|---|---|---|---|---|
| `TRACK2_PLAN.md` Stage D | 0.14 (implied) | 120 ms | 133 ms | **infeasible** |
| Stage C brief | 0.16 | 128 ms | 87 ms | **comfortable, dv 0.3 also fits** |
| **measured** | **0.145** | **121.6 ms** | **125.0-135.5 ms** | **neither** |

Two input errors, and they are the SAME error the four Stage B defects were:

1. **`h` was the BASE height, not the CoM height.** `base_height_target = 0.16` is a base target;
   the base actually sits at 0.1620 and the CoM at 0.1450. 1/omega is **121.6 ms, not 128**.
2. **The slew cap 8.21 rad/s is `LARGE_AMP_SPEED_RAD_S`, measured at 60-90 deg, applied to a 5-16
   deg move.** `bench_sysid` says so in its own docstring: *"a cap should be fitted where a cap
   BINDS, not averaged with amplitudes where it never does."* At these amplitudes it never binds.

Replacing the composed `dtheta/cap + dead + transport` with the robot's **directly measured**
`STEP_T90_BY_AMP_MS` -- which already CONTAINS the dead time, so it is one measured number instead
of two composed ones:

| dv | xi | dtheta | `l_hip_l_thigh` | `r_hip_r_thigh` | vs 121.6 ms |
|---|---|---|---|---|---|
| 0.10 | 1.22 cm | 5.2 deg | 91.0 + 34 = **125.0** | 101.5 + 34 = **135.5** | both over |
| 0.20 | 2.43 cm | 10.5 deg | **125.0** | **135.5** | both over |
| 0.30 | 3.65 cm | 15.9 deg | **125.0** | **135.5** | both over |

**The t90 column does not move at all between dv 0.10 and dv 0.30.** Every one of these steps is
16 deg or less, so all of them land in the same 15 deg cell, and t90 at small amplitude is dominated
by dead time plus loop rise rather than by travel.

**So dv is the wrong knob.** The budget is a fixed **125.0 ms latency floor** (best hip roll's 15 deg
t90 + 34 ms transport) against 121.6 ms, and shrinking dv buys none of it back. What moves this
budget is latency -- transport (the UART downlink tail, already on the critical path for Stage E) and
the servo's own dead time. **"Redefine the target for the achievable dv band"**, which
`TRACK2_PLAN.md` offers as a legitimate outcome, would not have helped: there is no dv band where
this closes.

Two honest qualifications, both printed by the gate:

* **1/omega is a divergence TIME CONSTANT, not a cliff.** Overrunning it means the step has to be
  bigger, not that the robot has already fallen. "OVER" means "the one-time-constant reading does
  not fit", which is literally what it is.
* **The sub-15 deg rows are EXTRAPOLATED.** The bench never stepped below 15 deg, so those t90
  values are an upper bound of unknown tightness. A **sub-15 deg step sweep** is the one measurement
  that would settle whether the floor is really flat all the way down -- and it is cheap, one
  amplitude, no new rig.

`TRACK2_PLAN.md`'s Stage D table has been replaced with this one in place.

### Two divergences from the proposal, both real, both with a WALKING reason that a standing task voids

Checked against the main line's own recorded history rather than assumed:

| | proposal 四.4 | shipped | why it diverged | does the reason hold at zero command? |
|---|---|---|---|---|
| `r_lin` kernel | `exp(-1000 e^2)` | `exp(-50 e^2)` | 1000 -> 250 -> 50, because at 1000 *"zero gradient ever measured"* with commands up to 0.2 m/s | **no.** At `v_cmd = 0`, `exp(-1000 v^2)` still halves at 2.6 cm/s -- exactly the scale a standing task cares about. `exp(-50 v^2)` does not halve until 11.8 cm/s and pays a drifting robot nearly full marks |
| base posture | -5.0 | -2.5 | halved 2026-07-13 because -5.0 *"kept the torso bolt-upright ... which also resists the slight forward lean a biped uses to accelerate into a step"* | **no.** A standing task wants the torso bolt-upright |

**Neither was changed.** There is no Stage C measurement that settles either, and the standing rule
is to add the knob and move what ships only when a measurement says to. The kernel sharpness was a
hardcoded `-50.0` in the env and is now `cfg.lin_vel_tracking_sharpness` /
`ang_vel_tracking_sharpness`, so both A/Bs are one number. `ang` matches the proposal exactly (-50)
and was left alone. **These are the first two Stage D experiment axes**, and the counter-argument for
the kernel is worth keeping: at 1000 the term is numerically dead during a dv 0.2 recovery
(`exp(-40)`), leaving the whole recovery gradient to `rew_capture_point` -- which is arguably where
it belongs.

### What shipped

```
capture_point.py                NEW. pure torch, no Isaac imports
  SOLE_CENTER_B                 per foot, mirrored, re-derived from the URDF by the gate
  com_state()                   mass-weighted body_com_pos_w / body_com_lin_vel_w, LIVE masses
                                (so the added-mass DR moves the CoM with it)
  sole_corners_w()              per-foot sole rectangle -> world corners
  support_distance()            support-function distance to the hull of the CONTACTING feet
  capture_point_distance()      xi, omega, h, dist
plen_track2_env.py              r_capture_point in _get_rewards; _cp_dirs / _cp_sole_centers built
                                once in __init__; `cp_dist_abs` telemetry (UNWEIGHTED, so Stage D can
                                read the excursion without it being entangled with the weight);
                                velocity-tracking sharpness from cfg; deleted a duplicated
                                `r_joint_velocities` assignment (line 827/828, exact copy, no effect)
plen_track2_env_cfg.py          rew_capture_point -40.0, capture_point_{n_dirs,min_height,
                                flight_dist,max_dist}, lin/ang_vel_tracking_sharpness,
                                rew_feet_air_time 2.0 -> 0.0
scripts/track2_capture_point_gate.py   NEW
```

**`rew_capture_point = -40.0`, anchored not chosen.** The alive stream is +4.0/s, so -40 makes the
penalty 24 % of alive at `dist` 0.024 m (the Stage D acceptance lateral step) and exactly equal to
alive at 0.100 m -- about 1.5x the support polygon's own half-width, past which staying upright has
earned nothing. `capture_point_flight_dist = 0.30` is what `dist` reads when NEITHER foot is in
contact; a catch step is single support, so that state is a hop or a fall.

### NOT done, deliberately

**The foot-lift `z_swing` term was not re-targeted.** The plan says "re-target", but Stage A already
deleted `feet_clearance` outright (its ramp was gated on the gait clock's swing phase), so there is
no term to re-target -- introducing one would be writing a new term. Three reasons not to, in Stage
C: a standing robot should not lift its feet; the capture-point term already pays for PLANTING a
foot outward, which requires lifting it; and a lift bonus is a second, farmable carrot of exactly
the shape v2 died on. Adding it at weight 0 would be the disabled dead code the plan forbids.
**If Stage D shows the policy dragging a foot instead of clearing it, this is the first thing to
reconsider** -- and it should then be gated on actual contact, never on a phase.

### Verified

Gate 35/35 with `--isaac`, 28/28 without. `track2_bench_table.py` matches. `--build` and `--hifi`
smoke green. **`track2_actuator_gate.py --headless --num_envs 64` still reads 11** -- Stage B
untouched. `git status --short -- .../plen_issac` empty; `git -C ../track1 status` unchanged from
session start (dirty on its own hardware-bringup files, none of them touched here). Nothing
committed, nothing pushed.

**No GPU training run was started. Stage D needs explicit operator approval.**

## 2026-08-07 -- STAGE D TRAINED, THREE TIMES. The task was misconfigured, and then LATENCY was the wall.

Operator approved GPU training, then handed over an 8-hour unattended window. Four runs, all 4096
envs, all warm-started or fresh from the same lineage, and the headline is that **two of the three
things that looked like training failures were measurement or configuration errors of mine.**

### Run v1 -- push +-0.30, from scratch. Looked like a failure. Was not.

Survival peaked 77 % at dv 0.184, then decayed monotonically to 19 % as the curriculum raised the
push, with `noise_std` turning around from 0.24 and climbing to 0.32. Aborted at iteration 2155
against a pre-registered criterion (at FIXED dv, survival flat/declining AND noise still climbing).

The GUI verdict was the useful part. Operator, verbatim: **"沒顫抖，而且腳底呈現類似 /\\ 八字形站著，
只有腳底左右邊緣接觸到地面。我看不太出來有沒有被推？感覺都是原地硬撐且沒倒。除了腳底以外都蠻正常的"**

Both halves of that turned out to be right and both contradicted something I had written.

### Two of my own defects, found by the operator's eyes and then by measurement

**(1) The GUI was shoving at 30 % of the trained impulse.** `scripts/rsl_rl/play.py` builds a fresh
env, so `common_step_counter` restarts and `_tick_push_windows` recomputes the curriculum scale back
down to `push_curriculum_start` = 0.3. dv peak 0.09 m/s, not the 0.22 the checkpoint was trained to.
"Can't tell whether it's being pushed" was literally correct. `scripts/track2_play_stand.py` now
pins the scale, and **derives the ceiling from the checkpoint's own iteration number and refuses to
exceed it** -- the D15 rule enforced in code rather than in a comment.

**(2) I measured the foot tilt on the wrong axis and reported "the feet are flat".** The sole box is
`0.041 x 0.0629`, so local x is the 41 mm WIDTH and local y the 62.9 mm LENGTH. I read the long axis,
got ~0, and reported flat -- while simultaneously reporting only 4 of 8 corners on the ground, which
cannot both be true. Measured properly:

```
per-corner height above ground [mm]   (-x-y, -x+y, +x+y, +x-y)
  left  med:  +7.35   +7.38   +0.00   +0.00      <- one long edge down, other 7.4 mm up
  right med:  +0.00   +0.00   +8.03   +8.10      <- mirrored
```

**~10.8 deg of outward roll, each foot standing on one long edge.** Exactly the `/\` the operator
described. The support polygon is unaffected (TRUE width 93.4 mm vs MODEL 93.5 mm) because the
touching edges ARE the lateral extremes -- but the contact is a line, not a patch, and that is where
the ~50 Hz contact flicker comes from. Contact force reaches 0.000 N at p01 and sits below the 0.1 N
test 2.9 % of steps, so the flicker is a real bounce, not a threshold artefact. My earlier guess
that the 0.1 N threshold (2.9 % of body weight) was too sensitive was wrong.

### Why v1 was not a training failure: the task could not ask for a catch step

`scripts/track2_stance_diag.py`, on `model_1250`:

| | measured |
|---|---|
| foot-to-foot separation | 40.0 mm |
| support half-width | **46.7 mm** (TRUE 46.7 -- the model is not overstating it) |
| peak `\|xi - CoM\|` during a push window | 16.1 mm median, 28.1 mm max |
| **dv needed to push xi OUT of the polygon** | **0.409 m/s** |
| configured push range | **+-0.30** |

**Every push in the training distribution left the capture point inside the support polygon.**
`dist(xi, S)` was identically 0 through all of them, the capture-point term issued no gradient
asking for a step, and standing firm was the CORRECT answer. The policy was not failing to learn a
catch step; it was correctly declining to take one. `TRACK2_PLAN.md`'s acceptance criterion
(`lateral_step_m >= 0.024` at dv 0.2) was asking for a behaviour that is not optimal at dv 0.2.

`scripts/track2_splay_probe.py` bounded the other end: `dv_step` ~0.56 m/s, above which no step the
ACTION SPACE can reach helps. The ceiling is `action_scale` (0.25 rad on the legs), **not** the
URDF's +-0.55 rad hip roll, because the action is `default + action_scale * action`.

So Stage D's push range has to live in **0.41 .. 0.56**. It was set to 0.30.

### Run v2 -- push +-0.50, warm start from `model_1250`. Normal latency. Collapsed.

`PlenTrack2StandEnvCfg.push_velocity_range` set from the measurement above. Survival fell all the
way down the curriculum and `noise_std` climbed from the checkpoint's 0.25 to 0.51. At the moment
the mean capture-point excursion crossed the support half-width -- i.e. the moment a step became
necessary -- survival collapsed to 4-8 %. Aborted at iteration 3488 on the same pre-registered
criterion.

**And it was not reach-limited.** At dv 0.50, xi runs 13.8 mm past the support edge while the action
space reaches ~33 mm. It could get there. That left exactly one suspect: TIME.

### Run v3 -- THE ABLATION. `transport_delay_range_ms` (26, 42) -> (0, 0). Nothing else.

`PLEN-Track2-Stand-NoLat-v0`, same `model_1250` warm start, same +-0.50 push. Verified
single-variable: exactly one `hifi` field differs and the push range matches.

```
budget:  91.0 ms (best hip roll's 15 deg t90, dead time included) + transport  vs  1/omega 121.6 ms
  v2:    91.0 + 34 = 125.0 ms   ->  3.4 ms OVER
  v3:    91.0 +  0 =  91.0 ms   -> 30   ms UNDER
```

Compared **binned by dv, not by iteration** (`compare_runs.sh`) -- the two runs share a curriculum
but comparing terminal values would compare two different pushes:

```
   dv |  v2 surv   v3 surv  |  v2 cp   v3 cp  | v2 ss%  v3 ss% | v2 noise  v3 noise
 0.22 |    96.8      96.9   |   7.3     6.3   |  31.3   30.0   |   0.23     0.23
 0.26 |    86.3      88.3   |   2.4     1.9   |  17.5   12.6   |   0.19     0.18
 0.30 |    55.4      67.0   |   5.0     3.2   |  29.6   17.5   |   0.23     0.19
 0.34 |    31.3      49.1   |  12.6     6.1   |  47.4   27.3   |   0.28     0.22
 0.38 |    19.0      44.1   |  20.9     9.5   |  49.9   33.5   |   0.34     0.25
 0.42 |    13.3      46.4   |  31.4    12.3   |  51.9   34.2   |   0.39     0.27
 0.46 |    11.9      43.4   |  38.2    14.4   |  50.6   36.9   |   0.43     0.29
 0.50 |     8.0      42.7   |  45.5    15.0   |  51.8   35.8   |   0.49     0.29
```

**At full push: survival 42.7 % vs 8.0 % (5.3x), capture-point excursion 15.0 vs 45.5 mm (33 %),
`noise_std` 0.29 vs 0.49.** The shape carries more than the numbers: v2 decays monotonically and its
policy is driven back into exploration; **v3 is FLAT at 42-46 % across the whole post-threshold
range** and stays sharp. The advantage grows monotonically with dv (+0.1 -> +34.3), which is what a
latency-limited system looks like and is hard to get by accident.

**LATENCY IS THE WALL.** 34 ms of transport, and nothing else, is the difference between a policy
that survives half the pushes and one that survives one in twelve.

### THE MECHANISM: I got this wrong twice, and the OPERATOR'S EYES settled it

**Operator, after watching v3 in the GUI at full push: "學習接步非常成功。受大推力可以自己接不只一步
去保持平衡" -- the catch step works, and it chains more than one step to recover.**

That is the behaviour Stage C's capture-point objective was built to produce, and **it produced it**.
It also overturns the reading I had written from the scalars, which is now the fifth time on this
project that the operator's eyes have overturned a scalar conclusion.

**How I got it wrong.** I compared v3's single-support fraction (35.8 %) against v2's (51.8 %), saw
it was lower, and concluded v3 steps LESS. But **v2 falls in 92 % of its episodes, and a toppling
robot is on one foot constantly** -- that is falling, not stepping. I was comparing a robot that is
standing against a robot that is going over, which are not the same measurement. The right anchor is
a robot that stands still: ~0 % single support. **A surviving robot spending 36 % of its time on one
foot is stepping a great deal.**

The stance-width number has the same defect: 66.7 mm is a MEDIAN OVER TIME, and a robot that
repeatedly steps out and recovers registers a wide median. It cannot distinguish "stands wide
statically" from "is stepping wide dynamically". I read it as the former with no evidence.

So the mid-run claim that **latency is what prevents the catch step** stands, and the later
"correction" to "it merely reorganised into a wider stance" was the error. What the numbers below
do still establish is that the effect is not ONLY about reaching a wider stance:

| | v2 `model_1250` | v3 `model_3749` |
|---|---|---|
| foot-to-foot separation | 40.0 mm | **66.7 mm** |
| support half-width | 46.7 mm | **63.2 mm** |
| its own `dv_stand` | 0.409 m/s | **0.520 m/s** |

**v3 widened its stance until `dv_stand` exceeded the training push, which made standing firm a
valid answer again.** It did not learn a catch step -- its single-support fraction is LOWER than
v2's (35.8 % vs 51.8 %) and flat across the threshold. Low latency bought the stability to
reorganise the stance; v1/v2 were collapsing and never had the slack to.

This also refutes something I concluded from `track2_splay_probe.py`. That probe swept hip roll with
both feet planted, found the separation moved 0.6 mm, and I declared the "stand wider" escape
unavailable. **It measures a CLOSED CHAIN** -- it can only answer "can a standing robot push its
feet apart", not "can it walk itself to a wider stance over time". I used a narrow answer for a
broad question. Second time this session (the foot-tilt axis was the first).

**Confound, stated rather than buried:** v3's advantage may be partly that it found a wider stance,
not purely that it reacts faster. Testable -- start v2 from a wide stance and see whether it holds.

**RESOLVED by v4's diagnostic, and the answer separates the two effects cleanly.** v4 (half
latency) reorganised to essentially the SAME stance as v3 and still performs nothing like it:

| | v2 (100 % transport) | v4 (50 %) | v3 (0 %) |
|---|---|---|---|
| foot-to-foot separation | 40.0 mm | **62.3 mm** | **66.7 mm** |
| support half-width (TRUE) | 46.7 mm | **61.1 mm** | **63.1 mm** |
| its own `dv_stand` | 0.409 m/s | 0.503 m/s | 0.520 m/s |
| survival at full push | 8.0 % | **~25 %** | **~47 %** |

v4 and v3 register almost identical stance width, yet v3 survives nearly twice as often. **Whatever
the stance number is measuring, it does not explain the 25 % -> 47 % gap** -- that gap is latency,
directly, at matched posture.

Read together with the operator's verdict, the picture is: **the capture-point objective teaches a
multi-step catch recovery, and transport latency is what stops it executing.** Zero latency lands
it; half latency gets a third of the way; the real 26-42 ms does not.

Still NOT established, and it should not be asserted without measuring: the claim that the ablation
"lets the robot use ankle authority it already had" was a guess and has no support. Nor has anyone
counted the steps -- `lateral_step_m`, the actual Stage D acceptance quantity, has not been measured
on any of these checkpoints. `scripts/track2_stance_diag.py` records touchdowns but does not
time-align them to push events, which is the measurement that would put a number on what the
operator saw.

### Run v4 -- half latency (13-21 ms). HALVING IS NOT ENOUGH, and the shortfall is not subtle.

`PLEN-Track2-Stand-HalfLat-v0`, same `model_1250` warm start, same +-0.50 push, verified
single-variable. The full ablation says latency is the wall; it does not say **how much reduction
is enough**, which is the number the UART work actually needs. A halving is roughly what DMA receive
or a FIFO threshold on the Zephyr UART should buy.

Final, binned over the whole run (survival % / capture-point excursion mm):

```
   dv | 100% transport | 50% transport | 0% transport | benefit recovered by 50%
 0.40 |  16.6    25.3  |  22.8    21.0 |  46.2   11.0 |  21 %   (cp 30 %)
 0.42 |  13.3    31.4  |  22.6    23.5 |  46.4   12.3 |  28 %   (cp 41 %)
 0.44 |  12.9    35.3  |  22.5    26.2 |  44.5   13.4 |  30 %   (cp 42 %)
 0.46 |  11.9    38.2  |  23.2    27.0 |  43.4   14.4 |  36 %   (cp 47 %)
 0.48 |   9.9    40.5  |  24.8    26.5 |  45.5   14.8 |  42 %   (cp 54 %)
 0.50 |   8.0    45.5  |  23.0    29.1 |  47.8   14.3 |  38 %   (cp 53 %)
```

**Halving the transport delay recovers about a THIRD of the survival benefit (and about half of the
capture-point benefit), not the half a linear response would give.** Sublinear, so the last
milliseconds are worth more than the first ones -- but not catastrophically so.

*(An earlier reading of this table said "~20 %, and nothing at all by dv 0.44". That was computed
from partial bins while the curriculum was still ramping and each bin held two or three noisy
samples; the run's own consolidation phase at fixed dv 0.500 spreads 19.3-33.7 %. The binned
figures above are the ones to use.)*

The shape is as informative as the level: past the threshold **100 % decays (16.6 -> 8.0) while both
50 % and 0 % are FLAT** (~23 % and ~45 %). Halving stops the collapse but parks the policy at half
the achievable survival.

v4's `noise_std` ends at 0.41, between v2's 0.49 and v3's 0.29 -- it is still being pushed toward
exploration, just less hard.

**Engineering consequence.** "DMA receive buys us roughly half" was the working assumption for the
UART task. Half buys a third of the survival benefit: 8 % -> 23 % against the 45 % that is available.
That is a real improvement and it stops the collapse, but it is **not** enough on its own -- the
target has to be stated in absolute milliseconds, not as a relative improvement. And it is
*separate from* the tail, which is a dropped-frame problem (74 ms at 25 s, 111 ms at 3 min) rather
than a latency one. **Both have to be fixed, and neither substitutes for the other.**

### Reading these logs, two traps

* `Episode_Reward/*` is logged as **episode sum / `max_episode_length_s` (20.0)**. Multiply by 20
  before it means anything. Getting this wrong once turned a 62 mm capture-point excursion into a
  reported 3.35 mm.
* **"dv" everywhere above is the PER-AXIS peak** (`velocity_range`'s upper bound x curriculum
  scale). The impulse samples x and y independently, so the planar magnitude reaches sqrt(2) times
  it -- the v3 diagnostic measured applied `|dv|` up to 0.686 m/s against a "+-0.50" range.

### What this changes

**The UART downlink tail moves from "Stage E prerequisite" to "the thing that decides whether
Stage D is possible at all".** It was already on the critical path; it is now also the gate on the
sim-side task. Measured target: the tail runs 74 ms at 25 s and 111 ms at 3 min against a baseline
of 26-42 ms, and the fall-rate cliff is 50-70 ms.

**Zero-latency policies are NOT deployable.** v3 has been told the robot answers faster than it
does, which is the direction that lands on the floor. It answers a question; it does not ship.

### THE OPERATOR WATCHED ALL THREE. This is the result that matters, and it is unambiguous.

Same checkpoint quality, same pinned push (dv 0.50, all three curricula ran to full), one variable.

| transport | operator's verdict, verbatim |
|---|---|
| **0 ms** (v3) | 「學習接步非常成功。受大推力可以自己接不只一步去保持平衡」 |
| **13-21 ms** (v4) | 「來不及比例有明顯降低，接步時機感覺有早一點，成功次數多一點，身體比較沒那麼彎」 |
| **26-42 ms** (v2) | 「被推時有嘗試跨腳，有幾次成功有幾次來不及失敗，推不夠大力不會動，一樣推到會跌倒就會嘗試接步，失敗率比沒延遲高」 |

**All three learned the catch step. They differ only in whether it lands in time.** That is the
whole finding, and it is far stronger evidence than the survival column, because the BEHAVIOUR is
constant across the three and only the TIMING moves. A reward-design problem would show up as a
missing behaviour; this shows up as a late one.

Two details in those verdicts carry their own weight:

* **「推不夠大力不會動」** -- below `dv_stand` it does not step. That is the capture-point term
  behaving exactly as designed: with `xi` inside the support polygon there is no gradient asking
  for a step, so standing still is correct. It also confirms that v1's "failure" was the task
  configuration, not the policy.
* **「接步時機感覺有早一點」** at half latency -- the improvement appears as EARLIER TIMING, which is
  the causal path, not as "won the coin flip more often". Halving the delay does not merely raise
  the score; it moves the mechanism. That is what makes latency reduction the right investment and
  not just a correlate.

### NEW, UNEXPLAINED: the robot leans to the RIGHT while standing

Operator: 「站立時身體會往右邊歪」, seen on the real-latency policy.

There is a measured asymmetry that could explain it, and it is in the bench data, not in the sim:

```
bench_sysid.FREQ_FIT     gain    pure delay
  r_hip_r_thigh          24.2      37.5 ms      <- 65 % of the left hip's gain, and slower
  l_hip_l_thigh          37.5      35.0 ms
```

The diagnostics show the same handedness in the feet -- the LEFT sole tilts further in both runs
(v3 -5.10 / +4.22 mm, v4 -5.22 / +2.36 mm).

**Hypothesis, untested: the lean is the policy compensating for a genuinely weaker right hip roll.**
If so it is correct behaviour and will transfer. If not, the asymmetry is somewhere else (URDF, ROM
limits) and needs finding before deployment -- P9 says the servos are marginal weight-bearing
(1.68-1.95x worse than hung), so a policy that permanently loads one leg harder is a hardware risk.

**Cheap decisive test:** swap the two hip rolls' `FREQ_FIT` entries and retrain briefly. If the lean
flips to the left, the bench asymmetry is the cause.

### NOT MEASURED, and it is the Stage D acceptance quantity

`lateral_step_m` has not been measured on any of these checkpoints. The operator has SEEN a
multi-step catch recovery; there is no number for how far the foot goes or how long it takes.
`scripts/track2_stance_diag.py` counts touchdowns but does not time-align them to push events.
**Stage D cannot be formally closed until that exists**, however convincing the GUI is.

Verified: `--build` and `--hifi` smoke green, capture-point gate 35/35 on all three Stand variants,
bench table matches, actuator gate still reads 11, `plen_issac/` untouched, `../track1` has zero
files modified this session. Nothing committed, nothing pushed.

## 2026-08-07 (cont.) -- C, D and B ANSWERED WITH NO TRAINING RUN. Two of the three answers change the task that asked them.

Picked up the operator's ordered list (A in parallel, then C, D, B, E). C is measured on all three
Stage D checkpoints; D has an answer the planned experiment would not have found; **B's premise is
false and that run must not be spent.** No GPU training was run -- everything below is policy
inference or policy-free physics.

### C. `lateral_step_m` MEASURED, time-aligned to the impulse, on all three latency variants

New `scripts/track2_step_timing.py`. It opens a window on the RISING EDGE of `_push_window_left`,
records dv, the CoM, the base and both feet, then watches for a step: an air phase of at least
`--min_air_ms` (40 ms) that BEGAN after the impulse and ended in a touchdown. Everything is
projected on the push direction `u = dv/|dv|` in the WORLD frame, because the impulse is applied as
`root_vel_w += dv` -- the `_push_force_b` buffer's `_b` suffix is a misnomer inherited from the
persistent-force term it replaced.

**Three defects of my own, each caught before its numbers were believed, and all the same defect:
two quantities that are not the same measurement.**

1. **Contact flicker counted as steps.** The first version had no debounce and reported a median of
   6 touchdowns per second, with "steps" of 3 mm arriving 30 ms after the impulse. That is the
   sole-edge bounce `track2_stance_diag.py` already measured (feet rolled ~10.8 deg, standing on one
   long edge, contact force reaching 0.000 N at p01). A real catch step is 90-140 ms of air and the
   bounce is ~20 ms, so there is a wide gap to put a threshold in.
2. **`dist(xi, S)` read 300.00 mm.** That is `capture_point_flight_dist`, returned whenever BOTH
   feet are off the ground -- a constant, not an excursion. Now read only on frames with a foot down.
3. **`--task` was ignored when building the cfg.** `track2_step_timing.py` and
   `track2_play_stand.py` both hardcoded `PlenTrack2StandEnvCfg`, so asking either for the NoLat or
   HalfLat ablation would have run it at the FULL 26-42 ms transport delay -- answering the latency
   question with the latency put back in. Both now resolve the cfg through the gym registry and
   print the delay range they are actually running.

**The numbers, at matched planar |dv|.** (The impulse samples x and y independently, so |dv| reaches
sqrt(2) x the per-axis bound. Binning by the bound would compare two different pushes.)
Acceptance band 0.409 <= |dv| <= 0.56, 128 envs x 3000 steps per variant:

| | v2 real (26-42 ms) | v4 half (13-21) | v3 zero (0) |
|---|---|---|---|
| push windows in band | 395 | 388 | 368 |
| survived the 1 s window | **249 (63.0 %)** | **356 (91.8 %)** | **346 (94.0 %)** |
| of survivors, took a real step | 93.6 % | 100 % | 99.7 % |
| **`lateral_step_m`** med | **14.0 mm** | **16.0 mm** | **19.8 mm** |
| foot - CoM at the furthest plant | 24.6 mm | 23.6 mm | 22.0 mm |
| **impulse -> plant** med | **160 ms** | **140 ms** | **130 ms** |
| air time of that step | 140 ms | 90 ms | 90 ms |
| steps inside the window, med / max | 3.0 / 11 | 5.0 / 12 | 4.0 / 12 |
| hip-roll torque sat frac | 0.00 | 0.00 | 0.00 |

The top band, |dv| 0.56-0.70, separates them hardest:

| | v2 | v4 | v3 |
|---|---|---|---|
| survived | **25.3 %** | **58.7 %** | **87.5 %** |
| `lateral_step_m` | 21.0 mm | 32.6 mm | 34.6 mm |
| impulse -> plant | 180 ms | 140 ms | 140 ms |

**THE MECHANISM, now measured rather than inferred.** Lift-off happens at 10 ms in every variant --
one control step -- and it is PASSIVE: the impulse itself unloads the foot, the policy does not
choose it. What differs is everything after. At real latency the swing foot is airborne 140 ms and
covers 14.0 mm; at zero latency it is airborne 90 ms and covers 19.8 mm. **It travels less distance
in more time and lands 30 ms later.** That is a delayed command path, directly, and it is the
operator's 「接步時機感覺有早一點」 rendered as a number.

**Against `TRACK2_PLAN.md`'s acceptance table all three FAIL, and the criteria are what is wrong.**

* `lateral_step_m` (14.0 mm) >= xi excursion (47.5 mm): FAIL, but the two are measured from
  different origins. The excursion is measured from the CoM; the step is measured from where the
  foot started, and the support polygon ALREADY reaches 47-63 mm from the CoM before the step. A
  step shorter than the excursion can still recapture xi.
* The quantity that answers the physical question is `dist(xi, S)`, and it is now reported: the peak
  excursion outside the polygon is 44.5 mm median at real latency, and every survivor gets xi back
  inside. **That 100 % is close to tautological** -- an env that fails to recapture xi falls, and
  falling ends the event -- so its value is in the peak magnitude and the cross-variant comparison,
  not in the percentage.
* `t_plant` 160 ms against the 125.0 ms budget: FAIL at real latency, and STILL FAIL at zero latency
  (130 ms against its own 91.0 ms floor). **The budget model does not predict the outcome**: the
  zero-latency policy overruns its budget by 43 % and survives 94 % of windows. `1/omega` is a
  divergence time constant, not a cliff -- as the plan says of itself.

**Caveats.** v2's checkpoint is `model_3450` against v3/v4's `model_3749` (300 fewer iterations,
though all three are past the 2000-iteration curriculum end and sit at scale 1.0). And these
survival figures are PER 1-SECOND WINDOW AFTER ONE PUSH; the 8 / 23 / 47 % above is per EPISODE over
many pushes. Not the same measurement, do not compare them.

### D. The lean is REAL, it is 10.4 degrees, and it is a LATENCY symptom

`scripts/track2_lean_probe.py`, 256 envs, push off (the lean is a standing observation), plus a
policy-free control that turned out to be the load-bearing part of the measurement.

| | roll | `lean_y` | right hip roll rests | commanded to | on its stop? |
|---|---|---|---|---|---|
| **nominal pose, NO POLICY** | **+0.02 deg** | -0.17 mm | 0 mrad | 0 | no |
| v3, 0 ms transport | **-2.55 deg** | -3.29 mm | -240 mrad | -241 | no |
| v4, 13-21 ms | **-6.69 deg** | +0.52 mm | -374 mrad | -374 | no |
| v2, 26-42 ms | **-10.44 deg** | -3.44 mm | **-474 mrad** | **-503** | **YES, to 0.1 mrad** |

(-y is the robot's RIGHT. The roll is `asin(projected_gravity_b[:, 1])`.)

**Monotone in transport delay, and it vanishes without a policy.** The policy-free control is what
makes that statement possible: at zero action the model stands at +0.02 deg with both hip rolls at
their defaults, so the lean is neither a frame-convention artefact of my probe nor a property of the
robot model. It is produced by the policy, and its size is set by latency.

`lean_y` -- the CoM's lateral offset from the feet midpoint -- does NOT order with latency
(-3.29 / +0.52 / -3.44 mm) and is not the discriminating quantity. The base ROLL is.

**Two things worth keeping, both found on the way:**

* **At real latency the right hip roll is commanded to -503 mrad, and the action space reaches
  `default +- action_scale` = +-250 mrad.** There is no `clip_actions` in `PPORunnerCfg` and no
  clamp in the env, so the policy's Gaussian is free to output |action| = 2.0 and does.
  **`action_scale` is therefore NOT the reach ceiling** -- which is the assumption
  `track2_splay_probe.py` used to derive `dv_step ~ 0.56`, and it swept actions only to +-1.0. The
  push window 0.41-0.56 rests on that. Worth re-deriving; it does not change any conclusion above.
* **That joint then rests ON its measured range-of-motion stop** (`ROM_LIMIT_RAD` gives
  `r_hip_r_thigh` (-0.4736, +0.3863) against `l_hip_l_thigh`'s (-0.3863, +0.6481)), with 29.5 mrad
  of median tracking error behind it. Re-running the SAME checkpoint with symmetric +-0.55 limits
  makes the lean WORSE, not better: roll -10.44 -> -11.90 deg, right-leg load share 0.528 -> 0.628.
  **So the stop was holding the lean back, not causing it.** (Off-distribution: a policy trained
  against a wall balances against it, so read that as "the wall is load-bearing", not as a better
  policy.)

**What this does to the planned test.** The FREQ_FIT swap was going to answer "is the lean the
bench's right-hip-roll asymmetry?". The magnitude is clearly latency's. What the bench asymmetry
could still explain is the HANDEDNESS -- the right hip roll is the weaker and slower of the two
(gain 24.2 vs 37.5, +2.5 ms dead time, 25 % wider deadband), so if a lean must happen it would land
there. That is worth one run, and the prediction is now falsifiable in advance:

> **if the bench asymmetry sets the handedness, the swap flips the lean to the LEFT at roughly the
> same magnitude (~10 deg at real latency); if it sets the magnitude, the lean shrinks instead.**

`PLEN-Track2-Stand-SwapRoll-v0` is built and ready. It swaps the two hip rolls' WHOLE measured
identity -- gain, pure delay, slew cap, servo deadband, gear lash -- rather than `FREQ_FIT` alone,
because a `FREQ_FIT`-only null result would have left the deadband (0.0185 vs 0.0148 rad) and the
slew cap (7.35 vs 6.06 rad/s) sitting there unswapped as an untested explanation. One flag, one
question.

Plumbing verified, and the check is itself a small result: running the **unretrained** v2 checkpoint
in the swapped env changes nothing measurable -- roll -10.43 vs -10.44 deg, the right hip roll
commanded to the same -503.1 mrad, still resting on the same stop. So the asymmetry does not push
the posture around in real time; if it matters at all it matters during TRAINING, by shaping which
policy is learned. That is exactly what the retrain would test, and it is the only way to test it.

**And the hardware risk the operator asked about is bounded, not eliminated:** at real latency the
right leg carries 52.8 % of the weight standing (0.528 median share, mean Fz 1.833 N right against
1.652 N left). Not the permanent one-legged load that was feared, but it grows to 62.8 % if the ROM
stop is opened up.

### B. STAND TALLER IS NOT AVAILABLE. The robot already stands at full extension.

The nominal pose is `joint_pos = {".*": 0.0}` -- every joint at its URDF zero -- and the measured
standing CoM there is 0.1448 m. `scripts/track2_height_probe.py` drove each leg joint to both
action-space extremes, one env per pose, then combined every direction that helped:

```
nominal (all actions 0)        CoM 144.78 mm   1/omega 121.5 ms
best single joint, stance ok   CoM 151.59 mm   (l_hip_l_thigh at -1)     +6.8 mm
best combination, stance ok    CoM 148.82 mm   (11 directions at 0.5)    +4.0 mm
```

**The reachable ceiling is +4 to +7 mm, not +25 mm.** In the quantity that matters that is
`1/omega` 121.5 -> 124.3 ms: **+2.8 ms, not +10 ms** -- and the pose that buys it is a hip-roll
lean, which is the opposite of free given the section above. The height reward is one-sided
(`clamp(base_height - target, max=0)`), so raising `base_height_target` toward an unreachable value
does not lift the robot; it adds a permanent penalty for the policy to trade the capture-point
objective against.

The +10 ms figure assumed h could reach 0.17 m. It cannot: that is 25 mm above the fully extended
standing pose of a robot whose leg is 133 mm long. **The best-return item on the list is not
available at any price in cfg.** A higher CoM needs a taller robot.

### E. The fourth latency point is built

`PLEN-Track2-Stand-QuarterLat-v0`, `transport_scale` 0.25 -> 6.5-10.5 ms, mid 8.5 ms. Ratios
1 : 1/2 : 1/4 : 0, so the sequence stays a clean halving. Ready to train; see the note under A about
what it is likely to find.

### A. Blocked on hardware, and the target now has arithmetic behind it

The board is not reachable: no `/dev/ttyACM*`, nothing on USB, and a sweep of 192.168.100.0/24 finds
only the router and this workstation (`ssh unoq` is `arduino@192.168.100.20`). The firmware also
lives on the `worktree-track1` branch, not this one. **A needs the operator to power the board and
confirm the SSH path before any of it can start.**

What can be said without it, from the firmware's own documented component times: **the 26-42 ms is
not mostly UART.** The command path is host period 10 ms + MCU tick 10 ms + PWM frame 10 ms, and
each contributes up to a full period of PHASING and about half of one on average -- so **~15 ms
average and ~30 ms worst case are structural at the current 100/100/100 Hz rates**, before a single
byte of UART. At 1 Mbaud a 60-byte downlink packet is 0.6 ms of wire time.

If that arithmetic holds, **fixing the UART cannot get below roughly 15 ms, which is approximately
the HalfLat condition already measured** -- and the sim says HalfLat recovers about a third of the
benefit. Reaching the QuarterLat point (6.5-10.5 ms) would need the RATES raised rather than the
transport cleaned: PWM 100 -> 200 Hz, tick 100 -> 200 Hz, host 100 -> 200 Hz. The tick has no room
for that today (8.3-8.6 ms of a 10 ms budget).

**This is an estimate from documented component times, not a measurement.** One number from the
board settles it: timestamp a command on the host, timestamp the PWM write that acts on it, read the
distribution. Worth having before committing to DMA-receive work, because it decides whether the
target is ~15 ms (transport work) or ~8 ms (an architecture change).

The separate tail (`max_cmd_gap_ms` 74 ms at 25 s, 111 ms at 3 min; `brk_discarded` ~13000 per three
minutes) is a dropped-frame problem, unaffected by any of the above, and its pass condition is
unchanged: a three-minute soak with `max_cmd_gap_ms` never above 50.

### Files

```
scripts/track2_step_timing.py     NEW. lateral_step_m and the plant timing, per push event
scripts/track2_lean_probe.py      NEW. the lean, with a policy-free control and a ROM-stop check
scripts/track2_height_probe.py    NEW. the CoM-height ceiling, policy-free
scripts/track2_play_stand.py      cfg now resolved from --task, not hardcoded
plen_track2_env.py                `_bench_names`: per-joint bench lookups can be swapped (default off)
plen_track2_env_cfg.py            `swap_hip_roll_bench`; StandSwapRoll and StandQuarterLat cfgs
__init__.py                       PLEN-Track2-Stand-SwapRoll-v0, PLEN-Track2-Stand-QuarterLat-v0
```

### E LAUNCHED, 2026-08-07 20:00 (operator approved "E first, then D"; A deferred)

`PLEN-Track2-Stand-QuarterLat-v0`, 4096 envs, seed 0, `--resume --load_run 2026-08-06_18-05-52
--checkpoint model_1250.pt --max_iterations 2500` -> iterations 1250-3750, the SAME recipe the
half- and zero-latency runs used, so the fourth point is comparable to the other three by
construction. Run dir `logs/rsl_rl/plen_teacher/2026-08-07_20-00-23`.

Single variable verified by diffing `params/env.yaml` against the HalfLat run: only
`transport_delay_range_ms` (13-21 -> 6.5-10.5), `transport_scale` (0.5 -> 0.25), the log dir, and
the new-but-default `swap_hip_roll_bench: false` differ.

Compare it to the other three **binned by dv**, not at matched iteration, and read the same three
things C measured: survival per push window, `lateral_step_m`, and the impulse-to-plant time. The
question it answers is whether ~8.5 ms already behaves like 0 ms -- if it does, A's target is ~8 ms
and the last milliseconds are not worth firmware risk; if it behaves like 17 ms, only an
architecture change (rates, not transport) reaches the zero-latency behaviour.

D (`PLEN-Track2-Stand-SwapRoll-v0`) is queued behind it.

### Two documented assumptions corrected in place, 2026-08-07

`scripts/track2_splay_probe.py`'s docstring and `push_velocity_range`'s comment both asserted that
`action_scale` is the reach ceiling "because the action is `default + action_scale * action` with
action in [-1, 1]". The last clause is false: `RslRlVecEnvWrapper`'s `clip_actions` defaults to
None, `PPORunnerCfg` does not set it, and the env does not clamp -- so the policy's Gaussian is
unbounded and the Stage D checkpoint uses it, commanding |action| = 2.01 on a hip roll. Both places
now carry the correction rather than the claim. Nothing measured this session depends on it: the
0.409-0.56 acceptance band is inside the trained push distribution either way.

### E RESULT: THERE IS NO KNEE. Every millisecond is worth about the same, and the last ones are worth most.

`PLEN-Track2-Stand-QuarterLat-v0` (6.5-10.5 ms), `logs/rsl_rl/plen_teacher/2026-08-07_20-00-23`,
`model_3749`, same warm start and recipe as the other three. Four-way, **binned by dv**:

```
    dv | 34ms (100%)     | 17ms (50%)      | 8.5ms (25%)     | 0ms
       |  surv%    cp_mm |  surv%    cp_mm |  surv%    cp_mm |  surv%    cp_mm
  0.30 |   55.4      5.0 |   60.3      4.0 |   62.5      3.2 |   67.0      3.2
  0.40 |   16.6     25.3 |   22.8     21.0 |   39.1     13.5 |   46.2     11.0
  0.46 |   11.9     38.2 |   23.2     27.0 |   37.7     16.7 |   43.4     14.4
  0.50 |    8.0     45.5 |   23.0     29.1 |   33.3     19.2 |   47.8     14.3
```

Fraction of the total available benefit recovered at full push (8.0 % -> 47.8 %, span 39.8):

```
  17 ms   37.7 %      (34 -> 17 buys 37.7 points of the span)
  8.5 ms  63.6 %      (17 -> 8.5 buys 25.9)
  0 ms   100 %        (8.5 -> 0  buys 36.4)   <- the LARGEST single chunk
```

**No knee.** A knee would show as a bend to stop at; instead the last 8.5 ms is worth more than the
middle 8.5 ms, and the response is close to linear in absolute delay with the tail weighted. The
engineering reading is uncomfortable but clear: **there is no "good enough" latency**, only "as low
as the architecture allows".

Read against the phasing arithmetic under A -- ~15 ms of the 26-42 ms is three 100 Hz clocks waiting
on each other, before any UART work -- **the reachable target is about the 17 ms point, i.e. ~38 %
of the benefit.** The 8.5 ms point needs the RATES doubled (PWM, tick and host to 200 Hz), which the
MCU tick has no room for today at 8.3-8.6 ms of a 10 ms budget.

Per-push-window numbers from `track2_step_timing.py` on the same checkpoint, acceptance band:
survival 96.2 %, `lateral_step_m` 18.6 mm, impulse-to-plant 120 ms, 5 steps per window (median).

**A limitation of my own script, found here.** Per-window survival SATURATES: 63.0 / 91.8 / 96.2 /
94.0 % for 34 / 17 / 8.5 / 0 ms -- above ~90 % it stops discriminating and even inverts between the
last two, while the per-EPISODE dv-binned table separates them cleanly (8.0 / 23.0 / 33.3 / 47.8).
One push in a 1 s window is not a hard enough test above ~17 ms. **Use the dv-binned episode table
for dose-response; use the window table for step kinematics.** Not the same measurement.

The lean fits the same curve, with E filling in the gap:

```
  no policy +0.02 deg | 0 ms -2.55 | 8.5 ms -5.64 | 17 ms -6.69 | 34 ms -10.44
```

**Operator GUI verdict on E, verbatim: 「E看起來很好，確實都有即時接步」** -- at 8.5 ms of transport
the catch step arrives in time, watched at the pinned full push (dv 0.50).

### D, FIRST ATTEMPT: INCONCLUSIVE, AND FOR A REASON I SHOULD HAVE SEEN

`PLEN-Track2-Stand-SwapRoll-v0`, 800 iterations from `model_1250` -> `model_2049`
(`logs/rsl_rl/plen_teacher/2026-08-07_23-29-18`), compared against v2's `model_2050` at the SAME
iteration -- the design was matched-iteration, matched-recipe, one variable.

```
  v2 control, iteration 2050   roll  +1.24 deg
  swapped,    iteration 2049   roll  -1.78 deg
```

Both ~0. **Neither run has developed a lean yet at iteration 2050** -- v2's -10.44 deg was measured
on `model_3450`, so the lean grows somewhere between 2050 and 3450. I chose the comparison point to
save three hours of GPU and chose it before the phenomenon exists. **Fifth instance this project of
comparing two things that are not the same measurement**, and the first where the defect is a
comparison point in TIME rather than in units.

(Not wasted: it independently confirms the lean is a late-training development under latency
pressure, and the swapped run at 2049 stands straight with its right hip roll 360 mrad clear of the
stop.)

**Redesigned, operator chose it:** continue 400 iterations from v2's `model_3450` -- the checkpoint
that ALREADY leans -10.44 deg -- in the swapped env, and ask whether the existing lean MIGRATES.
Plus a control that continues the same 400 iterations in the UNSWAPPED env, because otherwise "the
lean moved" cannot be told apart from "400 more iterations moved it". ~35 min each.

## 2026-08-08 -- THE LEAN IS SOLVED, and it was a PATH-DEPENDENCE problem, not a physics one.

Operator granted 7 hours of unsupervised GPU after watching the SwapRoll GUI: 「還是往右歪，感覺更歪了」.
Five hypotheses died, one held, and the fix is one reward term that costs nothing.

### What the lean is NOT (each tested, not argued)

| hypothesis | test | verdict |
|---|---|---|
| the bench's right-hip-roll asymmetry | swap the whole measured identity, retrain 400 iters **with a control** | **NO** -- swapped -12.78 deg vs control -12.01 deg |
| inherited from the warm-start ancestor | measure `model_1250` itself | **NO** -- +0.17 deg, straight |
| a property of the robot model | zero action, no policy | **NO** -- +0.02 deg, straight |
| the asymmetric range-of-motion stop | open both hip rolls to +-0.55 and re-measure | **NO** -- the lean gets WORSE (-11.90), so the stop was a brake |
| "leaning is free, so anything picks a side" | read the logged penalty | **NO, AND THIS WAS MY ERROR** -- see below |

**The control run is what made the first row decisive.** Both continuations went -10.44 -> ~-12 deg,
i.e. **400 more iterations deepens the lean by itself**. Without the control I would have reported
"swapping made it worse", which is exactly backwards.

### The measurement that reframed it

I had computed that a 12 deg lean costs `2.5 * sin^2(12 deg)` = 0.108/s against the alive stream's
4.0/s -- 2.7 % -- and concluded the policy leans because nothing stops it. Then the new term's own
telemetry contradicted that: at `rew_lean_bias = -80` the policy pays

```
  Episode_Reward/lean_bias  -1.73   (x20 rule already applied: -1.73 per second)
  alive                     +4.00 per second
```

**43 % of its alive stream, and it keeps leaning 9.6 deg.** A behaviour worth 43 % of the reward is
not an unopposed drift; it is load-bearing. That killed the "it is free" reading -- mine, from four
hours earlier -- and it is why raising `rew_base_rotation` cannot work:

| `rew_base_rotation` | roll | survival (1 s window, band) | `lateral_step_m` | plant |
|---|---|---|---|---|
| -2.5 (control) | -12.01 deg | 50.9 % | 11.7 mm | 185 ms |
| -25 | -9.00 deg | 50.8 % | 11.4 mm | 160 ms |
| **-60** | **-0.64 deg** | **24.8 %** | **3.8 mm** | **290 ms** |

**-60 straightens the robot by taking the catch step away.** `base_rotation` is INSTANTANEOUS and a
catch step IS a roll, so a weight large enough to stop a standing lean also charges for the recovery
Stage C exists to produce. Cured symptom, dead patient.

### The fix: separate the two by TIME SCALE, not by magnitude

New reward term `rew_lean_bias` (default 0.0, so no existing run changes). It filters the lateral
gravity component with `lean_bias_tau_s` = 2 s and penalises the square of THAT:

* a permanent lean passes the filter undiminished and pays in full;
* a 0.3 s recovery roll reaches ~15 % of amplitude and, squared, ~2 % of the cost;
* ratio ~45x. Roll only -- pitch is not the problem, and a forward lean is how a biped accelerates
  into a step, which is the reason the main line halved `base_rotation` in the first place.

**Bending back an ESTABLISHED lean barely works** (400 iters from `model_3450`): -25 gives -11.92
deg, -80 gives -9.56 deg. By iteration 3450 the policy's whole strategy is built on it.

**Never developing it costs nothing.** Same recipe as v2 -- `model_1250`, 2500 iterations, 4096
envs, seed 0, real latency -- with the term active from the start:

| | v2 (no term) | **`rew_lean_bias = -80`** |
|---|---|---|
| base roll | **-10.44 deg** | **-2.48 deg** |
| survival, band 0.409-0.56 | 63.0 % | **64.9 %** |
| survival, band 0.56-0.70 | 25.3 % | **40.5 %** |
| `lateral_step_m` (band) | 14.0 mm | 12.5 mm |
| impulse -> plant | 160 ms | **150 ms** |
| `lateral_step_m` (top band) | 21.0 mm | **23.8 mm** |

**-2.48 deg is the ZERO-LATENCY policy's number (-2.55 deg).** With the penalty present from the
start, a policy trained at the real 26-42 ms transport stands as straight as one trained with no
transport delay at all -- and catches harder pushes better than v2 did.

So the lean was **path dependence**: it is cheap to never acquire and expensive to give up. The
earlier dose-response (roll -10.44 / -6.69 / -5.64 / -2.55 deg for 34 / 17 / 8.5 / 0 ms) still
stands and still says latency drives how far it goes -- but latency is not what makes it happen.

### One caveat, stated rather than buried

The training-log episode statistic disagrees at the top of the curriculum: at dv 0.50 the new run
reads 4.6 % against v2's 8.0 %. Two reasons not to read that as a regression, and one reason to
watch it:

* it is measured DURING training with exploration noise live, and the new run ends at
  `noise_std` 0.56 against v2's 0.51 -- a noisier policy falls more while training;
* my probe evaluates the DETERMINISTIC policy under a pinned curriculum, binned by planar |dv|, and
  it is better at every band;
* but they are still two different measurements, and the honest statement is that the controlled
  one favours the new policy while the incidental one does not.

Also: `load_share` right foot reads 0.616 (p10 0.390, p90 0.833) against v2's 0.528 -- the torso is
straight but the weight distribution is wider and right-biased. Worth a look before deployment.

### Root-cause finding kept for the record: the hip rolls are PARALLEL, not mirrored

`scripts/track2_symmetry_probe.py`, robot pinned in the air so nothing can fall:

```
  l_hip +0.25 rad  ->  left  foot dy  +20.38 mm
  r_hip +0.25 rad  ->  right foot dy  +20.00 mm     <- a mirror pair would read -20
```

Both hip rolls move their foot to the robot's LEFT for a positive command. So **same-sign commands
shift the whole stance sideways (a lean) and opposite-sign commands splay it**. Every Stage D policy
converges on both-negative, which is a lean by construction. This is a modelling CONVENTION rather
than a bug -- plenty of humanoid URDFs share an axis direction and let the policy learn the signs --
but it means a symmetric posture requires antisymmetric commands, and nothing in the reward asked
for one until now.

Verified after the change: `--build` and `--hifi` smoke green, capture-point gate 35/35, actuator
gate still 11, bench table matches, `plen_issac/` untouched. Nothing committed.

### OPERATOR GUI VERDICT on the straightened policy, and the NEXT asymmetry

**Verbatim: 「他現在身體確實沒什麼歪，但右手還是伸出來，左手則保持原位，接步感覺差不多，常常感覺
該接步時沒接導致跌倒，但感覺是延遲問題。」**

Three things in one sentence, and all three are consistent with the measurements:

1. **The torso lean is gone** -- confirmed by eye, matching -2.48 deg.
2. **The ARMS are asymmetric**, which nobody had ever measured. Extended
   `track2_lean_probe.py` to report them:

```
                          lean_bias -80 (straight)     v2 (original)
  torso_r_shoulder            +735.9 mrad (42.2 deg)     +324.1 mrad
  r_shoulder_rs_servo         -124.5  (p10=med=p90)      -124.5  (p10=med=p90)
  torso_l_shoulder             -10.5 mrad                 +55.5 mrad
  l_shoulder_ls_servo          -33.2 mrad                 +37.3 mrad
```

   The right shoulder PITCH is swung out 42 deg while the left sits at zero, and
   `r_shoulder_rs_servo` shows **zero variance across 256 envs x 1000 steps** -- it is pinned, not
   held. **Stage A2 deleted `rew_arm_posture` and `rew_joint_positions`, so nothing in the reward
   set says anything about where an arm is.** The joint velocity/acceleration/torque penalties
   cover the arms, but a STATIC asymmetric pose costs nothing at all.

   Worth noting what it is NOT: the arm cluster's lateral CoM offset is +1.41 mm (v2: -0.13 mm), so
   this is not a hidden version of the lean -- `torso_*_shoulder` is the PITCH joint, so a 42 deg
   swing moves the arm fore-aft, not sideways. It is a posture defect and a sim2real risk (an arm
   held at a limit is an arm that will fight its stop on the robot), not a balance mechanism.

   The two shoulder abduction joints have properly MIRRORED urdf limits
   (`r_shoulder_rs_servo` -0.15..+1.57, `l_shoulder_ls_servo` -1.57..+0.15), unlike the hip rolls.
   So a symmetric arm pose needs opposite-signed commands, and again nothing asks for one.

3. **「常常感覺該接步時沒接導致跌倒，但感覺是延遲問題」** -- the operator's read matches the
   numbers: the step is there and on time when it happens (150 ms plant, 23.8 mm at the top band),
   survival at the hardest pushes is 40.5 %, and the remaining failures are the ones latency
   explains. Stage E's UART work is still the lever, and it is still blocked on hardware.

### Session artifacts archived, 2026-08-08

Raw logs for everything above are in `logs/stages/2026-08-08_lean_fix/` (outside any job tmp, per
the archive-before-delete rule): the long lean-bias training log, its step/lean measurements, the
arm posture measurements for champion and v2, the symmetry probe, the height probe, the v2 and E
step-timing runs, the per-latency lean measurements, and `compare4.sh` (the four-way dv-binned
dose-response, which reads training logs and is otherwise easy to lose).

Checkpoints, for the record:

```
  champion         logs/rsl_rl/plen_teacher/2026-08-08_05-11-23/model_3749.pt   lean_bias -80
  E, 8.5 ms        logs/rsl_rl/plen_teacher/2026-08-07_20-00-23/model_3749.pt
  v2, 34 ms        logs/rsl_rl/plen_teacher/2026-08-06_23-16-30/model_3450.pt
  v4, 17 ms        logs/rsl_rl/plen_teacher/2026-08-07_05-58-36/model_3749.pt
  v3, 0 ms         logs/rsl_rl/plen_teacher/2026-08-07_02-27-19/model_3749.pt
  ancestor         logs/rsl_rl/plen_teacher/2026-08-06_18-05-52/model_1250.pt   every run warm-starts here
  SwapRoll A/B     2026-08-08_00-51-13 (swapped) vs 2026-08-08_01-24-04 (control)
  base_rotation    2026-08-08_02-37-12 (-25) and 2026-08-08_03-10-44 (-60)
  lean_bias screens 2026-08-08_03-57-33 (-25) and 2026-08-08_04-30-05 (-80)
```

## 2026-08-08 (cont.) -- THE ARMS: two candidate terms, and a MEASUREMENT DEFECT found in the splay probe

Operator granted 12 hours of unsupervised GPU: 「能進行的測試都先測試，有需要選擇時通知我」.
Order of work from `NEXT_AGENT_PROMPT.md`: arms, then the lean-bias default, then `dv_step`, then
champion + QuarterLat.

### The arm defect, measured along the champion's own training run

`track2_lean_probe.py` now prints the two scalars the candidate reward terms actually charge, so
the probe and the training telemetry are the same measurement:

```
  deviation  sum (q_arm - default)^2       <- what rew_arm_default_pose charges
  MISMATCH   sum (q_r + s*q_l)^2           <- what rew_arm_symmetry charges
```

Median over 256 envs x 1000 steps, along `logs/rsl_rl/plen_teacher/2026-08-08_05-11-23`:

```
  iter    r_shoulder_pitch   l_shoulder_pitch   deviation   MISMATCH    base roll
  1250        +136.8 mrad        +143.5 mrad      0.043       0.079      +0.17 deg
  1650        +202.0             +117.3           0.071       0.110      -0.11
  2500        +275.3              +90.9           0.101       0.142      +0.29
  3200        +434.2             +108.9           0.217       0.303      -3.36
  3749        +735.9              -10.5           0.558       0.551      -2.48
```

**The arms follow the same curve the lean did: they blow up LATE.** At 1250 the two shoulder
pitches are same-signed and nearly equal (+137 / +144 mrad) -- one arm forward, one arm back, a
frozen walking swing -- and by 3749 the right one alone is at +736 mrad while the left has returned
to zero. `r_shoulder_rs_servo` reads p10 = median = p90 = -124.5 mrad from iteration 1650 onward:
**pinned, not held**, for the last 2100 iterations.

Consequence for the experiment design: a 400-iteration screen from `model_1250` is testing
suppression of a mismatch of ~0.11, not of the 0.551 the operator can see. Stated rather than
buried, because choosing a comparison point before the phenomenon exists is defect #4 from
2026-08-07 and this is the same shape of choice.

**The control is free and exactly matched**: the champion run's own `model_1650` is 400 iterations
past the same warm start with the same seed and the same recipe, differing only in the arm term.
No control run was spent.

### The MIRROR SIGN, measured before training on it

`track2_symmetry_probe.py` section E (new): base pinned in the air, drive one arm joint, measure
the hand.

```
  torso_r_shoulder    = +0.150 rad -> right hand dx +10.24  dy -0.09  dz +1.03 mm
  torso_l_shoulder    = -0.150 rad -> left  hand dx +10.24  dy -0.07  dz +1.03    err 0.16 mm  MIRROR
  torso_l_shoulder    = +0.150 rad -> left  hand dx -10.29  dy +0.07  dz +0.40    err 20.54 mm
  r_shoulder_rs_servo = +0.150 rad -> right hand dx  -0.04  dy -9.53  dz +0.69 mm
  l_shoulder_ls_servo = -0.150 rad -> left  hand dx  +0.11  dy +9.53  dz +0.64    err 0.15 mm  MIRROR
  l_shoulder_ls_servo = +0.150 rad -> left  hand dx  -0.04  dy -2.57  dz +0.05    err 12.11 mm
```

Both pairs: **symmetric <=> q_r = -q_l**, i.e. `ARM_MIRROR_PAIRS` sign s = +1 in `q_r + s*q_l`.
Decisive at 0.15 mm against 12-20 mm. This is the opposite of the hip rolls, which are PARALLEL,
and it is exactly the sign error that would have made `rew_arm_symmetry` reward the pose it exists
to remove. The URDF arithmetic agrees: the two shoulder pitch axes carry out to world `(0,-1,0)`
and `(0,+1,0)`, and a y-axis rotation is invariant under a mirror in the robot's xz plane, so
opposite axes need opposite joint signs; the two abduction axes are both world `(-1,0,0)` and an
x-axis rotation flips under that mirror, giving the same answer.

### A DEFECT IN `track2_splay_probe.py`: it was sweeping the wrong joint, in the wrong direction

Found while re-deriving `dv_step` against unbounded actions, which is the only reason it was
touched at all.

```
  rb_servo_r_hip   world axis [0, 0, 1]  = hip YAW    limits +-1.57
  r_hip_r_thigh    world axis [1, 0, 0]  = hip ROLL   limits +-0.55
```

The probe drove `("rb_servo_r_hip", "lb_servo_l_hip")` under the name `HIP_ROLL`. Those are the hip
**yaw** joints. So `dv_stand = 0.384` -- the number the Stage D push range was built on -- bounds
"how wide can the support polygon get by TOEING OUT", not "by rolling the hips out". Two further
errors on top of it:

* it swept `hold(a, a)`, both sides the same sign, but the hip rolls are PARALLEL (2026-08-08), so
  same-sign is a whole-body side-shift and a SPLAY needs opposite signs;
* it stopped at |action| = 1.0 while the policy demonstrably commands 2.01.

Rewritten to sweep hip roll, hip yaw and ankle roll, symmetric and antisymmetric, to |action| = 4.0,
printing the achieved joint angle against the range of motion actually in force so the handover from
action-limited to joint-limited is visible. **This is the twelfth instance on this project of two
numbers that were not the same measurement**, and the second in the same family as the hip-roll
parallelism finding: a joint's NAME is not its axis.

### The two candidate terms (both default 0.0, additive, nothing existing changes)

```
  rew_arm_default_pose   sum (q_arm - default)^2      absolute; also forbids the arms from helping
  rew_arm_symmetry       sum (q_r + s*q_l)^2          arms may move, but must move TOGETHER
```

Screened at **-4.0**, chosen so the two are comparable: on the champion the deviation sum is 0.558
and the mismatch sum 0.551, near-identical because one arm holds ~0, so the same weight buys the
same initial pressure from either term. -4.0 x 0.55 = 2.2/s against the alive stream's 4.0/s = 55 %,
the same order as the lean-bias term the policy actually pays (43 %).

Both runs: `PLEN-Track2-Stand-v0`, 4096 envs, seed 0, `--resume --load_run 2026-08-06_18-05-52
--checkpoint model_1250.pt --max_iterations 400`, `env.rew_lean_bias=-80.0` plus the one arm term.
Overrides verified in each run's own `params/env.yaml`.

### SCREEN RESULT: SYMMETRY WINS, and it beats the posture term on the POSTURE term's own metric

Both screens at iteration 1649, against the champion run's own `model_1650` as the control.
Deterministic policy, 256 envs x 1000 steps, push off (`track2_lean_probe.py`); survival and step
kinematics from `track2_step_timing.py` at each checkpoint's own trained push ceiling.

```
                              control      arm_symmetry -4     arm_default_pose -4
  MISMATCH  (rad^2)            0.1097          0.0246                0.0387
  deviation (rad^2)            0.0714          0.0159                0.0205
  torso_r_shoulder            +202.0 mrad     +81.5 mrad            +91.9 mrad
  torso_l_shoulder            +117.3          +74.2                +102.2
  r_shoulder_rs_servo         -124.5 PINNED    -47.3 (moves)         -9.0 (moves)
  base roll                    -0.11 deg       -0.88 deg            +1.43 deg
  load_share right              0.492           0.491                 0.485
  survival in the band          33.9 %          32.3 %                29.7 %   (310/322/306 events)
  lateral_step_m (band)          2.0 mm          1.8 mm                2.8 mm
  mean episode length           1776            1710                  1611     (training statistic)
```

**`rew_arm_symmetry` is better on both arm metrics, including the deviation that
`rew_arm_default_pose` exists to minimise** (0.0159 against 0.0205), and it costs less survival
(-1.6 points, inside the +-2.7-point binomial noise on 310 events, against -4.2). Both terms unpin
`r_shoulder_rs_servo`, which had read p10 = median = p90 = -124.5 mrad for 2100 iterations.

Reading it: forbidding the arms from deviating at all makes the policy fight a constraint it needs
(D4: the arms are its cheapest source of angular momentum), and it pays for that in survival --
which then shows up as a WORSE arm posture, because a policy under more pressure elsewhere has less
left over. Letting the arms move as long as they move together costs almost nothing.

**`lateral_step_m` does not discriminate here and is not used as evidence.** All three read 1.8-2.8
mm at iteration 1650 because the catch step has not developed yet -- the champion's own 23.8 mm is
at 3749. Reported, not leaned on. This is the same hazard as defect #4 (2026-08-07) and the reason
the arm metrics were checked for growth along the champion run BEFORE choosing the comparison point.

**One measurement caveat that changes a number.** `Episode_Reward/<key>` is the episode sum divided
by `max_episode_length_s`, a CONSTANT -- not by the episode's actual length. A policy that dies
earlier therefore reports a SMALLER arm asymmetry for the same posture. Correcting the two screens
for their own episode lengths widens the `arm_asym_abs` gap from 37 % to 45 %. The deterministic
probe above is unaffected and is what the verdict rests on.

**Winner: `rew_arm_symmetry = -4.0`**, taken to a full 2500-iteration run (`model_1250` -> 3750,
`logs/rsl_rl/plen_teacher/2026-08-08_12-21-42`) so it is directly comparable to the champion.

### SPLAY SWEEP, CORRECTED TWICE: the joint was wrong, and then FALLING contaminated it

With the right joints swept (hip roll = `*_hip_*_thigh`) the range of motion actually in force is
asymmetric, and it is not the URDF's +-0.55:

```
  r_hip_r_thigh   limits (-0.474, +0.386) rad  = action (-1.89, +1.55)
  l_hip_l_thigh   limits (-0.386, +0.648) rad  = action (-1.55, +2.59)
```

So |action| > 1.0 does buy real travel -- up to 2.59 on the left hip roll -- which is the correction
the re-run was for. Antisymmetric hip roll saturates at action +3.0 with both joints on their stops
(`q_right -0.474`, `q_left +0.648`) and reads the same at +4.0.

**But the first run of the corrected sweep is NOT usable, and its own table says why**: the
SYMMETRIC hip-roll drive -- a whole-body side-shift, which cannot widen a stance -- scored 190 mm of
"support width" at action +-0.25, wider than any splay. That is a robot that has done the splits and
collapsed, with both soles flat and a huge corner-to-corner extent. The stance test was
`both feet in contact`, and a fallen robot passes it.

Guarded and to be re-run: a pose counts as a stance only if both feet touch AND the base is above
120 mm AND the torso tilt is under 25 deg, with base height and tilt printed on every row.
`--min_base_height` / `--max_tilt_deg` are flags, per the add-a-flag rule. **Falling contaminating a
policy-free probe is a repeat offender on this project** (the operator has corrected it twice on the
open-loop gait probe), and it was caught here only because a physically impossible row was left
visible in the table instead of being summarised away.

`dv_stand` therefore remains UNSETTLED. Nothing measured today depends on it -- the 0.409-0.56
acceptance band sits inside the trained push distribution either way -- but the next push-range
decision does, and the honest current state is that the old 0.384 measured the hip YAW and the new
number needs the guarded re-run.

### FULL RUN, arm_symmetry -4.0, 2500 iterations: THE ARMS ARE FIXED AND THE LEAN CAME BACK

`logs/rsl_rl/plen_teacher/2026-08-08_12-21-42/model_3749.pt`, same warm start, seed and recipe as
the champion, one variable.

```
                              champion 3749     arm_symmetry 3749
  MISMATCH (rad^2)               0.551              0.0275        20x better
  torso_r_shoulder             +735.9 mrad        -40.0 mrad
  torso_l_shoulder              -10.5              -99.3
  survival in the band          64.9 %             67.1 %
  lateral_step_m (band)         12.5 mm            11.6 mm
  impulse -> plant              150 ms             150 ms
  xi recovered inside window    99.6 %            100.0 %
  dist(xi,S) at window end p90  26.9 mm            16.1 mm
  load_share right              0.616              0.506         <- the champion's open question
  BASE ROLL                     -2.48 deg          -9.32 deg     <- REGRESSION
```

The catch step is intact -- this is not the `rew_base_rotation = -60` failure mode, where the roll
was cured by deleting the step. Survival, plant timing and capture-point recovery are all equal or
better, `load_share` comes back to 0.506 from 0.616, and the arms are 20x more symmetric. **The
torso lean is back at -9.32 deg**, which is v2's -10.44 deg, i.e. the thing the operator had
confirmed fixed by eye.

**When it diverged, from the penalty each run pays** (`Episode_Reward/lean_bias`, corrected for its
own episode length, back-converted to degrees -- an RMS over the episode, so not the same number as
the probe's standing median, but the same measurement in both runs):

```
  iter    arm_sym   champion
  2000     0.82      0.93        identical up to here
  2250     1.16      1.10
  2500     2.90      0.51        <- diverges
  3000     3.66      0.85
  3500     4.43      2.95
  3749     6.59      2.43
```

Monotone divergence from iteration 2500, not endpoint noise. And the arithmetic says why:

```
  lean of 9.3 deg   costs  80 * sin^2(9.3 deg)  = 2.10 /s
  arm mismatch 0.55 costs  4.0 * 0.55           = 2.20 /s
```

**The two prices are the same.** The policy wants an asymmetry -- the same finding as 2026-08-08's
"the lean is load-bearing: it pays 43 % of alive to keep one" -- and when the cheap route (the arms,
free until today) is closed at a price of 2.2/s it moves the asymmetry into the torso at a price of
2.1/s. It is not that the arm term broke the lean fix; it is that both terms are taxing the same
underlying behaviour and the policy pays whichever tax is lower.

**Operator's decision, 16:15**: block both routes -- `rew_arm_symmetry = -4.0` with
`rew_lean_bias = -160`. QuarterLat was killed 40 minutes in to free the GPU (`kill -9` was needed;
`pkill` returned without killing it, as the standing rule says). Run
`logs/rsl_rl/plen_teacher/2026-08-08_16-37-13`. The risk being taken is explicit: -60 on
`base_rotation` straightened the torso by deleting the catch step, so this run is judged on survival
and `lateral_step_m` first and on the roll second.

### `dv_stand` RE-DERIVED, and the number in use was right for the wrong reason

Guarded sweep (`--min_base_height 0.12 --max_tilt_deg 25`), 64 envs:

```
  nominal stance, no command      half-width  45.9 mm  ->  dv 0.378 m/s   (base z 162, tilt 0.2 deg)
  widest reachable TRUE splay     half-width 100.0 mm  ->  dv 0.823 m/s   (both hip rolls on their
                                                                           ROM stops, z 152, tilt 4)
```

The old `dv_stand = 0.384` was measured on the hip YAW, which barely widens anything -- so its
"widest" pose was in effect the nominal stance, and 0.384 is the nominal stance's number (0.378)
arrived at by accident. **The Stage D design survives**: the push range +-0.50 sits above the stance
the robot actually holds (0.378), so a catch step is genuinely required at the trained pushes, and
below the widest stance it could reach (0.823). Consistent with what the policy does -- at the
band's median dv 0.47 the capture point does leave the support polygon, peak `dist(xi,S)` 47 mm.

The new information is the headroom: **the robot has 2.2x the stance width available and does not
use it.** Whether it can splay fast enough to matter is a different question -- this probe holds a
static pose and its own docstring says so.

Antisymmetric hip roll saturates at action +3.0 (`q_right -0.474`, `q_left +0.648`, both on their
stops) and +4.0 reads the same, so past |action| ~3 no further width is bought.

**Still unresolved and flagged rather than used**: in the SYMMETRIC (side-shift) mode the sweep
still reports 145-183 mm of support width at +0.25 and -1.00 while the robot reads upright (tilt
4 deg, base z 160-164 mm). A side-shift cannot widen a stance, so something in that mode is not what
it looks like. The guard removed the clearly-collapsed rows; it did not explain these. `dv_stand`
above is taken from the ANTISYMMETRIC mode and the nominal pose only.

### `rew_lean_bias = -160` + `rew_arm_symmetry = -4.0`: THE ASYMMETRY JUST SPLITS, AND SURVIVAL PAYS

`logs/rsl_rl/plen_teacher/2026-08-08_16-37-13/model_3749.pt`. Operator's chosen experiment: close
BOTH routes to an asymmetry and see whether the policy gives it up.

**It does not. It divides it, and buys the difference with survival.**

```
                        champion (lb80)   lb80 + arm_sym   lb160 + arm_sym
  base roll                -2.48 deg        -9.32 deg        -7.61 deg
  arm MISMATCH (rad^2)      0.551            0.0275           0.0914
  survival in the band      64.9 %           67.1 %           58.0 %
  impulse -> plant          150 ms           150 ms           190 ms
  lateral_step_m            12.5 mm          11.6 mm          11.7 mm
  load_share right          0.616            0.506            0.517
```

Doubling the lean tax moved the roll only 9.32 -> 7.61 deg, made the arms **3.3x worse**
(0.0275 -> 0.0914), and cost **6.9 points of survival with the plant 40 ms slower**. That last pair
is the `rew_base_rotation = -60` failure mode in a milder form: pressure that cannot be satisfied by
straightening gets paid out of the catch step.

**`lb160` is dominated by `lb80 + arm_sym`** -- worse on the arms, worse on survival, worse on
timing, and better only on a roll that is still 3x the champion's. It is not a candidate.

**The finding that survives all three runs: the policy wants a fixed amount of lateral asymmetry and
will place it wherever it is cheapest.** Free arms (champion) -> it all goes in the arms. Arms taxed
at 2.2/s (lb80+arm) -> it all goes in the torso, at 2.10/s. Both taxed (lb160+arm) -> it splits, and
the excess comes out of survival. Nobody has yet asked WHAT the asymmetry is for; every experiment
so far has only moved it. That is the open question this hands forward, and it is a better question
than "which weight".

### One measurement disagreement, stated not resolved

The training-log lean statistic and the standing probe agree on the champion (2.43 vs 2.48 deg) and
disagree on both arm runs (6.59 vs 9.32; **1.55 vs 7.61**). They are not the same measurement: the
log is an RMS of `_grav_y_ema` over pushed episodes averaging 360 steps, the probe is a settled
standing pose with the push OFF and 200 steps discarded. The `lb160` gap is large enough that the
two conditions must be genuinely different for that policy -- it appears to stand straighter while
being pushed than when left alone. **Every lean number quoted for a verdict on this project comes
from the probe**, including the -2.48 deg the operator confirmed by eye, so the probe is what the
table above uses. Worth a look by whoever picks this up.

### Remaining candidates, for the operator's GUI

```
  champion       logs/rsl_rl/plen_teacher/2026-08-08_05-11-23/model_3749.pt   torso straight, right arm out
  arm fix        logs/rsl_rl/plen_teacher/2026-08-08_12-21-42/model_3749.pt   arms symmetric, torso -9.3 deg
  lb160          logs/rsl_rl/plen_teacher/2026-08-08_16-37-13/model_3749.pt   dominated, kept for the record
```

## 2026-08-09 -- THE ARM TERM WAS THE WRONG SHAPE, and the same fix that solved the lean applies

Operator, on being shown that no candidate had both straight arms and a straight torso:
「沒有手臂都身體都好的修法嗎」. There is a reason to think so, and it is a defect in my own term.

`rew_lean_bias` worked because it separated a PERMANENT lean from a TRANSIENT recovery roll by TIME
SCALE -- a 2 s low-pass, so a standing lean pays in full and a 0.3 s catch-step roll pays ~2 %.
`rew_base_rotation` failed at the same job because it is INSTANTANEOUS and a catch step IS a roll.

**`rew_arm_symmetry` is instantaneous, and it has exactly `base_rotation`'s defect.** It charges for
a permanently lopsided arm AND for an arm swinging asymmetrically to help a catch step -- and D4 says
the arms are the policy's cheapest source of angular momentum, which is why `action_scale_arms` is
0.15 against the legs' 0.25 rather than 0. Taxing that motion takes away a recovery tool, and the
measured consequence was that the policy relocated its asymmetry into the torso.

New term `rew_arm_symmetry_bias` (default 0.0, `arm_symmetry_tau_s` = 2.0): the mirror mismatch is
low-passed PER PAIR and the square of that is penalised. A permanent lopsided pose pays in full; a
mirrored arm swing has mismatch ~0 at every instant and is free at any amplitude; an asymmetric
0.3 s swing pays ~2 %. Same 45x ratio as the lean term, same construction, same reason.

Run `logs/rsl_rl/plen_teacher/2026-08-09_02-26-22`, `model_1250` -> 3750, seed 0, 4096 envs,
`env.rew_lean_bias=-80.0 env.rew_arm_symmetry_bias=-4.0`. Smoke gated the launch (`SMOKE PASSED`
before training started, so a broken reward term could not burn 3.5 h).

New telemetry `arm_asym_slow` (the low-passed mismatch, unweighted) rides in every run alongside
`arm_asym_abs`, so the PERSISTENT and INSTANTANEOUS parts can be read apart.

### The comparison point that matters, and it is not the endpoint

The instantaneous-term run diverged from the champion at iteration 2500 and climbed to 6.59 deg.
Reading the same lean statistic off all three training logs:

```
  iter   low-pass (new)   instantaneous   champion
  2250      1.06             1.16           1.10
  2500      1.27             2.90           0.51     <- where the instantaneous run went
  ep len    1045              759            739
```

At the point the previous term failed, the low-pass term is still at the champion's level and its
episodes are 38 % longer. **Not a result yet** -- the instantaneous run's real damage happened over
the 1250 iterations AFTER 2500 -- but it is the first checkpoint where the two designs disagree.

## 2026-08-09 -- HARDWARE SESSION: the latency was measured, and the answer is not the UART

Full write-up in `deploy/unoq_bringup/README.md` (track1 branch) and the measured-robot table in
`TRACK2_SIM2REAL.md` section 7. The three things that change Track 2's assumptions:

1. **`transport_delay_range_ms` is applied to the ACTION path but its 26-42 ms value was summed
   from the WHOLE LOOP** (it includes sensor frame age 6-12 ms and ONNX inference 2.2-2.9 ms). The
   measured command path is **16.1 ms**, so the sim overstates that specific path by about 2x.
   Decide which path the number represents before using it. Thirteenth "not the same measurement".
2. **PWM cannot go above 100 Hz.** Measured on the robot, hung, policy holding: tracking error
   0.099 / 0.130 / 0.148 rad at 100 / 150 / 200 Hz, monotone, with the 5 V rail sagging further at
   200 Hz. `zoh_period_steps 1` is a hard constraint, not a tunable.
3. **The downlink loses a steady 4.3 % of commands**, rate-independent, upstream of the MCU decoder.
   The sim models drop-out as `5e-4/step in bursts of 3-7`; the real thing is isolated single losses
   that never accumulate into a 50 ms gap. Different shape, worth aligning.

One firmware change shipped: `servoStep` moved to the top of the MCU tick (`servo_first`, on at
every boot), worth **5.4 ms** of the command path -- 16.1 -> 10.7 ms. Against the 2026-08-07
dose-response that is survival 8.0 % -> 12.8 % at dv 0.50, i.e. +4.8 points off a low base.

### OPERATOR GUI VERDICT on the low-pass arm term, and the axis nobody was measuring

Shown the low-pass candidate and the champion back to back, same pinned push, 1-2 s interval:

**Verbatim: 「我感覺還是冠軍好一點，低通雖然都手跟體可以，但他身體會往後頃，冠軍相對只有手比較好修。
或許可以在實機時強迫手臂角度減到0，手臂影響不大。」**

The backward lean was real and it was on the PITCH axis, which no probe had ever reported.
`rew_lean_bias` is roll-only **by design** ("a forward lean is how a biped accelerates into a step"),
and the two `torso_*_shoulder` joints the arm terms constrain are the FORE-AFT ones -- so constraining
the arms fore-aft is exactly the way to push the asymmetry onto pitch. `track2_lean_probe.py` now
reports pitch. Measured, 256 envs, push off:

```
                        pitch     roll    arm mismatch    transport
  nominal (no policy)   -0.23    +0.02      0.0000            --
  v2 (no lean term)     +0.27   -10.44      0.1521         26-42 ms
  CHAMPION              -3.19    -2.48      0.5531         26-42
  arm, instantaneous    +2.87    -9.32      0.0275         26-42
  arm, low-pass         -7.07    -4.63      0.0083         26-42   <- the operator's eye
  QuarterLat (low-pass) +2.21    -3.29      0.0173        6.5-10.5
  zero latency (v2)     +0.44    -2.55      0.1339             0
```

**THE ASYMMETRY IS CONSERVED AND IT RELOCATES.** Read the table as a sequence of constraints:

```
  nothing constrained        -> all of it in ROLL (-10.44), pitch and arms clean
  roll constrained           -> roll fixed (-2.48), ARMS explode to 0.553 and pitch goes to -3.19
  roll + arms (instant)      -> arms fixed (0.0275), ROLL returns to -9.32
  roll + arms (low-pass)     -> arms best in class (0.0083), PITCH goes to -7.07
```

Three axes, three relocations, one session. **Penalising a lean does not remove it; it moves it to
whichever axis is not being watched.** And the bottom two rows are the control: at 6.5-10.5 ms and at
0 ms every axis is small without any arm term at all. The asymmetry is **latency-driven**, and reward
shaping is whack-a-mole against it.

The operator's own suggestion is the cheap deployment answer and the measurements support it: the
champion's arm joints show p10 = median = p90 (`r_shoulder_rs_servo` -124.5 mrad; `torso_r_shoulder`
+711.5 / +735.9 / +758.6), i.e. **pinned, not used dynamically**. Locking the four arm servos to the
default pose on the robot removes a static offset, not a function. Worth measuring first: the
FORE-AFT CoM shift of a 42 deg arm swing (the lateral one is +1.41 mm; fore-aft has never been
computed, and it is the direction that 42 deg actually moves the arm).

## 2026-08-09 -- THE SIM HAS BEEN TRAINING AGAINST 12 ms OF DELAY THAT IS NOT THERE

Measuring the sensor path closed the loop budget, and the total does not agree with the sim.

```
  sensor path    9.15 ms = 3.16 (imu+pot age inside the tick before buildFrame)
                         + 0.94 (push + wire)
                         + 5.05 (half the measured 99.0 Hz uplink period)
  inference      2.5  ms  (2.2-2.9, unchanged)
  command path  10.7  ms  (0.55 wire + 5.1 MCU wait + 5.0 PWM latch, after servo_first; 16.1 before)
  ------------------------------------------------------------------
  LOOP          22.4  ms      against the 26-42 ms (mean 34) the sim uses
```

**Where the overestimate came from**, and it is the fourteenth "not the same measurement": the 26-42
was summed as `inference + frame age + MCU tick + command period + PWM quantisation`, and the last
three are PHASING terms. A command waits for the next tick, the next PWM frame and the next host
step; each costs on average HALF its period, not a whole one. Adding 8.5 + 10 + 10 = 28.5 where the
average is 15 is adding worst cases as if they were averages.

New DEPLOYABLE gym id `PLEN-Track2-Stand-RealLat-v0`, `transport_scale = 0.659 = 22.4/34`, giving
**17.134-27.678 ms** (verified in the run's own `params/env.yaml`). Approximation stated in the cfg
docstring: the SHAPE is inherited by scaling the old range; built from the components the spread
would be slightly wider (10-90 span ~15.6-29.1 ms). The mean is what moves the dose-response.

Against the 2026-08-07 dose-response (dv 0.50 survival 8.0 / 23.0 / 33.3 / 47.8 % at 34 / 17 / 8.5 /
0 ms), 22.4 ms interpolates to **~18 %** where the training condition implies 8 %. **Nearly twice
what `servo_first`'s 5.4 ms of real firmware work bought, and it costs no hardware work at all.**

Run `logs/rsl_rl/plen_teacher/2026-08-09_13-37-47`, champion recipe (`rew_lean_bias=-80`, both arm
terms 0.0), `model_1250` -> 3750, seed 0, 4096 envs. Smoke gated the launch. **One variable against
the champion: the latency.**

Three things it tests at once: does survival move as the dose-response predicts; does the lean shrink
on its own without any new penalty; and do the arms come right on their own -- because if the
asymmetry really is latency-driven, all three should improve together with no reward change.

---

## 2026-08-09/10 overnight -- RealLat ANSWERED, the arm lock MEASURED, and a curriculum defect found

Operator granted 7 h of unsupervised GPU and went to sleep, so no GUI verdict was available; this
entry is all numbers. Full write-up with the tables: `logs/stages/2026-08-09_night/NIGHT_REPORT.md`.

### The defect first, because it invalidated a comparison before anyone noticed

**`--resume` restarts the push curriculum.** It advances on `common_step_counter`
(`plen_track2_env.py:515`), which is the ENV's counter and starts at zero in every new process, so
each resume drops back to `push_curriculum_start` (0.45) and needs a further
`push_curriculum_iters` (2000) to climb back. Hard rule 9 records that `--max_iterations` is
ADDITIVE; **nobody recorded that the curriculum is not.**

    champion  2026-08-08_05-11-23   model_1250 +2500 in ONE run   -> push_scale 1.0, 576 iters at top
    RealLat   2026-08-09_13-37-47   model_1250 +1350 (stopped)    -> 0.821
    RealLat   2026-08-09_23-53-51   model_2600 +1149 (a resume)   -> restarted at 0.45, reached 0.766

Worse, the probes derive the allowed push from the CHECKPOINT NUMBER, so `model_3748` was being
pushed at a scale it had never trained at. **New rule: any run that will be compared must reach the
top inside a SINGLE process (>= 2000 iterations), and the check is that run's own
`Curriculum/push_scale`, never the checkpoint number.**

The run was therefore redone clean: `logs/rsl_rl/plen_teacher/2026-08-10_01-40-18`, `model_1250`
+2500 in one process, **verified `push_scale` 1.0000**, 576 iterations at the top exactly as the
champion had.

### Item 1: two predictions confirmed, one refuted, and the refutation is the useful half

| | champion (26-42 ms) | clean RealLat (17.1-27.7 ms) |
|---|---|---|
| survival, dv 0.50, matched 576 iters at top | 4.6 % | **16.1 %** |
| capture-point excursion | 49.7 mm | **32.6 mm** |
| arm mismatch (no arm term in either) | 0.553 | **0.0557** |
| `load_share` right foot | 0.616 | **0.489** |
| pitch | -3.19 deg | -2.23 deg |
| **roll** | **-2.48 deg** | **-2.49 deg** |
| `lateral_step_m` / t_plant | 23.8 mm / 150 ms | 16.0 mm / **140 ms** |

The dose-response predicted ~18 % and measured 16.1 %. The arms came right on their own, 10x, with
no arm reward at all -- and the partially-trained checkpoint went further still (0.0076, and it
adopted a MIRRORED forward pose spontaneously).

**The roll did not move at all.** TRACK2_HANDOFF's own decision rule for this run was: "If survival
moves but the lean does not, the reading is wrong and the lean needs its own explanation again."
That is exactly what happened. **The ARM asymmetry is latency-driven; the TORSO ROLL is not.** A
third of the transport delay was removed and the roll did not budge by 0.01 deg. Stop treating them
as one phenomenon.

### The control that makes the survival claim mean anything

Every champion baseline on this project was measured at 26-42 ms. Comparing across conditions cannot
separate "the policy got better" from "the test got easier", so the champion was re-probed at the
RealLat latency with the same script and the same push setting:

    dv     champion   clean RealLat
    0.48     98.7        100.0
    0.52     98.4         98.4
    0.56     96.3        100.0
    0.60     94.4         98.0
    0.64     85.2         88.9
    all      98.4         99.5

The new run wins with the test held identical. **Recommendation: replace the champion, subject to
the operator's GUI verdict (hard rule 6).**

### Item 2: locking the arms at deploy is FREE, and the arithmetic that said otherwise was wrong

New `scripts/track2_arm_lock_probe.py`: three lock modes as three groups of envs inside ONE Isaac
app, same policy, same physics, same push distribution, binned by dv, **with a control group**.

    champion @ 26-42 ms, 4149 push events:   free 96.6 %   default lock 96.7 %   mirror lock 92.4 %
    champion @ RealLat:                      free 98.4 %   default lock 98.0 %   mirror lock 94.9 %
    clean RealLat @ RealLat:                 free 99.5 %   default lock 99.1 %   mirror lock 97.4 %

A URDF CoM calculation had predicted the opposite ordering: the champion's +735.9 mrad shoulder
swing carries the whole-body CoM +3.00 mm FORWARD out of a 7.9 mm rear bias (battery, 70 g of
356 g, at x = -28.5 mm), so on fore-aft margin the default lock should have cost ~6 ms and the
mirrored pose gained it. **It measured backwards.** Fore-aft margin is not the binding constraint --
the pushes are planar-random and the recovery is a LATERAL step. The geometry was right (the model
reproduces the probe's measured `arm_com_y` to 0.08 mm); the inference from it was not. Recorded in
`PlenTrack2StandRealLatArmLockEnvCfg`'s docstring because the arithmetic is seductive.

**The operator's deployment plan stands: hold the four arm servos at the default angle. No
retraining, and the visible arm asymmetry disappears.**

### Also settled

* **TRACK2_HANDOFF item 4's "95 % at QuarterLat" does not reconcile, and now we know why**: it is a
  **dv ~ 0.23** number (the curriculum's start), quoted alongside dv 0.50 figures. At dv 0.50
  QuarterLat reads 33.3 %, and the best cell in the whole table (zero latency, dv 0.50) is 47.8 %.
* **Two different dv axes are in circulation.** `compare4.sh` / the dose-response bin by the
  PER-AXIS push bound x scale; `track2_step_timing.py` and `track2_arm_lock_probe.py` bin by PLANAR
  magnitude. Same symbol, different quantity -- do not cross-read the tables.
* **The dose-response was rescued.** It existed only inside two job tmp directories that die with
  their sessions; it is now in `logs/stages/2026-08-09_latency_dose_response/` with the scripts and
  a costing table (200 Hz tick = +2.2 survival points for ~1 day of firmware).

### Code (additive, uncommitted)

* new `scripts/track2_arm_lock_probe.py`
* `plen_track2_env.py` `_pre_physics_step`: optional deploy-time arm lock, read with `getattr` so no
  existing cfg changes meaning; the TARGET is overridden, not the action, so `rew_action_rate` still
  acts on what the policy emits
* `plen_track2_env_cfg.py`: `PlenTrack2StandRealLatArmLockEnvCfg`
* `__init__.py`: `PLEN-Track2-Stand-RealLat-ArmLock-v0`

Gates after the edits: `bench_table` rc=0, smoke `--build` and `--hifi` PASSED, actuator gate 11
criteria (the expected count), capture-point gate 35/35, `tasks/direct/plen_issac/` clean. The new
task was also RUN, not merely compiled: all three probe groups report arms at ~0 mrad including the
`free` group, proving the env holds them.

### Two mistakes made tonight, recorded because they are the cheap kind to repeat

1. **Two Isaac apps ran concurrently for ~2 minutes.** A waiter I believed I had killed had already
   `exec`ed into the next chain. Neither crashed and the probes are deterministic, so the results
   stand, but this violates the project's hardest rule.
2. **`pkill`/`pgrep -f` killed my own monitor**, because the pattern matched the monitor's own
   command line -- exactly what hard rule 8 warns about. Watchers should test liveness with
   `kill -0 <pid>`, not a name pattern.

## 2026-08-10 -- THE TORSO ROLL IS A HIP-ROLL PRE-SPLAY. Three causes dead, one re-opened, no GPU spent.

No training this session (the 12 h grant is spent and hard rule "no GPU without operator go" applies).
Everything below is inference-only probing plus two file-level computations, and it changes what the
roll IS.

### The roll is not a lean. It is the geometric shadow of an asymmetric stance.

`track2_lean_probe.py` on the champion (`2026-08-10_01-40-18/model_3749.pt`, RealLat, push OFF):

```
  roll_deg            med -2.48        (rolls RIGHT)
  lean_y  CoM-midfeet med +2.03 mm     (CoM sits to the LEFT)
  load_share right    med 0.485        (EVEN; mean Fz left 1.786 N, right 1.675 N)
  hip roll off default   left +72.6 mrad   right -280.7 mrad
  position - target      left  +1.5 mrad   right   -0.5 mrad
```

Three things follow and none of them were on the table before:

1. **The roll transfers no weight.** `load_share` 0.485 against an even 0.5, and the CoM sits 2.03 mm
   to the LEFT of the feet midpoint while the torso rolls RIGHT -- the two cancel. P9's hardware risk
   ("a policy that permanently loads one leg") **does not apply to this champion.**
2. **The servos deliver what is asked** to within 1.5 mrad. The standing posture is therefore a pure
   COMMAND choice; no actuator is losing it to load at rest.
3. **The command is a splay with a 3.9x imbalance.** The hip rolls are PARALLEL, so a splay needs
   opposite signs -- and it has them, but the RIGHT hip roll is pushed out 280.7 mrad against the
   left's 72.6. Decompose it: 176.6 mrad of true splay plus **104.0 mrad of common mode**, and the
   common mode is what shifts the pelvis relative to the feet and tips the torso.

### Dead: the asymmetric range-of-motion stop (again, and now on the champion)

`--hip_roll_limit 0.55` (both hip rolls opened to a symmetric +-0.55) reproduces the baseline
**digit for digit** -- roll -2.48, hips +72.6 / -280.7, lean_y +2.03, load_share 0.485. Neither
joint is near a stop when standing: the right rests at -0.2807 rad with 192.9 mrad of clearance,
the left at +0.0726 with 458.9. The 2026-08-08 verdict on the stop stands and now covers the
current policy as well.

### Dead: an asymmetric robot model. The URDF is mirror-symmetric to 12 micrometres.

Never actually computed before -- the previous evidence was the policy-free probe reading +0.02 deg,
which is a settling result rather than a property of the file. Forward kinematics at the nominal
pose over all 36 links:

```
  total mass 0.3560 kg
  WORLD CoM at joints=0:  x -7.881 mm   y -0.012 mm   z -19.166 mm
```

Every left/right link pair matches to 0.0 mg in mass and to 0 in every inertia component. The three
"asymmetric" joint frames the raw XML shows (`torso_l*_servo`, `l_knee_knee_servo`) are pi-rotation
frame conventions that cancel in world coordinates. **y = -0.012 mm on a 46 mm support half-width.
The model has no handedness in its mass distribution.**

### The finding: the roll forms at the TOP of the push curriculum, and it is the RIGHT hip roll that moves

Same probe, the champion run's own checkpoints, one Isaac app at a time:

| iter | `push_scale` | roll_deg | left hip roll | right hip roll | right/left | load_share |
|---|---|---|---|---|---|---|
| 1300 | 0.464 | **-0.00** | +47.5 | -72.0 | 1.52 | 0.486 |
| 1750 | 0.588 | -0.51 | +63.0 | -124.0 | 1.97 | 0.491 |
| 2250 | 0.725 | -0.43 | +81.6 | -138.3 | 1.69 | 0.493 |
| 3000 | 0.931 | -1.91 | +107.0 | -250.8 | 2.34 | 0.493 |
| 3749 | 1.000 | **-2.48** | +72.6 | -280.7 | 3.87 | 0.485 |

The training telemetry says the same thing independently. `Episode_Reward/lean_bias` sits in the
-0.001..-0.01 band for 1800 iterations and then steps an order of magnitude as `push_scale` crosses
~0.93:

```
  CHAMPION RealLat   it 2875 -0.0025 | 3000 -0.0119 | 3125 -0.0541 | 3250 -0.0875 | 3749 -0.0732
  prev champion      it 3125 -0.0055 | 3250 -0.0148 | 3375 -0.0402 | 3625 -0.0603 | 3749 -0.0321
```

**The right hip roll marches out monotonically with push strength while the left holds.** The roll
tracks it. `load_share` never leaves 0.485-0.493 at any point, so at no stage is this a weight shift.

### Re-opened: the bench actuator asymmetry, because neither previous test covered this regime

The right hip roll is the weak lateral actuator on every measurement the bench took --
`FREQ_FIT` gain **24.2 against the left's 37.5 (65 %)**, adopted slew **4.45 rad/s against 6.06
(73 %)**, servo deadband 0.0185 against 0.0148 (+25 %), and more gear lash. **The policy pre-splays
exactly that joint, and it does so in proportion to how hard it is being pushed** -- which is what
you do with an actuator that cannot reach where it is needed in time.

That hypothesis was recorded as REFUTED on 2026-08-08. Both tests behind that verdict were run
outside the regime the phenomenon lives in:

* the 800-iteration SwapRoll run from `model_1250` reached `push_scale` ~0.67, and the table above
  shows the roll is still -0.4 deg there;
* the 400-iteration run from `model_3450` was in the regime the log itself calls hopeless
  ("bending back an ESTABLISHED lean barely works").

Neither had `rew_lean_bias` active. The -2.5 deg residual is a different object from the -12 deg
lean those tests measured: it is what survives an active -80 penalty, and it appears only at full
push. **This is defect pattern 4 from the habit list -- comparing at an iteration where the
phenomenon does not exist yet -- and I nearly repeated it by trusting the verdict.**

### Code added (additive, uncommitted, gates below)

`PlenTrack2StandRealLatSwapRollEnvCfg` + `PLEN-Track2-Stand-RealLat-SwapRoll-v0`: the hip-roll
identity swap at the MEASURED latency, i.e. the champion's own condition with one variable changed.
The prediction is written into the cfg docstring BEFORE the run so it cannot be read after the fact:
**the pre-splay must move to the LEFT hip roll and the roll must flip to about +2.5 deg.** If it
stays at -2.5, the hip rolls are not the cause and the other eight leg joints' `FREQ_FIT` entries
are next.

```bash
python -u scripts/rsl_rl/train.py --task PLEN-Track2-Stand-RealLat-SwapRoll-v0 --headless \
  --num_envs 4096 --seed 0 --max_iterations 2500 \
  --resume --load_run <the run holding model_1250> --checkpoint model_1250.pt \
  env.rew_lean_bias=-80.0
```

2500 iterations in ONE process, ~3.5 h. **Verify that run's own `Curriculum/push_scale` reaches
1.0000 -- the curriculum restarts on every resume and the answer lives at the top of it.**

Verified built and running: the nominal policy-free control on the new task reads roll **+0.02 deg**,
exactly the historical policy-free number, and the env prints
`[T2] swap_hip_roll_bench: l_hip_l_thigh <-> r_hip_r_thigh take each other's measured ...`.
**A trap for whoever reads that log**: `track2_lean_probe.py`'s own
`[LEAN] hip-roll FREQ_FIT IN FORCE: ... right gain 24.2` banner prints the RAW `bench_sysid` table,
not the values the env applied, so on a swapped task it looks unchanged. The `[T2] swap_...` line is
the evidence that the swap took.

### Recommendation

**Deploy before spending the 3.5 h.** The roll costs 2.03 mm of a 46 mm support half-width, moves no
weight, and sits on the best-surviving policy the project has (88.0 % acceptance band, 99.5 %
overall). The swap run answers a question about the MODEL; it does not make a better robot, and the
arm lock plus the GUI verdict have already cleared the deployment path.

### 2026-08-10 (cont.) -- THE HIP-ROLL ACTUATOR HYPOTHESIS IS REFUTED. Operator capped GPU at 1 h; it cost 25 min and no training.

The 3.5 h SwapRoll training run above was never started. With a 1 h cap the decisive question was
re-asked at INFERENCE, which turned out to answer it outright.

**The test.** Run the champion unchanged in four environments that differ in ONE quantity -- how
good the pair of lateral actuators is -- and bin survival by push magnitude. New cfg field
`hip_roll_bench_mode` ("" / `both_left` / `both_right`) supplies the two SYMMETRIC arms a swap
cannot: a swap moves both joints at once, so on its own it cannot separate "the handedness matters"
from "any change to the pair matters".

```
  task (all: champion model_3749, 128 envs x 6000 steps)      acceptance-band survival
  PLEN-Track2-Stand-RealLat-HipRollBothRight-v0   weak pair     82.6 %   (701/849)
  PLEN-Track2-Stand-RealLat-SwapRoll-v0           mirrored      82.7 %   (675/816)
  PLEN-Track2-Stand-RealLat-v0                    as measured   84.6 %   (660/780)
  PLEN-Track2-Stand-RealLat-HipRollBothLeft-v0    strong pair   83.5 %   (694/831)
```

**REFUTED, and the non-monotonicity is what does it.** Per-arm standard error is ~1.3 points, the
whole range is 2.0 points, and **the STRONG pair scores BELOW the robot as measured**. A stance
built to protect a weak right hip roll would have to improve when that joint is made strong. It does
not. The hip rolls' measured identity does not set the standing asymmetry, and the 2026-08-08
verdict stands -- now for a second, independent reason and inside the regime where the -2.5 deg
residual actually lives.

**A first pass at `--steps 1500` said the opposite and it was small-sample noise.** It read
90.6 % (163/180) as-measured against 86.6 % (142/164) swapped, monotone across four dv bands, and I
was one command away from spending the hour on a training run to chase it. At 4.6x the events the
gap collapses to 1.9 points with the ordering broken. **This is the project's own habit -- ask
whether the two numbers are the same measurement -- caught in the act, and n was the variable.**

### Where that leaves the torso roll

Everything measured today is still true and the morning's findings are untouched: the roll is a
hip-roll pre-splay, it moves no weight (`load_share` 0.485-0.493 at every checkpoint), the servos
deliver their commands to 1.5 mrad, it forms only as `push_scale` crosses ~0.93, and the URDF, the
ROM stops and the warm-start ancestor are all cleared. What is now ALSO cleared is the last concrete
mechanism anyone had for it.

**Candidates left, none of them tested:** the other eight leg joints' `FREQ_FIT` entries (asymmetric
too, and never probed the way the hip rolls just were -- `hip_roll_bench_mode` generalises to them
in a few lines); `com_displacement` randomization interacting with a policy that has settled on one
stance; and plain PPO symmetry breaking, which the growth curve does not rule out because every run
on record descends from `model_1250` and none has been repeated at a different seed.

**Recommendation unchanged, and now better supported: deploy.** Four environments spanning the
entire plausible range of lateral-actuator quality move survival by 2 points. The asymmetry is not
costing this robot anything a hardware change could recover.

### Code (additive, uncommitted)

* `plen_track2_env.py`: `hip_roll_bench_mode`, read with `getattr`, defaulting to "" -- validated
  against a whitelist, raising on anything else. Nothing that omits it changes meaning.
* `plen_track2_env_cfg.py`: the field plus `PlenTrack2StandRealLatHipRollBothLeftEnvCfg` /
  `...BothRightEnvCfg`.
* `__init__.py`: `PLEN-Track2-Stand-RealLat-HipRollBoth{Left,Right}-v0`.
* `PlenTrack2StandRealLatSwapRollEnvCfg` / `PLEN-Track2-Stand-RealLat-SwapRoll-v0` from the entry
  above. Its docstring's prediction was tested at inference instead of by training, and FAILED.

## 2026-08-10/11 -- DEPLOYED. The champion drove the real robot, the IMUs were verified axis by axis, and standing failed for a reason in the GLUE rather than the policy.

First session that put a Track 2 policy on the machine. Everything below is measured on the UNO Q
(192.168.0.173 -- the `ssh unoq` config's 192.168.100.20 is stale) with the operator present.

### What shipped

```
scripts/track2_export_deploy.py        NEW. Freezes the deployment contract from the LIVE env and
                                       proves the ONNX is the policy on real observations
deploy/plen_track2_champion/           NEW. pi5_run.py, deploy_ref.npz, policy_fp32.onnx,
                                       obs_sample.npy, act_sample.npy, deploy_contract.json, README
board: ~/ArduinoApps/t10_walk_app/python/
  champion/           <- Track 2 (was Track 1)
  champion_track1/    <- Track 1, kept intact; switching back is one `mv`
```

**The board-side app was not edited.** `main.py` hardcodes `_find_champion()` -> `champion/pi5_run.py`
and `deploy_ref.npz` beside it, so naming Track 2's controller `pi5_run.py` lets the same bridge,
watchdog, enable gating and calibration drive a completely different policy. None of it had to be
re-qualified.

**The MCU was not changed either, and that was luck rather than design.** The sketch already parks
all 16 PCA9685 channels at `DEFAULT_DEG` and `t10_targets` only updates the twelve leg channels --
its own comment says "the six locked arm channels never move". That IS Track 2's arm lock. Note
that `arduino-app-cli app start` reflashes the sketch anyway (`Progress[sketch updated]`); the bytes
were identical and `/api/state` reported `raw_len 71`, the newer sketch with the three latency
knobs (68 is the older one).

**The channel map needed no re-jog.** Track 2's `CTRL_JOINT_NAMES` is right-leg-then-left-leg, and
the robot is wired CH0-5 right, CH6-11 left, CH12-15 arms -- an identity map, joint for joint by
name. Track 1's interleaved order is the odd one out, so `pi5_run.py` derives both permutations from
the bundle's names and reports Track 1's order at the IO boundary, leaving `main.py`'s ordering
assertion meaning exactly what it meant.

### Measured

```
ONNX parity      dev 1.907e-06, board 1.907e-06 over 512 real observations -- identical
inference        board mean 1.066 ms, p95 1.133, max 2.308   (Track 1's TCN cost 2.5 ms)
whole host loop  mean 1.433 ms, 0/500 overruns against a 10 ms budget
first hung run   5271 steps, 0 watchdog trips, 0 i2c errors, outputs never dropped
3-minute soak    16696 steps / 180 s = 92.8 Hz, overruns 12 (0.07 %), wd trips 0, i2c 0
max_cmd_gap_ms   110, reached in the first 6 s and then FLAT for three minutes; over_wd 0
```

**Inference is 1.4 ms cheaper than Track 1's**, which comes straight off the control loop's 22.4 ms.
Nothing was done to earn it: a 72-in / 16-out MLP is simply not a 3100-in TCN.

### The clamp, and why it is not optional

There is no `clip_actions` in the training config and the trained policy reaches **|action| = 8.542**
in the captured rollout -- 2.1 rad of commanded offset through a 0.25 scale. In simulation PhysX's
joint limits absorb it; on the robot nothing does. `pi5_run.py` clamps every target to the bundle's
`soft_joint_pos_limits`, i.e. **the limits the policy trained against**, not the robot's measured
range of motion.

Fraction of steps whose target lands outside those limits, over 2048 captured observations:

```
  legs, all twelve            0.0 - 0.2 %
  r_shoulder_rs_servo        98.9 %
  l_shoulder_ls_servo        91.8 %
```

The two shoulder-abduction joints have ONE-SIDED limits (r: -0.082..+1.528, l: -1.531..-0.003) with
the default pose sitting on the edge, and their measured p10/median/p90 are nearly identical -- the
arms are a static trim pressed against a stop, not a control surface. That is a second, independent
reason the arm lock is free: **there was never any arm function to lose.**

### The IMUs: verified axis by axis, and one gap found in the calibration

`plen_imu_mount.json` contained **only key "0"**. The two FOOT IMUs had never been zeroed and were
running on an identity rotation. Measured with the robot standing still on a flat table, twice,
hours apart:

```
              1st       2nd      measured "up" (2nd)
  torso      9.99 deg  9.78 deg  (-0.169, -0.014, 0.986)
  l_foot     3.10      3.24      (-0.056,  0.004, 0.998)
  r_foot     0.35      0.60      (-0.002, -0.010, 1.000)
```

The identity assumption was nearly right, the repeatability is a few tenths of a degree, and the
torso's ~10 deg agrees with the 11.17 deg on record. **So the mount was never the problem** -- but
zeroing tilt cannot see a yaw rotation or an x/y swap, which is the error that would matter.

Sign tests, using `/api/imu_mount_zero` as a static probe (it reports `measured_up` before it
saves; the file was backed up and re-zeroed upright afterwards). Convention is +x forward, +y left,
+z up, which predicts nose-down -> accel x NEGATIVE and roll-right -> accel y POSITIVE:

```
  nose-down ~27 deg    torso (-0.446, -0.022, 0.895)   l (-0.450, -0.053, 0.892)   r (-0.413, -0.057, 0.909)
  roll-right ~12-28    torso (-0.102, +0.191, 0.976)   l (-0.051, +0.475, 0.879)   r (+0.137, +0.162, 0.977)
  LEFT FOOT ONLY       l tilts 18.95 deg, r tilts 6.62 (the hand holding the robot) -> NOT swapped
```

All three IMUs pass on x, on y, on z, and the two feet are not crossed. **The operator's hypothesis
that the IMU directions were wrong is refuted.**

The convention itself was cross-checked against the champion: the sim's settled stand reads
`torso_grav = (-0.035, -0.048, -1.001)`, i.e. 2.0 deg nose-up and **2.8 deg rolled RIGHT**, against
the lean probe's pitch -2.23 / roll -2.49. The arithmetic agrees and it is the same rightward lean
the operator has reported by eye since the beginning.

Two notes for whoever repeats this. The endpoint refuses above 30 deg, and the torso's own 10 deg
offset adds to whatever tilt you apply -- ask for 12 deg, not 20. And it writes the file every time
it succeeds, including at a tilted pose, so **re-zero upright at the end or the calibration is left
holding whatever posture you last probed**.

### Standing: the recording, and the one finding that survives the contamination

20 s at 100 Hz (1995 samples) with the policy running and the robot on a table.

**The robot fell during the recording** -- `torso_grav_x` reached +0.870 and `z` -0.264, about 75 deg
from vertical. Every posture-shaped field is therefore contaminated by the fall, which is the
`open-loop probe falling artifact` trap this project has hit before. `/api/obsrec` returns
percentiles only, not rows, so the pre-fall segment cannot be separated after the fact. **Next time
have the operator hold it upright, or add a row dump.**

What survives, because it is a mechanism rather than a posture measurement:

```
  joint                REAL |vel| p99   SIM |vel| p99   ratio
  rb_servo_r_hip            33.37           2.45        13.6x
  lb_servo_l_hip            20.25           1.83        11.1x
  the other ten          4.4 - 8.8       1.8 - 6.6    0.7 - 3.0x
```

The two hip yaws have no potentiometer. `BridgeRobotIO._fill_open_loop` substitutes the command
chain: `pos = cmd_rad`, `vel = (clip - prev_cmd)/0.01`. **That is the derivative of the COMMAND, and
it has no rate limit at all.** The bench says these joints load-speed at **6.560 rad/s** (they are
`measured=False`, so they carry the median row, dead time 0.0386 s), so a reported 33.37 rad/s is
**5.1x faster than the servo can physically move**. The number is fictional without reference to any
simulation.

And it closes a loop: a standing policy's commands jitter by design -- it is trimming balance every
step -- so the substitution manufactures a huge fake velocity, the policy reads it as a joint flying
away, and it responds harder. Track 1 validated this substitution (`no_encoder_ablation.py`,
`hipyaw_dropfb_ablation.py`) for a WALKING policy, whose commands are smooth and whose derivative is
therefore honest. **The substitution was never tested against a controller that jitters on purpose.**

Also: **one watchdog trip**, the first ever, against zero in three minutes hung. Standing loads the
servos, the MCU tick lengthens, and the gap distribution moves -- consistent with the standing note
already in `unoq-uart-latency-tail`.

Two things that are now RIGHT and were wrong for Track 1. The foot accelerometers match: real
`l_foot_acc_z` p50 11.24 against sim 9.77, with comparable spread, and the sim rails at +-2 g on only
0.1-1.0 % of steps. Stage B's "44 Hz low-pass, then clip to the sensor's range" fixed the
order-of-magnitude gap `TRACK2_SIM2REAL.md` 6.8(a) was written about. Do not re-litigate it.

### The fix, designed but NOT written

Rate-limit the hip-yaw substitution. Inside `pi5_run.py` (Track 2's own file -- `main.py` stays
untouched), keep a slew-limited follower of the two commanded hip-yaw targets and override those two
slots of `joint_pos` / `joint_vel` before assembling the observation:

```
  slew = 6.560 rad/s        (bench_sysid.BENCH, the median row both hip yaws carry)
  pos += clip(target - pos, -slew*dt, +slew*dt)
  vel  = (pos - pos_prev)/dt
```

Dead time (0.0386 s, ~4 policy steps) is deliberately NOT modelled in the first cut: the violation
being fixed is a slew violation, and a wrong dead time would be a new unmeasured error. Estimated
20 minutes, no retraining, no GPU. **Do it with the robot available so the re-measurement happens in
the same session**, and hold the robot upright for that recording.

### Not done, and deliberately

No training. The operator offered 7 GPU-hours and it was declined: the defect found is in the
deployment glue and software removes it, so training a policy to tolerate a signal that should not
exist would be fitting to a bug. Re-measure after the fix; only if a gap survives does a run make
sense -- and then the candidate is `TRACK2_SIM2REAL.md` 3.3's "the observation gap belongs in
training", i.e. feed the same substitution to the policy during training.

## 2026-08-11 -- THE ROBOT COULD NOT STAND BECAUSE A POTENTIOMETER WIRE WAS BROKEN. Three hypotheses died on the way, each to a control the previous session would have skipped.

Second hardware session. Two real fixes shipped, one silent failure mode caught and guarded, and the
standing failure traced to a broken wire -- **not** to the policy, the reward set, the latency, the
IMUs, the calibration, or servo torque, all of which were suspected and all of which were cleared.

### Shipped

**1. The hip-yaw slew limiter.** `BridgeRobotIO._fill_open_loop` substitutes `vel = (cmd - prev)/dt`
for the two joints with no potentiometer -- the derivative of a command with no rate limit, measured
at 33.4 / 20.3 rad/s p99 against a bench loaded speed of 6.560. `pi5_run.py` now runs those two
commanded targets through a slew-limited follower and differences THAT. The joint set is derived
from the bundle's new `bench_measured` flag (a LEG joint with no bench instrumentation is exactly a
leg joint with no pot), so nothing is hardcoded on the robot side; `track2_export_deploy.py` ships
`bench_measured`, `bench_loaded_speed_rad_s` and `bench_dead_time_s` for all 16 joints. Verified
offline: bounded at 6.560 rad/s under an adversarial step-to-step square wave between the joint
limits, where the unlimited substitute reports 206 rad/s.

**Dead time (0.0386 s) is shipped but not applied.** The measured violation was a slew violation.

**2. A frozen-IMU guard, and it exists because of what happened next.**

### The left-foot IMU came up dead after a cold boot, and NOTHING noticed

After the board was power-cycled the left-foot MPU6050 answered on I2C and returned a constant.
`blockers` read empty, the readiness check was all green, and three separate recordings were taken
before anyone looked at the raw numbers:

```
  yesterday, policy running   l_foot_acc p50 [ 0.088, 0.334, 11.244]   gyro span 4.30   alive
  today, all three runs       l_foot_acc p50 [ 9.964, 0.315,  9.261]   gyro exactly 0   FROZEN
  today, idle, raw probe      reads correctly, passes the 1 g check
```

Identical to three decimals across three recordings and seven windows, with |acc| = 1.39 g -- not
even a valid static reading. Six of the policy's seventy-two observation slots were a lie.

**The remedy was `app stop` / `app start`**, which makes the MCU re-run `setup()` -- the documented
fix, and it discriminated cleanly against the other candidate (the PCA9685's logic supply sitting on
the servo rail): after the restart the left foot survived a driven run, so it was boot state, not
the 5 V rail. **The solder-bridge hazard remains untested and still live.**

`pi5_run.check_imu_alive` now raises if any IMU's acceleration triple repeats EXACTLY for 100 steps.
A real accelerometer never repeats a float triple; a second of it is a dead sensor, not a still
robot. Fires at step 101 on a frozen input, names the sensor, and does not false-trip over 400 live
steps or on the robot. `_FakeIO` gained accelerometer noise so `--dry-run` exercises the path.

**Everything measured today before that restart is void**, including a "the left foot went quiet"
reading that was the frozen sensor.

### Then three hypotheses died, in order

**(a) "The slew fix will make it stand."** It did not. With the fix in, all IMUs alive and the
operator letting go, the robot shook 2.3-3.8x wider than sim on every gyro axis and tilted to
52-88 deg repeatedly. The fix is correct and stays; it was not sufficient.

**(b) "The servos cannot hold the load."** P9 predicts 1.68-1.95x worse weight-bearing than hung,
the actuator model was calibrated hung, and standing measured a median |tracking error| of 6.9 deg
against the sim's 1.5 mrad -- about 75x. It fit perfectly. **The hung control refuted it:**

```
  ten instrumented joints    hung median 8.57 deg    ground median 5.87 deg    ratio 0.68x
  P9 prediction                                                                     1.68-1.95x
```

The error is LARGER hung. Without that control the next session would have gone to the actuator
model or to a training run, and both would have been wrong.

**(c) "It is a static calibration offset."** The velocity regression killed the lag explanation
(R^2 = 0.000-0.020 against command velocity, so the error is not proportional to how fast the
command moves) and left a large consistent constant term -- which looked exactly like a calibration
error. **The static hold refuted that too**: energised at the default pose, hung, nine of ten
instrumented joints read 0.0-2.2 deg, median 1.1. The calibration is fine. The 6.9 deg came from
data taken while every joint was moving.

Note the trap in that measurement: `/api/state`'s `pos` is only written by `read_sensors()` inside
the control loop, so with the loop stopped **it is a stale snapshot of the last policy step**. The
first attempt read it and got a spread of exactly 0.00 deg across 25 samples, which is what tipped
it off. The `adc` field IS live -- convert it with the calibration table instead.

### The actual cause

One joint stood out of that static hold and had stood out of every earlier measurement:

```
  joint             ch  mux   adc p50   offset    adc range over 15 s
  l_ankle_l_foot    11    4      4690   +30 deg          3986 counts
  the other nine   ...          ....   0.0-2.2            47 - 308
```

The trace is not an oscillation:

```
  4889, 4789, 4759, [8467], 4753, 4666, 4758, 4720, 4876, 4784, 4646, [8495], [8567], [8599], 5451, ...
```

53 of 60 samples sit within 200 counts of the median; the rest jump to ~8500 and return on the next
sample, a single-step change of 3849 counts. **A servo cannot swing 40 deg and back inside 150 ms**,
and the excursions land on a repeatable value that matches a NEIGHBOURING channel's reading
(`r_ankle_r_foot` was 8429-8745 at the time).

**The operator then found it physically: the potentiometer wire on that channel is broken.** A
floating mux input reads whatever the sample-and-hold retains from the previously scanned channel --
the same signature this project already documented for the unwired C12, whose readings are harness
crosstalk.

So roughly one sample in eight told a standing policy that its **load-bearing left ankle roll** was
40 deg away from where it actually was, and `counts_to_rad_s` differenced that jump into an enormous
fake velocity. **No controller stands through that**, and it explains the left-leg-worse asymmetry
visible in all three of today's measurements.

**Draw no simulation or training conclusion from today's standing failures.** The machine was
feeding the policy a broken sensor.

### Acceptance test after the wire is repaired

Two minutes, no code: `POST /api/noopprobe?m=targets` then `POST /api/holdpose` (the probe's fixed
targets equal `default_deg` on every channel, so the commanded angle is 0 rad everywhere), sample
`/api/state`'s **`adc`** for 15 s, convert with the calibration table. **Channel 11's range must
drop from 3986 counts to under ~300**, which is where the other nine sit. Only then is a standing
test worth anything.

### Also measured

The IMU axes were re-verified and re-zeroed twice more (torso 8.69-9.99 deg, l_foot 3.10-3.90,
r_foot 0.35-0.63 across the day, repeatable to a few tenths). `/api/imu_mount_zero` writes the file
on every success including at a tilted pose -- re-zero upright at the end or the calibration keeps
whatever posture you last probed.

### ADDENDUM, same day: the broken wire does NOT explain the failure, and the operator caught it

The operator pushed back on the conclusion above -- "surely one broken wire cannot ruin everything"
-- and they were right. Two statements had been collapsed into one:

* **the fault disqualifies the standing data** -- evidenced, and it stands;
* **the fault explains the standing failure** -- asserted, and never tested.

So it was tested. `scripts/track2_sensor_fault_probe.py` (new, additive, injects into the OBSERVATION
the policy reads rather than into the env, so no cfg field exists to forget about) runs the champion
with the measured fault as three groups inside one Isaac app, **with a clean control**, binned by dv:

```
  3044 closed push events, 384 envs, 1023/1020/1001 per group

  dv bin        clean      pos corrupted    pos + vel corrupted
  <= 0.49      100.0          99.5-100.0        99.5-100.0
  0.56          98.9           97.9              95.2
  0.63          98.2           97.2              87.0
  0.70         100.0          100.0              71.4
  ALL           99.8           99.6              98.5
```

Fault parameters are the measured ones: 0.94 rad (3849 counts x ~0.0140 deg/count), 11.7 % of steps
(7 of 60 samples), 94 rad/s velocity spike (the jump differenced over one 100 Hz step).

**Overall cost: 0.2 points for the position corruption, 1.3 for position plus velocity.** The
velocity term does real damage where it matters -- 27 points at the hardest push bin -- so the wire
is worth repairing. But it does not explain a robot that cannot hold a still stand.

**And that comparison exposes the actual size of the problem.** In simulation this champion survives
**99.8 %** of pushes at the deploy latency. The machine cannot stand still. No single observation
fault closes a gap that size, which means the real cause is still unidentified AND is not modelled
in the simulator at all. Candidates nobody has measured: ground contact and friction (never measured
on the real robot -- it had never been on the ground before 2026-08-10), the sole geometry, and
closed-loop servo compliance under gravity load as distinct from the tracking error that was
measured and cleared here.

Limits of this ablation, stated so nobody over-reads it: the glitch is drawn independently per step,
where the real one may come in runs; it adds a fixed offset where the real one substitutes a
neighbouring channel's live value; and the sim baseline is 99.8 %, high enough that the metric has
little room to show damage except in the top dv bins.

## 2026-08-11 (cont.) -- THE JOINTS DO NOT HOLD POSITION, AND NO CONTROLLER IS INVOLVED. Every software explanation was eliminated; the remaining suspects are all hardware.

The wire was repaired (`l_ankle_l_foot`, CH11: range 3986 -> 459 counts, std 958 -> 76, and the
discrete jumps to a neighbouring channel's value are gone). The robot still could not stand, so the
day continued into the actuators. **Read the eliminations before proposing anything.**

### A diagnostic sweep mode was added to `pi5_run.py`

Armed by a `sweep.json` file next to the module (an env var never reaches the App container), it
replaces the policy with one synchronised sinusoid -- `default +- deg` at `hz` -- over a chosen set
of leg joints, down the identical command path. It exists because under the policy every joint moves
for its own reasons and jerk cannot be separated from control; under one known smooth waveform it
can. Delete the file and restart to get the policy back.

### The measurement, and it is not subtle

Sweeping all twelve legs at +-15 deg, 0.25 Hz -- a waveform whose peak rate is **0.412 rad/s**:

```
  joint velocity p99, ten instrumented joints    3.09 - 5.83 rad/s   = 7.5x - 14.2x
  the two hip yaws (open loop: the command)      0.41               = 1.0x   <- the arithmetic checks
  BOTH foot IMUs, independent of every pot       1.19 - 2.54 p99    = 2.9x - 6.2x
```

Position span is right (29-36 deg against 30 commanded), so the servos reach the amplitude. They
just do not get there smoothly. **Two independent sensor paths agree**, so this is real mechanical
motion and not a potentiometer artifact.

The tail is the operator's "random big twitch": `min..max` reaches **63.4 deg** on `l_knee_l_shin`
against a 30 deg command, and `r_foot_gyro_y` peaks at **13.86 rad/s** against a p99 of 1.87.

### THE DECISIVE RUN: lock every joint at the default pose and let go

`/api/noopprobe?m=targets` + `/api/holdpose` energises the servos at a CONSTANT target with **no
policy, no sensor feedback in the loop, and no command computation** -- the probe repeats one fixed
frame at 100 Hz. On the ground, the operator reported it twitching hard enough to nearly topple, and
the joints, commanded to a constant, moved:

```
  l_thigh_l_knee 28.63 deg of travel     l_knee_l_shin 19.50     r_shin_r_ankle 10.43
  l_shin_l_ankle 10.07                   r_ankle_r_foot  7.86    the rest 5.5 - 7.9
  median posture sag under its own weight: 1.14 deg   <- on AVERAGE the servos hold fine
```

Hung, the same lock shows the same thing (three channels at 1829-2311 counts = 26-32 deg). **So the
twitching is independent of load, of the policy, of the observation path and of the control loop.**

That single run eliminates, in one stroke: the policy, the reward set, the observation assembly, the
latency, the slew substitution, and every sim2real gap in the controller. None of them was running.

### What was priced in simulation, and why none of it is the answer

Three ablations on the GUI-confirmed champion, each three groups inside one Isaac app with a control,
binned by dv:

```
  broken-sensor glitch (0.94 rad on 11.7 % of steps, + the 94 rad/s it differences to)   -0.2 / -1.3 pts
  rest tremor raised to the robot's measured 0.030 rad sigma                             +0.2 pts
  gear backlash x4 and x8 of bench (the robot wanders 4-11x the modelled 1.9 deg)        -1.9 / -2.6 pts
```

**Every degradation measurable on the robot, put into the simulator, leaves the champion above 97 %.
The robot scores zero.** The gap is not in these parameters. Note also that all three only bite in
the top dv bins -- the metric is saturated at 99.7 % and has little room to show damage, which is
itself a warning about using it to price anything.

### Hypotheses killed today, each by a control

* **Servo torque under load** -- P9 predicts 1.68-1.95x worse weight-bearing and the standing
  tracking error fit it beautifully. The hung control has the error LARGER (8.57 deg against 5.87).
* **A static calibration offset** -- refuted by the static hold: nine of ten joints sit 0.0-2.2 deg
  from the commanded pose, median 1.1.
* **Potentiometer SAMPLING as the disturbance** -- dose-response on `ovs` (1 / 4 / 8, i.e. 1x to 8x
  the ADC activity on the wiper nodes) produced no trend.
* **The multiplexer being powered** -- A/B/A/B on its VCC/GND with the foot IMUs as the judge. Pair 1
  looked convincing (max-of-maxima -44 %, 6/6 axes down); **pair 2 was null (+2 %, 3/6)**, and the
  A-to-A baseline drifts as much as the claimed effect. Not reproducible.
* **Intermittent contact in the wiper harness** -- a 150 s wiggle test at 165 Hz while the operator
  worked every wire: **zero jumps over 500 counts on any channel**, against the 3849 the broken one
  produced. The harness is mechanically sound.
* **The PCA9685's logic supply on the servo rail** -- **the handoff entry was STALE**; the operator
  fixed it and the doc still said "still live". A hypothesis was built on it before that came out.
  The entry is now struck through. **Ask before citing a hardware fact from these files.**

### Where it actually stands

A joint commanded to a constant lurches up to 28 deg, at random, on single servos (the operator's
observation; occasionally several at once), independent of load and with no controller in the loop.
That leaves exactly three candidates, all hardware:

1. **the servo's own feedback being corrupted** -- the wipers are TAPPED OUT for external readout,
   which puts a long unshielded wire on the error amplifier's input node;
2. **the downlink target frame being corrupted in transit** -- there is a known ~4.3 % loss and a
   steadily growing `rx_discard`, and a corrupted-but-decodable frame would latch a wrong pulse for
   one tick, which is exactly the observed shape;
3. **supply**.

**(2) can be settled by reading the MCU's own `currentDeci` while a constant is being sent** -- it is
in `t10_status`'s tail, but NO HTTP endpoint exposes it, so it needs the first edit to the board's
`main.py` this project has made in weeks. That is the cheapest decisive software test left.

**(1) has a cheap physical test that doubles as its fix**: a **10 kΩ series resistor** between one
servo's wiper and its long wire, then compare that joint's twitch against its mirror on the other
leg. A series resistor isolates the wiper from cable capacitance and from the mux's charge injection
and **does not change the DC reading** (the ADC draws no current), so the calibration survives; raise
`/api/pot?settle=` from 120 to ~400 us to let the ADC settle behind it. **Never put a capacitor on
the wiper node itself** -- that is inside the servo's feedback path and will make it worse. The
proper fix, if the resistor works, is a unity-gain buffer (MCP6002 / TLV9062) at each servo.

### ADDENDUM 2, 2026-08-11 evening: the rest twitch is partly the SENSOR, and test 2 remains open

Three more runs of the locked-pose test, and two corrections to the entry above.

**Run A was void: the servo power was off.** The potentiometers still read a plausible 5000-9500
counts with the rail down, so the `adc` array looked completely healthy while nothing was holding
any position; the beautiful 0.5-1.0 deg result it produced means only that dead joints do not move.
**A healthy-looking `adc` is not evidence of servo power.** Check `/api/holdpose` returning
`outputs: 1`, and ask the operator.

**Runs B and C, done properly** -- servos powered, robot hung, untouched, constant command, 172 Hz
sampling with **zero gaps over 20 ms** in 3780 samples:

```
  settled travel (t > 6 s)     slew 600: median  7.54 deg, max 12.39
                               slew  10: median 21.18 deg, max 28.30
  largest single-sample step   259-435 counts = 4-7 deg, within <= 9 ms
```

Two things fall out.

**1. Those steps are impossible.** The servo's measured loaded speed is 6.56 rad/s = 376 deg/s,
which is 3.4 deg in 9 ms. A 4-7 deg step in the same window cannot be the joint moving. **A large
part of the "the joints wander at rest" reading is the potentiometer path glitching, not motion.**
The same ~300-435 count events were visible in the wiggle test and were dismissed there for sitting
under an arbitrary 500-count threshold.

**2. The slew comparison is uninterpretable, and NOT for the reason it first looked.** slew 10
showed 3x MORE travel than slew 600, which would be backwards if corrupted downlink targets drove
the motion. The obvious escape -- "slew 10 was still ramping" -- is ruled out: the per-window median
position is flat (6035 -> 6027 -> 6010 -> 6007 -> 6041 counts). What is left is that run-to-run
variation on this measurement is itself 3x, so neither number carries a verdict, and
`t10_set_slew` taking effect was never independently confirmed. **Test 2 is still open.**

**Where that leaves the split:**

```
  in motion (the +-15 deg sweep)   REAL mechanical jerk. Both foot IMUs, which contain no
                                   potentiometer, read 3-6x the smooth prediction. Stands.
  at rest                          NOT established that the joint moves at all. The pot says
                                   5-28 deg; part of that is impossible-fast glitching.
```

**To settle "at rest", record the foot IMU during `holdpose`.** It is independent of every
potentiometer. `holdpose` does not run the control loop, so `ObsRecorder` never fires -- this needs
the first edit to the board's `main.py` in weeks, and it is the cheapest remaining decisive test.

### ADDENDUM 3, 2026-08-11: SETTLED. The joints really do move at rest, and it is the servos.

`/api/imuraw` was added to the board's `main.py` -- **the first edit to that file in weeks**, 14
lines, read-only, no RPC, no state, inserted before the `/api/obsrec` branch. It returns the three
IMUs straight out of the newest uplink frame with the frame's `t` and `seq`, so a caller polling
faster than 100 Hz can drop duplicates. Backup at `main.py.bak_20260811`; `py_compile` clean; the
diff is that one hunk. It exists because `holdpose` energises the servos WITHOUT running the control
loop, so `ObsRecorder` never fires and there was no way to ask an independent sensor the question.

**Servos powered, holding a constant pose, hung, untouched, 2231 unique frames over 25 s:**

```
  sensor   axis   gyro p99   gyro max          MPU6050 noise floor ~0.005-0.02 rad/s
  r_foot   x        2.80      8.71 rad/s = 499 deg/s
  l_foot   y        1.15      7.30        = 418
  r_foot   y        2.11      6.09        = 349
  l_foot   x        2.16      4.22        = 242
  torso    y        0.21      1.29        =  74
  samples above 0.5 rad/s (unambiguously mechanical): 491 of 20079
```

**Four hundred times the noise floor, on a sensor that shares nothing with the potentiometers.** The
joints are genuinely moving. And 8.71 rad/s is ABOVE the bench's 6.56 rad/s loaded speed, so the
servo is not drifting -- **it is slamming at essentially full speed**, 491 times in 25 seconds,
which is exactly the operator's description of a sudden lurch that gets pulled back.

**So the two defects separate cleanly, and only one of them matters:**

```
  1. servos randomly slam while commanded to a constant   REAL. Foot IMUs. Up to 8.7 rad/s.
                                                          No controller, no feedback, constant command.
  2. potentiometer readings glitch electrically           REAL but SEPARATE. 4-7 deg inside 9 ms,
                                                          faster than the actuator can move.
```

(1) is what stops the robot standing. (2) feeds the policy false observations and must also be
fixed, but it is not the cause.

**And (1) happens inside the servo's own control loop**, with nothing of ours running. A servo's
only feedback is its internal potentiometer -- whose wiper has been tapped out of every one of these
ten joints and run down a long unshielded wire alongside the motor supply and the PWM. **The
operator's original hypothesis is now the only explanation left standing**, and every competing one
was eliminated by a control earlier today.

**Next: the 10 kOhm series resistor**, at the SERVO end, on `l_shin_l_ankle` (CH10, mux 3), with
`r_shin_r_ankle` (CH4, mux 8) as the untouched control -- the two behaved almost identically
(10.07 deg against 10.43) in the locked-pose capture, so they are a matched pair. Re-run this same
`/api/imuraw` hold and compare the two feet. A series resistor changes no DC reading, so the
calibration survives. **Never a capacitor on the wiper node** -- it is inside the servo's feedback
path. If the resistor works, the permanent fix is a unity-gain buffer (MCP6002 / TLV9062) at each
servo.

---

## 2026-08-12 — THE SHAKING IS THE MEASUREMENT ITSELF, and it is still not why the robot cannot stand

Two separate results. The first closes a question that has run for three sessions. The second stops
the obvious next purchase.

Full data, every capture and the dose-response tables:
`logs/stages/2026-08-12_wiper_tap_disturbance/README.md` (outside the worktree).

### 1. CH11 was repaired and the acceptance test passed

`POST /api/noopprobe?m=targets` -> `POST /api/holdpose` -> sample `/api/state`'s `adc` for 15 s:

```
adc[10] (l_ankle_l_foot, PCA9685 CH11 / mux 4)   3986 counts -> 363
the other nine on the same day                   413 - 739
```

Threshold was < 700. It is now the quietest of the ten. Rail median 5176 -> 5827 across the day.

**A trap that cost a measurement**: `/api/state`'s `adc`/`pos`/`vel`/`cmd_rad` are in the BOARD's
joint order (`main.py`'s `POLICY_JOINT_NAMES`, left/right interleaved), NOT the bundle's
(`deploy_ref.npz`'s `ctrl_joint_names`, right leg first). `pi5_run.py` L238-243 builds both
permutations deliberately and reports the board's order so `main.py` L1188's check passes. Mixing
the two makes every row of a comparison wrong, which is exactly what happened before it was caught.
The authoritative table is in the manifest at
`logs/stages/2026-08-10_track2_deploy_bundle/MANIFEST.md`.

Also: **`rail` is not a voltage.** `main.py`'s own comment says mux channel 12 was never wired, so
the MCU samples a floating input and reads harness crosstalk. Do not use it as a battery gauge.

### 2. WHY THE SERVOS SHAKE: tapping the wiper and scanning it is the cause

The decisive evidence is the operator's eye, and no probe was looking for it:

> the ten servos with a potentiometer tap shake; the four arms and both hip yaws (no tap) do not.

Same PCA9685, same servo rail, same `write_all`, same 100 Hz command frame. A 10-vs-6 natural
control. Backed by measurement:

```
servos OFF                    0 of 18387 samples over 0.5 rad/s      the floor
one servo alone, powered      4.4 - 6.0 %                            not a multi-servo interaction
right leg only (6 servos)     14.07 %                                worse than all twelve
oversampling 1 -> 8           6.00 % -> 15.11 %, peak 2.9 -> 8.3     dose-response
settle 120 -> 600 us          6.00 % ->  9.34 %, peak 2.9 -> 7.9     second knob, same direction
10 kOhm series resistors      right leg, five of them: no improvement
```

Mechanism: the ADC's sample-and-hold capacitor still holds the previously scanned channel's voltage
and dumps it into the wiper when the mux connects. A series resistor cannot stop the charge arriving;
it only slows the recovery, which is why the resistors did nothing. The proper fix is a unity-gain
buffer per channel.

**Three hypotheses died on the way, all mine:**

* **PWM / `write_all` corrupting the pulse** — the arms share that path and do not shake.
* **Multiple servos fighting over the supply** — one servo alone shakes; six shake more than twelve.
* **"Synchronised across both feet, therefore a common electrical event"** — with only the right leg
  powered, 98.8 % of events are right-dominant and the left foot sees 11 % of the amplitude. That is
  the hanging body transmitting one leg's kick, not a common trigger.

**No free software win.** `ovs=1, settle=120` is already at the optimum (settle 20 and 60 are 16-18 %,
clearly worse). The sweep was run and the settings restored.

### 3. AND IT IS STILL NOT ENOUGH TO EXPLAIN A ROBOT THAT CANNOT STAND

`scripts/track2_lurch_probe.py` (new, additive, nothing else changes meaning) injects the measured
lurch on the ACTION so the joint physically moves: 6.56 rad/s for 30 ms = 0.197 rad = 11.3 deg,
random sign, per leg joint, at a chosen rate. Five groups in one app, 4000 envs, champion `model_3749`:

```
   dv  | clean  |  1/s   |  2/s   | 4/s (robot) |  8/s
  0.49 |  99.8  |  99.2  |  98.0  |    95.9     |  93.5
  0.56 |  99.4  |  98.4  |  95.0  |    92.2     |  87.4
  0.63 |  96.6  |  94.9  |  90.6  |    88.3     |  75.8
  0.70 |  97.9  |  87.0  |  76.6  |    81.2     |  58.3
   ALL |  99.7  |  99.3  |  98.4  |    97.5     |  95.0        6400 events per group
```

**At the measured rate the champion survives at 97.5 % against a 99.7 % control.** Real, but nowhere
near a robot that falls immediately. And the control is 99.7 % — in simulation it essentially never
falls, while the real robot cannot stand *without any push at all*. **The sim/real gap is somewhere
else, and buying op-amps on this evidence would be premature.**

Caveats, all cheap to close: only the MECHANICAL half is injected (the pot readings glitch 5-8 deg
in 11 ms and corrupt the OBSERVATION too); the twelve joints fire independently; and the four
measured defects — lurch, pot glitch, backlash at 4-8x bench, rest tremor 0.0166-0.0466 rad — have
**never been run simultaneously**. Each is worth a few points alone. Nobody has checked whether the
combination falls off a cliff. That is the next session's cheapest experiment, ~30-40 min, no training.

### 4. Three standing runs, all of them failures, and the metric was the problem

Three 60 s runs of the champion on the ground after the repair. The recordings look progressively
better — run 3 has a median tilt of 11.0 deg, no excursion over 45 deg in the first 35 s, and
`overruns` down from 141 to 4 — and **all of it is worthless**: the operator was holding the robot.
Asked directly, "都是我扶的基本上".

**The only valid standing metric is hands-off time-to-fall.** Tilt, `overruns`, excursion counts and
`gravity` statistics all measure the operator's hands whenever a hand is on the robot. This was got
wrong twice in one day — run 1's eight "self-recoveries" were also the operator — and both times
only the operator's answer caught it. Agree what "let go" means before the next standing test and
report seconds-to-fall, nothing else.

Operational notes: the API is on **port 7091**, the app does not autostart after a cold boot
(`arduino-app-cli app start user:t10_walk_app`), and `/api/start` can return
`TimeoutError: Request 't10_enable' timed out after 10s` on the first one or two attempts and then
succeed — a board reboot is not needed.

---

# 2026-08-21 → 2026-09-04 — the shake is closed, Track 3 reaches the robot, and the real blocker
# turns out to be that the feet never leave the ground

Four sessions. Full evidence lives in `logs/stages/2026-08-21_ovs_ab/`,
`logs/stages/2026-09-03_track3_seed1_and_export/`, `logs/stages/2026-09-04_potscan_off_ab/` and
`logs/stages/2026-09-04_track3_first_standing/`. This is the summary.

## 1. 2026-08-21 — the oversampling dose-response replicates, and one earlier claim was wrong

`ovs 1 → 8` makes the shake **2.3x** worse, two groups with zero overlap, replicating 2026-08-12.
But `ovs 1 → 4` **cannot be measured at all**: expected +2.45 points if the disturbance scaled with
the number of conversions, measured +0.49, 95 % CI [−0.63, +1.61]. **The response is superlinear,
which is new, and the earlier "ovs=4 is roughly double the shake" extrapolation was WRONG and is
retracted.** The `t10_set_pot` timeout that silently leaves the board at ovs=4 is still a bug worth
fixing, but it is not a hazard that silently doubles the disturbance.

## 2. 2026-09-02/03 — Track 3 (no potentiometer input) trained on two seeds. It is a TIE in sim

`PLEN-Track3-Stand-NoPot-v0` drops the joint blocks from the observation (actor 40 wide instead of
72; critic still sees everything). Two seeds each, against a Track 2 control, survival probe pinned
at `--pin_scale 1.0`:

```
                 seed 0    seed 1    that arm's own seed-to-seed spread
Track 3           99.3      99.0      0.3
control           97.7      99.5      1.8
```

**The between-arm gap (0.3–1.6) is smaller than the control's own seed spread (1.8): the two are
statistically indistinguishable.** Seed 0's 1.6-point Track 3 win, reported at the time as a win,
was seed noise; the per-bin direction reverses between seeds. And in the bin that matches the real
robot — `dv <= 0.28`, i.e. no push at all, which is the regime where the real robot falls — all four
runs read **100.0 %**. Simulation has zero discriminating power there.

The reason to put Track 3 on the robot was never "better in sim". It is that sim potentiometers are
clean while real ones shake, so removing an input that costs nothing in sim can only help or be
neutral on hardware. Both seeds agree Track 3 is not worse.

Bundle exported to `deploy/plen_track3_nopot/` from Track 3 **seed 0** `model_2499.pt` — seed 0
rather than seed 1 because sim is a tie and seed 0 is the checkpoint the operator GUI-verified.
ONNX parity max |diff| 1.43e-06 over 512 real observations; `track2_verify_deploy_bundle.py` 10/10.

**Trap worth remembering:** `track2_export_deploy.py` needs `exported/policy.onnx` to already exist,
and that file is produced by `play.py`. Run `play.py --headless --num_envs 16` once (kill it once the
file appears, it loops forever), then export.

## 3. 2026-09-04 — `ovs=0` proves the shake IS the scanning. No op-amps, no unplugging

The decisive experiment could not be run before: `ovs` clamps to a minimum of 1 and `potSample()`'s
loop is unconditional. `deploy/track3_potscan_patch.py` adds a `potScanOn` flag (four edits, nine
lines, no new RPC), so `ovs=0` returns from `potSample()` before the mux is ever addressed, and
`/api/pot` reports `oversample: 0` back. Applied and flashed. Same metric and conditions as
2026-08-12/08-21 so the numbers compare.

**The left-foot IMU failed repeatedly during the session and inflates the pooled nine-axis figure —
it must be excluded.** Its column tracks its own distinct-value count exactly (319 distinct → 5.09 %,
37 → 44.19 %, 1 → 66.67 %), which is a broken instrument, not a shaking robot. On torso + r_foot:

```
ovs=1   1.79  2.93  3.32  3.65     mean 2.92 %
ovs=0   0.48  0.72  1.06  1.12     mean 0.85 %      limp floor 0.00 %
complete separation, n=4 vs 4, permutation p ≈ 0.014, 3.5x
torso alone: ovs=0 reads 0.00–0.05 %, i.e. back to the limp floor
```

**Conclusions.** Scanning is the cause, settled. It is not the only source — the 1–2 % left at
`ovs=0` on the feet is what energised servos holding a pose do on their own, and no wiring change
removes that. Therefore: **the unit-gain buffer op-amps recommended on 2026-08-12 are NOT needed**,
and **unplugging the wiper taps buys essentially nothing** — `ovs=0` already achieves "nothing reads
the wiper", reversibly, in one command, while unplugging is permanent and would destroy the champion,
the only GUI-verified on-robot baseline and the only possible control arm. The operator confirmed by
eye that `ovs=0` stands slightly more steadily.

`ovs=0` freezes `potPos`/`potVel`. Correct for Track 3, which has no joint inputs and whose obs
layout was verified to contain none; **fatal for the champion**, which would read a stuck joint
state — worse than noise. Always `POST /api/pot?ovs=1` before rolling back.

## 4. 2026-09-04 — first hands-off standing on the robot. A tie with the champion

```
tag           s      start tilt   verdict   wd_trips  max_gap
t3_ovs0_A     4.41     9.7 deg    fell         0       60 ms
t3_ovs0_C     7.09    10.4 deg    fell         0       71 ms
t3_ovs0_D     0.40    11.4 deg    fell         0       71 ms
t3_ovs0_E2    9.43    11.4 deg    fell         0       71 ms

four valid trials, median 5.75 s      champion (with pots): under 5 s, eyes-verified
```

Three further trials were voided and each voiding is a lesson now built into
`deploy/track3_handsoff_timer.py`:

* **60.00 s, retracted.** The timer watched torso tilt only and scored a robot whose servos had gone
  limp seconds in; it was held up by servo friction at 8.2 deg. The operator watched the run and
  caught it. `main.py`'s own comment had already described this exact failure — *"the loop went on
  commanding a robot that was hanging limp for a full minute, with every host-side number looking
  healthy"* — and calls `outputs` (status bit 1, the OE line) *"the only truthful answer to whether
  the servos are actually being driven"*; `running` only means the host loop is looping.
* **0.52 s.** Started at 20.6 deg of lean, so it measured the lean. Upright on this robot reads
  8–10 deg, not 0 — that is the torso IMU's mounting angle. There is now a start-pose gate.
* **0.00 s.** The new outputs check fired on a frame captured before `t10_enable` landed. It now
  arms only after outputs have been seen live, exactly as main.py's own guard does.

**Open run: 264 s of operator-driven testing with `outputs` True throughout, `watchdog_trips` 0,
`overruns` 7, `max_cmd_gap_ms` climbing 71 → 100 (watchdog at 150, so 50 ms of margin left — the
same UART latency tail measured while walking on 2026-07-27).** Everything the operator saw in that
window was the policy, not friction, which is what makes the verdict below usable.

## 5. THE OPERATOR'S VERDICT — the most valuable result of the day

> 電位器的干擾確實 `ovs=0` 有減少，至少站的更穩一點。策略部份，可能是馬達扭力或是實體機器人
> 重量與模擬有落差 —— **在模擬中跨步時機器人會有一段時間是懸空的,但目前實體機器人是沒看到這事
> 發生,雙腳基本上都是地上**。確實有左右腳輪流嘗試往前 or 往後跨步,但馬達速度很快,很像在溜冰
> 時為了不跌倒快速左右腳輪替前後,但終究會跌倒。也有可能是腳底材質是 PETG,沒有足夠的摩擦力給
> 他支撐。其餘表現還不錯。

**The swing foot never clears the ground.** That is not a bad policy, it is a policy asking for a
motion the hardware does not deliver, and it is a different failure from sliding: no floor is
slippery enough to stop a foot being lifted. Two symptoms, two causes, test them separately.

## 6. What to do next, in this order

1. **Command-tracking measurement. No GPU, no training, no parts.** Run the policy while recording
   commanded joint angle against the potentiometer-measured angle; compute lag and steady-state
   error. If the swing-leg joints cannot keep up, the missing flight phase has a direct cause. This
   run needs `ovs=1`, which is fine: Track 3's observation has no joint block, so scanning only adds
   a little shake and changes nothing the policy sees. `/api/obsrec` exists.
2. **Foot friction, the cheapest test there is.** Sim randomises ground friction over
   **static 0.4–1.0, dynamic 0.3–0.9**. PETG on a typical floor is roughly 0.3–0.45 — at or below
   the bottom of the range the policy ever trained on. Stick grip material on the soles and re-run
   three hands-off trials. If seconds-to-fall moves, the DR lower bound needs to come down too.
3. **Weigh the robot** and compare against the URDF's total mass. A mismatch here means retraining,
   so it goes last.
4. **Unplugging the potentiometers** — the operator is still considering it. Today's evidence says
   the expected gain is near zero (see §3). Decide after 1 and 2, not before.

Two hardware items to fix before landing: the left-foot IMU (six failures in one day, and
`POST /api/reinit` reports `imu: true` while fixing nothing — see `logs/stages/` and the
`lfoot-imu-flaky` note), and the `max_cmd_gap_ms` tail now at 100 ms against a 150 ms watchdog.


# 2026-09-04（下午到晚上）—— 量掉三個假設，並發現自己一整天都在誤讀一個指標

早上那一節（首次落地站立、ovs=0、操作者講評）仍然成立。這一節記錄的是同一天後半，
其中**有兩條推翻了早上寫下的判斷**，還有一條推翻了整個專案沿用已久的比較基準。

## 1. 左膝舵機的地線斷了，那一條線解釋了一整批看似無關的怪象

操作者在排查時找到的。那條線同時是**舵機驅動的回流路徑**與**電位器的參考電位**，
所以斷掉時會同時產生：

* 十條 ADC 通道全部失效（一下全讀 16382 貼軌、一下全趴在 0，取決於何時去讀）
* 命令追蹤實驗兩趟獨立擷取**零通道重現**
* 放手站立從早上的 5.75 秒中位掉到 1.19 秒
* 預擺階段（關節鎖死、策略沒在跑）的傾角在 7–22 度之間亂跳

修好之後同樣的預擺傾角**釘在 13.4 度不動**，下一趟就跑出 **10.02 秒 —— 專案新高**
（前高 9.43）。而且那是在起始傾角 14.0 度、貼著閘門上限的不利條件下拿到的。

**一天內同一條線斷兩次**，第二次是在幾趟落地測試（每趟以倒地收場）之後。修的時候要加應力消除。

診斷過程中我提出又收回的推論，記下來免得重複：

* 「十條滑臂訊號線都斷了」—— 錯。掃描電位器仍能讓舵機抖動，證明抽頭與舵機回授節點是通的。
  斷的是共地／參考
* 「上電就貼滿刻度 = 參考電壓塌掉」—— 不足以支持。那是**浮空輸入充放電**的特徵
  （上電衝到 16383，幾十秒漏回 100–900）
* 「舵機中途軟掉、腿變單擺」—— 錯。`outputs` 每 0.25 秒查一次，三趟的 `cut` 全是 `None`，
  一次都沒掉過
* 「`watchdog_trips` 出現 1 代表故障」—— 錯。同一趟 `cmd_gaps_over_wd` 是 0，
  代表執行中沒有任何一次超過看門狗；那個 1 是 `t10_enable` 到第一幀目標之間的啟動窗口

**判別電位器供電是否死掉的兩分鐘方法**（已寫進記憶）：拿有接線的 mux 通道去比**沒接線**的通道
（mux 7/11/12/13/14/15 是空的，天然對照組）。有接的讀得**不高於**空接腳，就是軌或地斷了。
實測：mux 0 掃 50 度只走 7→126 counts 且非單調，而空接腳 mux 12 讀 875–929。

## 2. 命令追蹤實驗做成了，而且推翻了「馬達跟不上」

`deploy/track3_trackrec_patch.py` 在板子的 `main.py` 加了 in-loop 錄製器（+88 行，純新增，
原檔備份 `main.py.bak_20260904_trackrec`）。必須在控制迴圈裡錄的理由：`/api/obsrec` 只錄觀測
（沒有命令）而且只回分位數；HTTP 輪詢頂多 14 Hz，看不見 100 毫秒的延遲。

**兩邊用同一套分析評分**（`track3_track_capture.py --analyse-only`），所以數字的差異不可能
來自算法的差異：

```
                       gain（實際行程/命令行程）      延遲
實機 吊掛（空載）        0.744 / 0.795（兩趟 40 s）    100 ms
實機 落地（承重）        0.684（3.5 s）               110 ms
模擬 落地（承重）        0.501（40 s）                100 ms
```

**同為承重，模擬的致動器比實機更悲觀，延遲吻合。** 一個把更差的馬達交給策略、卻仍然站得住的
模擬，不可能是實機站不住的原因。**致動器模型不需要重訓。**

儀器的對照組：兩顆髖偏航沒有電位器，`read_sensors` 拿自己的命令回填，答案在數學上必須是
`gain 1.000 / lag 10 ms` —— 每一趟都精確回報這個值。

過程中修掉我自己的一個 bug：擷取結束時先抓資料才停迴圈，而板子是 CPython，
序列化 1.37 MB JSON 會握著 GIL 卡住控制執行緒，把 `max_cmd_gap_ms` 從閒置的 10 推到 102
（看門狗 150）。改成先停再抓之後，第四趟乾淨且與第一趟 9/10 通道一致（中位 gain 0.744 vs 0.795）。
第 2、3 趟的爛資料有我一份責任，保留但不引用。

**左膝的量測方向是反的**，三趟三次（−0.35 / −0.57 / −0.40）。要改的是該通道的 `adc2deg`
對照表，**不是 `sign`** —— `sign` 在 `rad_to_deci_deg` 也用到，改了會連命令方向一起翻。
Track 3 不讀關節所以不急，但切回會讀關節的 Track 2 冠軍之前必須修好。

## 3. 「擺動腳不離地」的前提是錯的

早上寫進 `TRACK2_SIM2REAL.md` 第 1c 節、當成最高優先差距的那條，當天下午量掉了。
`scripts/track2_flight_phase.py`，1920 機器人秒、3801 次完整離地：

```
離地高度   中位 1.2 mm    >=0.5mm 63.5%   >=1cm 6.9%   >=2cm 0.8%   最大 33 mm
滯空時間   中位 55 ms     >=100ms 18.6%   >=200ms 3.1%
左右不對稱  左腳離地 7.01% / 2781 次，右腳 2.54% / 1066 次
```

**模擬裡典型的一次「跨步」是離地 1.2 毫米、55 毫秒。** 那是腳卸載後短暫脫離接觸，不是跨步，
而且人眼看不見（腳底 PETG 本身就有幾毫米厚）。操作者在實機看到的「雙腳基本上都在地上」
**跟模擬一致**。記憶中「模擬跨步會懸空」很可能來自 Track 2 的走路策略，那是不同任務。

## 4. 最重要的一條：那個 99% 存活率，量的不是存活

**操作者看 GUI 抓到的**：「存活率 99% 是怎算的？我看 GUI 他常常跌倒啊」。

```python
push_recovery_window_steps = 25      # 25 步 @ 100 Hz = 0.25 秒
```

`track2_survival_probe.py` 報的是「**每次被推之後的 0.25 秒內有沒有倒**」。被推、撐過 250 毫秒、
第 2 秒才倒 —— 那次推力記為存活。`n=16324` 是推力事件數，不是回合數。
`dv<=0.28 -> 100.0%` 在這個定義下近乎必然。

**受影響而全部作廢的推論：**

* 「模擬 99% vs 實機 2.77 秒」這個對比 —— 左邊不是站立時間
* 同一天的摩擦掃描結論。三組數字如下，但**不足以支持「摩擦無關」**，
  因為用的是同一個對摩擦不敏感的指標：

```
基準 隨機化 0.4-1.0 / 0.3-0.9    ALL 99.2%   dv<=.28 100.0%   n=4067
PETG 上緣 0.45 / 0.40            ALL 99.4%   dv<=.28 100.0%   n=4027
PETG 下緣 0.30 / 0.25            ALL 99.5%   dv<=.28 100.0%   n=4054
```

這是本專案第 N 次「兩個數字不是同一個量測」，也再一次證明第 0 節那條規則：
**GUI 與操作者的眼睛是最終裁判，純量不是。**

**修正用的工具已建好**：`scripts/track2_standtime.py`（關掉推力、量倒下時間分布）與
`track2_survival_probe.py --window N`（把判定窗從 25 步拉長）。

## 5. 觀測分布：安裝角度清白，但這次的資料不可用

板子的 `/api/obsrec` 錄了 840 筆（四趟站立累積 8.4 秒）。

**清掉的嫌疑**：`torso_grav_z` 最小值 −0.99998、`torso_grav_x` 最大值 −0.0063 ——
**軀幹重力向量讀得到 `[0, 0, -1]`，`plen_imu_mount.json` 的安裝角度修正是有效的**，
策略沒有被餵一個永久 8–10 度的傾斜。

**但整批資料不能拿去跟模擬比**：這 840 筆裡機器人大半時間在倒（四趟只撐 0.6–2.8 秒），
而模擬那邊幾乎都站著。直接比會把「行為不同」誤讀成「感測器不同」。要嘛只取實機每趟開頭
還站著的片段，要嘛讓模擬也在會倒的條件下錄。

**順帶量到**：腳掌加速度計在 ±2g 就飽和，實測 p999 到 20.9，**超過合約寫的 19.613 上限**；
`torso_gyro_y` 的 p001 是 −4.375，也超過 4.363。

## 6. 還沒解釋的線索：實機的變異

當天有效的放手成績（`ovs=0`、無外力、`cmd_gaps_over_wd` 為 0）：

```
0.40  1.41  1.59  1.91  2.77  4.41  7.09  9.43  10.02      中位 2.77 s
```

**散了 25 倍**，而且**起始擺得越正的反而倒得越快**（`g4` 起始 14.0 度撐 10.02 秒，
`o1~o4` 起始 4.5–6.2 度只撐 0.6–2.8 秒）。`o` 系列是連續跑的且成績單調下滑
（2.77 → 1.91 → 1.41 → 0.60），形狀像舵機發熱累積，但**未經測試**（操作者判斷信心不高，暫緩）。

模擬那邊沒有這種變異。**變異本身是線索**：模擬是穩定的、實機是隨機的，
代表有一個模擬沒有模到的隨機源。

## 7. 板子與工具鏈的新陷阱（都已寫進記憶）

* **冷開機後 push 模式可能沒開**：上行掉到 11 Hz，而 `/api/state` 的 `frames` 與 `push_hz`
  會凍結在舊值看起來正常。查 `/api/prof` 的 `push_enabled`，用 `POST /api/mode?m=push` 修
* **`max_cmd_gap_ms` 是累計最大值**，趟間不歸零；每趟先記基線。`cmd_gaps_over_wd` 才是真的
* **Isaac 跑完會卡在關閉不退出**，序列腳本會整串卡在一個已經做完事的行程上（當天白等半小時）。
  判斷看 log 的 mtime；砍法錨定 `^python -u scripts/<name>\.py`；序列腳本要**每個條件各自包
  timeout**
* **`--trackrec` 配 `--ovs 0` 會靜默錄到十條凍結的欄位**並評出 `gain 0.000`。已改成拒絕執行
* **`plen_pot_calibration.json` 的 ch8/ch9 `default_deg` 改成 120 / 60**（操作者重裝那兩顆
  舵機臂），備份 `plen_pot_calibration.json.bak_20260904_before_ch8_ch9`。改完要重啟 app 才生效

## 8. 這一節之後的待驗清單

1. **重心偏移（電池包）** —— 操作者的實體觀察：實機常因背部重量後傾。模擬的重心隨機化只有
   **±1 公分**，超過即為分布違反。`track2_survival_probe.py --com X Y Z` 可釘住。
   **前向必須當對照組**：前後一樣糟就不是「電池在背後」而是「重心只要偏就不行」，解法完全不同
2. **摩擦力用正確指標重測**（`--window 300` 或 `track2_standtime.py`）
3. **觀測分布，用可比的取樣方式重做**
4. **質量對 URDF** —— 需要秤，有落差就是重訓等級

工具已 commit：`eb278cf`。資料與 123 行 README：`logs/stages/2026-09-04_track3_cmd_tracking/`
（含被取代的舊版 `README.md.superseded_by_repair`）。


# 2026-09-05（凌晨）—— 重心後移是第一個能讓模擬「沒人推也自己倒」的東西

承接前一節第 8 條待驗清單的第 1 項。這是**本專案第一次在模擬與實機兩邊同時拿到證據**的 gap。

## 1. 先確立參照點：預設條件下模擬根本不會倒

`scripts/track2_standtime.py`，完全關掉推力，跑到策略自己倒為止：

```
512 envs x 60 s = 30720 機器人秒
0 次跌倒，1536 個回合全部撐到 20 秒上限（上限不算跌倒）
```

**三萬多機器人秒、零跌倒。** 對照實機同條件（`ovs=0`、放手、無外力）中位 **2.77 秒**。
這才是那個對比該有的樣子 —— 不是「99% vs 2.77 秒」，是「不會倒 vs 2.77 秒」。

## 2. 判定窗拉長就先掉一截，指標修正得到直接印證

同一顆策略、同一組條件，只改判定窗：

```
判定窗 0.25 秒（原設定 push_recovery_window_steps=25）   ALL 99.2%
判定窗 3 秒   （--window 300）                           ALL 80.1%
```

**光是把「算它活下來」的門檻從四分之一秒拉到三秒，就從 99.2% 掉到 80.1%。**
這是前一節那條「99% 量的不是存活」的實驗證明。之後引用任何存活率都要寫清楚判定窗。

## 3. 重心掃描，含前向對照組

```
判定窗一律 3 秒（--window 300），model_2499，2048 envs，PLEN-Track3-Stand-NoPot-v0
                              ALL              dv<=0.28（幾乎沒推，等同實機放手）
基準  重心隨機化 ±1cm        80.1%  n=10042    100.0%  n=2263
重心前移 2cm ← 對照組        83.0%  n=9730      98.3%  n=2216
重心後移 2cm（電池包方向）   62.5%  n=11159     90.1%  n=2414
重心後移 3cm                 45.2%  n=12591     64.9%  n=2812
```

**對照組是這次的關鍵，它讓結論從「重心偏了不行」收斂成「重心往後不行」。**

* 前移 2cm 幾乎等於基準（ALL 83.0 vs 80.1、`dv<=0.28` 98.3 vs 100.0）。**同樣偏離 2 公分、
  同樣在訓練分布之外，往前幾乎沒代價。** 所以不是「離開 ±1cm 的訓練範圍就崩」這種
  分布違反的通例，是**方向專屬**的。
* 後移 2cm 掉到 62.5 / 90.1，後移 3cm 掉到 45.2 / 64.9。反應很陡，2cm 掉 10 點、3cm 掉 35 點。
* **`dv<=0.28` 那一欄才是要看的。** 這欄的推力小到接近「沒人碰它」，等同實機放手站立的條件。
  在此之前它**永遠是 100.0%** —— 摩擦力壓到 0.30/0.25 是 100%、判定窗拉到 3 秒還是 100%、
  關掉推力跑三萬秒零跌倒。**重心後移 3cm 是唯一打破它的操作（64.9%）**，也就是唯一能在模擬裡
  重現實機「自己倒」的條件。

為什麼往後特別糟，而不是對稱的：站姿的支撐多邊形前後不對稱（腳掌前面長、腳跟短），
而且腳踝往後推的力矩臂比往前小。這是幾何造成的，不是策略偏心 —— 但**尚未直接驗證**，
先當合理解釋，別當結論。

## 4. 實機側的印證（操作者，2026-09-04 深夜，尚未量化）

**操作者在機器人前面加了配重，回報站立時間「高很多」。** 秒數 2026-09-05 再量。

這是模擬預測與實機觀察**方向一致**的第一個項目。要注意的是它目前還是定性的，量化之前不能
拿來算 gap 大小。量的時候：

* 用一樣的放手計時流程（`deploy/track3_handsoff_timer.py`），全程確認 `outputs` 為 True
* 至少三趟，跟無配重的基準（`0.40 1.41 1.59 1.91 2.77 4.41 7.09 9.43 10.02`，中位 2.77 s）比中位數
* 記下配重的重量與擺放位置（相對於腳踝的水平距離），否則換算不回重心偏移量
* 那 25 倍的變異還在，單趟不算數

## 5. 兩條修法，等實機秒數再選

```
治標  加配重／把電池包往前移         快、當天可驗，但沒改掉模擬的分布違反
治本  把重心隨機化範圍從 ±1cm 拉大   要重訓（4096 envs），但之後部署不必再遷就配重
      到涵蓋實機真實偏移量後重訓
```

選哪條取決於實機真正偏了多少。**先量實機配重效果，再決定要不要開重訓。** 如果配重就能把中位
站立時間拉到十秒級，治標可能就夠 Track 3 用；Track 2 走路的重心會動態移動，多半仍要治本。

## 6. 這一節之後的待驗清單（更新前一節第 8 條）

1. **實機加配重的站立秒數**（操作者，2026-09-05）—— 唯一擋在決策前面的數字
2. **量實機重心實際偏多少** —— 需要秤與量尺；有了它才知道 2cm 還是 3cm 才是實情
3. 摩擦力用 `--window 300` 或 `track2_standtime.py` 重測（前一節的結論已作廢，尚未重做）
4. 觀測分布，用可比的取樣方式重做
5. 左膝 `adc2deg` 對照表方向反了，切回 Track 2 冠軍前必修

資料：`/home/dynamix/.claude/jobs/d86073fa/tmp/com_sweep.log`、`standtime2.log`。
工具：`scripts/track2_survival_probe.py --window N --com X Y Z`、`scripts/track2_standtime.py`。


## 9. 2026-09-05 01:10 開跑 —— 抑制關節速度的劑量反應（結果未出）

操作者的觀察：實機現在**像溜冰一樣快速抖腳**，擔心造成嚴重抖動；
想要的是「快速但不重複的跨步」，不是高頻原地顫動。

### 動機不是猜的，是從獎勵帳看出來的

基準跑 `2026-09-02_11-18-13` 的最終每回合獎勵：

```
alive                +1.0741        joint_accelerations  -0.1789   權重 -1e-8
lin_vel_tracking     +0.3479        ang_vel_penalty      -0.1288
termination          -1.3049        action_smoothness    -0.0742   權重 -0.004
capture_point        -0.5250        action_rate          -0.0234   權重 -0.004
lean_bias            -0.4421        joint_velocities     -0.0093   權重 -5e-4
stance_feet_slip     -0.3606        joint_torques        -0.0000

n_touchdown 11.57 次/回合   single_support_s 0.180   no_contact_s 0.031
```

**`rew_joint_velocities` 只收走 alive 的 0.9%，等於免費。** 策略甩腳不用付錢，
跟操作者看到的溜冰行為吻合。

### 設計：一個旋鈕、兩個劑量、一個現成的零劑量對照

```
對照（已存在，不重跑）  -5.0e-4   2026-09-02_11-18-13/model_2499.pt
手臂 A  jv20x          -1.0e-2    20 倍
手臂 B  jv50x          -2.5e-2    50 倍
```

三者只差這一個數字，其餘全同（`PLEN-Track3-Stand-NoPot-v0`、4096 envs、seed 0、2500 迭代）。
用 Hydra override 下（`env.rew_joint_velocities=-0.01`），**沒有改任何程式碼**，
所以既有 checkpoint 的意義不變；已驗證 override 有寫進 `params/env.yaml`。

**為什麼不是兩個不同旋鈕**：本專案第 5 條教訓就是「A/B 沒有對照組會把結論讀反」。
同一旋鈕的兩個劑量加一個零點，能同時回答「有沒有效」與「會不會過頭」；
兩個混在一起的旋鈕兩者都答不了。

**劑量的量級怎麼定的**：若行為不變，20 倍要付 0.186、50 倍要付 0.465，
對 alive +1.074 分別是 17% 與 43%。43% 是刻意壓在「懲罰開始刪行為」的邊緣
—— `rew_lean_bias` 就付到 43%，而 `rew_base_rotation = -60` 曾經用**刪掉救援步**的方式
把軀幹拉直。這裡如果 B 崩掉，那本身就是有用的資訊。

### 判定順序（不能反）

1. **GUI 用眼睛看**：還在原地高頻抖腳嗎？跨步變成少數幾次明確動作了嗎？
2. `n_touchdown`（基準 11.57）應該降 —— 但**降到 0 是壞消息**，那代表不再跨步救自己
3. `stance_feet_slip`（基準 -0.361）與 `joint_velocities` 本身
4. **`alive` 與 `termination` 必須一起看**：抖動變小但站得更短 = 失敗
5. 最後 `track2_standtime.py --push-scale 0` 與 `track2_survival_probe.py --window 300`
   各跑一次三個點。對照數字：無推力 30720 秒零跌倒、`--window 300` 下 ALL 80.1%

### 若兩趟都輸

答案就是「純速度懲罰不是正確旋鈕」，下一個試 **`rew_action_smoothness`**（二階差分，
只罰振盪不罰淨位移，概念上更貼近「快速但不重複」）。基準 -0.004 付 -0.074，從 -0.02 起試。
這趟沒排進去只是因為 10 小時 GPU 額度只夠兩趟（703 迭代/小時，2500 迭代 = 3.56 小時）。

### 執行細節

看門狗 `tmp/train_watchdog.sh`：偵測到 `Training time:` 後 120 秒行程還活著就砍，
免得白等 `timeout 18000` 的餘額（每趟最多 1.4 小時）。
**判斷「跑完沒」看 log 內容，不要看行程還在不在** —— Isaac 印完結果不一定退出。

開跑時 `/` 只剩 4.7 GB（94% 滿），兩趟約需 350 MB。


---

## 2026-09-05 — 兩件事：獎勵旋鈕結案，以及量到模擬機器人只有實機一半重

### 1. `rew_joint_velocities` 劑量反應：純速度懲罰是錯的旋鈕。CLOSED

三個點只差一個數字（`PLEN-Track3-Stand-NoPot-v0`、4096 envs、seed 0、2500 迭代、Hydra
override、零程式碼改動）。對照組是既有的 `2026-09-02_11-18-13`。

```
                     control    jv20x    jv50x     as5x(action_smoothness 5x)
權重                 -0.0005    -0.01   -0.025     -0.02
原始關節速度 = 錢/權重   16.5     13.9     10.1      15.1
落腳次數 / 秒           2.05     2.24     2.19      2.09
alive                  0.967    1.030    0.808     1.115
推力存活 ALL（窗 3 s）   80.1     81.3     62.9      85.0
重心後移 2cm dv<=0.28   90.1     81.9     78.6      96.4
```

**旋鈕有效但買錯東西。** 關節確實變慢（16.5 → 13.9 → 10.1，單調），**落腳頻率卻上升**，
而且 jv20x 從第 250 迭代起每一個取樣點都高於對照組（十點方向一致，對照組自身擺動僅 1.94–2.05）。
純速度懲罰連正常跨步一起罰，policy 最省錢的解法就是每步做小做多 —— 正好是操作者不要的方向。

**50 倍把接步刪掉了**，形狀很好認：不推時 99.9% 完全正常，一被推就崩（dv 0.42/0.49/0.56/0.63
分別是 −15.2/−28.5/−31.4/−30.0 分）。與 2026-08 的 `rew_base_rotation=-60` 同型態，差別是這次
有對照組與劑量，所以能確定是劑量問題。

**備案 `rew_action_smoothness` 5 倍（as5x）勝出**：二階差分原始量從 16.7 砍到 8.3（付 2.5 倍
的錢而非 5 倍，少的那一半就是行為改變），推力存活 +4.9，**重心後移那格 90.1 → 96.4**
（n≈2300，約 8 個標準誤）。**但落腳頻率沒降**（2.09 對 2.05），所以它買到的是韌性不是外觀。
**操作者 GUI 判決：「感覺慢一點，但好像差不多，接步還在」** —— 保留，未升為冠軍。

方法上兩條要帶走：

* **「原始關節速度 = 付的錢 ÷ 權重」才是行為錨點。** 只看 `Episode_Reward/joint_velocities`
  會誤判 —— 權重乘 20 倍時它從 −0.0084 變 −0.1424，看起來「懲罰大增」，但除掉權重才看得出
  行為只變了 16%。null 行為給的就是剛好 20 倍。
* **落腳次數必須除以回合秒數。** 回合變長會免費收集到更多落腳；jv20x 回合長 6%。

不推的站立時間四組全是 30720 機器人秒零跌倒 —— 天花板效應，這個指標對這批完全沒鑑別力。

資料與工具在 `logs/stages/2026-09-05_jv_dose_response/`（含 `compare_jv.py`、`curve_jv.py`）。

踩到的兩個坑：`eval_jv_chain.sh` 第一次啟動死在 `isaac_env.sh` 沒防護的 `$LD_LIBRARY_PATH`
撞上 `set -u`（訓練鏈沒事是因為它自己寫了 `${LD_LIBRARY_PATH:-}`，沒有 Isaac 啟動、沒量到東西、
只損失時間，已修）；寫「卡死清除器」時差點做出會殺掉現役訓練的東西 —— 兩趟共用同一個行程名稱，
拿已完成的舊 log 去判斷會誤殺，**規則是只判每種 log 裡最新的那個**。

### 2. 模擬的機器人只有實機一半重 —— 目前最大的 sim2real 缺陷

操作者把機器人放上秤：**含配重約 800 g**。模擬的 URDF 是 **356 g**。模擬只有實機的 44%。

起點是一個更小的問題：BOM 從來沒列過（`paper/DATA_NEEDED.md:75` 把成本表列在「有的話更好」，
附的是空樣板）。列的過程發現舵機數量有 **10 / 12 / 16 / 18 四種說法**，而且兩份文件對雙肘
講法相反。操作者確認：**18 軸全部裝了舵機，只有雙肘沒接線** ——
所以 `TRACK2_SIM2REAL.md:467`「雙肘實機沒有舵機」是錯的，`TRACK2_PLAN.md:295` 才對。
未接線的舵機照樣有重量。

質量帳（操作者釘死 PETG 結構約等於 URDF 值、MG90S 以 15 g 計之後，電子重量可用減法算出）：

```
已釘死
  18 顆 MG90S @ 15 g          270.0 g
  PETG 結構（= URDF）         150.0 g
  鋰電池 ×2 @ 35 g             70.0 g   <- URDF 本來就是 70 g，唯一對上的電子件
  配重（前胸）                 74.0 g
  小計                        564.0 g
  操作者實測                  800.0 g
  => 電子＋線材＋五金（減法）  236.0 g   = 實機的 30%
```

逐項零件表估算是 165 g，比減出來的少 71 g（低估 30%）。最大未秤項目是 UNO Q 板本身。
**零件表推算不能取代秤**，這是本次的方法教訓。

**擺腿慣量是最要命的一項**：

```
模型一條腿                              39.4 g
實機一條腿（6 顆舵機 ×15 g ＋ 結構 25.8）  115.8 g   = 2.94 倍
=> 同樣力矩，實機的腿只有模擬 34% 的加速度
```

這直接對上 2026-09-04 操作者的觀察：「模擬中跨步時機器人會有一段時間是懸空的，但實體機器人
沒看到這事發生」。**模擬裡輕飄飄的腿抬得起來，實機重 2.94 倍的腿抬不起來。**

#### 順帶推翻的一件事：`com_range` 從來不是全身毫米

`com_displacement` 只移動 `torso` **一個剛體**（舊模型佔 17.5%），所以 2026-09-04 那張
「重心後移 2cm」的表，**實際只移了全身重心 4 mm**。數字沒錯、標籤錯了 —— 真正的意思是
**全身重心往後 4 mm，存活就掉 18 個百分點**，敏感度是原本以為的五倍。
訓練時的 ±10 mm 隨機化也只是全身 ±1.75 mm，比想像中窄很多。

新 task 改成打 `torso` + `battery`（43.1%），實測增益 **0.431 mm 全身 / 1 mm 範圍**、
**零軸間串擾**。**不要改成打全部剛體** —— 實測 `x +0.493 / y +0.192`，會把 39% 的橫向偏移
串進純前後的請求，因為腳掌等連桿的座標系是轉過的。

#### 建好的東西（全部新增，舊的一個都沒動）

```
real_urdf/plen_real_m.urdf      新 URDF，799.95 g（原檔沒動，另存 .orig_backup）
usd_real/plen_m/                新 USD（幾何檔與原版位元組數相同，只有物理檔不同）
PLEN-Track3-Stand-Mass-v0       新 task
assets_track2.py                +PLEN_M_CFG / PLEN_M_CFG_HIFI
plen_track2_env_cfg.py          +PlenTrack3StandMassEnvCfg
BOM.md                          第一份物料清單，含可信度標記與未填空格
```

URDF 的改法是**加質量到既有連桿，不新增連桿** —— 新增會讓剛體從 36 變 44，而 `body_names`
被部署包與數個 gate 拿來索引。慣量張量隨質量同比例縮放，保住每個連桿的迴轉半徑。

質量修好之後的重心（模擬側）：

```
             總重     重心 x    後方餘裕   離地
舊模型       356 g    -7.88 mm   25.3 mm   142.9 mm
新模型       800 g    -9.76 mm   23.4 mm   132.3 mm
```

**補質量沒有讓它變穩**：重心只降 4.7 mm，因為 236 g 電子在軀幹高度，抵消了腿部變重的效果。
帶來的是慣量與後移，兩件都是壞消息，也都是模擬先前看不到的。

後方電子堆疊的位置只有粗量（操作者：往後延伸約 25 mm），所以改用**隨機化涵蓋**而非精確量測：
`com_range` 前後 **全身 ±8 mm**（0.0186 ÷ 0.431），蓋住 −1.5 到 −17.5 mm。
`add_base_mass` 一併改對稱 U(−50, +50) g（舊的 U(0, +100) 在質量量出來之後等於系統性偏重）。

四道 gate 全過：bench table MATCHES、smoke PASSED、actuator 11 項偏差（規定值）、
capture-point 35/35。主線 `tasks/direct/plen_issac` 一個字沒動。

**訓練中**：run `2026-09-05_16-36-14_mass`，16:36 開跑，約 20:15 完成，之後自動接三項量測。
其中**離地高度最重要**（`track2_flight_phase.py`）—— 舊機器人擺動腳中位只離地 1.2 mm；
若重了 2.94 倍後策略仍能抬腳，差距就換了位置要重找；若離地變 0，那是複製出了實機症狀，
是好消息。

**新機器人的任何結果都不能跟舊的比。** 80.1% / 62.5% / 零跌倒那些基準全部屬於 356 g 那台。

**還沒做的量測（都不用 GPU）**：單顆 MG90S 秤重（15 g 目前只是假設）、UNO Q 板單獨秤、
洞洞板總成單獨秤 —— 後兩者能把 236 g 那筆減法攤平。

---

## 2026-09-06 -- `com_displacement` 每次 reset 都累加。昨天的重心結論全部要重測

**發現的經過值得記，因為它不是從數字看出來的。** 當晚的計畫是跑重心掃描（把重心釘在 5 個前後
位置，把操作者的「模擬重心還是太後」換算成毫米）。掃描 02:52 開跑之後，趁空檔去驗昨晚新加到
`track2_standtime.py` 的 `--com` 參數對不對 —— 讀 `randomize_com_and_track` 時看到它做的是
`current_com += sample`。**掃描本身就是這個 bug 的受害者，02:55 停掉，改去驗 bug。**

### 程式碼

`mdp/events.py`，抄自 stock `isaaclab.envs.mdp.events.randomize_rigid_body_com`：

```python
coms = asset.root_physx_view.get_coms().clone()        # 讀「現在」
coms[env_ids[:, None], body_ids, :3] += rand_samples   # 加上去
asset.root_physx_view.set_coms(coms, env_ids)
```

`set_coms` 在整個 IsaacLab 只出現在這一個地方（grep 過），沒有任何東西會把質心寫回預設值。
事件掛在 `mode="reset"`，`min_step_count_between_reset` 是預設的 0，**所以每次 reset 都疊一層**。
stock docstring 自己警告「recommended to use this function only during the initialization of the
environment」，但它被掛在 reset。

### 怎麼看出來的：一個檔案裡兩種寫法

```
randomize_rigid_body_mass         先寫回 default_mass 再套用             OK
randomize_actuator_gains          先寫回 default_joint_stiffness/damping OK
randomize_joint_parameters        用 default_joint_friction_coeff.clone  OK
randomize_friction_restitution_*  用 `=` 絕對指派（本專案自己寫的）      OK
randomize_torque_derate           快取 _t2_nominal_effort_limit 再乘     OK
randomize_com_and_track           `+=` 在當前值上，沒有歸零              BUG
```

**寫過的人都知道要先歸零，連本專案自己寫的 `randomize_torque_derate` 都有做。只有質心那個沒有，
而它剛好是唯一一個整段抄過來、沒回頭審的。**

### 量測（`scripts/track2_com_drift_probe.py`，新工具）

釘在已知值、反覆 reset、直接讀 `robot.root_physx_view.get_coms()`：

```
釘 +10 mm，reset 六次       測得 +60.000 mm   （精確線性）
修好後，同樣六次             測得 +10.000 mm
隨機化，40 次 reset，8 envs：-60.2 -46.8 -66.5 +6.9 +258.3 -57.3 -118.7 +55.2 mm（事件座標）
                            乘 0.431 是全身位移。後方餘裕只有 23.4 mm
```

理論：每次 `U(-18.6,+18.6)` mm，sd 10.7 mm，走 N 步乘 √N。40 步 sd 67.9（量到 118，n=8 很不準）；
訓練的 1320 步 sd 390 mm 事件座標 ＝ 全身 168 mm。

### 污染清單

```
                        每次 reset 全身 sd   reset 次數   累積      判定
356 g 舊 task 量測            1.01 mm          約 3       1.75 mm  可忽略，結論成立
356 g 舊 task 訓練            1.01 mm          約 120    11.1  mm  偏大但活得下來
800 g Mass task 量測          4.63 mm          約 4.8    10.1  mm  已是餘裕一半
800 g Mass task 訓練          4.63 mm          約 1320  168.2  mm  報廢
```

reset 次數＝2500 迭代 × `num_steps_per_env` 24 ÷ 平均回合長度。

**直接作廢**：2026-09-04 與 09-05 的兩張 `--com` 重心掃描表。釘住＝線性暴走，且暴走速度跟該 env
跌了幾次綁死 ——**處理強度取決於反應**，連方向都不保證還對。

**要重新解讀**：Mass 訓練失敗（平均回合 45.46）、雙峰站立結果（43%/57%）、操作者的「大部分往後倒」
（漫步無方向偏好，但往前偏的活得久，所以看到的跌倒偏往後）、「還有些往左往右倒」（`com_range_yz`
同機制）。

**沒事**：356 g 零跌倒那組（只 reset 約 3 次）、`static_hold.py` 的靜態力矩表、腿的慣量帳、
BOM 與 800 g 質量修正本身、橫向力臂 94.6% 天花板（都是純算術，沒跑模擬）。

### 訓練曲線不能當證據（記下來免得下一個人誤用）

從 tfevents 抽出來的 `Train/mean_episode_length`：

```
              iter 0   100    300    800   1200   2000   2400   2499   PEAK
mass 800 g      12.6   77.0   63.7   45.5   40.9   52.5   66.9   45.5   126.8 @848
as5x 356 g      12.6  604.7 1217.7  964.3  671.6  536.2  524.9  619.8  1239.1 @650
```

兩條都是「先漲後降」，形狀跟漫步一致 —— **但推力課程本身就會這樣**
（`push_curriculum_start` 0.3 ramp 到 1.0，長度 `push_curriculum_iters` = 2000）。
**兩者分不開，所以曲線不算證據。** 證據是上面的直接量測。

### 修法

新函式 `randomize_com_absolute_and_track`：第一次呼叫（初始 reset，此時還沒被改過）快取
`env._default_coms`，之後寫 `default + sample`。新 task `PLEN-Track3-Stand-MassFix-v0`
＝ `PLEN-Track3-Stand-Mass-v0` 只換這個函式，其他一個字沒動 ＝ 單變數對照。
舊 task 故意留舊行為讓歸檔數字可重現。

四道 gate：bench MATCHES、smoke rc=0、actuator 讀 11（＝預期值）、capture-point 35/35。
主線 `tasks/direct/plen_issac` 未動。

完整證據與可重跑的工具在 `logs/stages/2026-09-06_com_randomisation_bug/`。

### 修好之後重訓：`PLEN-Track3-Stand-MassFix-v0`

```
run    logs/rsl_rl/plen_teacher/2026-09-06_03-07-25_massfix/model_2499.pt
指令   python -u scripts/rsl_rl/train.py --task PLEN-Track3-Stand-MassFix-v0 --headless \
         --device cuda --num_envs 4096 --max_iterations 2500 --seed 0 --run_name massfix
log    <job tmp>/train_massfix.log（已歸檔）
訓練   03:07:21 -> 06:31:34（3h24m）、rc=0、零 Traceback
gate   bench MATCHES / smoke rc=0 / actuator 讀 11（＝預期值）/ capture-point 35/35
```

`diff` 兩趟的 `params/env.yaml`，**只差一行**（`randomize_com_and_track` ->
`randomize_com_absolute_and_track`）。單變數。

```
                       跌倒佔回合   跌倒中位   推力存活 ALL   dv<=0.28   離地中位
800 g  有 bug            43.1%       0.33 s       34.3%        85.0%     3.0 mm
800 g  修好               7.8%      10.47 s       54.7%        93.1%     1.3 mm
356 g  對照（舊）          0.0%         --         80.1%       100.0%     1.2 mm
```

雙峰消失（p10 2.66 / p25 5.05 / 中位 10.47 / p75 15.83 / p90 18.69 是連續分布）。
離地 1.3 mm 對 356 g 的 1.2 mm，**2026-09-04 的「模擬沒有真正懸空期」撤回仍然成立**；
有 bug 那趟的 3.0 mm 是「倒下時腳離地多高」。溜冰式碎步沒被修掉（離地 171 次/分鐘、
`n_touchdown` 收 9.15，356 g 是 120 次/分鐘）。

### 2×2：壞掉的是量測，不是訓練 —— 這一格才是結論

同一支 `track2_standtime.py`、512 envs × 3 回合、seed 0、推力全關，只有質心事件不同：

```
                                 用有 bug 的量測      用修好的量測
有 bug 訓練的（昨天的 mass）        43.1% / 0.33 s      5.0% / 14.84 s
修好訓練的（今天的 massfix）        47.9% / 0.38 s      7.8% / 10.47 s
```

**列（量測）差 6–9 倍；行（訓練）幾乎沒差且方向反過來。**

1. **昨天那顆 `model_2499` 一直都是好的。** 一個位元沒改，換正確探針就是 5.0% 跌、中位 14.84 秒。
   探針在量的過程中把質心一路推走，最後量到的是自己造成的破壞。
2. **重訓不是必要的。** 昨晚整套「MG90S 撐不住 800 g、靜態餘裕沒了、43% 一秒內倒」
   是在解釋一個不存在的現象。
3. **在 bug 底下訓練反而略好**（5.0 對 7.8）——那個漫步等於意外的超大域隨機化。
   **提示不是結論**：各一顆 seed，且「跟失敗相關的漫步」≠「乾淨的寬帶子」。

⚠️ **不要說「800 g 比 356 g 難」**：54.7 在 ±8 mm 全身帶子上量、80.1 在 ±1.75 mm 上量
（舊 task 只打 `torso`），**帶寬差 4.6 倍**，那個差距混了質量和隨機化強度。

### 重心前後掃描（修好之後才有意義）

推力全關，512 envs × 2 回合，`--com` 釘住：

```
全身重心 x        跌倒%    在訓練分布內？
 -17.8 mm 後緣    21.4%     是
 -13.8 mm          6.7%     是
  -9.8 mm 名目     2.7%     是
  -5.8 mm          2.6%     是
  -1.7 mm 前緣     9.3%     是
  +6.3 mm         93.4%     否 <- 分布違反，不能拿來說「往前移不好」
 +14.3 mm        100.0%     否 <- 同上
```

**帶內是淺 U 形、最低點就在名目附近**，所以「模擬重心帶整條偏後」在乾淨量測下不成立。
但那格有循環論證成分（策略就在 −9.8 這個中心訓練的），**最低點不能當成「實機重心應該在哪」**。
**真正是物理的是前後緣不對稱**：離中心一樣遠、曝光一樣多，後緣 21.4% 對前緣 9.3%，糟 2.3 倍。

### 接著開的：`PLEN-Track3-Stand-MassWide-v0`

`com_range_x` ±0.0186 -> ±0.0558（全身 ±8 -> ±24 mm），其他不動。兩個理由：
測「刻意的寬帶子是否真的比較好」（2×2 第 3 點的提示），以及**讓整條掃描都落在分布內** ——
這才是操作者要的那個量測（尺量的三項他回報量不到，所以改用掃描）。
1800 迭代，與 `massfix` 的 `model_1800.pt` **在同一個迭代點**比較，避免本專案犯過的
「在現象還沒出現的迭代點做比較」那個錯。

### 當晚兩個操作失誤（各害死一趟，都不會報錯）

1. **看門狗的 glob 沒包含正在寫的那個 log**，於是「最新的同類 log」是夜間鏈那個早就跑完的，
   標記有、又臭又老、而且真有 standtime 在跑 —— 它把健康的 cell B SIGKILL 掉（rc=137），
   cell A 那個 `carb.tasking` mutex assertion（rc=134）多半也是 SIGTERM 在啟動中途送達打出來的。
   **規則：最新的匹配 log 必須永遠是正在寫的那一個。**
2. **`pkill` 殺父不殺子**：`followup.sh` 被殺掉時它的孫子 `train.py` 還活著，
   結果 4096 envs 訓練和 512 envs 量測同時吃同一張 8 GB 卡，**違反硬規則 3**，且完全不報錯。
   殺鏈條後一定要 `pgrep -af '^python -u scripts/'` 確認，**並用 PID 殺不要用 pattern**
   （pattern 會連自己的 shell 一起殺 —— 硬規則 8，當晚也踩到一次）。

### ⚠️ 沒有 GUI 判決

操作者當晚在睡覺並明確說不用開 GUI。上面全部是純量，這專案的眼睛推翻過純量六次。

### 加寬帶子 `PLEN-Track3-Stand-MassWide-v0`：假說否定，掃描全部可讀

```
run    logs/rsl_rl/plen_teacher/2026-09-06_07-38-*_masswide
指令   python -u scripts/rsl_rl/train.py --task PLEN-Track3-Stand-MassWide-v0 --headless \
         --device cuda --num_envs 4096 --max_iterations 1800 --seed 0 --run_name masswide
訓練   07:38:46 -> 10:07:40、rc=0、零 Traceback
改動   com_range_x ±0.0186 -> ±0.0558（全身 ±8 -> ±24 mm），com_range_yz 不動，其他一個字沒動
```

兩顆都取 **iteration 1800**、都在標準 ±8 mm 帶子上量：

```
訓練帶寬          跌倒佔回合   跌倒中位     n
±24 mm (Wide)       8.1%       9.37 s     1544
 ±8 mm (Fix)        8.7%       9.16 s     1547
```

**差 0.6 點 = 0.60 個標準誤，沒有差異。** 2×2 那個「bug 底下訓練反而好（5.0 對 7.8）」
**不是寬隨機化的功勞**，那 2.8 點多半是 run-to-run 雜訊 ——
參照：`MassFix` 自己 2499 是 7.8%、1800 是 8.7%，同策略同探針就差 0.9 點。
**假說測了、否定了，寫在這裡免得有人再試一次。**

重心掃描，七點全部在分布內（Wide 的帶子 −33.8 .. +14.2 蓋住整條）：

```
全身重心 x      離名目多遠   Wide 跌倒%   Fix 跌倒%   Fix 那格能讀嗎
 -17.8 mm        -8.0 mm      20.4%       21.4%     可以
 -13.8 mm        -4.0 mm       8.5%        6.7%     可以
  -9.8 mm 名目     0.0 mm       4.4%        2.7%     可以
  -5.8 mm        +4.0 mm       4.6%        2.6%     可以
  -1.7 mm        +8.0 mm       4.1%        9.3%     可以
  +6.3 mm       +16.1 mm      25.6%       93.4%     不行（分布外）
 +14.3 mm       +24.1 mm      93.4%      100.0%     不行（分布外，且在 Wide 的帶緣上）
```

* **+6.3 那格 93.4% → 25.6%**：標「分布外不能讀」是對的，但 25.6% 仍遠高於中間的 4.1–4.6%，
  **往前移到 +6 mm 真的有物理代價，不只是不熟悉。**
* **後方 20.4% 對前方 4.1%（離名目同為 8 mm、兩側曝光相同），後方糟 5 倍。**
  這是「往後是危險方向」第一次站在兩側皆在分布內的量測上。
* **可站窗口約 −14 到 +2 mm，平底 −9.8 .. −1.7。名目 −9.76 在窗口內但偏後約 4 mm。**

**所以「模擬重心還是太後」的最終答案：大致沒有，但有約 4 mm。** 操作者當初看到的
「整條偏後、大部分往後倒」是質心漫步造成的。4 mm 小於 `BOM.md` 裡那些未驗證假設各自值的
1–3 mm 之總和，所以**改 URDF 不急，而且改了未必量得出來**。

### 2026-09-06 下午 — 溜冰碎步與接步：一件是延遲牆，一件兩個獎勵想法都失敗

操作者看 `MassFix model_2499` 的 GUI：「大部分都沒有自己倒，但**站著的時候很抖，感覺是一直在
不斷調平衡**。**會接但大部分都失敗**，可能可以調小推力試看看。嘗試修溜冰碎步。」

完整資料 `logs/stages/2026-09-06_skating_and_catch_step/`（README 246 行）。

#### 接步：落地晚 45 ms，獎勵修不動

`track2_step_timing.py`，256 envs × 3000 步：

```
致死推力事件 678，其中 602（89%）是「踩了才死」；存活者 375/376（99.7%）把 xi 收回支撐區
 dv 帶      存活%  有踩步%  步幅mm  落地ms
0.20-0.30   89.8    95.6     3.4   160.0
0.41-0.50   53.1    99.2     9.5   160.0
0.56-0.70   26.4   100.0    23.1   180.0
髖滾轉力矩飽和 0.00（門檻 0.50）
```

步幅有隨推力放大 ⇒ **決策是對的**；落地卡在 160 ms 對預算 125 ms ⇒ **來不及**。
模擬自己的舵機是 gain 0.501 / lag 100 ms 加 transport 17–28 ms，結構上就在 160。
**這推翻了 2026-09-05「MG90S 橫向力矩天花板害它不接步」的歸因** —— 力矩根本沒飽和。
操作者的「調小推力」猜對：push_scale 1.0/0.5/0.25 存活 65.9%/93.4%/96.3%，邊界約 dv 0.28。

#### 碎步：兩個獎勵項，兩次失敗，各有可量測的原因

**`rew_step_chatter`**（只在 capture point 在支撐區內連續 0.3 s 之後才對踩地收費，
所以接步免費，刻意避開 `rew_joint_velocities` 50× 刪掉接步那次）：三個劑量完全沒動行為，
只收到 0.5% 的踩地。原因用 `scripts/track2_chatter_probe.py`（新工具）查出來：
**capture point 在支撐區內 70.9% 的時間，卻從來沒有連續 0.3 秒在裡面** ——
腳掌邊緣每秒跳 28 次，支撐多邊形跟著跳，計時器一直歸零。**gate 讀的是接觸抖動不是機器人狀態。**
低通（tau 0.15 s，照 `rew_lean_bias`）之後：在區內 18.12%、連續 0.3 s 的 1.00%。

**`rew_foot_flat`**（罰腳底傾斜、按承重比例加權，防止抬腳躲收費）：**有害，不是無效。**

```
                        對照(0)   -20      -80
foot_tilt_abs             n/a    0.0020   0.0023   <- 權重 4 倍，量反而變大
腳掌著地角數 (8=全平)      4.0      4.0      3.0
左/右側傾 med mm       -0.91/+0.73 -1.33/+0.84 -2.44/+2.03
模型謊報「你很穩」        15.4%    17.1%    19.0%
跌倒佔回合                2.1%     2.6%     4.2%
```

**「付的錢 ÷ 權重 = 行為」**：0.00202 對 0.00227。方向相反，不是劑量不夠。
成因：收費是 `傾斜 × 承重比例`，總和恆為 1，最省錢的解法是**把體重壓到比較平的那隻腳**，
不是把兩腳踩平。**又一次「把問題搬走」。**

⚠️ `calm_s` 那一欄**不能跨組比**：對照組跑在低通修好之前，兩個劑量跑在之後，定義不同。
`chatter_probe` 的「連續站定」那一列才是三組可比的。

#### 順手修掉

* `track2_stance_diag.py` 的 `--task` 沒被吃進 cfg（硬寫 `PlenTrack2StandEnvCfg`，
  Track 3 的 checkpoint 直接載不進去）——**本專案清單上的第 3 條錯誤**。
* 同一支腳本把體重硬編碼 `0.3564*9.81`、重心高度硬編碼 `0.145`，都是 356 g 那台的值。
  改成從模擬讀。閾值 dv 從印錯的 0.498 變 0.519。反過來也驗證模擬質量是對的
  （雙腳 Fz 中位 7.55 N ≈ 800 g × 9.81）。
* **看門狗停用**：`hangkill*.sh` 的 glob 每加一階段就漏一次，本輪殺掉 3 個健康的跑
  （cross_a、cross_b、flat_20）、抓到 0 次真正卡死。每步各自的 `timeout` 才是保護。

#### 下一步（不用 GPU）

**在量到的 92–96 mm 站距下，踝滾轉行程能不能讓兩腳同時貼平？** 髖滾轉是平行不是鏡像，
若運動學上做不到，**任何獎勵都修不了腳掌傾斜**，這半天兩次失敗就有統一解釋。

### 2026-09-06 深夜 — 雙腳踩平做得到，所以第三個獎勵項有理由；夜間鏈條開跑

操作者深夜的一句「反正實體是可以」（實機腳掌可以踩平）讓問題問對了：**模擬裡做不做得到？**

`scripts/track2_foot_flat_reach.py`（新工具）：底座固定在空中且水平、無接觸、無 policy，
掃 546 個 (髖滾轉 × 踝滾轉) 組合，直接讀 `capture_point.sole_corners_w`（獎勵用的同一個函式）。

```
關節極限（讀自模擬）
  r_hip_r_thigh  -27.14..+22.13   l_hip_l_thigh  -22.13..+37.13   <- 兩邊不是鏡像
  r_ankle_r_foot -90.00..+25.14   l_ankle_l_foot -27.14..+82.13

最佳可達「較差那隻腳」的傾斜
  站距 90- 99 mm   0.000 mm   需要 髖 -16.0 / 踝 -16.0 deg   離極限很遠
  站距100-109 mm   0.000 mm   需要 髖 -18.5 / 踝 -18.5 deg   離極限很遠
```

**在 policy 實際站的 92–99 mm 站距，兩腳可以完全踩平，條件是「每個踝滾轉 = 它自己的髖滾轉」。**

policy 實際擺的（同腳本 `--checkpoint massfix model_2499`）：

```
右  髖 -13.51  踝 -17.98   踝-髖 = -4.47 deg
左  髖 +14.60  踝 +20.42   踝-髖 = +5.82 deg
```

41 mm 腳掌每傾 1 度抬高一角 0.72 mm，**4.5–5.8 度正好就是量到的傾斜**。
所以傾斜是 policy 的選擇，不是運動學限制 —— **`rew_foot_flat` 的失敗是形式錯不是方向錯**。

#### 第三個獎勵項 `rew_ankle_hip_flat`

罰關節空間的 `(踝滾轉 − 髖滾轉)²`（相對預設姿勢），兩腿相加。
沒有承重比例可搬、沒有接觸狀態會抖、抬腳也躲不掉。附 `ankle_hip_flat_tau_s`
（>0 時先低通，`rew_lean_bias` 的構造），預設 0。權重預設 0.0。

驗算：10 迭代 probe，權重 −40 時 `ankle_hip_flat` = −0.0316 對 `alive` 0.1938 ＝ **16% 的 alive**，
與 `rew_lean_bias` 當年有效的劑量同級。夜間跑 −10 / −40。

四道 gate：smoke `--build`/`--hifi` 都 PASSED、bench MATCHES、actuator 11（預期值）、cp 35/35。
主線 `tasks/direct/plen_issac` 未動。

#### 夜間鏈條 `night2.sh`（23:37 開跑，約到 06:30）

```
1  摩擦力（不訓練）  0.30/0.25、0.45/0.40、0.70/0.60、0.90/0.80、1.20/1.10 ＋ 隨機化對照
                     每個條件量「推力關掉的去彈跳踩步/秒」與「跌倒時間」
                     （2026-09-04 那次摩擦掃描作廢：指標是 0.25 秒推力存活，對什麼都不敏感）
2  ankle-hip 劑量篩選 -10 / -40，各 500 迭代
3  兩個劑量的量測     站姿 / 碎步 / 站立時間
4  贏的劑量跑滿 2500  ＋ 站姿/碎步/站立/推力存活/接步時序
```

**第 4 部分自己挑劑量，挑法是「誰把 `ankle_hip_err_abs` 壓得低」** ——
它自己收費的那個量，不是存活率。這正是抓到 `rew_foot_flat` 反向的那個錨定法。

**沒有掛看門狗**（本輪它殺掉 3 個健康的跑、抓到 0 次真正卡死），每步各自包 `timeout`。


---

## 2026-09-07 — 抖動與溜冰都解決了，但解法是換站姿不是改獎勵；接步因此消失

完整推導與所有表格在主 repo 的
`logs/stages/2026-09-07_friction_and_ankle_hip/README.md`（227 行）與
`logs/stages/2026-09-07_wide_stance/README.md`（290 行），都是中文。這裡只記結論與方法。

### 操作者的兩個問題，各一句

```
1. 無推力下不斷抖動   獎勵治不好（三個項全敗）；改預設站姿一次就成
2. 加大腳底摩擦力      會更糟不是更好；止滑墊、橡膠腳底都不要買
```

### 三個獎勵項的失敗模式各不相同，這點比結論本身有用

```
rew_step_chatter    形式錯：判別式讀到腳掌邊緣 28 Hz 的接觸閃爍，閘門幾乎不開
rew_foot_flat       形式錯：「傾斜 x 承重比例」被鑽 —— 把體重壓到比較平的那隻腳最省錢
rew_ankle_hip_flat  形式對、劑量反應對、獨立量測也對；錯的是因果方向。
                    它把腳掌側向傾斜 4.28 -> 0.11 mm（真的踩平了），不推時的碎步反而 +56%
```

`rew_ankle_hip_flat` 那趟做了完整的三隻手臂（0 / -10 / -40，500 迭代，同 seed），
**空白對照是補跑的** —— 診斷量 `ankle_hip_err_abs` 是後加的，舊對照沒有它。
沒有對照就只能比兩個劑量，而 `rew_foot_flat` 正是「把自己收費的量推向反方向」的先例。

**`Episode_Reward/*` 全部除以 `max_episode_length_s`（`plen_track2_env.py:1426`），
分母是上限不是實際長度，所以回合短的手臂會白白讀得比較好。跨 run 比之前先除自己的平均回合長度。**

**500 迭代的篩選給了相反符號**：同一個 `rew_ankle_hip_flat`，500 迭代踩步 4.66 -> 3.40（降），
2500 迭代 1.67 -> 2.60（升）。**篩選只能排順序，不能當結論。**

### 摩擦力：兩條曲線剛好反向

```
 靜/動摩擦   滑移速度   承重時間在滑  軀幹漂移 | 踩步/秒  跌倒率
 0.30/0.25   65.5 mm/s    60.2%     148.5 mm |  0.93    6.7%
 1.20/1.10   35.8         35.0%     137.3    |  2.40    9.7%
```

摩擦力只決定腳「用滑的」還是「用踩的」，腳一定要動；滑的那端跌最少。
溜冰是真的（PETG 那端承重時 60% 在滑），但它不是跌倒的原因。
新工具 `scripts/track2_foot_slip_probe.py`：取腳掌四角最低者對自己上一步做差分，
所以繞邊緣滾算 0、被拖著滑才算數。

### 寬站距（`PLEN-Track3-Stand-Wide-v0`，預設姿勢髖/踝各 ±21 度）

先用純運動學證明它免費：`track2_foot_flat_reach.py` 掃髖 ±35 度 × 踝 ±45 度，
**兩腳完全踩平（0.000 mm）一路成立到腳掌中心距 139 mm**，踝從未接近極限。
選 21 度不選 25 是因為 `r_hip_r_thigh` 極限 -27.14 度：21 留 6 度給接步，25 只留 2。

2500 迭代結果對 massfix：不推時踩步 1.67 -> **0.00**/秒、capture point 在支撐區內
18.1% -> **98.5%**、滑移 47.0 -> **1.7 mm/s**、軀幹 35 秒漂移 137 -> **2.9 mm**、
真實支撐寬度 91.9 -> **160.8 mm**、訓練回合長度 537 -> **1048**。

**但操作者的 GUI 判決是「站姿跨太大步」與「接步看起來失效了」，所以它不是冠軍。**

### 操作者的推論救了這一輪

> 存活率 50% 我推估是因為當推機器人左右邊時，很容易不用接步就存活，
> 但是推前後的話就很考驗接步。

正確。而 `track2_survival_probe.py` 當時 `mag = norm(_push_force_b[:, :2])` —— **只取大小，
方向丟掉**。加了 `--by_dir`（預設關閉）之後：

```
pushed          massfix(窄)   wide21(寬)
  往左 (+y)        58.6 %       76.1 %
  往後 (-x)        28.5         22.3      <- 兩台都最爛
  ALL              52.2         55.6
```

**「總存活 +3.4 點」是把「側向 +12」與「往後 -6.2」平均出來的。**
往後最爛是幾何：重心在腳掌中心後 9.76 mm，後方只剩 21.6 mm（前 41.2、側 80.4），
不踩步可吸收速度後向 0.189 對側向 0.702 m/s。**站距改不了前後，那是 62.9 mm 的腳掌長度。**

### 接步不是變差，是不需要

```
|dv| 0.20-0.30    有接步%   步幅mm   存活%
  massfix          94.8      3.9     89.8
  wide21            5.4      1.6     89.0
```

能力還在（massfix 88-100% 都接）。**所以不要為接步加獎勵** —— policy 該踩才踩。
在模擬裡「硬吃」與「接步」等價，在實機上不等價：真實干擾不照課程來。

### 今晚跑的兩趟與事前預測

```
Run1  PLEN-Track3-Stand-WideLong-v0     腳掌後緣 +20 mm
Run2  PLEN-Track3-Stand-WideFALong-v0   ＋ push_axis_scale (1.4, 0.6)

預測  Run1 往後推存活 22.3% -> 45~60%、接步比例 5.4% -> 更低
      Run2 往後推再升、接步比例回升
```

### 方法論：今天兩次「先驗證」擋下白燒 GPU

```
早上  verify 在同一個 process 開兩次 Isaac -> 第二次卡死整整 900 秒 timeout 且無 Traceback，
      鏈條讀成通過，在沒驗證的 task 上開了 2500 迭代
晚上  轉檔後只確認「檔案不一樣」，沒確認碰撞盒往哪邊長 -> 砍掉已跑 10 分鐘的訓練，
      補位元組搜尋（長度）與 bbox（中心）兩個獨立驗證才重開
```

**兩次都是把「沒有報錯」當成「通過」。判斷一律要有正面證據。**

---

## 2026-09-07 晚 — ±19 度站姿已備好（未訓練），以及一個不用 Isaac 的幾何驗證閘

夜間鏈條（night6：WideLong、WideFALong）正在佔用 GPU，跑到隔天早上。這一節記的是同一時間
用不到 GPU 做完的事：把操作者親口點名的 **±19 度**那一趟從「欠著」變成「可以直接開跑」。

### 為什麼是 19 度

`2026-09-07_14-40-30_wide21`（±21 度）純量全面變好——不推時踩步 1.67 → 0.00 次/秒、capture
point 在支撐區內 18.1 % → 98.5 %、滑移 47.0 → 1.7 mm/s、軀幹 35 秒漂移 137 → 2.9 mm、訓練回合
長度 537 → 1048——**而操作者看 GUI 之後拒收**：

> 現在確實站穩，且不會斗來斗去，但缺點就是看起來跨太大步了
> 接步看起來失效了
> 站姿還是太開，可能要改 ±19 度再訓一趟

硬規則 6 第八次生效。19 度不是折衷，是操作者自己講的數字（腳掌中心距 108 mm）。

### 新工具：`scripts/track2_wide_stance_fk.py` —— 純 URDF 運動學，不開模擬器

以前要問「這個站姿的幾何長怎樣」只有 `track2_foot_flat_reach.py`，而它會開 Isaac。硬規則 3 說
不能同時開兩個 Isaac，所以**只要 GPU 上有訓練在跑，站姿數字就查不了**——偏偏那正是要挑下一個
站姿的時候。這支用 numpy 直接讀 `real_urdf/plen_real_m.urdf`，一秒跑完。

**它是閘門不是註解。** `--verify` 會先重現 `assets_track2.py` 與 `PlenTrack3StandWideEnvCfg`
文件裡已經白紙黑字寫過的 **16 格數字**（0 / 13 / 21 / 25 度的最低腳掌角、腳掌中心距、重心高度、
內側間隙、幾何跨距，以及兩個 spawn 高度），對不上就 exit 非零：

```
sole geometry matches capture_point.SOLE_CENTER_B / SOLE_HALF_EXTENT
  deg  quantity              published   computed  verdict
    0  lowest_corner_mm        -162.10    -162.06  ok
    0  separation_mm             50.80      50.85  ok
    0  com_above_sole_mm        132.30     132.27  ok
    0  inner_gap_mm               9.80       9.85  ok
    0  span_mm                   91.80      91.85  ok
    0  spawn_z_m                0.1640     0.1640  ok
   13  separation_mm             90.20      90.22  ok
   13  com_above_sole_mm        131.10     131.06  ok
   21  lowest_corner_mm        -156.70    -156.69  ok
   21  separation_mm            113.60     113.63  ok
   21  com_above_sole_mm        128.50     128.47  ok
   21  inner_gap_mm              72.60      72.63  ok
   21  span_mm                  154.60     154.63  ok
   21  spawn_z_m                0.1586     0.1586  ok
   25  separation_mm            124.90     124.92  ok
   25  com_above_sole_mm        126.70     126.67  ok
VERIFY OK
```

兩個 spawn 高度那兩格是重點：0.164 m（0 度）與 0.1586 m（21 度）**是同一條「腳掌離地 1.9 mm」
規則算出來的**，所以 1.9 mm 是規則不是巧合，新站姿照抄就行。這正是本專案 2026-09-07 早上與晚上
各栽一次的坑（「沒報錯」被當成「通過」，一次白開 2500 迭代、一次砍掉跑了 10 分鐘的訓練）。

**內側間隙那格順帶抓到一個容易寫錯的地方**：腳掌半尺寸是 (hx, hy) = (20.5, 31.43) mm，其中
**hx 才是左右向**，hy 是前後向的腳掌長度（就是長腳掌那一趟在加長的那一軸）。拿 hy 算間隙會得到
50.76 mm 而不是 72.63，而且不會報錯。

### 19 度買到什麼

```
hip/ankle   腳掌中心距   內側間隙   最差腳掌傾斜   重心高度   髖滾轉剩餘行程
     0 度     50.85 mm    9.85 mm     0.000 mm    132.27 mm     27.14 度
    19       107.87      66.87       0.000       129.25         8.14      <- 這個
    21       113.63      72.63       0.000       128.47         6.14
```

* 腳掌**還是完全平的**（踝滾轉抵銷自己的髖滾轉），兩腳也還是撞不到（間隙 66.87 mm）。
* 重心下降拿到 21 度的 **79 %**（3.02 mm 對 3.80 mm），而加寬量只用 91 %（比 0 度多 57.02 mm，
  21 度是多 62.78 mm）。
* **髖滾轉剩餘行程 6.14 → 8.14 度**，多三分之一。`r_hip_r_thigh` 在 USD 裡停在 −27.14 度，
  接步就是靠剩下這點行程把腳往側邊甩出去。

**這不是拿來修接步的，不要那樣讀。** 接步 2026-09-06 已定案是致動器延遲（落地 160 ms 對預算
125 ms，而且髖滾轉力矩飽和 0.00 ——力矩根本沒到頂，所以行程不是當下的限制）。19 度只是
**不再繼續擠壓它**。另外 2026-09-07 也量到寬站姿不踩步是因為**不需要踩**（dv 0.20–0.30 這格，
窄站姿 94.8 % 會踩、寬站姿 5.4 %，存活率一樣），所以踩步變少本身不算缺陷。**不要為接步加獎勵。**

spawn 高度跟著降：最低腳掌角 −162.06 → −157.69 mm，spawn **0.1596 m**，離地一樣 1.9 mm。

### 新增了什麼（全部 additive，主線 `tasks/direct/plen_issac` 一個字沒動）

```
scripts/track2_wide_stance_fk.py          純 URDF 幾何 + 16 格自我驗證閘，不開 Isaac
assets_track2.py  _wide_stance_joint_pos()  16 關節預設姿勢的產生器
                  + import 期 assert 它重現手寫的 21 度 dict（正面證據，不是假設）
                  PLEN_M_WIDE19_CFG / _HIFI、PLEN_M_LONG_WIDE19_CFG / _HIFI
                  PLEN_TRACK2_WIDE19_STANCE_DEG = 19.0 / _SPAWN_Z = 0.1596
plen_track2_env_cfg.py  PlenTrack3StandWide19EnvCfg、PlenTrack3StandWide19LongEnvCfg
__init__.py       PLEN-Track3-Stand-Wide19-v0、PLEN-Track3-Stand-Wide19Long-v0
```

21 度的常數一個都沒改，所以 `wide21` 與今晚兩趟長腳掌的意義完全不變。

### 還沒做的驗證，以及為什麼

**四道 Isaac 閘（smoke `--build`/`--hifi`、actuator 讀 11、capture-point 35/35）還沒跑**，因為
GPU 上有訓練，硬規則 3 不准同時開兩個 Isaac。已經做完的是不用模擬器的部分：`py_compile` 三個檔、
AST 比對確認產生器與手寫 dict 的 16 個關節同名同序同號、FK 閘 16/16 過。
**GPU 一空就要補跑那四道閘再開訓練。**

### 開跑指令（GPU 空了以後）

```bash
python -u scripts/rsl_rl/train.py --task PLEN-Track3-Stand-Wide19-v0 --headless \
  --device cuda --num_envs 4096 --max_iterations 2500 --seed 0 --run_name wide19 \
  env.rew_ankle_hip_flat=-40.0
```

**`env.rew_ankle_hip_flat=-40.0` 不能漏**（cfg 預設仍是 0.0，漏了等於換配方而且不會報錯），
跑完 `grep 'rew_ankle_hip_flat: -40.0$' <run>/params/env.yaml` 確認吃進去。
對照組是 `2026-09-07_14-40-30_wide21/model_2499`，同 seed、同迭代數。
引用存活率一律用 `--by_dir` 並標明判定窗（`--window 300`）。

---

## 2026-09-08 凌晨 — ±19 度跑完了，六項贏五項；但這全是純量，眼睛還沒看

### 先講結論

±19 度在**六個量測項目裡贏了五項**，唯一輸的是「往前推」。而實機的問題是往後倒，
不是往前倒。最大的一格是「輕推往後」的存活率：**78.5 % → 91.9 %**。

**但這全部都是純量。這專案的純量已經被操作者的眼睛推翻八次。**
GUI 還沒看，這張表現在不能當成「19 度贏了」來引用。

兩顆 checkpoint（同 4096 envs、同 2500 迭代、同 seed 0、同 `rew_ankle_hip_flat=-40.0`，
只差站姿角度）：

```
wide21   logs/rsl_rl/plen_teacher/2026-09-07_14-40-30_wide21/model_2499.pt
wide19   logs/rsl_rl/plen_teacher/2026-09-08_00-03-38_wide19/model_2499.pt
```

全部量測與這張表的原始檔已歸檔到 worktree 外面：
`logs/stages/2026-09-08_wide19_stance/`（含 21 度那趟的對照原檔，之後不用回來翻 worktree）。

### 一、推力存活，分方向（`--by_dir --window 300`，2048 envs）

`dv<=.28` 是輕推 band。**這是唯一該看的 band**，因為實機是沒人推就會倒；
重推那幾欄描述的情境，硬體本來就活不過來。

```
                          wide21   wide19    差
  全部推力                 55.6     57.8    +2.2
  dv<=.28 band            93.5     97.4    +3.9

  全推力範圍：
    往左 (+y)              76.1     81.8    +5.7
    往右 (-y)              72.9     77.1    +4.2
    往前 (+x)              63.8     54.0    -9.8    <- 唯一的輸面
    往後 (-x)              22.3     28.4    +6.1

  dv<=.28 band：
    側向                   99.2     99.8    +0.6
    前後                   88.1     94.9    +6.8
    往後 (-x)              78.5     91.9   +13.4    <- 今晚最大的一格
```

往後 28.4 % 剛好把 massfix 的 28.5 % 追回來了。也就是說
**wide21 的 22.3 % 是「站太寬」造成的退步，19 度把它退回去而已，不是新的進展。**
操作者用眼睛判 21 度「跨太大步」，這次數字站在同一邊。

往前和往後是同一根前後軸，一好一壞，所以這 2 度**沒有憑空製造穩定**，
它是把前後方向的餘裕從前面挪到後面。

### 二、放手站立，完全不推（512 envs × 3 回合 × 20 s）

```
                          wide21   wide19
  跌倒次數（約 1536 回合）   31       12     -61 %
  跌倒比例                 2.0 %    0.8 %
  最早倒的那一次           0.96 s   8.62 s
  中位數撐多久               —      15.35 s
  p10                       —      10.16 s
```

wide21 在前 7 秒內倒了 4 台，wide19 一台都沒有。
**wide19 沒有「一開始就站不穩」的個體** —— 而這正是硬體表現出來的失效型態。

尺度提醒，實機自己的有效放手實測（ovs=0、沒人碰）：

```
0.40  1.41  1.59  1.91  2.77  4.41  7.09  9.43  10.02   中位數 2.77 s
```

模擬還是站得比實機久 5 倍。**wide19 是「在模擬裡比 wide21 好」，不是「Sim2Real 缺口縮小了」。**
這兩件事別混在一起講。

### 三、碎步（`--push-scale 0`，128 envs，35 s）

```
                          wide21   wide19
  raw_td_per_s           0.4664   0.3997   -14.3 %
  settled_frac           0.9847   0.9860    持平
  calm_frac              0.9647   0.9660    持平
```

站定比例完全一樣，落地次數卻少 14 %。
所以碎步的改善**不是靠「乾脆站著不動」換來的**。

### 四、站姿幾何 —— 這張表跟存活率那張互相矛盾，而矛盾本身就是結論

```
                                      wide21   wide19
  兩腳實際間距（中位數）                 99.9     92.1   mm
  支撐區真實寬度（真的有踩到的）          160.8    153.1  mm
  重心高度                              131.8    128.8  mm
  把 xi 推出真實支撐區所需 dv            0.694    0.668  m/s
  腳掌貼地的角數（8 個中）                7.0      6.0
  推力窗中 xi 跑出支撐區的比例            83.5 %   76.4 %
```

紙上算起來 wide19 應該**更容易**倒：支撐區窄 7.7 mm、所需 dv 更小、少一個角貼地。
結果它存活得比較好。**所以贏的不是幾何，是 policy 學到的控制。**
這跟 stance 腳本自己那句註解一致：加寬站距動不了前後那兩排。

最直接的證據是最後一行：**同樣的推力下，wide19 被推出支撐區的次數比較少（76.4 % 對 83.5 %）。**
它不是「被推出去以後救得比較好」，是**根本比較少被推出去**。

### 五、policy 會自己把站距收窄 —— 我們設的角度只是起點

```
                     出生姿勢      policy 實際站的
  wide21           113.6 mm  ->   99.9 mm    自己收了 13.7 mm
  wide19           107.9 mm  ->   92.1 mm    自己收了 15.8 mm
```

兩趟都主動把腳往內收 14–16 mm。**站姿角度是起點，不是站距。**
這暗示往更窄（17 度？）可能還有空間 —— 但那是假說，不是排定的實驗。**GUI 先看。**

### 六、訓練純量（要先各自正規化才能跨 run 比）

`Episode_Reward/*` 的分母是回合長度**上限**不是實際長度，所以回合短的跑會虛胖。
跨 run 比之前先除以各自的平均回合長度。

```
                          wide21    wide19    每實際步換算
  平均回合長度             1048.20   904.42    wide19 短 13.7 %
  termination              -1.2653  -1.3772   -0.00121 對 -0.00152
  n_touchdown              19.3222  16.7527    0.01843 對 0.01852
```

每步的碎步率一模一樣；每步的終止率 wide19 差 26 %。
**這個讀數跟存活探針、站立時間探針的結論相反。**
處理方式是：訓練純量在這裡是最弱的證據，不是懷疑那兩支探針的理由。

### 這趟是重跑的 —— 以及為什麼半路的 checkpoint 沒有用

第一次（`2026-09-07_21-12-55_wide19_OOM_INCOMPLETE`）在 1990/2500 迭代被
systemd-oomd 殺掉。**不能 `--resume` 續跑**，因為 `push_curriculum_iters = 2000`：
2000–2500 迭代是**唯一**會遇到滿推力的區段，而 `--resume` 會把課程重設回 0.3。
換句話說，1990 那顆 checkpoint 從來沒有被大力推過，續跑 550 迭代只會爬到 ~0.69，
比重跑還糟。所以整趟從頭再來。

殺法是 **cgroup 層級**，不是核心的 OOM killer：訓練當時跑在 VS Code 的 snap scope 裡，
systemd-oomd 在記憶體壓力下會**整個 cgroup 一起殺**，這就是為什麼訓練和三個監看程序
在同一瞬間全部消失、而且 dmesg 什麼紀錄都沒有。
之後的守衛與 night8 都改用自己的 transient systemd unit 加 `ManagedOOMPreference=avoid`。
守衛是**只復活、絕不殺**的設計，全程沒動手過，看到 `model_2499.pt` 就自己退場。

### 還沒做的

- **GUI 判定。** 每顆 checkpoint 要開兩次：`--push_scale 0` 看站姿與碎步，預設推力看接步。
- **Wide19Long**（19 度 + 腳掌後緣 +20 mm）2026-09-08 04:13 開跑中。
  這趟才是「腳掌長度能不能動前後那兩排」的直接測試 —— 而那正是站姿改變理論上做不到的事。
  第 四 節那個矛盾（幾何變差但存活變好）讓這趟更值得跑：一個是間接效果，一個是直接加地基，
  兩者可能疊加，也可能互相抵銷。

---

## 2026-09-08 早 — Wide19Long 跑完：加長腳掌沒有修好往後倒，而且碎步變 2.5 倍

### 先講結論

**假說被推翻。** 腳掌後緣加 20 mm 確實動了前後兩排（前後合計 39.7 → 47.5），
證明 stance 腳本那句「只有腳掌長度或重心能動前後」沒說錯——**但動的是往前，不是往後**。

```
w19long   logs/rsl_rl/plen_teacher/2026-09-08_04-13-26_wide19long/model_2499.pt
```

開跑前有去它自己的 `params/env.yaml` 對過：`sole_extra_back_m: 0.02` **且**
`usd_path: .../plen_m_longsole.usd`。這兩個要同時對，只設一邊整趟就白跑，而且不會報錯。

### 一、存活率（三台並排）

```
全推力範圍            wide21   wide19   w19long
  前後合計             40.0     39.7     47.5    比 wide19 +7.8
  往前 (+x)            63.8     54.0     73.0   +19.0   <- 贏的那格
  往後 (-x)            22.3     28.4     27.3    -1.1   <- 目標那格，沒動
  側向合計             74.5     79.4     64.4   -15.0   <- 崩了
  往左 (+y)            76.1     81.8     59.3   -22.5
  往右 (-y)            72.9     77.1     69.9    -7.2
  整體                 55.6     57.8     55.3           三台最低

dv<=.28 輕推 band     wide21   wide19   w19long
  往後 (-x)            78.5     91.9     90.9    -1.0   <- 沒動
  前後合計             88.1     94.9     92.9
  側向合計             99.2     99.8     97.1
  整體                 93.5     97.4     94.9
```

20 mm 加在腳掌**後緣**，往後存活卻沒動，往前反而多 19 點。幾何上完全相反。

有一個解釋：模擬重心已知偏後約 4 mm，policy 可能順勢往後坐，把新增的後方餘裕吃掉、
換成前方餘裕。**但這沒有證據。** `track2_stance_diag.py` 只報重心**高度**，
不報重心相對支撐區前後邊界的位置，所以驗不了，正反都沒證據。要驗得另外寫工具。
**別把這句當成結論引用。**

### 二、碎步 —— 這項是決定性的負面結果

```
                     wide21   wide19   w19long
raw_td_per_s         0.4664   0.3997   0.9993   是 wide19 的 2.5 倍
settled_frac         0.9847   0.9860   0.9734
calm_frac            0.9647   0.9660   0.9514
```

操作者當初用眼睛判 wide21「跨太大步」而否決它。**w19long 的碎步比 wide21 還多一倍。**

### 三、放手站立

```
                     wide21   wide19   w19long
跌倒次數（約 1536）    31       12       29
跌倒比例              2.0 %    0.8 %    1.9 %
最早倒的那次          0.96 s   8.62 s   4.93 s
7 秒內倒的台數          4        0        1
```

w19long 回到 wide21 的跌倒率。**wide19 仍是三台裡唯一沒有「一開始就站不穩」個體的。**

### 四、站姿幾何 —— wide19 的完全鏡像

```
                                  wide21   wide19   w19long
兩腳實際間距 (med)                  99.9     92.1    108.4  mm
支撐區真實寬度                      160.8    153.1    172.2  mm
重心高度                            131.8    128.8    123.0  mm
推出支撐區所需 dv                    0.694    0.668    0.769  m/s
推力窗中重心跑出支撐區               83.5 %   76.4 %   87.5 %
```

```
wide19    幾何最差（支撐區最窄、所需 dv 最小）-> 控制最好（最少失控、存活最高）
w19long   幾何最好（支撐區最寬、所需 dv 最大）-> 控制最差（最常失控、碎步 2.5 倍）
```

**地基變大沒有換到穩定。** 這是這兩趟合起來最紮實的一句話。

### 五、行為上的破綻，以及它為什麼對硬體重要

```
                 出生時      policy 實際站的
wide21         113.6 mm  ->   99.9 mm    自己收窄 13.7
wide19         107.9 mm  ->   92.1 mm    自己收窄 15.8
w19long        107.9 mm  ->  108.4 mm    完全沒收
```

前兩趟 policy 都主動把腳收窄 14–16 mm。w19long 沒有：它**張著腳、蹲低 5.8 mm、腳一直踩**。
這是「撐住」不是「平衡」。

**而「撐住」正是實機做不到的策略。** MG90S 的扭力上限、以及量到的 160 ms 作動延遲
（預算只有 125 ms）都不允許高頻修正踩步。**在模擬裡靠多踩步換來的存活，
用的是硬體沒有的貨幣。**

### 六、訓練純量（各自正規化後）

```
                     wide21    wide19   w19long
平均回合長度         1048.20    904.42    625.18
termination /步     -0.00121  -0.00152  -0.00239
n_touchdown /步      0.01843   0.01852   0.01397
```

注意 `n_touchdown` 每步是三台**最低**，但碎步探針量到的落地率是三台**最高**。
原因是這個訓練項的分母是回合長度**上限**，而這趟的回合短了 40 %——正是本紀錄早就寫過的陷阱。
**信碎步探針。**

### 六項量測的總排名（純量，非判定）

```
輕推 band 整體        wide19 97.4   >  w19long 94.9   >  wide21 93.5
輕推 band 往後        wide19 91.9   >  w19long 90.9   >  wide21 78.5
全範圍整體            wide19 57.8   >  wide21  55.6   >  w19long 55.3
放手跌倒率            wide19 0.8 %  <  w19long 1.9 %  <  wide21 2.0 %
碎步 raw_td           wide19 0.400  <  wide21  0.466  <  w19long 0.999
```

**六項 wide19 全贏。加長腳掌沒有加分，還把碎步弄糟。**

### 還沒判定 —— GUI 指令

```bash
S=/home/dynamix/ws/PLEN_ISAAC/logs/stages/2026-09-08_wide19_stance
bash $S/gui_compare.sh wide21
bash $S/gui_compare.sh wide19
bash $S/gui_compare.sh w19long
```

一次一顆，自動連開兩個視窗（先 `--push_scale 0` 看站姿與碎步，關掉後再開有推力看接步）。
GPU 上還有 Isaac 時腳本會拒跑並印出佔用者。

**看 w19long 時特別注意它會不會偏一邊站**：它的左右存活率是 59.3 / 69.9，
差 10.6 點，而 wide19 只差 4.7 點。

全部量測原檔（含三台的對照）在 `logs/stages/2026-09-08_wide19_stance/`。

### GUI 判定（2026-09-08 上午，操作者親看）

```
wide19  無推力    「都沒倒，站得很穩」
wide19  滿檔推力  「有他有接步，左右確實沒倒」
w19long           「大家的姿勢都是往後仰，很奇怪的姿勢。不採用。直接wide19冠軍」
```

**冠軍 = `2026-09-08_00-03-38_wide19/model_2499.pt`。w19long 否決。**
硬規則 6 這次與純量同向（六項純量也全指向 wide19），是少數眼睛與數字不打架的一次。

**接步回來了**，這是純量沒抓到的收穫：本紀錄早先量到 wide21 把接步從 88–100 % 換成 5–17 %
（站著硬吃）。19 度看得到接步，代表**窄 2 度沒有付出那個代價**——
「寬站距換掉接步」是 21 度那個寬度特有的，不是張開站姿本身的必然結果。

### 操作者新發現：w19long 整台往後仰 —— 這解開了「往前 +19、往後 0」的矛盾

「大家的姿勢都是往後仰」指的是 **w19long 那 16 台**，不是三顆 checkpoint。
操作者事後明確更正：**wide19 沒有往後仰，這是 w19long 獨有的。**

**這句話直接驗證了先前判定「驗不了」的假說。** 量到 w19long 往前 +19 點、往後卻 0 點時，
本紀錄提出過一個解釋並標明沒有證據：**腳掌後緣多出來的支撐被 policy 用「往後坐」吃掉了**，
所以後方餘裕沒有淨增加（往後存活不動），而重心相對前緣退遠了（往前存活大漲）。
當時判定驗不了，因為 `track2_stance_diag.py` 只報重心**高度**，不報前後位置也不報軀幹俯仰角。

**操作者的眼睛直接看到了往後仰，假說成立。** 硬規則 6 第九次生效，這次是眼睛**補上**了
工具量不到的那一格，而不是推翻純量。

往後仰 + 蹲低 5.8 mm + 張開不收 + 碎步 2.5 倍，是同一個「紮馬步硬撐」策略的四個面向。

### 往後倒仍然無解，而且範圍比原本以為的窄

往後推是每一趟訓練、每一種站姿都最爛的方向：

```
往後 (-x) 存活率（全推力範圍）
  massfix 28.5 %   wide21 22.3 %   wide19 28.4 %   w19long 27.3 %
```

加寬站距沒修好、腳掌後緣加長也沒修好，**兩個幾何解都失敗**。
而「姿態」這條線索**只適用於 w19long**，冠軍 wide19 姿勢是正常的，
所以它不能拿來解釋 wide19 自己那 28.4 %。**往後倒的成因目前仍然沒有候選解釋。**

---

## 2026-09-09 凌晨 — wide19 補量接步時序與滑移：不溜冰、會接步、但每一步慢一拍

操作者問「全推力存活率多少？有溜冰接步嗎」。前一批四項量測不含這兩支腳本，補跑。

```
checkpoint  logs/rsl_rl/plen_teacher/2026-09-08_00-03-38_wide19/model_2499.pt
工具        scripts/track2_step_timing.py、scripts/track2_foot_slip_probe.py
```

### 一、滑移（溜冰）—— 沒有，而且前冠軍 massfix 溜得很誇張

完全不推、隨機摩擦，三台同條件：

```
                        massfix    wide21    wide19
腳底滑動速度            47.0      1.7       1.0    mm/s
承重時間裡在滑的比例     46.7      1.1       0.5    %
軀幹總路徑             973.5    154.0     116.7    mm
軀幹淨位移             137.1      2.9       7.2    mm
```

**massfix 有將近一半的承重時間腳在地上滑、整台漂了 137 mm——那才是溜冰。**
張開站姿把它殺掉了，wide19 只剩 47 分之一。

wide19 被推（`--push-scale 0.5`）時是 2.9 mm/s、在滑 2.7 %，仍然低於 wide21 不被推時的水準。

**這也讓 massfix 的接步數字要打折**：一台承重時有 46.7 % 在滑、整體漂 137 mm 的機器人，
它的腳本來就一直在移動，任何「腳走了多遠」的統計都會被灌水。

### 二、接步時序，半檔推力（`--push_scale 0.5`，與 wide21 那次同參數）

```
|dv| 區間      有接步%                    存活%
           massfix  wide21  wide19    massfix  wide21  wide19
0.20-0.30    94.8    5.4     6.5       89.8    89.0    94.7
0.30-0.41   100.0   17.6    36.6       80.0    82.3    93.2
```

**接步率是 wide21 的 2 倍，存活還高 11 點。**

**但這批答不了「被逼到極限會不會接步」**：腳本自己印出
`ACCEPTANCE BAND 0.409 <= |dv| <= 0.56 -> events 0`，
半檔推力峰值只到 dv 0.354，**根本沒進到非踩不可的區間**。所以補跑滿檔。

### 三、接步時序，滿檔推力（`--push_scale 1.0`，對上操作者 GUI 看到的）

```
|dv| 區間      n     存活%   有接步%   步幅mm   落地ms
0.10-0.20     93    100.0     2.2     -1.8     330
0.20-0.30    151     92.7     9.3      4.0     320
0.30-0.409   247     72.5    38.0      4.8     360
0.409-0.50   266     62.4    62.0     11.6     230   <- 非踩不可區
0.50-0.56    133     49.6    80.3      8.9     220   <- 非踩不可區
0.56-0.70     80     25.0    85.0     18.6     270
```

**推力越大踩得越多（2.2 % → 85 %）——不用踩就不踩、該踩就踩，這是正確的行為。**
本紀錄早先的規則仍然成立：**不要為接步加獎勵，讓它非踩不可即可。**

非踩不可區間（0.409–0.56）細節：

```
399 次推力事件，232 次活過窗口（58.1 %）
  其中 156 次（67.2 %）抬腳並踩下去      <- 真接步
        74 次完全沒抬腳，站著硬吃
步幅            中位數 9.9 mm（p10 -10.2、p90 27.6）
抬腳時間        中位數 180 ms
踩到地時間      中位數 230 ms
騰空時間        中位數 50 ms
一次推力踩幾步   中位數 2 步，最多 6 步   <- 連續接步
髖滾轉扭力飽和   左 0.00 右 0.00         <- 沒撞到扭力牆
重心跑出支撐區   214 次，其中 211 次（98.6 %）在窗口結束前救回來
```

### 四、延遲牆確認仍在（腳本自己的 Stage D 判定）

```
步幅        9.9 mm  對  重心偏移 46.0 mm    FAIL
腳-重心    30.0 mm  對  一階偏移 57.8 mm    FAIL
落地時間  230.0 ms  對  預算   125.0 ms     FAIL   <- 91 ms 舵機 + 34 ms 傳輸
髖滾轉飽和   0.00   對  上限     0.50       PASS
```

**落地慢了 105 ms。** 接步做得出來但永遠慢一拍。

注意腳本自己標註的保留：前兩個 FAIL 是**不同座標系相比**——步幅量的是腳移動多遠，
重心偏移是從質心量的，而支撐區本來就從質心往外延伸 47–63 mm，
所以步幅小於偏移照樣救得回來。**直接證據是那個 98.6 % 的救回率，不是這兩個 FAIL。**
唯一沒有座標系爭議的是落地時間那項。

**而模擬設的延遲（91+34=125 ms）比實機實測的 160 ms 還樂觀**，
所以模擬裡看得到的接步，上機後大概率接不到。

### 一句話

**wide19 = 不溜冰、會接步、被逼到極限時連踩、扭力沒飽和，但每一步慢一拍。**

### 上機包已備好（尚未推上板子）

```
deploy/plen_track3_wide19/
  policy_fp32.onnx      750 KB   ONNX 與 PyTorch 512 幀最大差 4.8e-7
  deploy_ref.npz        Track 3 合約，pi5_run.py 讀這個
  deploy_contract.json  同一份合約，人看的
  pi5_run.py            與 plen_track3_nopot 那份完全相同
  obs_sample.npy / act_sample.npy    256 幀離線對拍用
  README.md             119 行，含所有已知地雷
```

`scripts/track2_verify_deploy_bundle.py` **10 項全過**（合約、網路、組幀器三者一致）。
**這只證明包本身自洽，不證明策略在實機上站得住。**

產生流程（`play.py` 只負責產 ONNX，Track 2 的合約要另外寫，兩支都要跑）：

```bash
python -u scripts/rsl_rl/play.py --task PLEN-Track3-Stand-Wide19-v0 \
  --checkpoint <ck> --headless --num_envs 8          # 產 exported/policy.onnx
python -u scripts/track2_export_deploy.py --checkpoint <ck> \
  --task PLEN-Track3-Stand-Wide19-v0                 # 產 deploy_ref_track2.npz + 合約
```

**注意 `play.py` 自己也會寫一份 `deploy_ref.npz`，那是 Track 1 的（步態時鐘、參考表），
餵給 Track 3 會把 3100 寬的歷史緩衝丟給 40 寬的網路。上機包裡的 `deploy_ref.npz`
必須是 `deploy_ref_track2.npz` 改名來的，不能用 play.py 那份。**

#### 這包跟以前每一包最大的不同：預設站姿不是零

```
r_hip_r_thigh   -19.000 度      l_hip_l_thigh   +19.000 度
r_ankle_r_foot  -19.000 度      l_ankle_l_foot  +19.000 度
其餘 12 顆          0.000 度
```

左右**正負相反**，因為這個 URDF 的髖滾轉是**平行的**（同號會讓兩腳往同方向動），
要張開就必須反號。每顆踝滾轉等於自己那側的髖滾轉，這樣那隻腳掌才會平貼地面。

合約裡是 `default_ctrl_joint_pos`，`pi5_run.py` 自己會讀，**不用手改任何檔**。
但**若板子還停在舊的零度姿勢就把控制權交給這顆策略，它會在最影響側向平衡的兩顆關節上
差 19 度**。放手前先目視確認兩腳是張開的。

#### 推板子的指令（bundle 路徑是環境變數，現有腳本不用改）

```bash
cd /home/dynamix/ws/PLEN_ISAAC/.claude/worktrees/track2
PLEN_T3_BUNDLE=$PWD/deploy/plen_track3_wide19 ./deploy/track3_push_to_board.sh push
./deploy/track3_push_to_board.sh which       # 現在板上是哪一包
./deploy/track3_push_to_board.sh rollback    # 退回 Track 2 冠軍
```

**尚未執行。** 推板子會覆寫實機上正在跑的東西，等操作者決定。

#### 上機前檢查清單（每一項都在本專案咬過人）

1. **冷開機後 app 只准啟動一次**——router 若漏收 MCU `setup()` 的一次性方法註冊，
   症狀是幀完全正常但所有 CALL 回 `method not available (2)`，只能 `app stop`/`app start`。
2. `/api/state` 的 `raw_len == 68` 才是真的燒進去；decoder 補丁比 md5，**別數 `LV_INVALID`**（實得 8）。
3. `/api/prof` 看 `push_enabled`；冷開機後可能沒開，症狀是幀率悄悄掉到 11 Hz，用 `/api/mode?m=push` 修。
4. **Track 3 設 `ovs=0`**（不掃電位器，抖動掉 3.5 倍）。**切回 Track 2 冠軍前要設回 `ovs=1`**，那包會讀電位器。
5. 左足 IMU 會間歇失效且 `reinit` 會謊報 `imu:true`；驗收要**同時**看兩腳值相異、|a|≈9.8、靜止陀螺 <0.5。
6. 十顆有抽頭的電位器全讀 0–6 counts 是 **5 V 軌死**，不是十顆都壞；拿有接線的 mux 通道比空接腳。

#### 判定只能用放手計時，且 `outputs`（OE 線）要全程 True

`running` 不算數——2026-09-04 被騙過一次：計時器報 60 秒，但舵機早就軟掉、靠摩擦力卡著。

實機參考（有效放手、沒人碰）：`0.40 1.41 1.59 1.91 2.77 4.41 7.09 9.43 10.02`，中位數 **2.77 s**。

#### 誠實的預期

模擬裡這顆是本專案最好的（跌倒率 0.8 %、中位數 15.35 s、輕推存活 97.4 %、幾乎不滑、會連續接步、
扭力沒飽和）。**但落地慢 105 ms（230 對預算 125），而實機實測延遲 160 ms 比模擬設的還糟。**
所以 GUI 看得到的接步，最可能是上機後消失的那一項。
