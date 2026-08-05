# Track 2 handoff — READ THIS FIRST

Rewritten 2026-07-24. Single entry point for the next session. Machine facts (pids, GPU occupancy,
disk) go stale — re-check them.

**State: T2-P1 (18 DOF) is DONE and GUI-passed. D15 (catch-step under push) has now FAILED its GUI
gate FOUR times across four training runs — the original impulse fix, a reward-effort-forgiveness +
`push_step` displacement reward, a `push_step_vel` foot-velocity reward, and an impulse reduction to
+-0.30. Every variant lands the same "stiffen + ~12 mm weight-shift + ride it out", never a catch-step,
and push survival has started REGRESSING. Reward-shaping is exhausted; the next move is structural.
The user has asked for a fresh agent to redesign the approach — the self-contained brief is
`TRACK2_CATCHSTEP_BRIEF.md`. Full evidence: `TRACK2_LOG.md` entries 2026-07-24 and 2026-07-25.**

Reading order: this file → `TRACK2_LOG.md` (dated journal; the last three entries are the ones that
matter) → `TRACK2_PLAN.md` §Amendments A1 (the D15 decision) → `TRACK2_PHASE1_DESIGN.md`.
`TRACK2_PLAN.md` is append-only: record deviations in `TRACK2_LOG.md`, never by rewriting the plan.

---

## 0. Hard rules (do not violate)

1. **Additive-only.** Zero edits to main-line files (`tasks/direct/plen_issac/`, `PLAN.md`,
   `HANDOFF.md`, or `scripts/` other than the four `track2_*` scripts). Track 2 lives in
   `tasks/direct/plen_track2/`.
2. **No GPU run without explicit user go**, and never two Isaac apps at once (an Isaac app is
   ~3–4 GB; a 4096-env run holds ~4.7 GB of an 8 GB card and ~9 GB of 14 GB RAM). Running two has
   twice killed a session — once by OOM, once by a PhysX sim-view clash.
3. **Do not commit, do not push.** The user commits at milestones and pushes manually.
4. **GUI is the verdict, not the scalars.** This has now overturned a scalar-based "pass" twice.
   Every phase ends with a non-headless run on `DISPLAY=:0` and a user verdict.
5. **Never `--resume` across a dim change.** Track 2 is action 18 / obs 80 / state 144 and is
   incompatible with every main-line checkpoint. Within Track 2 the dims have never changed, so
   warm-starting from a Track 2 checkpoint is legal and has been used.
6. **Open-loop velocity numbers are inadmissible** (falling contaminates them). Use survival counts
   and the probes below.

## 1. Environment (the TMPDIR trap is real)

```bash
source ~/miniforge3/etc/profile.d/conda.sh && conda activate env_isaaclab
export TMPDIR=~/pip_tmp OMNI_KIT_ACCEPT_EULA=Y LD_LIBRARY_PATH=~/isaac_compat_libs:$LD_LIBRARY_PATH
cd /home/dynamix/ws/PLEN_ISAAC/.claude/worktrees/track2
export PYTHONPATH=$PWD/source/PLEN_ISSAC:$PYTHONPATH     # REQUIRED — the editable install points
                                                          # at the MAIN checkout; without this you
                                                          # silently train main-line code
```

`python -u` is **required** for every Isaac script — buffered stdout is swallowed at teardown and a
silent exit 0 looks exactly like a silent failure.

## 2. What is waiting for you: train the D15 catch-step fix

`model_4650` (the trained D15 run) got the GUI verdict *"still hasn't learned; some fall while
standing, some fall while walking, no catch-step."* Three causes were diagnosed and all three are
already fixed in code (`TRACK2_LOG.md` 2026-07-24 has the full reasoning):

1. **Recovery was un-penalised but never paid.** A catch-step still cost action-rate / joint-vel /
   joint-acc effort, so stiffening and leaning was cheaper. Now those four effort terms are forgiven
   in-window **and** a new `push_step` reward pays for outward foot displacement
   (`rew_push_step = 40.0`, `push_step_outward_deadzone = 0.035`).
2. **Standing envs physically could not step.** `_standing_mask()` froze the gait phase and amp was
   0, so a stand-commanded robot's target was `default + action_scale*action` — a whole catch-step
   from ±0.25 rad of residual with no clock. Now the freeze is suspended and amp floored at
   `push_stand_recovery_amp = 0.6` inside a recovery window.
3. **Impulse magnitude** (`velocity_range` ±0.35 m/s) was left alone ON PURPOSE, so the reward fix
   can be judged by itself. Raise it to ±0.6 only if catch-steps still fail *after* confirming the
   reward change, never at the same time.

**CPU gate first (~3 min, safe any time):**
```bash
timeout 900 python -u scripts/track2_smoke.py --build --num_envs 4 --steps 5 --device cpu
# last line must be: SMOKE PASSED -- all checks green
```

**Then, with user go, warm-start from the D15 run's peak:**
```bash
nohup python -u scripts/rsl_rl/train.py --task PLEN-Track2-Flat-v0 --headless --device cuda \
  --num_envs 4096 --max_iterations 4000 --seed 0 \
  --resume --load_run 2026-07-24_00-55-20 --checkpoint model_4650.pt \
  > ~/isaac_logs/train_t2_p4_catchstep.log 2>&1 &
```
Immediately verify the run's own `params/`: `action_space: 18, observation_space: 80,
state_space: 144` in `env.yaml` (anything else = stale main-line code, kill it) and that
`rew_push_step: 40.0` / `push_stand_recovery_amp: 0.6` are present.

**4096 envs is mandatory.** At 1024 the task hits a false plateau (`mean_cmd_scale` stuck ~0.43);
this cost a whole 6000-iteration run. See `TRACK2_LOG.md` 2026-07-21.

## 3. How to judge it — the ONLY acceptance test that counts

A1 is explicit that reward curves are not evidence for D15. Watch `Episode_Reward/push_step` to
confirm the term is firing at all, then run the kinematic probe and compare against the recorded
pre-fix numbers:

```bash
python -u scripts/track2_push_recovery_probe.py --checkpoint <abs.pt> --dv 0.2 --num_envs 64 --device cuda
python -u scripts/track2_push_recovery_probe.py --checkpoint <abs.pt> --dv 0.3 --num_envs 64 --device cuda
```

| baseline to beat | dv | survival | lateral_step_m | torso_lean_deg |
|---|---|---|---|---|
| pre-D15 (v3 `model_1800`) | 0.2 | 0.719 | 0.0094 | 9.18 |
| D15 v1 (`model_4650`) — **GUI FAILED** | 0.2 | 0.828 | 0.0120 | 11.12 |
| D15 v1 (`model_4650`) — **GUI FAILED** | 0.3 | 0.609 | 0.0092 | 10.90 |

`lateral_step_m` 0.012 was *statistically* better and *visually nothing*. Treat a result under
~0.03 m as another failure however good the survival number looks, and confirm with the GUI before
declaring anything.

Finish with a GUI run and capture the user's verdict verbatim into `TRACK2_LOG.md`:
```bash
DISPLAY=:0 python -u scripts/rsl_rl/play.py --task PLEN-Track2-Flat-v0 --num_envs 16 \
  --device cuda --checkpoint /abs/path/to/model_N.pt
```
**`--checkpoint` takes an ABSOLUTE PATH**, not a bare filename (`play.py:158` feeds it straight to
`retrieve_file_path`), and `--load_run` is ignored entirely when `--checkpoint` is given.

Note `play.py` uses the env's default command distribution: `cmd_scale(0.75) * U(0, 0.05)`, so ~13%
of envs are commanded to STAND (standing still is correct for them) and most others walk far below
target speed. For a full-speed view use the probe instead:
```bash
python -u scripts/track2_residual_ab_probe.py --checkpoint <abs.pt> --mode full --gui \
  --num_envs 16 --steps 30000 --cmd_vx 0.04 --no_push --device cuda
```

## 3b. Sim2real — the robot walks hung up, but not the way the sim does (2026-07-27)

The main line put the champion on the real robot: it walks hung up (1.57 s cycle vs the sim's 1.58,
zero watchdog trips, a 3 min soak at 17867 steps) but the operator's verdict is that **the gait is
not the complete one the sim produces**. Everything measured about that gap — bench system-ID vs
the env's assumptions, the transport-latency tail against the measured 50-70 ms cliff, the
observation gap from joints that have no encoder, and the fact that a 16-channel PCA9685 cannot
drive 18 joints — is written up in **`TRACK2_SIM2REAL.md`**, together with what to change in
`actuators_hifi.py` before T2-P2 trains and in what order to do it.

**Headline findings so far, all measured on 2026-07-27:**

1. **A joint limit in the URDF that the hardware does not have.** `l_hip_l_thigh` is capped at
   +0.150 rad (`r_hip_r_thigh` at −0.150) while the policy commands +0.714/−0.749 and the real joint
   travels ±0.6 rad (hand-measured, both stops). The sim spends **96–100 % of every step at full
   torque against that wall**. The champion learned to balance against a stop that does not exist.
   **Change spec (±0.55 rad, runtime-override and URDF routes, quantified acceptance numbers) is in
   `TRACK2_SIM2REAL.md` (1e) — deliberately not applied, apply it in one pass here.**
2. **The accelerometer observation is an order of magnitude off, and saturated on hardware.** Sim
   torso accel z spans −80.5..125.1 m/s²; the robot's spans 8.84..11.98. Three of four foot-accel
   axes sit on the ±2 g rail **while hung up with no ground contact**. Cheapest next move is an
   accel-ablation in sim before any retraining (`TRACK2_SIM2REAL.md` 6.8).
3. **Commands match, responses do not.** Hung-up sim vs robot at the same command: mean command span
   0.890 vs 0.845 rad, period 1.57 vs 1.59 s — but mean `pos/cmd` is 0.77 in sim and 1.19 on the
   robot. Nothing in the sim's actuator chain can overshoot; the real servo rings on arrival.

Read it before launching T2-P2: four of its parameters (`deadband_rad`, `zoh_period_steps`,
`quantization_rad`, and the delay distribution) are now known to be wrong against the hardware that
exists today, and `zoh_period_steps` is wrong specifically because the firmware changed on
2026-07-27 (PWM 50 -> 100 Hz, all twelve channels written every tick, now the compile-time default).

## 4. Settled facts — do not re-derive any of these

- **Dims**: action 18, policy obs 80 (`3+2+9 + 3*18 + 12`), privileged 64, state 144. The smoke test
  re-derives these from the joint lists; never hardcode them.
- **Action order is frozen** (D2 / `deploy_ref.npz` v2 contract): 12 legs then 6 arms, exactly
  `CTRL_JOINT_NAMES`. Never reorder.
- **The residual action space is sound — the concern was tested and refuted.** A/B probe: with the
  policy zeroed (reference only) BOTH checkpoints got **0% survival** and ~0 travel. The open-loop
  reference cannot even stand, so the policy is doing load-bearing balance work; the gait is not
  reference playback. Keep `residual_mode = True`. (`TRACK2_LOG.md` 2026-07-22.)
- **The reference drives the arms correctly** — verified three ways (table dump, runtime target,
  runtime joint angle). At `ref_arm_swing_amp` 0.12 the shoulders swung a real but near-invisible
  9.9°; it is now **0.3**, which **exceeds D12's 0.15 rad naturalness gate** — that gate must be
  re-stated or the value re-lowered before D12 is signed off.
- **Reference foot lift is only 9.9 mm** (measured, base pinned at 0.16 m). Foot clearance is
  nonetheless learnable with the current shaping: the 12-DOF baseline reached 0.011–0.023 with
  identical parameters, and the D15 impulse run reached 0.019–0.038.
- **`entropy_coef` must scale with action count.** 0.002 on 18 actions (vs the baseline's 0.001 on
  12) made `Policy/mean_noise_std` *grow* 0.27→0.45 and destroyed every downstream metric. It is now
  **0.0007** (= 0.001 × 12/18). Do not retune this again — it is solved, and it was NOT the thing
  limiting walking performance.
- **The old persistent push was itself a major drag.** `push_robot_and_track` held its force for the
  whole 2–5 s interval — 0.2 N on 0.36 kg = 0.057 g = permanently walking on a 3.3° side-slope.
  Replacing it with an occasional impulse pushed scalars past the 12-DOF baseline and finally moved
  foot clearance (6.9×). It is the likely source of v2/v3's undiagnosed late-training decay.
- **`scripts/list_envs.py` cannot list PLEN ids** (it filters on `"Template-"`). Use
  `scripts/track2_smoke.py`.
- **12-DOF baseline for all A/B**: `PLEN_ISAAC/logs/stages/stage2_walking_v2/` (tfevents) and
  `~/isaac_logs/train_v10_residual.log` (stdout). Its `mean_cmd_scale` peaks ~0.82 and ends 0.759 —
  so **0.85 is not a reachable gate**; anything near 0.78+ is baseline-class. Do NOT use
  `logs/stages/phase8_student_ft_v3/` as a baseline (that is the main-line champion fine-tune).

## 5. Files (all untracked — the user commits)

| Path | Role |
|---|---|
| `source/.../tasks/direct/plen_track2/` | The Track 2 package. `plen_track2_env.py`, `plen_track2_env_cfg.py`, `assets_track2.py`, `actuators_hifi.py`, `agents/`, `mdp/`. |
| `scripts/track2_smoke.py` | The CPU gate. `--build` instantiates and steps the env; `--hifi` covers T2-P2. |
| `scripts/track2_residual_ab_probe.py` | Residual A/B + general eval harness. `--mode full/A/B`, `--gui`, `--pin_air <h>` (hold the base in the air to inspect the reference without the falling artifact), `--arm_amp` (eval-only swing override), `--cmd_vx`, `--no_push`. |
| `scripts/track2_push_recovery_probe.py` | **The D15 acceptance test.** Controlled lateral impulse on a walking robot; reports `lateral_step_m`, `torso_lean_deg`, survival, settle time. |
| `scripts/track2_arm_fk_probe.py` | Static FK measurement of the arm-swing signs. Re-run only after a URDF/USD change. |
| `TRACK2_LOG.md` | Dated journal. The authoritative record — read the last three entries first. |

## 6. Where the phases stand

- **T2-P0 scaffold** — done.
- **T2-P1 18 DOF** — **done, GUI-passed** on `2026-07-23_17-46-59/model_1800.pt` (user: *"arms swing,
  feet lift, gait is acceptable"*).
- **T2-P2 hi-fi MG90S** — code done and CPU-gated (29/29), **never trained**. Owes one CPU gate
  before its GPU launch: the explicit-PD ringing probe (`[PROBE:*]` lines, `--build` vs `--hifi`),
  run one Isaac app at a time. Recipe in `TRACK2_PHASE2_DESIGN.md`. May warm-start.
- **T2-P4 D15 catch-step** — **BLOCKED after four GUI-failed training runs.** Impulse fix, then a
  displacement `push_step` reward + effort forgiveness, then a `push_step_vel` foot-velocity reward,
  then an impulse cut to +-0.30 — all failed the same way (no catch-step; ~12 mm step, ~12 deg lean),
  and dv-0.2 survival regressed 0.83 -> 0.72 -> 0.63. Reward-shaping is exhausted. **Next step is a
  structural redesign, briefed for a fresh agent in `TRACK2_CATCHSTEP_BRIEF.md`.** See `TRACK2_LOG.md`
  2026-07-24 / 2026-07-25. Code currently carries `push_step_vel = 20.0` and `velocity_range +-0.30`
  (untracked); the redesign may want to revert `push_step_vel` given the survival regression.
- **T2-P3 terrain (5–15° slopes, friction, rough)** — not started. `PLEN-Track2-Terrain-v0` raises
  `NotImplementedError`. Note the phase order was inverted in practice: D15 landed before T2-P3
  because the user asked for it.
- **T2-P5..P7** (distill / PPO FT / export) — not started.
