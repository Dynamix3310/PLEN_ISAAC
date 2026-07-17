# Session handoff — read this first

> **⚠️ STOP — 2026-07-16 (late): the root-cause theory below is REFUTED.** The pre-registered
> control probe (Probe B at the OLD kd=0.05) **PASSED** — knee amp_ratio 0.950, peak |q̇| 5.3–7.0
> rad/s, rms 0.03 rad, torque-saturation duty **0.000 on all 12 joints**. Per this file's own stop
> condition, that kills the plant-limit theory: `effort_limit/Kd` only caps speed under stall-level
> load, and an airborne swing needs ~0.01 Nm ≪ 0.18. The damping fix (0.017 / DR (0.7,1.3)) was
> briefly applied out of order by an interrupted session and has been **REVERTED** (0.05 /
> (0.5,1.5)); **no training was launched**. The sections "THE ROOT CAUSE" and "THE FIX" below are
> historical record only — do not execute them. The static knee is a learning/landscape problem;
> the pre-registered fallback branch applies: **Path B (residual action space, §4 below — its spec
> survives) is the recommended next lever, pending user go.** Full refutation write-up + probe
> table: `NOTES_INSTALL.md` § "knee-speed plant-limit theory REFUTED". New tools/telemetry:
> `pd_track_probe.py` (validated), `Episode_Reward/knee_abs_err` env metric,
> `action_reach_probe.py` (rollout stats unreliable, see its header).

> **✅ SOLVED (2026-07-17): v10 Path B WALKS FORWARD — USER GUI VERDICT.** First real net forward
> travel of the project (v1–v9 marched in place). Run `2026-07-16_23-18-37`, from scratch, 6000
> iters, `model_5999.pt`; archived **`logs/stages/stage2_walking_v2/`** (main checkout — README
> there has the full mechanism, telemetry, replay + deployment notes). Milestone committed on the
> worktree branch and ff-merged to master (user pushes manually). Key mechanism:
> `residual_mode=True` → target = default + amp_eff·ref(phase) + 0.25·action (zero action = track
> the reference; policy learns corrections only), after the plant-limit theory was refuted by its
> own control probe. **Replay rule: v10+ checkpoints need `residual_mode=True`; pre-v10 need
> False; never --resume across the flag. Probe scripts force False internally.** Final telemetry:
> forward_progress 4–6× v9's best all second half (peak 0.120), knee_abs_err 0.034 (knee tracks),
> cmd_scale equilibrium ~0.76. Next candidates: cmd curriculum toward 1.0 / speed range up, DR
> ramp-back toward Table IV (mass/COM/push), ep_len consolidation (late-run ~780), then Phase 7
> student distillation per PLAN.md.

Last updated **2026-07-16**. Phase 6, **stage 2 ("make the robot walk FORWARD")**. Balance and
foot-lift are solved; forward translation was blocked on a STATIC KNEE (previous session, v6→v9).
**This session found the root cause by pure arithmetic (no GPU) and independently re-verified it
with a Plan agent.** No code was changed and nothing was trained this session — that is the next
model's job. Deep history: `NOTES_INSTALL.md`, `PLAN.md` (11-phase roadmap), `GUI_GUIDE.md`.
Auto-memory: `~/.claude/projects/-home-dynamix-ws-PLEN-ISAAC/memory/MEMORY.md` (read
`phase-status-plen.md`, `open-loop-probe-falling-artifact.md`).

---

## TL;DR — where we are

- **Stage 1 (balance): SOLVED & archived.** Servo damping Kd 0.6→0.05 (was saturating the 0.18 Nm cap).
- **Stage 2 foot-lift: SOLVED (2026-07-12).** Alternating single-leg stance, GUI-verified. `model_6498`.
- **Stage 2 FORWARD TRAVEL: blocker ROOT-CAUSED this session, fix not yet applied.** Nine
  reward/reference attempts (v1–v9) all marched in place. The v6→v9 session GUI-diagnosed a STATIC
  KNEE (policy only moves the ankle). **This session found why: the knee reference demands more
  angular speed than the actuator model can physically deliver — a hard plant limit, not a reward
  problem.** Same failure class as stage-1's Kd=0.6. **No amount of reward tuning can fix this.**
  Full arithmetic below. **This is the #1 thing to do next: apply the fix, run the two cheap
  validation probes, report the numbers to the user, get a go, then retrain.**

## THE ROOT CAUSE (confirmed twice independently — do not re-litigate, just fix it)

PhysX's implicit position-drive actuator applies `τ = clamp(Kp·(target − q) − Kd·q̇, ±effort_limit)`.
Once the drive saturates, the torque available to keep accelerating drops to zero at a **terminal
speed = effort_limit / Kd** — a hard ceiling on how fast a joint can move, independent of how far
the target has moved ahead of it. `assets/plen.py`'s own comment already documents this formula (it's
exactly how stage-1's Kd=0.6 bug was diagnosed and fixed to 0.05).

At the current `damping=0.05` (`assets/plen.py:62`) and `effort_limit_sim=0.18` (`assets/plen.py:53`):
**max sustainable joint speed = 0.18 / 0.05 = 3.6 rad/s**, dropping to **2.4 rad/s** at the worst
case of the actuator-gain domain randomization (`damping_distribution_params=(0.5,1.5)`,
`plen_issac_env_cfg.py:87`).

The reference gait (`_build_gait_ref_table`, `plen_issac_env.py:147`, built from
`motions/46_Walk_Forward.json` with the current `ref_sagittal_gain=1.4`, `ref_ankle_pushoff=0.15`,
`ref_hip_yaw_amp=0.15`, URDF-clamped) was rebuilt and measured exactly this session (Python, 160
samples over the 1.58 s cycle — reproduced independently by a Plan agent from the raw keyframes,
numbers match to 2 decimal places):

| joint | peak-to-peak amplitude | **peak required speed** |
|---|---|---|
| **knee** (`l/r_knee_shin`) | ±0.88 rad | **4.89 / 5.97 rad/s** (still 4.27 at `ref_sagittal_gain=1.0`, i.e. the UNAMPLIFIED official reference) |
| hip pitch (`l/r_thigh_knee`) | ±0.83 rad | 3.43 / 3.46 rad/s |
| ankle pitch (`l/r_shin_ankle`) | ±0.65 rad | 2.97 rad/s |
| hip yaw / rolls | ≤0.49 rad | ≤1.4 rad/s |

**The knee demands 4.9–6.0 rad/s. The plant ceiling is 2.4–3.6 rad/s. The knee reference is 1.4–2.5×
faster than the actuator can ever move it, in EVERY configuration ever trained (even at gain 1.0,
before any of v6–v9's amplification).** Ankle demand (2.97) is always feasible. Hip demand (3.43) is
feasible only in envs sampling damping DR below ~0.94. **This exactly predicts the GUI symptom**:
ankle moves (feasible), hip half-moves (marginal, DR-dependent), knee stays static (infeasible
everywhere). v9's reward re-referencing (`|q−ref|` instead of `|q−default|`) correctly removed the
force that *penalized* knee motion — and the knee still didn't move, because reward shape was never
the constraint. **This is a plant/dynamics problem, structurally identical to stage-1's Kd bug.**

A Plan agent independently re-derived all of this from the raw JSON and PhysX drive equations and
additionally checked the fix for solver-stability subtleties — see "The fix" below, which folds in
its corrections (the DR range and the stability analysis are agent-refined, not just the original
session's guess).

**Secondary, weaker barrier (don't fix first, but be aware of it):** the policy's action space is
`target = 0.25·action + default_pose` (`plen_issac_env.py:282`, `action_scale=0.25`). Even once the
plant is fixed, sustaining the knee's ±0.88 rad swing needs `|action| ≈ 3.5` — far outside the
explored region at the policy's current noise std (~0.4–0.5). No action clipping exists anywhere in
the pipeline (checked `train.py`/`play.py` RSL-RL wrapper construction — `clip_actions` defaults to
`None`). v7→v8→v9 all warm-started from the static-squat checkpoint (`model_24193`), which may also
be a basin-lock independent of reachability. This is why Path A (below) is a bet, not a certainty,
and Path B exists as a fallback that removes the barrier by construction.

## THE FIX — do this next, in order

### 1. Plant fix (apply first, cheap, no training needed to validate)

- **`assets/plen.py:62`**: `damping=0.05` → **`damping=0.017`**. Why 0.017: `0.18 / 10.5 = 0.01714`,
  where 10.5 is `velocity_limit_sim` (`assets/plen.py:54`) — the MG90S datasheet's own no-load speed.
  This makes the saturated torque-speed line `τ_net(q̇) = 0.18·(1 − q̇/10.5)` land EXACTLY on the
  datasheet curve (stall 0.18 Nm at q̇=0, zero torque at the no-load speed). It is **more physically
  faithful, not a hack** — the two independent limits (`effort_limit_sim`, `velocity_limit_sim`) stop
  fighting each other and instead meet at the one physical point they should. New zero-load ceiling
  ≈10.5 rad/s, ≈7.2 rad/s under load at the new DR worst case below — well above the 5.97 rad/s knee
  demand. Also rewrite the stale "~3.6 rad/s" comment at lines 56–61 to reflect the new number and
  reasoning.
- **`plen_issac_env_cfg.py:87`**: `"damping_distribution_params": (0.5, 1.5)` →
  **`(0.7, 1.3)`**. Why: at the old ×1.5 worst case, new Kd would be 0.0255 → zero-load ceiling 7.06
  rad/s, but under a swing's ~0.02 Nm gravity load the loaded ceiling drops to ≈6.3 rad/s — only ~5%
  margin over the 5.97 demand, before backlash catch-up transients (each direction reversal eats
  0.0262 rad of deadband that must be re-earned at above-reference speed) eat into it further. `(0.7,
  1.3)` gives worst-case Kd=0.0221 → ≈7.2 rad/s loaded, ~20% margin — safer. Lower bound 0.7 (Kd≈0.012)
  keeps the damping ratio from getting too close to zero (see stability note below).
- **Stability check (already done, don't re-derive)**: PhysX solves the implicit drive inside its
  constraint solver, so Kp=20 with near-zero Kd at 1 kHz **cannot numerically diverge** — the risk is
  *physical* underdamping (estimated ζ≈0.3 at Kd=0.017 vs ζ≈1.0 at the old 0.05, using the shin+foot's
  ~2–4e-5 kg·m² distal inertia about the knee), i.e. possible standing jitter/ringing at ~100–150 Hz,
  amplitude-bounded by the 0.18 Nm cap and the EMA+slew-filtered target — not divergence. **This is
  exactly what Probe stand-test (below) checks.** If it jitters: mitigation ladder is Kd 0.017→0.022
  (ceiling still 8.2 rad/s, comfortably above demand), then if still jittery, add a small joint
  `friction` term (0.005–0.01 Nm) to `PLEN_LEG_ACTUATOR_CFG` — friction only shifts the terminal speed
  formula to `(0.18−friction)/Kd`, barely changes the ceiling, and is physically real for geared
  servos (don't reach for this unless the plain Kd bump doesn't resolve jitter).
- **Note for the resume in Path A**: old checkpoints were trained with effective Kd sampled from
  [0.025, 0.075] (old DR range around old nominal 0.05). The new nominal range [0.0119, 0.0221] is
  entirely *below* the old floor — a resumed policy starts mildly out-of-distribution on damping and
  will likely dip in performance for the first ~100–200 iterations before re-adapting. **Don't
  interpret that dip as the fix failing.**

### 2. Validate the plant fix with two cheap probes BEFORE any training (~10 minutes GPU time total)

Write a new sibling script `scripts/rsl_rl/pd_track_probe.py`. Clone the scaffolding (AppLauncher /
argparse / hydra boilerplate) from `scripts/rsl_rl/fk_foot_traj.py` — **do not modify fk_foot_traj.py
itself**, it's the trusted geometry oracle and must stay untouched. Its `--loop` drive mechanism
already does the hard part: it drives targets through the REAL actuator path via
`env.step(ref/action_scale)` rather than teleporting joint state, so the same call pattern is exactly
what this probe needs, just with logging instead of a GUI loop.

**Probe B — fixed-base PD tracking (the decisive one):**
- Env overrides before `gym.make`: `fix_root_link=True` (pins the base — pure actuator-vs-reference
  test, no falling contamination, unlike the `ref_gait_probe.py` free-base probes — see
  `open-loop-probe-falling-artifact` memory), spawn height 0.30 (clear of ground so leg swings aren't
  ground-clamped), `rsi_probability=0` (deterministic start), `events.actuator_gains=None` (skip that
  DR event entirely so damping is exactly the `--kd` you set — EventManager treats a `None` term as
  disabled, same pattern used elsewhere in Isaac Lab play configs).
- Runtime overrides: `env.unwrapped.cfg.imitation_term_err_threshold = 1e9` (never early-terminate on
  reference deviation — irrelevant with a fixed base, but harmless to set), and **re-assert
  `env.unwrapped._commands[:, 0] = 0.15` every step** (a fixed value, not a one-time set — command
  resampling on mid-run resets could otherwise silently zero it and produce a false-negative reading).
- A `--kd` CLI flag sets `robot_cfg.actuators["legs"].damping` directly before `gym.make`.
- Drive the FULL-AMPLITUDE reference open-loop (`action = ref(phase) / action_scale`, same identity
  `fk_foot_traj.py` uses) for 1 warm-up cycle + 3 measured cycles (1.58 s each → ~7 s sim per run).
  Log per leg joint: `amp_ratio = p2p(realized_q) / p2p(ref)`, peak `|q̇|` (print the theoretical
  ceiling `effort_limit/Kd` right next to it — the smoking-gun side-by-side), RMS tracking error,
  peak-time phase lag in ms, and torque-saturation duty cycle (fraction of steps with
  `|applied_torque| ≥ 0.175`, read from `robot.data.applied_torque[:, leg_dof_idx]` — already
  populated for implicit actuators, the reward function already reads it at `plen_issac_env.py:429`
  for reference).
- **Run this at three settings and compare:**
  1. `--kd 0.05` (current/control). **Expected: FAIL** — knee peak `|q̇|` pinned near 3.6 rad/s,
     `amp_ratio` ≤ ~0.75. **If this control run instead PASSES (knee tracks fine at the OLD damping),
     the whole root-cause theory is wrong. Stop. Do not apply the Kd fix or launch any training. Come
     back and re-open the investigation** (the static-knee cause would then be pure exploration/basin-
     lock, and the honest next move is Path B directly, not a plant fix).
  2. `--kd 0.017` (proposed fix). **PASS threshold**: knee `amp_ratio ≥ 0.85`, knee peak `|q̇| ≥ 5.4`
     rad/s (90% of the 5.97 demand), RMS err ≤ 0.1 rad, phase lag ≤ 40 ms; hip/ankle `amp_ratio ≥ 0.9`.
  3. `--kd 0.0221` (new DR worst case). **PASS threshold**: knee `amp_ratio ≥ 0.80` (some degradation
     acceptable at the DR extreme, but not collapse).

**Probe A — zero-action stand (stability check, reuses the stage-1 method):**
- `--stand` mode of the same script: free base (no `fix_root_link`), zero actions, 64 envs, DR **on**
  (so it also sanity-checks the new damping DR range), run 10 s.
- **PASS**: 64/64 envs alive ≥ 8 s — the same bar Kd=0.05 cleared when it was first validated
  (`phase-status-plen.md`: "64/64 envs > 8 s" at Kd=0.05/0.1). Plus a short (~1–2 min) GUI eyeball for
  visible limb ringing/jitter at the knee — the quantitative pass/fail catches gross failure, the eye
  catches "technically standing but visibly buzzing."
- **FAIL** → apply the mitigation ladder from the stability note above (Kd 0.022, then joint friction)
  and re-run this probe. **Do not proceed to training on a failed stand probe.**

**Protocol (user-specified, follow exactly):**
1. Kill any leftover probe/GUI process and confirm GPU is free (`nvidia-smi`) before each probe run —
   they don't auto-exit (see Ops gotchas below).
2. Run all three Probe B configs + Probe A.
3. **Report the actual numbers to the user and wait for an explicit go before launching any training
   run** — this is the user's standing instruction for this specific handoff, on top of the usual
   >15–20 min GPU sign-off rule.
4. Gate to retrain: control (Kd 0.05) FAILS Probe B + nominal (Kd 0.017) PASSES + DR-worst PASSES +
   Probe A PASSES → proceed to Path A. Any other outcome → stop and reconsider with the user.

### 3. Path A — conservative resume (try this first; ~3 hours to a verdict, needs user go)

**Recommendation, with honest odds (from the Plan agent's cost analysis):** try this before Path B.
Every prior march-in-place run (v4–v9) was fighting a plant that could not physically execute the
knee swing — RSI (`rsi_probability=0.7`) spawns 70% of episodes ON the moving reference with matching
velocities, and pre-fix, *holding* that reference state was impossible (the target recedes at ~6 rad/s
against a 3.6 rad/s ceiling), so abandoning the reference and marching was the only physically
reachable strategy. Post-fix, tracking becomes physically possible, `rew_gait_imitation=8` pays ~2× the
`rew_alive=4` baseline at good tracking, and the reference-deviation early termination
(`imitation_term_err_threshold=3.0`) makes abandoning it costly. That's a genuinely different
landscape, not a re-roll of the same dice — but the secondary reachability barrier (action-space
scale) and possible basin-lock from warm-starting are real countervailing risks. Rough estimate:
35–50% chance this alone resolves it. The expected-cost math still favors trying it first: ~1.2 h to
a kill-gate vs. committing straight to Path B's 7 hours.

- **Instrumentation (add before launching, cheap)**: a new `knee_abs_err` episode-sum scalar — mean
  `|q − ref|` over just the two knee joint columns (`l_knee_l_shin`, `r_knee_r_shin` in
  `LEG_JOINT_NAMES`), computed alongside the existing imitation block (`plen_issac_env.py:600`,
  `imitation_err = torch.sum(torch.square(joint_pos_rel - ref), dim=1)`), added to the
  `self._episode_sums` dict (populate near lines 110–121) so it appears in TensorBoard automatically
  via the existing extras-logging loop (`_reset_idx`, ~lines 793–797). This turns "is the knee moving"
  into an objective TensorBoard curve instead of a subjective GUI-only signal for the kill-gate.
- **Launch**: resume from `logs/rsl_rl/plen_teacher/2026-07-13_14-09-13/model_15595_stdreset.pt` — the
  **v4 std-reset checkpoint** (the march basin), **NOT** `model_24193`/`model_26250` (the v7/v9
  static-squat basin — resuming from there risks being stuck in the same local optimum the whole
  problem is about escaping). Same v9 reward config otherwise, unchanged PPO cfg. ~2600 iters ≈ 3
  hours at 4.2 s/iter, 4096 envs.
- **Kill-gate at +1000 iters (~70 min)**: check TensorBoard `Metrics/knee_abs_err` trending down AND
  `Episode_Reward/gait_imitation` at least ~2× the v9 plateau value. If neither — kill the run, don't
  burn the remaining 2 hours, move to Path B. Optional: a 5-minute GUI peek at the saved +1000
  checkpoint (`save_interval=50` should have one nearby) if the scalars are ambiguous.
- **Verdict at +2600 iters (~3 h)**: **GUI only** — `play.py`, TEMP-VIEW forward-command override
  (pattern below), user's eye. Knee swings + forward travel → success, archive + milestone commit.
  Knee swings but still no net travel → that's real progress and a *different* problem (now solvable
  by the v1–v9 reward-shaping toolbox, since the plant is no longer the obstacle) — report and
  reassess with the user rather than silently moving to Path B. Knee still static → Path B.

### 4. Path B — residual action space (fallback only; ~7 hours from scratch, needs user go)

Only pursue if Path A's kill-gate or final verdict fails. Removes the reachability barrier and any
basin-lock **by construction**: the policy's zero-action output becomes "track the reference exactly,"
so it only has to learn corrections/stabilization, not the whole swing from scratch.

- **Mechanism**: `target = default_pose + amp_eff · ref(phase) + action_scale · action`, gated behind
  a new `cfg.residual_mode` flag (default `False`, so this doesn't silently change Path A behavior).
- **`plen_issac_env.py:277-285` (`_pre_physics_step`)**: move the gait-phase advance (currently lines
  284–285) to run BEFORE the target computation, so the feedforward term samples the same phase value
  the reward and termination checks will later score against (right now phase advances after the
  target is computed — fine for the current pure-policy action space where target doesn't depend on
  phase, but would be a one-step lag bug for the residual feedforward).
- **Reference-sampling duplication**: the phase→reference interpolation currently appears sample-coded
  three times (imitation reward `~line 600`, termination check `~line 667` — confirmed duplicate this
  session, `imitation_err` computed twice with the same expression — and RSI reset `~line 747-756`).
  Factor into one `_sample_ref(phase) -> Tensor` helper and call it from all four sites (three existing
  + the new feedforward) — reduces the chance of a fourth copy drifting out of sync.
- **Amplitude ramp for non-RSI resets**: without one, a fresh standing reset (30% of episodes, per
  `rsi_probability=0.7`) would instantly command up to a ~0.9 rad knee jump under the residual term,
  which the 10-step (0.1 s) termination grace (`plen_issac_env.py:668-670`-ish) won't tolerate. Add
  `ref_amp_ramp_s` (new cfg field, suggest 1.0 s) and compute
  `amp_eff = amp · clamp(episode_length_buf · step_dt / ref_amp_ramp_s, 0, 1)` for non-RSI envs (RSI
  envs start already at the right phase/velocity, no ramp needed — track via a new `_rsi_started`
  per-env bool buffer set in `_reset_idx`'s existing RSI branch).
- **New cfg fields** (`plen_issac_env_cfg.py`, near the other `ref_*` knobs at lines 371–390):
  `residual_mode: bool = True` (only True for the Path B run's actual config), `ref_amp_ramp_s: float
  = 1.0`.
- **What does NOT need to change**: RSI logic itself (zero residual action reproduces the RSI pose
  exactly, so it stays self-consistent), the observation space (`_actions` at line 378 already reports
  whatever the policy output was), `action_rate`/`action_smoothness` penalties (577–580), the
  imitation reward and joint_positions reward (both already compare against `ref`, unaffected by how
  the target was constructed).
- **Must train from scratch** — `--resume` from any existing checkpoint is invalid, the action
  semantics changed completely (old checkpoints interpret their own output as `0.25·action + default`;
  under the new formula the same network weights would produce a completely different, likely
  destabilizing, target). Budget ~6000 iterations ≈ 7 hours at 4.2 s/iter; consider gating a sign-off
  at 3000 iters ≈ 3.5 h first — with tracking free, the remaining learning problem (stabilization) may
  converge faster than a from-scratch full gait would.
- **Gates**: +300 iters — sanity check (episode length climbing, imitation reward near its ceiling of
  `~8·dt·exp(−2·lag²)` given good tracking); +1500 iters (~105 min) — `forward_progress` should exceed
  v9's ~0.016 plateau AND episode length > ~800, else stop and investigate before spending the rest of
  the budget; final verdict — GUI only, same TEMP-VIEW pattern.
- **If residual + fixed plant STILL doesn't produce forward travel**: that's decisive — the remaining
  suspect becomes the raw reference's own propulsion content (its measured full-amplitude open-loop
  reading was only ~2.7 cm/s, see `open-loop-probe-falling-artifact` memory for why that number itself
  is suspect) rather than anything about how the policy executes it. Worth knowing either way.
- **Deployment note for whenever this reaches hardware**: `play.py`'s ONNX export
  (`scripts/rsl_rl/play.py:170-173`) currently exports only the actor network. Under residual mode the
  Raspberry Pi control loop needs to additionally implement `default + amp·ramp·ref(phase) +
  action_scale·action` using the SAME phase clock the sin/cos gait-clock observation already requires
  it to maintain — not new deployment complexity, just an existing requirement extended. Add a
  `--dump_ref` option (to `play.py` or the probe script) that writes the `_gait_ref_table`, default
  pose, `gait_cycle_time_s`, `action_scale`, `imitation_full_speed`, and `ref_amp_ramp_s` into one
  `.npz` alongside the exported `policy.onnx` so the two artifacts can't drift apart.
- **Stand-mode interplay (added 2026-07-16, after the stand-deadband machinery went into the env)**:
  the residual feedforward needs NO extra gating for stand — `amp` is already 0 inside the deadband
  and the phase clock is frozen, so `amp_eff · ref(phase)` vanishes and zero-action = hold default,
  exactly right. Two obligations remain: (1) the `--dump_ref` `.npz` must additionally record
  `stand_cmd_deadband_lin/ang` and the clock rule ("cmd inside deadband → freeze phase, publish
  (0,0) as the sin/cos obs"), since the Pi controller must reproduce both; (2) commands are
  per-episode constant today — if mid-episode command resampling is ever introduced, the
  `ref_amp_ramp_s` ramp must also run on each stand↔walk transition (amplitude AND phase-rate),
  not just on reset, or the feedforward would step discontinuously. The EMA+slew servo chain
  (`ema_alpha=0.6` per 1 kHz substep, slew 10.47 rad/s, backlash 0.0262 rad) bounds any residual
  target step to ≤0.0105 rad/substep regardless, and PhysX clamps torque at 0.18 Nm — hard spikes
  are impossible by construction, but a ramp keeps the REWARD/termination side smooth too.

## Risks / regressions to watch (whichever path)

1. **Underdamped stand** at the lower Kd — gated by Probe A; mitigation ladder above.
2. **Full knee swing with self-collisions OFF** (`assets/plen.py:106`, `enabled_self_collisions=False`
   — legs can visually interpenetrate with zero force/sensor event; only the soft feet/knee/foot-knee
   proximity-penalty rewards discourage it). Once the knee actually swings its full amplitude, watch
   the GUI for leg crossing. Lever: `ref_sagittal_gain` 1.4→1.2 (FK-re-verify with `fk_foot_traj.py`
   after any change — sign errors have bitten this project repeatedly), not re-enabling self-collisions
   (known torso-hull collision-mesh artifact, see `assets/plen.py:100-105`).
3. **Stance-knee torque saturation at touchdown**: weight acceptance through a flexed knee needs
   roughly 0.1–0.2 Nm, which can occasionally hit the 0.18 Nm cap regardless of the damping fix — may
   show as knee buckling right at footfall. This would be servo-faithful behavior (the real MG90S has
   the same limit), not a new bug — the lever if it's a real problem is reference stance-knee flexion
   angle, not the gains.
4. **DR floor shift**: new damping DR range sits entirely below the old trained-on range — expect Path
   A's resumed run to dip in the first ~100–200 iterations before re-adapting; don't kill-gate on that
   dip alone (the +1000 iter gate should be well past it).
5. **Old checkpoints are invalid on the new plant** — never GUI-judge a pre-fix `.pt` file after the
   Kd change goes in; behavior will differ.
6. **PYTHONPATH trap** (see below) — after editing `assets/plen.py`, verify any run actually picked up
   the new damping via that run's `params/env.yaml`, not just that the file on disk was edited.
7. **GPU hygiene** — probe and GUI processes hold ~4 GB and don't reliably auto-exit; `kill -9` them as
   their own separate command (see Ops gotchas) before launching training, verify with `nvidia-smi`.

## Environment activation (ALWAYS first)

```bash
source ~/miniforge3/etc/profile.d/conda.sh && conda activate env_isaaclab
export TMPDIR=~/pip_tmp OMNI_KIT_ACCEPT_EULA=Y LD_LIBRARY_PATH=~/isaac_compat_libs:$LD_LIBRARY_PATH
export PYTHONPATH=/home/dynamix/ws/PLEN_ISAAC/.claude/worktrees/stage1-reward-rebalance/source/PLEN_ISSAC
cd /home/dynamix/ws/PLEN_ISAAC/.claude/worktrees/stage1-reward-rebalance
```
- **PYTHONPATH IS MANDATORY.** The editable `PLEN_ISSAC` install points at the MAIN checkout; without
  this prepend you silently run stale main-checkout code (bit us on a v5 smoke test — no error, just
  old rewards). Verify a run used worktree code via its `params/env.yaml` (e.g. check the damping value
  directly, or any v6→v9 field like `ref_ankle_pushoff`).
- `TMPDIR=~/pip_tmp` mandatory (`/tmp` tmpfs quota breaks Isaac). `~/isaac_compat_libs` = old-ABI libs.
  NVIDIA driver 580. GUI needs `DISPLAY=:0`.
- **TensorBoard** (keep alive at localhost:6006):
  ```bash
  setsid nohup tensorboard --logdir /home/dynamix/ws/PLEN_ISAAC/.claude/worktrees/stage1-reward-rebalance/logs/rsl_rl/plen_teacher --port 6006 --bind_all > ~/isaac_logs/tensorboard.log 2>&1 < /dev/null & disown
  ```

## Training / resume recipe

```bash
python -u scripts/rsl_rl/train.py --task PLEN-Flat-Direct-v0 --headless --device cuda \
  --num_envs 4096 --max_iterations <N> --seed 0 \
  --resume --load_run <RUN_DIR_NAME> --checkpoint <model_XXXX.pt>
```
- `--max_iterations` is ADDITIONAL on resume (continues numbering). ~4.2 s/iter at 4096 envs →
  ~2600 iters ≈ 3 h (Path A), ~6000 iters ≈ 7 h (Path B, omit `--resume`/`--load_run`/`--checkpoint`
  for the from-scratch launch). Launch detached: `setsid nohup … > LOG 2>&1 < /dev/null & disown`.

## Where everything lives / key checkpoints

| What | Where |
|---|---|
| Active code | worktree `.../.claude/worktrees/stage1-reward-rebalance`, branch `worktree-stage1-reward-rebalance` |
| Main checkout | `/home/dynamix/ws/PLEN_ISAAC`, `master` (ff-merged at milestones; USER pushes manually) |
| Env (rewards, obs, imitation, `_build_gait_ref_table`, `_pre_physics_step`/`_apply_action`) | `source/PLEN_ISSAC/PLEN_ISSAC/tasks/direct/plen_issac/plen_issac_env.py` |
| Env cfg (all weights/ranges/DR, ref knobs, `action_scale`) | `.../plen_issac_env_cfg.py` |
| **Robot cfg — THE FIX GOES HERE** (Kp=20, `damping` line 62, `effort_limit_sim`/`velocity_limit_sim` lines 53-54, self-collisions OFF) | `.../assets/plen.py` |
| PPO cfg (`entropy_coef=0.001`) | `.../agents/rsl_rl_ppo_cfg.py` |
| FK geometry oracle (trusted, DO NOT MODIFY — clone as scaffold for the new probe) | `scripts/rsl_rl/fk_foot_traj.py` |
| **NEW this session's spec, not yet written** | `scripts/rsl_rl/pd_track_probe.py` |
| Durable stage archives | `/home/dynamix/ws/PLEN_ISAAC/logs/stages/` (MAIN checkout: `stage1_balance_v5_full_push`, `stage2_walking_v1`) |
| **Path A resume source (march basin — use this)** | `logs/rsl_rl/plen_teacher/2026-07-13_14-09-13/model_15595_stdreset.pt` |
| v9 partial (knee still static, pre-fix — do NOT resume from this) | `logs/rsl_rl/plen_teacher/2026-07-15_13-44-46/model_26250.pt` |
| v7 (best pre-fix telemetry, ankle works, knee static — do NOT resume from this) | `logs/rsl_rl/plen_teacher/2026-07-15_09-13-31/model_24193.pt` |
| stage-2 foot-lift v1 | archived `logs/stages/stage2_walking_v1/` (`model_6498`) |

## Key facts about the robot & reference

- **Reference has:** hip PITCH ±38.5°, knee PITCH ±60.5°, ankle PITCH ±29°, hip ROLL ±15° — but **hip
  YAW exactly 0** in the raw keyframes (v8 added a synthetic yaw term). Measured from
  `motions/46_Walk_Forward.json` loop frames 2–7.
- **Knee peak angular speed demand (this session's finding): 4.89–5.97 rad/s** — see root-cause table
  above. This is the number that matters for the plant fix.
- **Self-collisions are OFF** (`enabled_self_collisions=False`): legs pass through each other with no
  force/sensor event; the robot CANNOT feel leg contact. Only soft distance-penalty reward terms
  (feet/knee/foot-knee, 2–4 cm margins) discourage overlap. Becomes more relevant once the knee
  actually swings its full range (risk #2 above).
- 0.36 kg PLEN2, 12 leg DOF, 6 arm joints locked, MG90S servos (**0.18 Nm effort cap, 10.5 rad/s
  no-load speed — both now used together correctly by the fix**), 100 Hz policy / 1 kHz physics.
  Teacher-student per Katayama et al. 2504.00614; deploy target Raspberry Pi 5. Phases 5b/10/11
  blocked on physical hardware.

## User habits & etiquette (standing rules)

- **After every run: show the final model in the GUI** (`play.py`, `DISPLAY=:0`, `--num_envs 16`). The
  user judges by EYE and reports plainly — **the GUI is the verdict, NOT the scalars.** Never over-claim
  from a metric (`forward_progress` went positive in v6–v9 yet every one still marched).
- **This handoff's specific protocol: report probe numbers to the user and get an explicit go BEFORE
  launching any training run**, on top of the standing >15–20 min sign-off rule.
- **TEMP-VIEW pattern for forward-cmd viewing** (REVERT after): set `command_lin_vel_x_range=(0.04,0.05)`,
  `command_lin_vel_y_range=(0.0,0.0)`, `command_ang_vel_z_range=(0.0,0.0)`, `cmd_curriculum_init=1.0`;
  `play.py` needs an ABSOLUTE checkpoint path. Tag edits `# TEMP-VIEW` and grep to confirm reverted.
- **Close GUI/probe BEFORE training** — they hold ~4 GB and OOM a 4096-env run. `pkill -9 -f play.py` /
  `-f "fk_foot_traj.py"` / `-f pd_track_probe.py` as its OWN command; verify with `nvidia-smi`.
- **Commit only at big-progress milestones.** User curates history and **pushes manually — NEVER push.**
- **Get user sign-off before any GPU run >15–20 min.**
- Findings → `NOTES_INSTALL.md`, roadmap → `PLAN.md`, handoff → `HANDOFF.md` (this file).

## Ops gotchas (each has bitten us)

- **Compound-command trap**: `pkill …;` aborts the rest of a Bash call on nonzero exit. Run kill/launch
  as SEPARATE commands; tolerate pkill exit 1.
- `pgrep -af foo` matches its own bash/grep wrapper — filter `| grep -v "eval '" | grep -v pgrep`.
- Isaac GUI/probe procs DON'T auto-exit reliably; `simulation_app.close()` can linger — `kill -9`.
- RSL-RL resume writes a NEW timestamped run dir and CONTINUES iteration numbering.
- Foreground `sleep` is blocked by the harness — use `timeout`-bounded until-loops / background jobs.
- `gym env.step` returns a 5-tuple (`_, _, terminated, truncated, _`).
- **Open-loop free-base velocity probes (`ref_gait_probe.py`) are contaminated by falling** — do not
  use them to judge propulsion direction; see `open-loop-probe-falling-artifact` memory. The new
  `pd_track_probe.py` avoids this entirely by using `fix_root_link` (no falling possible).
