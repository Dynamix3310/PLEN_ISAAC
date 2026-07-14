# Session handoff — read this first

Last updated **2026-07-14 ~16:15**. Picks up **Phase 6 stage 2 ("make the robot actually walk
FORWARD")**. Foot-lift is solved; the open problem is FORWARD TRANSLATION. Deep history:
`NOTES_INSTALL.md`, `PLAN.md` (11-phase roadmap), `GUI_GUIDE.md`. Auto-memory index:
`~/.claude/projects/-home-dynamix-ws-PLEN-ISAAC/memory/MEMORY.md` (read `phase-status-plen.md` and
`open-loop-probe-falling-artifact.md`).

---

## TL;DR — where we are

- **Stage 1 (balance): SOLVED & archived.** Servo damping Kd=0.6 saturated the 0.18 Nm cap → Kd=0.05.
- **Stage 2 foot-lift: SOLVED (2026-07-12).** Alternating single-leg stance with real ground
  clearance, GUI-verified. Archived `logs/stages/stage2_walking_v1/` (`model_6498`). Commit `3438807`.
- **Stage 2 FORWARD TRAVEL: the current open problem.** Robot lifts feet and steps but **marches in
  place** (no net forward travel). Five reward-shaping runs (v1–v5) all failed the same way. v6 is a
  new approach (below) and **is training RIGHT NOW — check it FIRST.**

## Running job — check this FIRST

**v6 launched 2026-07-14 ~16:11** (bg task `b9jzumhf3`), with the user's approval ("lets do 1a and
resume at v4"):
```bash
tail -40 ~/isaac_logs/train_v6.log                          # latest iteration block
pgrep -af "train.py --task PLEN" | grep -v "eval '"          # alive?
```
- Resumes from **v4 std-reset checkpoint** `logs/rsl_rl/plen_teacher/2026-07-13_14-09-13/model_15595_stdreset.pt`.
- New checkpoints land in **`logs/rsl_rl/plen_teacher/2026-07-14_16-11-05/`**. Iterations 15595→17695
  (2100, ≈2.4 h, ETA ≈ 18:35). Final will be `model_17694.pt`.

**What v6 changes (vs v4/v5):** the real fix is the REFERENCE, not the reward.
1. **Amplified forward stride** (`ref_sagittal_gain = 1.6` in env_cfg). FK proved the reference was a
   correct-but-tiny (~2.8 cm) forward walk; 1.6× enlarges it to ~3.9 cm stride / +3.7 cm forward foot
   placement, so more forward placement survives the stance-foot slip that ate v1–v5. Sign is
   preserved (scaling around the cycle mean can't flip direction). **Verify any gain change with
   `scripts/rsl_rl/fk_foot_traj.py --headless --device cuda` — it prints the per-phase foot x/z.**
2. **Optimizer unlock, kept from v5** (this part of v5 worked): checkpoint `std` reset 1.33→0.5 +
   `entropy_coef` 0.005→0.001. v4 had self-locked (noise_std pumped to 1.33 → KL high → adaptive LR
   pinned at its 1e-5 floor → "high noise, no learning").
3. **Reverted v5's two destabilizers:** `rew_stance_feet_slip` −3.0→**−1.0** (moderate grip; −3.0 made
   most envs fall), `rew_foot_placement` 50→**0** (at 50 it got farmed by air-stepping; the amplified
   reference now enforces forward placement geometrically, so it's redundant).

**When it finishes** (bg task will notify; or if found dead, `grep -E "Traceback|out of memory|Killed" ~/isaac_logs/train_v6.log`):
1. **Show the final model in the GUI** (standing rule — see Habits). To force a straight-forward
   command for viewing, temporarily set the 4 TEMP-VIEW overrides in env_cfg (pattern below), launch
   `play.py`, get the user's eye verdict, then **revert the overrides**.
2. Telemetry to check (TensorBoard localhost:6006, run `2026-07-14_16-11-05`): `Episode_Reward/forward_progress`
   crossing **positive** (the true signal — it stayed ~0/neg in v1–v5), `gait_imitation` rising,
   `Policy/mean_noise_std` should stay ~0.3–0.5 (NOT climb back to 1.3 = re-locked),
   `Loss/learning_rate` climbing off 1e-5, `Train/mean_episode_length` high & stable (v5 regressed
   here — falls), `Curriculum/mean_cmd_scale` toward 1.0. **The GUI is the real verdict, not the scalars.**
3. **If it WALKS forward:** revert any TEMP-VIEW overrides, archive `logs/stages/stage2_walking_v2/`
   (copy final .pt + policy.onnx + events + params/ + git diff + README, follow v1's pattern), append
   `NOTES_INSTALL.md`, commit the whole v6 stack on the worktree branch, ff-merge master, **do NOT push**.
4. **If it still marches / falls:** don't commit. Next levers (discuss with user, needs GPU sign-off):
   raise `ref_sagittal_gain` further (1.6→2.0, re-verify FK); re-enable a SMALL `rew_foot_placement`
   (~5–8); add ankle push-off to the reference (plantarflex the late-stance ankle — verify its sign
   with `fk_foot_traj.py` first, sign errors have bitten us repeatedly); or attack stance-foot grip
   directly (higher foot friction in the asset, or a contact-impulse-based propulsion reward).

## The forward-travel saga (why v1–v5 failed) — don't repeat these

- **v1** lin_vel_tracking 1.5→4, **v2** +contact_state trim, **v3** +linear `forward_progress` (35) +
  relaxed brakes, **v4** DeepMimic (ref-deviation termination `imitation_term_err_threshold`=3.0, RSI
  velocity init `rsi_probability`=0.7, imitation 8, commands narrowed to (0,0.05)), **v5** optimizer
  unlock + anti-slip −3.0 + foot_placement 50. **All still marched in place** (v5 also regressed to
  falling). v4 was the key negative result: a STABLE policy that tracked the reference well STILL
  marched → proved the problem is the reference/dynamics, not the reward incentive.
- **KEY (2026-07-14): the reference is geometrically FORWARD, FK-verified** (`fk_foot_traj.py`, fixed
  base = pure kinematics): stance foot rakes backward rel. body (body vaults forward), swing foot
  plants ahead. It's just SMALL and dynamically lost to stance-foot slip. → v6 amplifies it.
- **PROBE CAVEAT (learned the hard way, user corrected twice):** open-loop FREE-BASE velocity probes
  (`ref_gait_probe.py --freebase`) are CONTAMINATED by falling — a toppling robot shows body velocity
  that isn't gait propulsion, even with an "upright" filter (topple onset is still near-upright). The
  `--hang` "+2.7 cm/s forward" reading was ALSO wrong (it assumed the stance foot grips as a pivot).
  The `--planar` teleport-lock attempt BLEW UP numerically. **Trust only FK/geometry (`fk_foot_traj.py`,
  hang mode) and the trained-policy GUI verdict — never open-loop free-base velocity numbers.**

## Environment activation (ALWAYS first)

```bash
source ~/miniforge3/etc/profile.d/conda.sh && conda activate env_isaaclab
export TMPDIR=~/pip_tmp OMNI_KIT_ACCEPT_EULA=Y LD_LIBRARY_PATH=~/isaac_compat_libs:$LD_LIBRARY_PATH
export PYTHONPATH=/home/dynamix/ws/PLEN_ISAAC/.claude/worktrees/stage1-reward-rebalance/source/PLEN_ISSAC
cd /home/dynamix/ws/PLEN_ISAAC/.claude/worktrees/stage1-reward-rebalance
```
- **PYTHONPATH IS MANDATORY** for training/probing: the editable `PLEN_ISSAC` install points at the
  MAIN checkout, so without this prepend you silently run stale main-checkout code (bit us on a v5
  smoke test — no error, just old rewards). Verify a run used worktree code via its `params/env.yaml`.
- `TMPDIR=~/pip_tmp` mandatory (`/tmp` tmpfs quota breaks Isaac). `~/isaac_compat_libs` supplies
  old-ABI libs Ubuntu 26.04 renamed. NVIDIA driver stays on **580**. GUI runs need `DISPLAY=:0`.
- **TensorBoard** (keep alive at localhost:6006; `--die-after-stdin` kills it under plain nohup — use
  setsid + `</dev/null`):
  ```bash
  setsid nohup tensorboard --logdir /home/dynamix/ws/PLEN_ISAAC/.claude/worktrees/stage1-reward-rebalance/logs/rsl_rl/plen_teacher --port 6006 --bind_all > ~/isaac_logs/tensorboard.log 2>&1 < /dev/null & disown
  ```

## Where everything lives

| What | Where |
|---|---|
| **Active code (work here)** | worktree `.../.claude/worktrees/stage1-reward-rebalance`, branch `worktree-stage1-reward-rebalance` |
| Main checkout | `/home/dynamix/ws/PLEN_ISAAC`, `master` ff-merged to worktree at milestones |
| Env (rewards, obs, imitation, RSI, curriculum, **reference table `_build_gait_ref_table`**) | `source/PLEN_ISSAC/PLEN_ISSAC/tasks/direct/plen_issac/plen_issac_env.py` |
| Env cfg (all weights/ranges/DR, `ref_sagittal_gain`) | `.../plen_issac_env_cfg.py` |
| Robot cfg (Kp=20, Kd=0.05, effort 0.18, `enabled_self_collisions=False`) | `.../assets/plen.py` |
| PPO cfg (`entropy_coef=0.001`) | `.../agents/rsl_rl_ppo_cfg.py` |
| FK foot-trajectory oracle (trustworthy geometry) | `scripts/rsl_rl/fk_foot_traj.py` |
| Reference-gait probes (velocity numbers SUSPECT — see caveat) | `scripts/rsl_rl/ref_gait_probe.py` (`--hang/--freebase/--reverse`) |
| Durable stage archives | `logs/stages/` → `stage1_balance_v5_full_push`, `stage2_walking_v1` (foot-lift) |
| Training run dirs | `logs/rsl_rl/plen_teacher/` — v4 `2026-07-13_14-09-13`, v5 `2026-07-13_22-18-19`, **v6 `2026-07-14_16-11-05`** |

## Uncommitted working-tree state (v6, NOT committed — wait for the verdict)

`git status` shows modified `plen_issac_env.py`, `plen_issac_env_cfg.py`, `agents/rsl_rl_ppo_cfg.py`
and new `scripts/rsl_rl/ref_gait_probe.py`, `scripts/rsl_rl/fk_foot_traj.py`. This is the full v1→v6
forward-travel stack (forward_progress term, DeepMimic termination+RSI-velocity, foot_placement term
at weight 0, sagittal amplification, entropy 0.001). Command ranges are at TRAINING values (x
(0.0,0.05), y (-0.02,0.02), ang (-0.5,0.5)); `cmd_curriculum_init=0.5`. **No TEMP-VIEW overrides are
active right now** — they were reverted after the v5 GUI review.

**TEMP-VIEW pattern for GUI viewing** (forces a straight 4–5 cm/s forward command on all envs; REVERT
after): set `command_lin_vel_x_range=(0.04,0.05)`, `command_lin_vel_y_range=(0.0,0.0)`,
`command_ang_vel_z_range=(0.0,0.0)`, `cmd_curriculum_init=1.0`. Then
`DISPLAY=:0 python scripts/rsl_rl/play.py --task PLEN-Flat-Direct-v0 --device cuda --num_envs 16 --checkpoint <ABSOLUTE path to model_17694.pt>`
(play.py needs an ABSOLUTE checkpoint path, not a bare filename).

## User habits & etiquette (standing rules)

- **After EVERY run: show the final model in the Isaac Sim GUI** (`play.py`, `DISPLAY=:0`,
  `--num_envs 16`). User judges by eye, reports plainly. Give an honest read — do NOT over-claim
  progress from a scalar (I called a v3 blip a "breakthrough" once and had to walk it back).
- **Close the GUI/probe BEFORE launching training** — they DON'T auto-exit (loop on
  `simulation_app.is_running()`, hold ~4 GB) and OOM the next 4096-env run. `pkill -9 -f "play.py"` /
  `pkill -9 -f ref_gait_probe` as its OWN command, verify GPU freed with `nvidia-smi`.
- **Commit only at big-progress milestones.** User curates history and **pushes manually — NEVER push.**
- **Get user sign-off before any GPU run >15–20 min.** (v6 was approved via "lets do 1a and resume at v4".)
- Merge to master: `git -C /home/dynamix/ws/PLEN_ISAAC merge --ff-only worktree-stage1-reward-rebalance`.
- Findings → `NOTES_INSTALL.md`, roadmap → `PLAN.md`, handoff → `HANDOFF.md` (only when asked).
- Durable models/success code → `logs/stages/`, never inside `.claude`.

## Ops gotchas (each has bitten us)

- **Compound-command trap**: `pkill ...;` aborts the rest of the Bash call on nonzero exit. Run
  kill / launch as SEPARATE commands; tolerate pkill exit 1.
- `pgrep -af foo` matches its own bash wrapper — filter `| grep -v "eval '"`.
- RSL-RL resume writes to a NEW timestamped run dir and CONTINUES iteration numbering.
- `gym env.step` returns a 5-tuple (`_, _, terminated, truncated, _`).
- Foreground `sleep` is blocked by the harness — use until-loops / background.

## Hardware / deployment context

0.36 kg PLEN2, 12 actuated leg DOF, 6 arm joints locked, MG90S servos (0.18 Nm cap — the binding
constraint behind most failures), 100 Hz policy / 1 kHz physics. Teacher-student per Katayama et al.
2504.00614; deploy target Raspberry Pi 5. Phases 5b/10/11 blocked on physical hardware.
