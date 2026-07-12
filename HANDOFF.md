# Session handoff — read this first

Written 2026-07-12, last updated **2026-07-12 ~17:10** (mid-long-run snapshot below) so a fresh
Claude Code session can pick up **Phase 6 stage 2 ("make the
robot actually walk")** exactly where this one left off. Deep history: `NOTES_INSTALL.md` (timestamped
findings log — stage-1 + stage-2 + imitation-track sections), `PLAN.md` (11-phase roadmap),
`GUI_GUIDE.md`. Auto-memory index: `~/.claude/projects/-home-dynamix-ws-PLEN-ISAAC/memory/MEMORY.md`.

---

## TL;DR — where we are

- **Stage 1 (balance) is SOLVED and archived.** Root cause was servo damping Kd=0.6 saturating the
  0.18 Nm torque cap → Kd=0.05. Definitive model: `/home/dynamix/ws/PLEN_ISAAC/logs/stages/stage1_balance_v5_full_push/model_299.pt`
  (18 s standing under full push DR, commit `ea39e81`).
- **Stage 2 (walking) is UNSOLVED.** Every run so far converges to standing / shuffle-skating /
  foot-vibration instead of lifting feet. Nine distinct root causes were found and fixed (list below);
  the last and biggest was **phase blindness** — the actor had no gait-phase signal, so all
  phase-locked rewards were unlearnable. Fixed in commit `6844a54` (gait-clock sin/cos in obs,
  60→62; critic 114).
- **A 5000-iteration LONG RUN IS IN FLIGHT RIGHT NOW** (the "all fixes + enough training time"
  hypothesis — all previous verdicts were at ≤1500 iters, comparable clock-gait literature needs
  several times more). See "Running job" below — check it FIRST.
- **Snapshot at 2026-07-12 17:05 (~iter 3250/6499, ~halfway):** run healthy, ~4.5 s/iter, ETA
  ≈ 20:45. `feet_air_time` **still slightly negative (−0.067)** — the verdict signal has NOT
  crossed 0 yet. `contact_state` 1.38, `gait_imitation` +0.036, `swing_contact` −0.35,
  `mean_cmd_scale` 0.69 (recovering from the init=1.0 restart, see quirk). Latest checkpoint
  `model_3250.pt`. Too early to call — **do not kill it**; let it reach 6499 (or clear failure).

## Running job — check this FIRST in a new session

Launched by the **user themself** ~15:00 on 2026-07-12:

- **PID 516909**: `train.py --task PLEN-Flat-Direct-v0 --headless --device cuda --num_envs 4096
  --max_iterations 5000 --seed 0 --resume --load_run 2026-07-12_11-41-26`
- Resumed from **walk v6 final** (`logs/rsl_rl/plen_teacher/2026-07-12_11-41-26/model_1499.pt`, in
  the **worktree**, see paths below). Iterations run 1500→**6499**.
- **New checkpoints land in a NEW dir**: `logs/rsl_rl/plen_teacher/2026-07-12_15-00-19/`
  (RSL-RL always makes a fresh run dir on resume).
- Log: `~/isaac_logs/train_stage2_antiskate.log` — **the filename is misleading** (recycled from an
  old launch script); it IS the v6 long run. ~4.5 s/iter, ETA ≈ 21:00–22:00 on 2026-07-12.
- **IMPORTANT QUIRK**: this run trains with an *uncommitted* diff — `cmd_curriculum_init = 1.0`
  (normally 0.1; it was a temporary sed for GUI viewing that wasn't reverted before the user
  launched). Consequence: on resume every env restarted at full command amplitude; the adaptive
  curriculum corrected down to ~0.65 and is climbing again. Not harmful — arguably more pressure to
  step. **Leave the diff in place while the run lives** (and it's convenient for GUI viewing);
  decide commit-vs-revert after the verdict.

```bash
pgrep -af "train.py --task PLEN" | grep -v "bash -c"     # alive?
tail -40 ~/isaac_logs/train_stage2_antiskate.log          # latest iteration block
```

**What to do when it finishes** (or if you find it dead):
1. Verify no crash (`grep -E "Traceback|out of memory|Killed"` in the log).
2. **Show the final model in the Isaac Sim GUI** (user's standing rule — see Habits). Latest
   checkpoint in `2026-07-12_15-00-19/`.
3. Judge success on: `Episode_Reward/feet_air_time` **crossing above 0** (the key signal — it has
   been stuck slightly negative), `contact_state` (~2.5 = shuffle ceiling; real stepping breaks the
   pattern), `Curriculum/mean_cmd_scale` near 1.0 with high ep_len, and above all **the user's GUI
   verdict** — they check visually and describe plainly ("it didn't lift feet", "still vibrating").
4. If it WALKS: archive to `/home/dynamix/ws/PLEN_ISAAC/logs/stages/stage2_walking_v1/` (copy final
   .pt + env.py + env_cfg.py + agent cfg, update that dir's `README.md` — follow the existing
   pattern), commit as a milestone, merge to master (see git section).
5. If it still shuffles/vibrates at 6499 iters: the "just needs more time" hypothesis is dead too.
   Next candidates (discuss with user): raise `rew_gait_imitation` and/or drop shuffle-friendly
   rewards (`contact_state`, `alive` dominance), pure-imitation pretrain then RL fine-tune
   (DeepMimic-style), or periodic forced-swing curriculum.

## Environment activation (ALWAYS first)

```bash
source ~/miniforge3/etc/profile.d/conda.sh && conda activate env_isaaclab
export TMPDIR=~/pip_tmp OMNI_KIT_ACCEPT_EULA=Y LD_LIBRARY_PATH=~/isaac_compat_libs:$LD_LIBRARY_PATH
export PYTHONPATH=/home/dynamix/ws/PLEN_ISAAC/.claude/worktrees/stage1-reward-rebalance/source/PLEN_ISSAC
cd /home/dynamix/ws/PLEN_ISAAC/.claude/worktrees/stage1-reward-rebalance
```
- `TMPDIR=~/pip_tmp` mandatory (`/tmp` tmpfs quota breaks Isaac, EDQUOT).
- `~/isaac_compat_libs` supplies old-ABI libs Ubuntu 26.04 renamed.
- NVIDIA driver stays on **580** (595 beta breaks the RTX renderer).
- GUI runs need `DISPLAY=:0`.

## Where everything lives

| What | Where |
|---|---|
| **Active code (work here)** | worktree `/home/dynamix/ws/PLEN_ISAAC/.claude/worktrees/stage1-reward-rebalance`, branch `worktree-stage1-reward-rebalance` |
| Main checkout | `/home/dynamix/ws/PLEN_ISAAC`, `master` kept ff-merged to the worktree HEAD (verify: `git log --oneline -1` in both) |
| Env (rewards, obs, imitation, RSI, curriculum) | `source/PLEN_ISSAC/PLEN_ISSAC/tasks/direct/plen_issac/plen_issac_env.py` |
| Env cfg (all weights/ranges/DR) | `.../plen_issac_env_cfg.py` (**has the uncommitted cmd_curriculum_init=1.0 diff**) |
| Robot cfg (Kp=20, Kd=0.05, effort 0.18, `enabled_self_collisions=False` — critical) | `.../assets/plen.py` |
| PPO cfg (noise 0.5, entropy 0.005, RND 0.3) | `.../agents/rsl_rl_ppo_cfg.py` |
| Official walk keyframes | `source/PLEN_ISSAC/motions/46_Walk_Forward.json` |
| **Durable stage archives (.pt + code snapshots)** | `/home/dynamix/ws/PLEN_ISAAC/logs/stages/` → `stage1_balance_v5_full_push` (definitive stage 1, `model_299.pt`), `stage1_balance_v4`, `stage2_curriculum_tracking_attempt4`, `README.md` explains each |
| Training run dirs (this worktree) | `logs/rsl_rl/plen_teacher/` — v6 = `2026-07-12_11-41-26`, **long run = `2026-07-12_15-00-19`** |
| Run logs | `~/isaac_logs/*.log` |
| Probe scripts (hanging rig, FK calibration, servo fidelity, reference-puppet GUI…) | `/home/dynamix/.claude/jobs/210185f6/tmp/` — **ephemeral**, copy out anything worth keeping |

Which python files made stage 1 succeed (user asked): `plen_issac_env.py`, `plen_issac_env_cfg.py`,
`assets/plen.py`, `agents/rsl_rl_ppo_cfg.py` — snapshots frozen in the stage archive dirs.

## Current model/reward design (commit 6844a54)

- **Obs**: actor 62 = proprio + commands + **gait clock sin/cos** of `_gait_phase` (cycle 1.58 s);
  critic 114 = proprio + privileged. Phase obs is THE fix for phase-blindness — don't remove it.
- **Imitation track**: FK-calibrated reference table from official PLEN2 keyframes (0.1° units,
  relative to home; pitches mirrored right, **rolls NOT mirrored**; clamped to joint limits −0.02
  margin). Reward `exp(-2·Σerr²)·4.0·dt`, amplitude ramps with |cmd_x| (full at 0.04 m/s).
  **RSI**: 50% of resets start at a random reference phase/pose.
- **Anti-exploit terms**: swing-contact stick −2.0 (foot on ground during reference swing),
  air-time threshold 0.2 s (matches the 0.25 s clock swing), continuous clearance ramp
  0.022→0.04 m, stance-slip −0.3, contact_state +2.5, alive +4.0, termination −30.
- **Per-env command curriculum**: ×1.25 survive / ×0.9 fall, min 0.05 (init see quirk above).
- **Actuator proxy** (MG90S): per-1 kHz-substep EMA α=0.6, delay buffer, backlash 0.0262 rad,
  slew limit. Servo fidelity verified against hanging-rig reference puppet (~1.7° mean err).

## Ruled out — do NOT re-chase these

1. Mass model (phantom 1 kg) — fixed in a prior session, robot is 0.36 kg.
2. Damping saturation (Kd=0.6·qdot ate the whole 0.18 Nm budget) → Kd=0.05.
3. Dead reward gradients: `lin_vel exp(-1000·err²)` → coeff 50; imitation coeff 20 → 2.
4. Air-time threshold 0.5 s contradicting the 0.25 s executable swing → 0.2 s.
5. Clearance baseline below foot-origin rest height (always saturated) → 0.022/0.04.
6. Phantom 30–80 N thigh/torso convex-hull self-collisions → `enabled_self_collisions=False`.
7. Keyframe misinterpretation — units ARE 0.1° relative to home (user doubted "605"; confirmed via
   firmware docs). Sign calibration done via FK scoring; knee frames exceed URDF limit → clamped.
8. Phase blindness (actor couldn't see gait phase) → gait clock obs.
9. Zero-g calibration rigs — PhysX sleeps free-floating articulations; use `fix_root_link=True`
   hanging rig instead.

Known exploit taxonomy the policy will try: freeze, hip-yaw splay, shuffle-skating (feet never
leave ground), crouch-mimic, **vibration-farming** (rapid foot oscillation to harvest air-time /
clearance without stepping — the current failure mode).

## User habits & etiquette (IMPORTANT — standing rules)

- **After EVERY training run finishes: show the final model in the Isaac Sim GUI** (non-headless
  `play.py`, `DISPLAY=:0`, `--num_envs 16`). The user judges progress by eye and reports plainly.
- **Close the GUI viewer BEFORE launching training** — 4096-env training (~5.8 GB) + GUI (~2.8 GB)
  OOMs the 8 GB RTX 4060. Kill with `pkill -9 -f "play.py --task PLEN"` as its OWN command (see
  gotchas), verify with pgrep. The window's X button does not reliably kill the process.
- **Keep TensorBoard alive at http://localhost:6006** — verify (curl 200) after every session
  restart / training launch, relaunch if dead:
  `tensorboard --logdir_spec main:/home/dynamix/ws/PLEN_ISAAC/logs/rsl_rl/plen_teacher,rebalance:/home/dynamix/ws/PLEN_ISAAC/.claude/worktrees/stage1-reward-rebalance/logs/rsl_rl/plen_teacher --port 6006 --host 127.0.0.1`
- **Commit only at big-progress milestones** (user: "commit when make big progress"). The user
  curates and **pushes manually — NEVER push**.
- **Get user sign-off before any GPU run longer than ~15–20 min.** (The current long run was
  launched by the user, which is that sign-off.)
- Merge to master with `git -C /home/dynamix/ws/PLEN_ISAAC merge --ff-only worktree-stage1-reward-rebalance`
  (user asked us to do merges).
- Docs: findings go to `NOTES_INSTALL.md`, roadmap to `PLAN.md`. Update `HANDOFF.md` only when the
  user asks for a handoff.
- Keep durable models/success code in `PLEN_ISAAC/logs/stages/`, never inside `.claude`.
- The user launches some commands themself and pastes them in — read what they ran, don't re-run.

## Ops gotchas (each one has bitten us)

- **Compound-command trap**: anything after `pkill ...;` in the same Bash call may silently never
  run (pkill's nonzero exit aborts). Run kill / sed / launch as SEPARATE commands and verify each.
- `pgrep -af foo` matches its own bash wrapper — always `| grep -v "bash -c"`.
- Long runs: `nohup ... & disown`, then verify the PID is alive and grep the log for
  "Loading model checkpoint" (on resume it must name the intended .pt).
- RSL-RL resume writes to a NEW timestamped run dir; `play.py` auto-loads the latest run dir's
  latest checkpoint — make sure that's actually the one you want to show.
- `play.py` for viewing: 16 envs; for full-amplitude commands during viewing you can temporarily
  set `cmd_curriculum_init = 1.0` (currently already set — see quirk).

## Hardware / deployment context

0.36 kg PLEN2, 12 actuated leg DOF (pitch+yaw+roll set per leg per URDF), 6 arm joints locked,
MG90S servos (0.18 Nm cap — the binding constraint behind most failures), 100 Hz policy / 1 kHz
physics. Teacher-student per Katayama et al. 2504.00614; deploy target Raspberry Pi 5. Phases
5b/10/11 blocked on physical hardware.
