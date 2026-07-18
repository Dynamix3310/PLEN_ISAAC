# Session handoff — read this first

Last updated **2026-07-19**. Phase 6 (teacher) and Phase 7 (student distillation) **fully
consolidated**. **Phase 8 (PPO fine-tune) is CODED, CPU-verified, GPU-smoke-verified, and its
FT-init checkpoint is already built — it is ready to launch, needs only the user's go.** Deep
history: `NOTES_INSTALL.md`, `PLAN.md` (11-phase roadmap), `GUI_GUIDE.md`, `PHASE7_DESIGN.md`,
`PHASE8_DESIGN.md`. Auto-memory: `~/.claude/projects/-home-dynamix-ws-PLEN-ISAAC/memory/` (read
`phase-status-plen.md`).

---

## #1 NEXT ACTION — launch the Phase 8 PPO fine-tune (everything else is done)

Everything below the "user go" gate is already true: the FT-init checkpoint exists, an Isaac GPU
smoke test passed cleanly, the pre-FT GUI baseline is recorded. **All that's missing is asking the
user to launch the real run** (standing rule: sign-off before any GPU run >15-20 min — do not skip
this, a prior session already asked and the user said "not yet, write a handoff instead").

**Launch command** (env activation block is below in "Environment activation"):

```bash
python -u scripts/rsl_rl/train.py --task PLEN-Flat-StudentFT-v0 --headless --device cuda \
  --num_envs 1024 --max_iterations 1500 --seed 0 \
  --resume --load_run 00_init --checkpoint model_0.pt
```

This resumes from `logs/rsl_rl/plen_student_ft/00_init/model_0.pt` (the pre-built FT-init
checkpoint — see below), which makes `TCNActorCritic.load_state_dict` take its `student.*→actor.*`
remap branch and return `False`, so the run starts a FRESH optimizer at iteration 0 (not a real
resume) — this is by design, verified by the GPU smoke test (see below).

**Gates while it runs** (from `PHASE8_DESIGN.md`):
- **+300 sanity**: mean reward ≥ the iteration-0 value; `std` in 0.1–0.4; curriculum ≥0.89 not
  regressing; adaptive LR not pinned at its floor. A crash below iter-0's reward = catastrophic
  forgetting → kill and reassess (recovery ladder in Risks below).
- **~800 kill-gate**: reward trending up, curriculum past ~0.92, `std` < 0.4.
- **Final verdict = GUI A/B, not scalars** (project's own repeated lesson — Phase 6 v6-v9 and Phase
  7 both had good scalars with GUI-visible failures). Compare: FT checkpoint vs the **pre-FT
  baseline `model_1799.pt`** (v2 distill student, already GUI-verified this session — see below)
  vs teacher `model_8400`. Success = walks ≥ teacher speed at cmd ~0.9, no new jitter, gait
  character preserved.

**If the user says go:** launch headless + backgrounded (`nohup ... &`, log to `~/isaac_logs/`),
monitor via TensorBoard (`logs/rsl_rl/plen_student_ft/<new run dir>/`) and the gates above; DO NOT
`--resume` a second time into `00_init` (it's a pseudo-checkpoint, not a real training history) —
resume future interruptions from the run's own `logs/rsl_rl/plen_student_ft/<timestamp>/` dir
instead, which will take the `load_state_dict → True` branch (real resume, optimizer restored).

## What's already done for Phase 8 (this session, 2026-07-18/19)

1. **Code**: `TCNActorCritic(ActorCritic)` in `agents/tcn_student_teacher.py` (actor = the existing
   `TCNStudentNet`, critic = stock 114-dim MLP matching the teacher's shape exactly, so its weights
   slot in); new `agents/rsl_rl_student_ft_cfg.py`; new gym id `PLEN-Flat-StudentFT-v0`; new env cfg
   `PlenIssacStudentFTEnvCfg` (adaptive curriculum from 0.89); `play.py` export path generalized to
   dispatch on any net with `.history_len` (student OR FT actor); `--dump_ref` now records
   `student_history_len`/`frame_dim`. `train.py` needed **zero changes**. Full design rationale:
   `PHASE8_DESIGN.md`.
2. **CPU smoke** (`scripts/rsl_rl/test_tcn_actor_critic.py`): ALL PASS — construction, PPO contract,
   distill-checkpoint load (remap → `False`, missing-critic warns), merged FT-init load (→ `False`,
   critic warm-started), self round-trip (→ `True`), one real `PPO.update()` finite. Phase-7's own
   smoke (`test_tcn_student.py`) re-run clean, no regression from the shared-file edit.
3. **v2 distillation finished + GUI-verified** (was in flight when Phase 8 code was written):
   `logs/rsl_rl/plen_student/2026-07-18_21-53-41/model_1799.pt`, 1800/1800 iters, curriculum-pin fix
   worked (`mean_cmd_scale` ended **0.89**, matching the teacher exactly — v1 had drifted to 0.34).
   **User GUI verdict: "it walks faster and less shake then student v1, but still slower then v13
   teacher."** This is now the Phase 8 pre-FT A/B baseline — no need to re-run this GUI pass before
   launching.
4. **FT-init checkpoint built**: `make_student_ft_init.py --student model_1799.pt --teacher
   model_8400.pt --std 0.2` → `logs/rsl_rl/plen_student_ft/00_init/model_0.pt` (actor from the v2
   student, critic + critic-normalizer warm-started from the teacher, `std` reset to 0.2). CLI
   verified end-to-end on synthetic checkpoints during CPU verification.
5. **Isaac GPU smoke test PASSED** (`--num_envs 256 --max_iterations 5`, log
   `~/isaac_logs/phase8_gpu_smoke.log`): obs groups resolved clean (`policy: ['student_history'],
   critic: ['critic']`, no unclaimed-group error); **fresh-optimizer load proven structurally** — the
   FT-init checkpoint has no `optimizer_state_dict` key, so a `True`/resume return would have
   KeyError'd immediately, and it didn't (5 iters ran clean); value loss converged fast
   27.0→13.2→3.9→3.0→2.96 (consistent with a warm, not random, critic); `std` held flat at 0.20;
   curriculum adaptive and stable (0.889→0.865); episode length rising (20→35); no NaN/Inf anywhere.
   Process exited clean, GPU freed.
6. **None of this is committed** (worktree convention: user commits at milestones). Nothing has
   touched `master`.

## Replay / checkpoint rules (CRITICAL — mode-bound semantics)

- **v10+ teacher checkpoints (runs `2026-07-16_23-18-37` and later): `residual_mode=True`.
  Pre-v10: False. NEVER `--resume` across the flag.** Probe scripts force False internally —
  correct, don't "fix" that.
- **Distillation/FT student checkpoints are a DIFFERENT observation/action contract** — 3100-dim
  flattened history in, 12-dim action out. Task IDs are distinct per stage:
  `PLEN-Flat-Direct-v0` (teacher), `PLEN-Flat-Distill-v0` (distillation), `PLEN-Flat-StudentFT-v0`
  (Phase 8 PPO fine-tune). Don't cross-`--resume` between them.
- Key checkpoints:

| what | where |
|---|---|
| **teacher champion (v13)** | `logs/rsl_rl/plen_teacher/2026-07-17_21-28-46/model_8400.pt` |
| **v2 distill student (GUI-verified pre-FT baseline)** | `logs/rsl_rl/plen_student/2026-07-18_21-53-41/model_1799.pt` |
| v1 distill student (superseded, slower/shakier) | `logs/rsl_rl/plen_student/2026-07-18_00-13-35/model_8499.pt` |
| **Phase 8 FT-init (ready to launch from)** | `logs/rsl_rl/plen_student_ft/00_init/model_0.pt` |
| Phase 8 GPU smoke (throwaway, 5 iters only, NOT a real run) | `logs/rsl_rl/plen_student_ft/2026-07-19_02-25-01/` |
| training logs | `~/isaac_logs/phase8_gpu_smoke.log`, `play_v2_distill_student.log`, `train_phase7_student.log`, `train_v13.log` |

## Environment activation (ALWAYS first)

```bash
source ~/miniforge3/etc/profile.d/conda.sh && conda activate env_isaaclab
export TMPDIR=~/pip_tmp OMNI_KIT_ACCEPT_EULA=Y LD_LIBRARY_PATH=~/isaac_compat_libs:$LD_LIBRARY_PATH
export PYTHONPATH=/home/dynamix/ws/PLEN_ISAAC/.claude/worktrees/stage1-reward-rebalance/source/PLEN_ISSAC
cd /home/dynamix/ws/PLEN_ISAAC/.claude/worktrees/stage1-reward-rebalance
```
- **PYTHONPATH IS MANDATORY** — editable install points at MAIN checkout; without the prepend you
  silently run stale code. Verify via the run's `params/env.yaml` (check e.g. `residual_mode`).
- `TMPDIR=~/pip_tmp` mandatory (`/tmp` tmpfs breaks Isaac). GUI needs `DISPLAY=:0`. Driver 580.
- **TensorBoard** (scope to `logs/rsl_rl` to see all three experiments — teacher/student/student_ft):
  ```bash
  curl -s -o /dev/null -w "%{http_code}\n" http://localhost:6006 --max-time 3   # check alive first
  setsid nohup tensorboard --logdir /home/dynamix/ws/PLEN_ISAAC/.claude/worktrees/stage1-reward-rebalance/logs/rsl_rl --port 6006 --bind_all > ~/isaac_logs/tensorboard.log 2>&1 < /dev/null & disown
  ```

## Training / resume / play recipes

```bash
# Phase 8 launch (see #1 NEXT ACTION above for the full command + gates)

# teacher train (resume): --max_iterations is ADDITIONAL, numbering continues
python -u scripts/rsl_rl/train.py --task PLEN-Flat-Direct-v0 --headless --device cuda \
  --num_envs 4096 --max_iterations <N> --seed 0 \
  --resume --load_run <RUN_DIR_NAME> --checkpoint <model_XXXX.pt>

# distillation train (teacher checkpoint via --load_run/--checkpoint, NOT --resume; 1024 envs, not
# 2048 -- OOMs at 2048 on this GPU's 7.62 GiB)
python -u scripts/rsl_rl/train.py --task PLEN-Flat-Distill-v0 --headless --device cuda \
  --num_envs 1024 --max_iterations <N> --seed 0 \
  --load_run <teacher_run_dir> --checkpoint <teacher_model_XXXX.pt>

# play / GUI verdict (user judges by EYE; --checkpoint needs an ABSOLUTE or repo-relative FULL PATH
# to the .pt file -- NOT --load_run/--checkpoint-by-name, passing --checkpoint at all bypasses that
# resolution path entirely (bit us this session). --task must match the checkpoint's origin:
# PLEN-Flat-Direct-v0 teacher / PLEN-Flat-Distill-v0 distill student / PLEN-Flat-StudentFT-v0 FT)
DISPLAY=:0 python scripts/rsl_rl/play.py --task <task id above> \
  --num_envs 4 --checkpoint logs/rsl_rl/<experiment>/<run>/model_XXXX.pt
# --dump_ref flag writes deploy_ref.npz next to policy.onnx -- REQUIRED for deployment. Implemented
# (now also records student_history_len/frame_dim for TCN policies), still never run for real
# deployment prep (only exercised transiently during Phase 7 dev).
```
- **TEMP-VIEW pattern for forward-cmd viewing** (REVERT after): `command_lin_vel_x_range=(0.04,0.05)`,
  y/ang 0, `cmd_curriculum_init=1.0`; tag edits `# TEMP-VIEW`, grep to confirm reverted.
- Std-surgery pattern (proven v5/v12): load checkpoint, set `model_state_dict['std']` to target,
  save as `model_XXXX_stdreset.pt`, resume from that. Obs-normalizer stats untouched. (Phase 8's
  FT-init checkpoint already does this via `make_student_ft_init.py --std`, no manual surgery
  needed for that path.)

## User habits & etiquette (standing rules)

- **After every run: show final model in GUI** (`play.py`, `DISPLAY=:0`). **GUI is the verdict, NOT
  scalars** (v6-v9 had positive forward_progress and still marched; Phase 7's converged losses
  didn't predict the speed gap either).
- **Get user sign-off before any GPU run >15-20 min.** Report numbers, wait for explicit go — a
  smoke test alone does not imply approval for the full run; ask again.
- **Commit only at big-progress milestones.** User curates history, **pushes manually — NEVER push.**
- Close GUI/probe procs BEFORE training — they hold ~4 GB, don't auto-exit, OOM a run.
  `pkill -9 -f play.py` etc. as its OWN command; verify `nvidia-smi`.
- User likes to GUI-compare checkpoints back-to-back before deciding (kill one, launch the next,
  wait for verdict) rather than trusting scalars alone — expect this pattern to repeat.
- Findings → `NOTES_INSTALL.md`; roadmap → `PLAN.md`; handoff → this file; memory → auto-memory dir.

## Ops gotchas (each has bitten us)

- **Compound-command trap**: `pkill …;` aborts the rest of the Bash call on nonzero exit — run
  kill/launch as SEPARATE commands.
- `pgrep -af foo` matches its own wrapper — filter `| grep -v "eval '" | grep -v pgrep`.
- RSL-RL resume writes a NEW timestamped run dir, CONTINUES iteration numbering.
- Foreground `sleep` blocked by harness — use `timeout`-bounded until-loops / background jobs.
- `gym env.step` returns a 5-tuple.
- **2048 envs OOMs the distillation/FT tasks on this GPU (7.62 GiB) — use 1024.** PPO teacher runs
  are fine at 4096 (much smaller per-env observation; no 3100-dim history storage).
- **`play.py --checkpoint <name>` alone does NOT search `--load_run`** — it calls
  `retrieve_file_path()` on whatever string you pass, so it must be a real (repo-relative or
  absolute) path to the `.pt` file, not just a filename. Bit us launching the v2 distill GUI check
  this session.
- **`OnPolicyRunner.load()` unconditionally reads `loaded_dict["infos"]`** — any hand-built
  checkpoint (like an FT-init merge) MUST include an `"infos"` key (`None` is fine) or `load()`
  KeyErrors. `make_student_ft_init.py` already does this.
- **TorchScript export of custom nn.Module attributes**: avoid `Optional[Tensor]`/`X | None`
  annotations under `from __future__ import annotations` in anything that gets `torch.jit.script`'d
  — use an always-real-Tensor sentinel instead, or `@torch.jit.unused` the method (root-caused in
  Phase 7, the fix pattern is now baked into `TCNStudentNet`, no need to redo it).
- **Stock ONNX exporter assumes `nn.Sequential` actors** — any future non-MLP student/actor
  architecture needs the same `_export_tcn_policy_as_onnx`-style workaround in `play.py` (already
  generalized for Phase 8's FT actor, dispatches on any net with `.history_len`).
- **Open-loop free-base velocity probes are falling-contaminated** — never judge propulsion
  direction from them (`open-loop-probe-falling-artifact` memory). Fixed-base probes
  (`fk_foot_traj.py` geometry, `pd_track_probe.py` tracking) are the trustworthy oracles.
- Stand-mode deadband (`stand_cmd_deadband_lin/ang` 0.005/0.05): cmd inside deadband → frozen
  phase, clock obs (0,0), both-stance targets. Deploy rule: Pi must reproduce this.
- **Standalone `import PLEN_ISSAC.tasks...` (or any isaaclab import) cannot run without the Sim app
  launched** — the chain hits `from pxr import Usd`, which only resolves once Isaac Sim's app is up.
  Don't try to sanity-import task/cfg modules from a bare python REPL outside `hydra_task_config`;
  use `py_compile` for syntax checks and the real Isaac smoke test for import/registration checks.

## Teacher consolidation record (for context — champion already decided, don't re-litigate)

| | v11 | v12 | v13 (champion) |
|---|---|---|---|
| run dir | `2026-07-17_09-24-22` | `2026-07-17_12-08-52` | `2026-07-17_21-28-46` |
| entropy_coef | 0.001 | 0.003 | **0.002** |
| peak checkpoint | `model_6500`, ep 1354, fwd 0.190, cmd 0.87 | `model_7000`, ep ~1390, fwd 0.27, std 0.31, cmd 0.81 | `model_8400`, std flat 0.28-0.30 |
| GUI verdict | "looks great, walks stable" (slow, low leg lift) | "faster, more standard pose, but joints shake" | **"win both" — faster + less shake than either** |

`entropy_coef` 0.002 is the validated anti-jitter fix (v12's 0.003 let `noise_std` re-inflate
0.35→0.52; v13 held it flat and jitter measurably dropped). Reused as-is in Phase 8's `StudentFTPPOCfg`.

## Phase 7 distillation record (for context — pipeline validated, don't re-litigate)

Three real bugs were found+fixed getting a student walking in the GUI: (1) `train.py`'s teacher
checkpoint-path resolver assumed `agent_cfg.experiment_name`, 404'd on distillation's
`plen_student` dir instead of the teacher's `plen_teacher` dir — fixed with a
`"Distillation" in algorithm.class_name` substring check. (2) `TCNStudentNet._last_belief` as
`Optional[Tensor]` broke `torch.jit.script` under `from __future__ import annotations` — fixed to
an always-real-Tensor sentinel (see Ops gotchas above). (3) Stock ONNX exporter assumed
`nn.Sequential` — fixed with a custom exporter keyed on `.history_len`/`.frame_dim` (also see Ops
gotchas). v1 distillation (`model_8499`) walked but underperformed the teacher (GUI: "like v11, not
v13") — root cause was `Curriculum/mean_cmd_scale` drifting to 0.34 during BC training instead of
staying near the teacher's 0.89. **v2 fixed this** (`cmd_curriculum_frozen=True,
cmd_curriculum_init=0.89` in `PlenIssacDistillEnvCfg`) and reached `mean_cmd_scale=0.89` exactly —
GUI-verified faster and smoother than v1, though still slower than the teacher (see #1 NEXT ACTION
above — this residual gap is exactly what Phase 8's PPO fine-tune targets).

## Robot facts (quick reference)

0.36 kg PLEN2, 12 leg DOF (hip yaw/ROLL, knee ×2, ankle pitch/ROLL — rolls EXIST), 6 arm joints
locked, MG90S servos (0.18 Nm cap, 10.5 rad/s no-load; Kp=20, Kd=0.05, DR (0.5,1.5) — plant is
CORRECT, the 2026-07-16 plant-limit theory was refuted by `pd_track_probe.py`), 100 Hz policy /
1 kHz physics, self-collisions OFF (only soft proximity penalties keep legs apart). Reference gait:
`motions/46_Walk_Forward.json`, 1.58 s cycle, sagittal gain 1.4 + ankle push-off 0.15 + hip yaw
0.15. Teacher-student per Katayama et al. 2504.00614; deploy target Raspberry Pi 5. Phases 5b/10/11
blocked on physical hardware.
