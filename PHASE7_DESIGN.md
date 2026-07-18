# Phase 7 — TCN belief encoder + student distillation: design & recon findings

Written 2026-07-17 while v12 trains (GPU busy — code + CPU smoke only this session; Isaac
integration smoke needs the GPU). PLAN.md §Phase 7 flagged one "critical unresolved gap": whether
the installed `rsl_rl` can host a custom (non-MLP) student without hand-rolling the training loop.
**Answer: it can — findings below, from reading the installed package source
(`~/miniforge3/envs/env_isaaclab/.../site-packages/rsl_rl`, the version Isaac Lab actually runs).**

## Recon findings (read before touching anything)

1. **Custom policy class WITHOUT forking rsl_rl.** `distillation_runner.py:156` does
   `student_teacher_class = eval(self.policy_cfg.pop("class_name"))` — `eval` resolves in that
   module's globals, which contain `import rsl_rl` (line 14) and the from-import of
   `rsl_rl.modules`/`rsl_rl.algorithms` (so both submodules exist as attributes). Therefore:
   `setattr(rsl_rl.modules, "StudentTeacherTCN", cls)` + `class_name =
   "rsl_rl.modules.StudentTeacherTCN"` resolves cleanly. Same trick for the algorithm at line 162
   (`"rsl_rl.algorithms.PlenDistillation"`). Registration lives in
   `agents/tcn_student_teacher.py::register_with_rsl_rl()`, called at import time by the cfg
   module — hydra imports the cfg before the runner is constructed, so ordering is guaranteed.
2. **The Distillation algorithm is DAgger-style on-policy BC** (`algorithms/distillation.py`):
   student acts in the env (with its own noise), teacher runs `evaluate()` on the SAME obs →
   `privileged_actions` stored; `update()` replays the rollout **in time order**
   (`storage.generator()` yields step 0..N-1 across all envs — `rollout_storage.py:154`) calling
   `act_inference` per step, MSE to teacher actions, backward every `gradient_length` steps.
   `reset(dones)`/`detach_hidden_states` hooks are called per replayed step, so stateful students
   are supported — but we don't need statefulness (below).
3. **Storage keeps the FULL obs TensorDict** (all groups, not just what the nets consume) — the
   privileged reconstruction target (`critic[62:114]`) is available in `update()` for free.
4. **`RslRlVecEnvWrapper` is group-agnostic**: `TensorDict(obs_dict)` passes through whatever keys
   `_get_observations()` returns (`vecenv_wrapper.py:149`). `DirectRLEnv` declares gym spaces only
   for `policy`/`critic` (`direct_rl_env.py:590-602`) but never validates extra keys (and the env
   checker is disabled) — a third `student_history` key flows end-to-end untouched. The env-side
   `_observation_noise_model` (cfg-level, unused here) would only touch `"policy"`.
5. **Teacher loading path** (`train.py:175` + `OnPolicyRunner.load` → `StudentTeacher.
   load_state_dict`, `student_teacher.py:181-196`): when the checkpoint contains `actor.*` keys
   (a PPO checkpoint), they're renamed to `teacher.*`, `actor_obs_normalizer.*` →
   `teacher_obs_normalizer.*`, `loaded_teacher=True`, returns "not a resume". Consequences:
   - launch distillation with `--load_run <teacher run> --checkpoint model_XXXX.pt`;
   - `teacher_hidden_dims` MUST equal the PPO actor's `[512,256,128]` + `activation="elu"`;
   - `teacher_obs_normalization=True` is REQUIRED (PPO used EmpiricalNormalization; Identity
     would have no slots for the loaded stats);
   - the teacher obs group must be `["policy"]` (the 62-dim proprio the actor was trained on).
   - **`train.py:175/205` gates this load on `algorithm.class_name == "Distillation"` (exact
     string) — our class_name differs, so those two conditions must become a substring check
     (`"Distillation" in ...`). train.py is project-owned; patched.**
6. **`Distillation.__init__` takes no `**kwargs`** — extra cfg fields (recon coef etc.) must be
   consumed by the subclass's own `__init__` before `super().__init__`.
7. `clip_grad_norm_` targets `self.policy.student.parameters()` (`distillation.py:144`) — the
   whole student net (encoder + head + recon decoder) must live under the `student` attribute.

## Architecture (Katayama et al. 2504.00614, teacher-student)

- **History**: env-side ring buffer, `H=50` steps (0.5 s @ 100 Hz policy rate) of the SAME 62-dim
  noisy proprio vector the teacher's actor sees (incl. sin/cos gait clock; per-step Table II noise
  and per-episode bias baked into each frame, exactly what the real robot's own history buffer
  would contain). Flattened to `(N, 50*62=3100)` as a new obs key `student_history`; zero-filled
  on reset (zeros = "no history yet" signature, reproducible on the Pi). Env cost: 50 MB @ 4096
  envs. Guarded by `cfg.student_history_len = 0` (off ⇒ key absent, PPO runs unchanged).
  Newest frame LAST (`[..., -1, :]` = current step) — the head consumes that slice as its
  "current obs", so no separate current-obs group is needed.
- **Why env-side, not net-side state**: the stored obs then already contain the full window, so
  the time-ordered replay in `update()` is correct by construction — no hidden-state
  save/restore, no `reset(dones)` bookkeeping in the module, and `gradient_length` chunking
  can't sever a dependency that lives inside a single stored tensor.
- **Student net** (`StudentTeacherTCN.student`, single module for the grad-clip contract):
  - `CausalTCNEncoder`: reshape `(B,3100)→(B,62,50)`; 4 causal dilated Conv1d blocks
    (62→64→64→64→64 ch, kernel 5, dilations 1/2/4/8, left-pad only, ELU) — receptive field
    `1+(5−1)(1+2+4+8)=61 ≥ 50`, i.e. the belief sees the whole window; take the last timestep →
    belief `z ∈ R^64`. (Paper specifies "causal TCN over ~50-step history"; exact channel counts
    are our choice pending the paper's appendix — revisit at Phase 8 fine-tune if capacity binds.)
  - Action head: `cat(proprio_now(62), z(64)) → MLP [256,128] → 12` (ELU).
  - Recon decoder: `z → MLP [128] → 52`, trained to regress the privileged tail
    `critic_obs[62:114]` (mass/COM/friction/push/contacts... — the stage-5 privileged block).
    Decoder output is NOT used by the action path (pure auxiliary, per the paper).
- **Loss**: `behavior_MSE(student_actions, teacher_actions) + recon_coef ·
  MSE(decoder(z), privileged)`, `recon_coef=0.5` (cfg field, tune by eye on the loss curves).
- **Noise**: `init_noise_std=0.1` scalar — small DAgger exploration around the student mean.
- Student obs normalization ON (3100-dim EmpiricalNormalization; window-position duplicates of
  the same stat are wasteful but harmless).

## Files (all in the worktree)

| file | change |
|---|---|
| `.../plen_issac/agents/tcn_student_teacher.py` | NEW — encoder/net/`StudentTeacherTCN`/`PlenDistillation`/`register_with_rsl_rl()` |
| `.../plen_issac/agents/rsl_rl_distill_cfg.py` | NEW — `@configclass` cfgs + `DistillRunnerCfg` (experiment_name `plen_student`, obs_groups `{"policy": ["student_history"], "teacher": ["policy"]}`) |
| `.../plen_issac/plen_issac_env_cfg.py` | `student_history_len: int = 0` (50 for distillation runs, via cfg or env-cfg entry override) |
| `.../plen_issac/plen_issac_env.py` | `_student_obs_history` buffer: zero rows in `_reset_idx`, roll+write+emit in `_get_observations` |
| `.../plen_issac/__init__.py` | register `rsl_rl_distill_cfg_entry_point` |
| `scripts/rsl_rl/train.py` | lines 175/205: `"Distillation" in agent_cfg.algorithm.class_name` |
| `scripts/rsl_rl/test_tcn_student.py` | NEW — pure-torch CPU smoke (no Isaac): shapes, causality, teacher-load mapping, one `PlenDistillation.update()` on synthetic storage |

## Launch recipe (AFTER v12 verdict + user go; GPU must be free)

```bash
python -u scripts/rsl_rl/train.py --task PLEN-Flat-Direct-v0 --headless --device cuda \
  --num_envs 2048 --max_iterations 2000 --seed 0 \
  --agent rsl_rl_distill_cfg_entry_point \
  --load_run <teacher run dir> --checkpoint <teacher model_XXXX.pt>
```
- 2048 envs (not 4096): storage now carries the 3100-dim history per step
  (~0.6 GB at 2048); BC needs far fewer samples than PPO anyway.
- env cfg must set `student_history_len=50` for this run (the distill cfg entry point's env
  override — set it via hydra `env.student_history_len=50` on the CLI or a small env-cfg variant).
- Gates: behavior loss ↓ monotonic from ~1e-1; recon loss ↓; then `play.py` GUI with the STUDENT
  (its `act_inference` path) — walk quality vs teacher is the verdict, same TEMP-VIEW pattern.
- Distillation checkpoints resume normally (student keys present → resume branch).

## Deployment note (extends `--dump_ref`)

Student ONNX input = flattened 3100-dim history (normalizer baked in by the exporter). The Pi
keeps the same 50-frame ring buffer (zeros on boot), newest-last, flattens, feeds. Add
`student_history_len` + frame layout to `deploy_ref.npz` when the student ships. Phase 8
(PPO fine-tune, asymmetric critic) reuses this module unchanged — actor = the same
`StudentTeacherTCN.student`.

## Open items / risks

- TCN channel sizes & recon_coef are engineering guesses pending the paper's appendix; both are
  cfg knobs, not code.
- `resolve_obs_groups` default-sets `["teacher"]`: our explicit obs_groups dict covers policy +
  teacher; if it errors on the extra `critic` group being unclaimed, map it to teacher's set or
  extend obs_groups with an ignore — check in the Isaac smoke (cheap, first failure mode).
- Storage stores `student_history` twice in effect (inside history + current frame equals
  `policy` key's content) — memory, not correctness. If VRAM binds at 2048 envs, drop to 1024.
