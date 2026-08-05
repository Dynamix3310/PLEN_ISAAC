# Phase 8 — PPO fine-tune of the distilled student (asymmetric actor-critic): design & recon

Written 2026-07-18 while the v2 distillation trains (GPU busy — **code + this doc + CPU smoke only
this session; no Isaac/GPU launches**, per the standing sign-off rule and to not disturb the running
run). PLAN.md §Phase 8: fine-tune the distilled TCN student with PPO — actor = the proprio-only TCN
student, critic = a privileged-obs MLP (asymmetric) — to close the student↔teacher speed gap and
harden the proprio-only policy before deployment. All recon below was verified by reading the
installed `rsl-rl-lib 3.1.2` source (`~/miniforge3/envs/env_isaaclab/.../site-packages/rsl_rl`), the
version Isaac Lab actually runs.

## Recon findings (read before touching anything)

1. **Custom policy WITHOUT forking rsl_rl.** `OnPolicyRunner._construct_algorithm`
   (`on_policy_runner.py:416`) does `actor_critic_class = eval(self.policy_cfg.pop("class_name"))`;
   the module has `import rsl_rl` (line 16), so `setattr(rsl_rl.modules, "TCNActorCritic", cls)` +
   `class_name = "rsl_rl.modules.TCNActorCritic"` resolves. The stock `"PPO"` algorithm resolves
   directly (imported at line 17). Registration reuses `register_with_rsl_rl()` (now also injects
   `TCNActorCritic`), called at import time by `rsl_rl_student_ft_cfg.py`.
2. **`ActorCritic` contract** (`modules/actor_critic.py`): `__init__(obs, obs_groups, num_actions,
   actor_obs_normalization, critic_obs_normalization, actor_hidden_dims, critic_hidden_dims,
   activation, init_noise_std, noise_std_type="scalar", …, **kwargs)` — unknown kwargs are
   printed+ignored. It builds `self.actor` (MLP), `self.critic` (MLP → value), both
   `EmpiricalNormalization` normalizers, and `self.std` (Parameter, `num_actions`). Obs slicing is
   done BY the module: `get_actor_obs`/`get_critic_obs` concat the `obs_groups` lists. `act`,
   `act_inference`, `evaluate`, `get_actions_log_prob`, `update_normalization`, `reset`,
   `action_mean/std/entropy` all route through `self.actor`/`self.critic`/`self.std` — so swapping
   `self.actor` for the TCN net after `super().__init__` is sufficient; no other override is needed.
3. **`StudentTeacherTCN` cannot run under PPO** (no critic/value, `evaluate()` returns teacher
   actions, no `get_actions_log_prob`). A new `ActorCritic` subclass — `TCNActorCritic` — is
   required.
4. **`OnPolicyRunner.load()` resume semantics** (`on_policy_runner.py:309-326`):
   `resumed = policy.load_state_dict(model_state_dict)`. If it returns **True** → optimizer + iter
   restored (real resume). If **False** → fresh Adam, iteration 0, and `optimizer_state_dict`/`iter`
   are **never read**. There is no strict flag at the runner, so the distill→FT key remap must live
   in the policy's own `load_state_dict` override (exactly like `StudentTeacher.load_state_dict`).
   **Caveat that bit us:** `load()` ends with `return loaded_dict["infos"]` **unconditionally** — so
   the FT-init checkpoint MUST carry an `"infos"` key or `load()` KeyErrors (see D2 / Files §5).
5. PPO (`algorithms/ppo.py`) has no MLP assumptions; `obs_batch` is the full TensorDict of ALL obs
   groups; `RolloutStorage` (`training_type="rl"`) stores every group generically (the 3100-dim
   history included), reshapes rewards/dones via `.view(-1, 1)`, and needs `evaluate` → `(N, 1)`.
   RND optional via `rnd_cfg` (left `None`). Symmetry unused.
6. **Checkpoint key inventories.** Distill checkpoint: `student.{encoder,head,recon}.*`,
   `student_obs_normalizer.*`, `teacher.*`, `teacher_obs_normalizer.*`, `std` (12-dim, 0.1). Teacher
   PPO checkpoint: `actor.*`, `critic.*`, `actor_obs_normalizer.*`, `critic_obs_normalizer.*`, `std`
   (~0.29). `MLP` is an `nn.Sequential` (first Linear = key `…0.weight`, so critic input width =
   `critic.0.weight.shape[1]` = 114). `EmpiricalNormalization` buffers: `_mean/_var/_std` shape
   `(1, D)`, `count`.
7. **`TCNActorCritic` state_dict keys** (after the actor swap): `actor.{encoder,head,recon}.*`,
   `actor_obs_normalizer.*`, `critic.*` (MLP 114→[512,256,128]→1, identical to the teacher critic),
   `critic_obs_normalizer.*`, `std`. So the distill/merged `student.* → actor.*` +
   `student_obs_normalizer.* → actor_obs_normalizer.*` remap lands exactly on the module's keys.
8. **JIT/ONNX export.** `export_policy_as_jit` (`_TorchPolicyExporter`) copies `policy.actor` if
   present else `policy.student`; both resolve to a `TCNStudentNet`, and `torch.jit.script` works
   because `reconstruct_last` is `@torch.jit.unused` and `_last_belief` is a real Tensor (Phase-7
   lesson) — no JIT change needed. Stock `export_policy_as_onnx` (`_OnnxPolicyExporter`) builds its
   dummy input from `self.actor[0].in_features`, which **breaks** on the non-subscriptable
   `TCNStudentNet` — so play.py dispatches the TCN net to `_export_tcn_policy_as_onnx` (D7).

## Design decisions (D1–D10)

- **D1 — `TCNActorCritic(ActorCritic)`** in `tcn_student_teacher.py`: pop the TCN kwargs, call
  `super().__init__` with the cfg (its `actor_hidden_dims=[64]` builds a throwaway MLP the parent
  also uses to build the real critic + normalizers + std + obs plumbing), then replace
  `self.actor = TCNStudentNet(...)`. Inherited `act/act_inference/evaluate/…` are correct as-is.
- **D2 — Critic warm-start from teacher v13** via a standalone pre-merge script
  (`make_student_ft_init.py`) producing a distill-format init checkpoint at
  `logs/rsl_rl/plen_student_ft/00_init/model_0.pt`. A random critic is the #1 forgetting risk; the
  teacher critic's input (114-dim `critic` obs) and architecture (`[512,256,128]` elu) are identical
  to what `TCNActorCritic` builds, so weights + normalizer stats slot in directly. Launch is then
  plain stock `--resume --load_run 00_init --checkpoint model_0.pt` → **zero train.py changes**.
  The saved dict is `{"model_state_dict": merged, "iter": 0, "infos": None}` — `"infos"` is REQUIRED
  (recon fact 4); no `optimizer_state_dict` (never read on a False load).
- **D3 — forgetting mitigations:** merged-checkpoint `std=0.2` (distill's 0.1 is too cold, teacher's
  healthy band is 0.28–0.31); `learning_rate=3e-4`, `schedule="adaptive"`, `desired_kl=0.01`;
  `entropy_coef=0.002` (validated anti-jitter value from teacher v13 — do not re-tune); no
  actor-freeze warmup (warm critic makes it unnecessary); **RND off** (`rnd_cfg` left None).
- **D4 — keep the recon decoder** params in the actor (unused under PPO — `grad=None`, Adam skips
  them; single GPU, no DDP). Keeps the `student.* → actor.*` remap total and preserves the option to
  revive the aux loss.
- **D5 — `PlenIssacStudentFTEnvCfg(PlenIssacDistillEnvCfg)`** with `cmd_curriculum_frozen=False`
  (adaptive again; PPO self-paces like the teacher did). `cmd_curriculum_init=0.89` inherited;
  rewards/DR untouched.
- **D6 — new gym id `PLEN-Flat-StudentFT-v0`**; new `rsl_rl_student_ft_cfg.py`;
  `experiment_name="plen_student_ft"`; `obs_groups={"policy": ["student_history"], "critic":
  ["critic"]}`; stock `OnPolicyRunner` + stock `"PPO"`.
- **D7 — generalize play.py's TCN export** to dispatch on the net (found via `student` OR `actor`
  attr) having `history_len`, not on the attribute name. Teacher's Sequential actor has no
  `history_len` → stock ONNX path preserved. `_export_distill_policy_as_onnx` → renamed
  `_export_tcn_policy_as_onnx(net, …)`.
- **D8 — CPU smoke `test_tcn_actor_critic.py`** incl. one real `PPO.update()` on synthetic storage.
- **D9 — add `student_history_len`/`frame_dim`** (+ a `history_rule` string) to `--dump_ref`'s npz
  when a TCN net is present (closes the PHASE7_DESIGN.md deployment TODO).
- **D10 — run at 1024 envs** (validated VRAM bound for 3100-dim storage on the 8 GB card),
  `num_steps_per_env=24`, `max_iterations=1500`.

## Files (all in the worktree; NOT committed — user commits at milestones)

| file | change |
|---|---|
| `.../plen_issac/agents/tcn_student_teacher.py` | + `TCNActorCritic(ActorCritic)` (actor swap + `student.*→actor.*` load remap returning False); `register_with_rsl_rl()` also injects `TCNActorCritic`; `+ActorCritic` import. `TCNStudentNet`/`StudentTeacherTCN`/`PlenDistillation` untouched. |
| `.../plen_issac/agents/rsl_rl_student_ft_cfg.py` | NEW — `TCNActorCriticCfg`/`StudentFTPPOCfg`/`StudentFTRunnerCfg`; calls `register_with_rsl_rl()` at import. |
| `.../plen_issac/plen_issac_env_cfg.py` | + `PlenIssacStudentFTEnvCfg(PlenIssacDistillEnvCfg)` with `cmd_curriculum_frozen=False`. |
| `.../plen_issac/__init__.py` | register `PLEN-Flat-StudentFT-v0`. |
| `scripts/rsl_rl/make_student_ft_init.py` | NEW — pure-torch CPU merge (`merge_ft_init` + CLI); writes `{model_state_dict, iter:0, infos:None}`. |
| `scripts/rsl_rl/train.py` | **NO CHANGES** — the `00_init` pseudo-run makes plain `--resume` resolve via the stock branch; `load_state_dict → False` gives a fresh optimizer at iteration 0. Interrupted FT runs resume through the returns-True branch. |
| `scripts/rsl_rl/play.py` | `_export_distill_policy_as_onnx` → `_export_tcn_policy_as_onnx(net,…)`; unified TCN dispatch on `student`/`actor` + `history_len`; `--dump_ref` records `student_history_len`/`frame_dim`/`history_rule`. |
| `scripts/rsl_rl/test_tcn_actor_critic.py` | NEW — CPU smoke (construction, PPO contract, distill-load remap, merged FT-init load, self round-trip, one real `PPO.update()`). |

## Launch recipe (LATER — needs: v2 distill finished + GUI verdict, GPU free, user go)

```bash
# 0. user picks the student checkpoint (v1 model_8499 vs v2 final) after the GUI verdict, then:
python scripts/rsl_rl/make_student_ft_init.py \
    --student logs/rsl_rl/plen_student/<run>/model_XXXX.pt
    # --teacher defaults to logs/rsl_rl/plen_teacher/2026-07-17_21-28-46/model_8400.pt; --std 0.2
# 1. Isaac GPU smoke (~5 iters, 256 envs): verify the load logs "not a resume"/iteration 0, a sane
#    (small, warm-critic) value loss, KL not exploding, no resolve_obs_groups error.
# 2. real run (user sign-off):
python -u scripts/rsl_rl/train.py --task PLEN-Flat-StudentFT-v0 --headless --device cuda \
    --num_envs 1024 --max_iterations 1500 --seed 0 \
    --resume --load_run 00_init --checkpoint model_0.pt
```

**Gates (project pattern).** +300 sanity: mean reward ≥ the iteration-0 value estimate (a crash
below = forgetting → kill); `std` in 0.1–0.4; curriculum ≥ 0.89 not regressing; adaptive LR not
pinned. ~800 kill-gate: reward up, curriculum past ~0.92, `std` < 0.4. Final: **GUI A/B verdict**
(TEMP-VIEW) — FT checkpoint vs pre-FT student vs teacher v13; success = walks ≥ teacher speed at cmd
~0.9, no new jitter, gait character preserved. Do the pre-FT GUI pass BEFORE launching so the A/B
baseline is fresh.

## Deployment note (extends `--dump_ref`)

For a TCN policy the `policy.onnx` input is the flattened proprio-history window (normalizer baked
in by the exporter). The Pi keeps a `history_len`-frame ring buffer of the 62-dim proprio frame
(same order as the `policy` obs group), **newest frame LAST**, zero-filled on boot, flattened to
`history_len*frame_dim = 3100` and fed each policy step. `deploy_ref.npz` now records
`student_history_len`, `frame_dim`, and a `history_rule` string alongside the residual-mode gait
table. Everything else (gait ref table, amplitude ramp, clock/stand rules, EMA) is unchanged from
the teacher bundle — the FT actor is a drop-in for the distilled student.

## Verification done this session (CPU only)

- `test_tcn_actor_critic.py` — **all checks pass** (construction; PPO contract incl.
  `act_inference == action_mean`; distill-load remap → False with actor weights carried, normalizer
  stats carried, teacher dropped, critic left at random init; merged FT-init load → False, critic +
  critic-normalizer warm-started from teacher, `std`=0.2, actor from student; self round-trip →
  True; one real `PPO.update()` → finite value/surrogate/entropy).
- `test_tcn_student.py` — Phase-7 smoke **still passes** (no regression from the shared-file edit).
- `py_compile` on all touched files — clean.
- `make_student_ft_init.py` CLI end-to-end on synthetic checkpoints — output has
  `{model_state_dict, iter, infos}`, FT-init state groups only (no `teacher.*`), `std`=0.2, critic
  input 114.

## Open items / risks

- **Import/gym-registration check deferred.** `import PLEN_ISSAC.tasks.direct.plen_issac` (and any
  standalone import of the cfg/env modules) pulls in `isaaclab`, which imports `pxr` (USD) — only
  available once the Sim app is launched. So the gym-registration + configclass-instantiation check
  can only run at launch time (the first Isaac smoke, gated on user go), NOT standalone this session.
  Mitigations already in place: `py_compile` clean; `rsl_rl_student_ft_cfg.py` mirrors the proven
  `rsl_rl_distill_cfg.py` exactly (same bases, same bare-assignment style, same
  `register_with_rsl_rl()` import-time call); `TCNActorCritic` construction is fully exercised by the
  CPU smoke. First failure mode of the Isaac smoke — cheap to fix if a field name mismatches.
- **Unclaimed `policy` obs group** under `resolve_obs_groups` — Phase 7 survived the analogous case
  (unclaimed `critic`); first thing to watch in the Isaac smoke.
- **Adaptive LR spike early** (small KL on a converged policy → LR ratchets up); fallback
  `schedule="fixed"`, lr 3e-4.
- **std drift**: band 0.1–0.4, kill at 0.4 (v4/v13 history).
- **VRAM**: 1024 envs is the validated bound for 3100-dim storage on the 8 GB card; don't raise
  without measuring.
- **Forgetting despite warm critic**: recovery ladder = reload `00_init` → `desired_kl` 0.005 →
  `num_learning_epochs` 3; actor-freeze warmup only as a last resort (custom code).
- **Cfg drift**: the TCN kwargs in `TCNActorCriticCfg` MUST stay identical to `TCNStudentTeacherCfg`
  or the remap loads mismatched shapes — smoke check 3 catches this.
