# Phase 8 — Student PPO fine-tune (asymmetric actor-critic): implementation plan

> **For the implementing model (Claude Sonnet).** All recon below was verified 2026-07-18 by reading
> the installed `rsl-rl-lib 3.1.2` source and the worktree — trust it, do not re-derive. Deliverable
> this session: **code + `PHASE8_DESIGN.md` + CPU smoke only. NO GPU runs** — a Phase-7 v2
> distillation run is training right now (PID may differ later; check `nvidia-smi`), and the standing
> rule is user sign-off before any GPU run anyway.

## Context

Phase 7 distillation works: TCN student (`model_8499`, run `plen_student/2026-07-18_00-13-35`)
walks, but slower than its teacher v13 `model_8400` (project champion) — v1 distill's cmd curriculum
drifted to 0.34. A v2 distill run with frozen curriculum (0.89) is training now
(`plen_student/2026-07-18_21-53-41`, 1800 iters, 1024 envs). Phase 8 per `PLAN.md` §Phase 8:
**fine-tune the distilled student with PPO** — actor = TCN student (proprio history only), critic =
privileged-obs MLP (asymmetric) — to close the student-teacher gap and harden the proprio-only
policy before deployment. Catastrophic forgetting is the #1 risk; final judge is the user's GUI A/B
(student-before vs student-after vs teacher).

**Work in the worktree** `/home/dynamix/ws/PLEN_ISAAC/.claude/worktrees/stage1-reward-rebalance/`
(branch `worktree-stage1-reward-rebalance`; all Phase-7 code is there, uncommitted). Task package
path abbreviated below as `.../plen_issac/` =
`source/PLEN_ISSAC/PLEN_ISSAC/tasks/direct/plen_issac/`. Do NOT commit — user commits at milestones.
Do not touch upstream IsaacLab (`/home/dynamix/IsaacLab_ref/...`) or installed rsl_rl.

## Verified recon facts (do not re-derive)

**rsl_rl (installed `rsl-rl-lib 3.1.2`,
`~/miniforge3/envs/env_isaaclab/lib/python3.11/site-packages/rsl_rl`):**

1. `OnPolicyRunner._construct_algorithm` (`on_policy_runner.py:416-423`) resolves policy/algorithm
   classes via `eval(class_name)` in module globals that contain `import rsl_rl`. A **dotted**
   `"rsl_rl.modules.TCNActorCritic"` resolves after `setattr(rsl_rl.modules, "TCNActorCritic", cls)`
   (bare name would NameError). Same trick Phase 7 already uses (`register_with_rsl_rl()` in
   `.../agents/tcn_student_teacher.py:249-261`). Stock `"PPO"` resolves directly.
2. **`ActorCritic` contract** (`modules/actor_critic.py`): `__init__(obs, obs_groups, num_actions,
   actor_obs_normalization, critic_obs_normalization, actor_hidden_dims, critic_hidden_dims,
   activation, init_noise_std, noise_std_type="scalar", ..., **kwargs)` — unknown kwargs
   printed+ignored. Methods PPO calls: `act(obs, **kwargs)`, `act_inference(obs)`,
   `evaluate(obs, **kwargs)` → value, `get_actions_log_prob(actions)`, `update_normalization(obs)`,
   `reset(dones)`, properties `action_mean/action_std/entropy`; `is_recurrent=False`; noise =
   `self.std` Parameter (num_actions,). Obs slicing is done BY THE MODULE via
   `get_actor_obs`/`get_critic_obs` (concat of `obs_groups` lists); asserts each group is 2-D
   `(N, D)` — `student_history` is already flattened `(N, 3100)`, fine.
3. **`StudentTeacherTCN` CANNOT run under PPO** (no critic/value, `evaluate()` returns teacher
   actions, no `get_actions_log_prob`, `act`/`evaluate` lack `**kwargs`). A new `ActorCritic`
   subclass is required.
4. `load_state_dict(state_dict, strict=True) -> bool` semantics in `OnPolicyRunner.load()`
   (`on_policy_runner.py:309-326`): return **True** → optimizer + iter restored (real resume);
   return **False** → fresh Adam, iteration 0, `optimizer_state_dict`/`iter` never read. No strict
   flag at the runner — remapping must live in the policy's own `load_state_dict` override (exactly
   like `StudentTeacher.load_state_dict`'s `actor.*→teacher.*` rename).
5. PPO (`algorithms/ppo.py`) has no MLP assumptions; `obs_batch` is the full TensorDict of ALL env
   obs groups; `RolloutStorage` stores every group generically (the 3100-dim history included).
   RND optional via `rnd_cfg` (leave `None`). Symmetry unused.
6. Distill checkpoint keys: `student.encoder.*`, `student.head.*`, `student.recon.*`,
   `student_obs_normalizer.*`, `teacher.*`, `teacher_obs_normalizer.*`, `std` (12-dim, 0.1).
   Teacher PPO checkpoint keys: `actor.*`, `critic.*`, `actor_obs_normalizer.*`,
   `critic_obs_normalizer.*`, `std` (~0.29).

**Worktree:**

7. `TCNStudentNet` (`.../agents/tcn_student_teacher.py:76`): attrs `frame_dim=62`,
   `history_len=50`; `forward(flat_history (B,3100)) → (B,12)` actions; submodules `encoder`
   (CausalTCNEncoder, belief 64), `head` (MLP 62+64→256→128→12), `recon` (64→128→52,
   `reconstruct_last()` is `@torch.jit.unused`). Reused as-is — no changes.
8. Env obs dict (when `cfg.student_history_len=50`): `policy` (62), `critic` (114 = 62 proprio +
   52 privileged), `student_history` (3100, ring buffer zeroed on reset). Wrapper is
   group-agnostic; unclaimed groups are fine (Phase 7 left `critic` unclaimed, worked).
9. `PlenIssacDistillEnvCfg` (`.../plen_issac_env_cfg.py:480-491`): base + `student_history_len=50`,
   `cmd_curriculum_init=0.89`, `cmd_curriculum_frozen=True`.
10. Teacher PPO cfg (`.../agents/rsl_rl_ppo_cfg.py`): critic `[512,256,128]` elu over 114-dim
    `critic` group — **identical shape** to what stock `ActorCritic.__init__` will build here, so
    teacher critic weights slot in directly.
11. `train.py`: runner chosen by `agent_cfg.class_name` (`"OnPolicyRunner"`/`"DistillationRunner"`);
    checkpoint load gated on `agent_cfg.resume or "Distillation" in algorithm.class_name`; resume
    path resolves under the cfg's own `experiment_name` root.
12. `play.py`: exporter dispatch at ~line 221 keys on `hasattr(policy_nn, "student")`;
    `_export_distill_policy_as_onnx` (~line 91) builds the ONNX dummy input from
    `student.history_len * student.frame_dim`. `--dump_ref` writes `deploy_ref.npz` (~lines
    229-276) but does not yet record student history fields.
13. Checkpoints: teacher champion `logs/rsl_rl/plen_teacher/2026-07-17_21-28-46/model_8400.pt`;
    student v1 `logs/rsl_rl/plen_student/2026-07-18_00-13-35/model_8499.pt`; student v2 in flight
    `logs/rsl_rl/plen_student/2026-07-18_21-53-41/` (paths relative to worktree `logs/`).

## Design decisions (already made — implement, don't re-litigate)

- **D1**: `TCNActorCritic(ActorCritic)` lives in `.../agents/tcn_student_teacher.py`. Construction:
  pop TCN kwargs, call `super().__init__` with the cfg as-is (cfg passes `actor_hidden_dims=[64]`
  as a throwaway — same trick as Phase 7's `student_hidden_dims=[64]`; super also builds the real
  critic, both normalizers, std, obs plumbing), then replace `self.actor = TCNStudentNet(...)`.
- **D2**: **Critic warm-start from teacher v13** via a standalone pre-merge script producing a
  distill-format init checkpoint at `logs/rsl_rl/plen_student_ft/00_init/model_0.pt`. Launch is
  then plain stock `--resume --load_run 00_init --checkpoint model_0.pt` → **zero train.py
  changes**. A random critic is the #1 forgetting risk; the teacher critic's input (114-dim critic
  obs) and architecture are identical, stats valid.
- **D3**: forgetting mitigations — merged-checkpoint `std=0.2` (distill's 0.1 too cold, teacher's
  healthy band 0.28-0.31); `learning_rate=3e-4` with `schedule="adaptive"`, `desired_kl=0.01`;
  `entropy_coef=0.002` (validated anti-jitter value — do not re-tune); no actor-freeze warmup
  (complexity not justified given warm critic); **RND off** (`rnd_cfg` left None).
- **D4**: keep the recon decoder params in the actor (unused under PPO, `grad=None`, Adam skips
  them; single GPU, no DDP issue). Keeps the `student.* → actor.*` remap total and preserves the
  option of reviving the aux loss.
- **D5**: env cfg `PlenIssacStudentFTEnvCfg(PlenIssacDistillEnvCfg)` with
  `cmd_curriculum_frozen=False` (adaptive; PPO self-paces like the teacher did), init 0.89
  inherited. Rewards/DR untouched.
- **D6**: new gym id `PLEN-Flat-StudentFT-v0`; new cfg file `.../agents/rsl_rl_student_ft_cfg.py`;
  `experiment_name="plen_student_ft"`; `obs_groups={"policy": ["student_history"], "critic":
  ["critic"]}`; stock `OnPolicyRunner` + stock `"PPO"` algorithm.
- **D7**: generalize play.py's TCN export to dispatch on the net (found via `student` OR `actor`
  attr) having `history_len`, not on the attribute name.
- **D8**: CPU smoke `scripts/rsl_rl/test_tcn_actor_critic.py` incl. one real `PPO.update()` on
  synthetic storage (Phase-7 precedent: its smoke ran a real `PlenDistillation.update()`).
- **D9**: add `student_history_len`/`frame_dim` to `--dump_ref`'s npz now (closes PHASE7_DESIGN.md
  TODO).
- **D10**: run at 1024 envs (validated VRAM bound for 3100-dim storage on the 8 GB card),
  `num_steps_per_env=24`, `max_iterations=1500`.

## Files

### 1. `.../agents/tcn_student_teacher.py` — MODIFY

Add `TCNActorCritic(ActorCritic)` below `PlenDistillation`:

```python
class TCNActorCritic(ActorCritic):
    """Phase 8: actor = TCNStudentNet over the flat history; critic = stock privileged MLP."""

    def __init__(self, obs, obs_groups, num_actions,
                 history_len=50, recon_dim=52, head_hidden_dims=(256, 128),
                 recon_hidden_dims=(128,), tcn_channels=(64, 64, 64, 64),
                 tcn_kernel_size=5, tcn_dilations=(1, 2, 4, 8), **kwargs):
        super().__init__(obs, obs_groups, num_actions, **kwargs)
        # num_actor_obs = sum of obs_groups["policy"] dims = 3100; assert % history_len == 0
        # then: self.actor = TCNStudentNet(frame_dim=3100 // history_len, history_len=..., ...)

    def load_state_dict(self, state_dict, strict=True):
        # if any key startswith "student.":  (distill or merged FT-init checkpoint)
        #   remap student.* -> actor.*, student_obs_normalizer.* -> actor_obs_normalizer.*
        #   drop teacher.* and teacher_obs_normalizer.*
        #   pass through critic.*, critic_obs_normalizer.*, std if present
        #   if critic.* absent: load with strict=False + LOUD print("critic random, no warm-start")
        #   else nn.Module.load_state_dict(remapped, strict=True)
        #   return False   # fresh optimizer, iteration 0
        # else: return super().load_state_dict(state_dict, strict)   # True -> real FT resume
```

Extend `register_with_rsl_rl()` with `setattr(rsl_rl.modules, "TCNActorCritic", TCNActorCritic)`.
No changes to `TCNStudentNet` / `StudentTeacherTCN` / `PlenDistillation`. Inherited
`act/evaluate/get_actions_log_prob/update_normalization/reset` are correct as-is (`get_actor_obs`
→ (N,3100) matches `TCNStudentNet.forward`; `get_critic_obs` → (N,114) → stock critic). Mind the
`Optional[Tensor]` TorchScript lesson from Phase 7 — don't add None-typed Tensor attrs.

### 2. `.../agents/rsl_rl_student_ft_cfg.py` — NEW

Model on `rsl_rl_distill_cfg.py` (call `register_with_rsl_rl()` at module import).

```python
@configclass
class TCNActorCriticCfg(RslRlPpoActorCriticCfg):
    class_name = "rsl_rl.modules.TCNActorCritic"   # dotted — bare name won't eval
    init_noise_std = 0.2
    actor_obs_normalization = True     # 3100-dim; stats arrive via student_obs_normalizer remap
    critic_obs_normalization = True    # stats arrive from teacher critic_obs_normalizer
    actor_hidden_dims = [64]           # throwaway MLP, replaced by TCNStudentNet
    critic_hidden_dims = [512, 256, 128]   # MUST match teacher critic for warm-start
    activation = "elu"
    # TCN kwargs — MUST mirror TCNStudentTeacherCfg exactly (checkpoint shape compatibility):
    history_len = 50; recon_dim = 52
    head_hidden_dims = (256, 128); recon_hidden_dims = (128,)
    tcn_channels = (64, 64, 64, 64); tcn_kernel_size = 5; tcn_dilations = (1, 2, 4, 8)

@configclass
class StudentFTPPOCfg(RslRlPpoAlgorithmCfg):
    # class_name stays "PPO" (stock)
    value_loss_coef = 1.0; use_clipped_value_loss = True; clip_param = 0.2
    entropy_coef = 0.002; num_learning_epochs = 5; num_mini_batches = 4
    learning_rate = 3.0e-4; schedule = "adaptive"; desired_kl = 0.01
    gamma = 0.99; lam = 0.95; max_grad_norm = 1.0
    # no rnd_cfg — RND off for fine-tune

@configclass
class StudentFTRunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24; max_iterations = 1500; save_interval = 50
    experiment_name = "plen_student_ft"
    obs_groups = {"policy": ["student_history"], "critic": ["critic"]}
    policy = TCNActorCriticCfg(); algorithm = StudentFTPPOCfg()
```

### 3. `.../plen_issac_env_cfg.py` — MODIFY

Below `PlenIssacDistillEnvCfg` (~line 491):

```python
@configclass
class PlenIssacStudentFTEnvCfg(PlenIssacDistillEnvCfg):
    """Phase 8 PPO fine-tune: history obs on, curriculum ADAPTIVE from the distill freeze point."""
    cmd_curriculum_frozen = False   # PPO self-paces, like the teacher did (init 0.89 inherited)
```

### 4. `.../plen_issac/__init__.py` — MODIFY

Third `gym.register`, same shape as the Distill one: id `PLEN-Flat-StudentFT-v0`,
`env_cfg_entry_point` → `PlenIssacStudentFTEnvCfg`, `rsl_rl_cfg_entry_point` →
`rsl_rl_student_ft_cfg:StudentFTRunnerCfg`.

### 5. `scripts/rsl_rl/make_student_ft_init.py` — NEW

Pure torch, CPU, no Isaac imports. Testable pure function + CLI:

```python
def merge_ft_init(student_sd: dict, teacher_sd: dict, std_init: float = 0.2) -> dict:
    # keep student.*, student_obs_normalizer.* verbatim; drop teacher.*/teacher_obs_normalizer.*
    # copy critic.*, critic_obs_normalizer.* from teacher_sd
    # std = torch.full_like(student_sd["std"], std_init)
    # validate: critic first-layer in_features == 114 == critic_obs_normalizer size; print manifest

def main():
    # --student <distill model_XXXX.pt>  (REQUIRED — user picks v1 or v2 after GUI verdict)
    # --teacher <default logs/rsl_rl/plen_teacher/2026-07-17_21-28-46/model_8400.pt>
    # --std 0.2   --out logs/rsl_rl/plen_student_ft/00_init/model_0.pt
    # torch.save({"model_state_dict": merged, "iter": 0}, out)  # no optimizer key — never read
```

### 6. `scripts/rsl_rl/train.py` — **NO CHANGES**

The `00_init` pseudo-run under `plen_student_ft/` makes plain `--resume --load_run 00_init
--checkpoint model_0.pt` resolve via the stock resume branch; `load_state_dict → False` gives a
fresh optimizer at iteration 0. Interrupted FT runs resume through the returns-True branch.
State this explicitly in PHASE8_DESIGN.md so nobody "fixes" it.

### 7. `scripts/rsl_rl/play.py` — MODIFY

- Rename/refactor `_export_distill_policy_as_onnx` → `_export_tcn_policy_as_onnx(net, normalizer,
  ...)` taking the raw TCN net (dummy input from `net.history_len * net.frame_dim`, unchanged
  logic).
- Dispatch (~line 221): `net = getattr(policy_nn, "student", None) or getattr(policy_nn, "actor",
  None)`; use the TCN exporter `if net is not None and hasattr(net, "history_len")`, else stock.
  (Teacher's Sequential actor has no `history_len` → stock path preserved. JIT export unchanged —
  `reconstruct_last` is `@torch.jit.unused`.)
- Normalizer pick (~line 211) already prefers `actor_obs_normalizer` — correct for FT, no change.
- `--dump_ref`: when the TCN net is present, add `student_history_len=net.history_len`,
  `frame_dim=net.frame_dim` to `deploy_ref.npz` (frame layout = the 62-dim proprio order,
  newest-last, zeros on boot — document in PHASE8_DESIGN.md deployment note).

### 8. `scripts/rsl_rl/test_tcn_actor_critic.py` — NEW (CPU smoke)

Clone the `test_tcn_student.py` harness. Fake obs TensorDict: `policy (N,62)`, `critic (N,114)`,
`student_history (N,3100)`. Checks:

1. Construction: `policy.actor` is `TCNStudentNet`; critic first layer `in_features == 114`;
   `actor_obs_normalizer` sized 3100.
2. PPO contract: `act` (N,12) stochastic; `get_actions_log_prob` (N,); `evaluate` (N,1);
   `act_inference` deterministic == `action_mean`; `update_normalization`, `reset(dones)` run.
3. Load remap, distill format: real `StudentTeacherTCN.state_dict()` → `load_state_dict` returns
   **False**; actor weights == student weights; normalizer stats carried; teacher keys ignored;
   missing-critic warning path exercised.
4. Load, merged FT-init: `merge_ft_init` (imported from `make_student_ft_init.py`) with synthetic
   student + synthetic teacher (critic from a throwaway stock `ActorCritic`) → returns **False**;
   critic weights match teacher's; `std` == 0.2.
5. Round-trip resume: `load_state_dict(policy.state_dict())` returns **True**.
6. One real `PPO.update()`: stock `PPO(policy, device="cpu", ...)`, `init_storage` 4 envs × 24
   steps, fake rollout via `alg.act`/`alg.process_env_step`, `compute_returns`, `update()` →
   finite losses.

Run: `PYTHONPATH=<worktree>/source/PLEN_ISSAC python scripts/rsl_rl/test_tcn_actor_critic.py`
(CPU-only, safe while the GPU trains).

### 9. `PHASE8_DESIGN.md` — NEW (worktree root)

Same skeleton as `PHASE7_DESIGN.md`: recon findings (§facts above), decisions D1-D10 with
rationale, files table, launch recipe + gates (below), deployment note (student ONNX input =
3100-dim flattened history; Pi keeps the 50-frame ring buffer, zeros on boot, newest-last),
open items/risks.

## Launch recipe — LATER, NOT this session (needs: v2 distill finished + GUI verdict, GPU free, user go)

```bash
# 0. user picks student checkpoint (v1 model_8499 vs v2 final) after GUI verdict, then:
python scripts/rsl_rl/make_student_ft_init.py --student logs/rsl_rl/plen_student/<run>/model_XXXX.pt
# 1. Isaac GPU smoke (~5 iters, 256 envs): verify "not a resume" load, iteration 0, sane value
#    loss (warm critic → small), KL not exploding, no resolve_obs_groups error.
# 2. real run (user sign-off): --num_envs 1024 --max_iterations 1500 --seed 0 \
#    --resume --load_run 00_init --checkpoint model_0.pt
```

Gates (project pattern): **+300 sanity** — mean reward ≥ iter-0 value (a crash below = forgetting →
kill); std in 0.1-0.4; curriculum ≥ 0.89 not regressing; adaptive LR not pinned. **~800 kill-gate**
— reward up, curriculum past ~0.92, std < 0.4. **Final: GUI A/B verdict** (TEMP-VIEW pattern) — FT
checkpoint vs pre-FT student vs teacher v13; success = walks ≥ teacher speed at cmd ~0.9, no new
jitter, gait character preserved. Do the pre-FT GUI pass BEFORE launching so the A/B baseline is
fresh.

## Risks

- Unclaimed `policy` obs group under `resolve_obs_groups` — Phase 7 survived the analogous case;
  first failure mode of the Isaac smoke; cheap fix if it errors.
- Adaptive LR spike early (small KL on a converged policy → LR ratchets up); fallback
  `schedule="fixed"`, lr 3e-4.
- std drift: band 0.1-0.4, kill at 0.4 (v4/v13 history).
- VRAM: 1024 envs is the validated bound; don't raise without measuring.
- Forgetting despite warm critic: recovery ladder = reload `00_init` → desired_kl 0.005 →
  num_learning_epochs 3; actor-freeze warmup only as last resort (custom code).
- Cfg drift: TCN kwargs in `TCNActorCriticCfg` must stay identical to `TCNStudentTeacherCfg` or
  the remap loads mismatched shapes — smoke check 3 catches this.

## Verification (this session, CPU only)

1. `python scripts/rsl_rl/test_tcn_actor_critic.py` — all checks pass.
2. Re-run `python scripts/rsl_rl/test_tcn_student.py` — Phase 7 smoke still passes (no regression
   from the shared-file edits).
3. `python -c "import PLEN_ISSAC.tasks.direct.plen_issac"` with worktree PYTHONPATH — gym
   registration + cfg imports clean.
4. Do NOT launch Isaac/GPU anything; do NOT touch the running distill process; do NOT commit.
