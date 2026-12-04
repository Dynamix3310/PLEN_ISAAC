# Track 2 — full-body 18-DOF + terrain (slopes 5°–15°, varied friction, rough ground) + high-fidelity MG90S + natural gait @ 2–3 cm/s: parallel-branch master plan

> **For the implementing model.** This is a MASTER plan for a **parallel research branch ("Track 2")** that must NEVER touch the main line (PLAN.md Phases 8→11 → Pi 5 deploy). Hard guardrails, all phases:
> - **Zero edits to any existing file.** No changes to `tasks/direct/plen_issac/`, `scripts/`, `PLAN.md`, `HANDOFF.md`, or any main-line file. Track 2 is additive-only: new sibling package + new docs + (later) new worktree.
> - **No GPU runs without explicit user go.** Standing rule: any GPU run >15–20 min needs user sign-off first. One RTX 4060 Laptop (8 GB) serves both tracks — **never train Track 2 while a main-line run is alive** (`nvidia-smi` + check for a live `train.py` pid first).
> - **Do NOT commit or push.** User commits at milestones and pushes manually; agents never push.
> - **Never `--resume` across track boundaries** or across any obs/action/actuator-model change (except the one explicitly allowed T2-P1→T2-P2 hop, D5).
> - **GUI is the verdict, not the scalars.** Every training phase ends with a `play.py` GUI session (DISPLAY=:0, non-headless) and a user verdict before the phase is called done.
> - Read `HANDOFF.md` and `PLAN.md` first. Doc dated 2026-07-19, verified against worktree `stage1-reward-rebalance` @ `1cf98d2`; machine facts marked (dated) go stale — re-verify them.

---

## 中文摘要（給使用者）

Track 2 是與主線（Phase 8→11、Pi 5 部署）**平行**的第二分支，7 個目標對應如下：

| 目標 | 對應階段 |
|---|---|
| 18 DOF（解鎖 6 個手臂關節，機器人本來就有 18 個旋轉關節） | T2-P1 |
| 更真實 MG90S 模擬（力矩-轉速曲線、50 Hz 保持、量化、電壓衰減） | T2-P2 |
| 坡度 5°–15° | T2-P3 |
| 不同材質/摩擦力表面 + 凹凸不平地形 | T2-P4 |
| 秒速 2–3 公分 + 步伐更自然（含手臂擺動） | T2-P5 |
| 蒸餾→微調→ONNX→Pi 5（沿用主線工具鏈） | T2-P6/P7 |

隔離原則：**只新增檔案**（新兄弟套件 `plen_track2/`、新 worktree），絕不改主線任何檔；GPU 一次只跑一條線；checkpoint 兩線永不互相 `--resume`。每階段結束都要 GUI 人工判定。

Git 策略（你的指示）：Track 2 全部活在獨立分支 **`worktree-track2`**（worktree `.claude/worktrees/track2`，2026-07-19 已建，基底 = `worktree-stage1-reward-rebalance` @ `1cf98d2`）；commit 只在里程碑、只進此分支；**等全部訓練成功（T2-P7 完成＋你最終判定）才由你手動 merge 回 `master`**，在那之前 master 上看不到 Track 2 任何東西。

---

## Git branch strategy (user directive, 2026-07-19)

- **All Track 2 work lives on branch `worktree-track2`** (worktree `.claude/worktrees/track2`), created 2026-07-19 from `worktree-stage1-reward-rebalance` @ `1cf98d2` (that base carries the distill/FT stack, which `master` does not). This plan file itself lives on that branch.
- **Commits**: milestone-only, on `worktree-track2` EXCLUSIVELY. Never commit Track 2 changes to `master` or to the stage1 branch. Agents never push; the user pushes manually.
- **Merge to `master` ONLY at the end**: after T2-P7 is complete AND the user declares the whole track trained successfully (final GUI/hardware verdict). The user performs that merge + push manually. Until then, nothing of Track 2 appears on `master`.
- **Picking up main-line progress**: the stage1 branch will keep moving (Phase 8 outcome, later fixes) and will merge to `master` on its own schedule. If Track 2 needs those updates, merge `worktree-stage1-reward-rebalance` (or `master`) INTO `worktree-track2` — only between phases, never mid-training-run, and only with user go. Because Track 2 is additive-only (new files, zero edits to shared files), such merges — and the final merge to `master` — are conflict-free by construction; keep it that way.

---

## Context

Main line status (2026-07-19): teacher champion = v13 `model_8400.pt`; Phase 7 TCN distillation done (v2 `model_1799.pt`); **Phase 8 student PPO fine-tune is TRAINING right now** (pid 69980, `plen_student_ft/2026-07-19_02-38-45`, 6000 iters, ETA ~4 h from launch — dated fact). Main line continues per `PLAN.md` Phases 8→9 (ONNX + quantization for Pi 5) →10 (ROS 2) →11 (validation). Track 2 must not slow or destabilize that.

Track 2 adds genuinely NEW scope, none of it in `PLAN.md` except MG90S fidelity (which extends PLAN.md Phase 5a/5b): full-body 18-DOF control, terrain (slopes/rough/friction variety), gait naturalness, and a low-speed 2–3 cm/s target (the robot's realistic hardware speed scale; the raw open-loop reference measured ~2.7 cm/s, `HANDOFF.md:280`).

Robot ground truth: the PLEN2 model has **18 revolute joints — 12 legs (currently the whole action space) + 6 arms (simulated but locked stiff)**; the head joint is `fixed` in the URDF. "18 DOF" therefore means **adding the 6 existing arm joints to the action space** — no URDF/USD edit is needed (arm joints are already revolute and already simulated; the USD is regenerated from `urdf/plen.urdf` by `scripts/tools/convert_urdf.py` and is gitignored).

Architecture to reuse (proven on main line): residual action space around the official PLEN2 reference gait (v10 breakthrough), RND+PPO privileged teacher → TCN belief-encoder student distillation → asymmetric-critic PPO fine-tune → TorchScript/ONNX export + `deploy_ref.npz` controller contract.

---

## Isolation contract (hard rules, all sessions)

1. **Code home**: new sibling package `source/PLEN_ISSAC/PLEN_ISSAC/tasks/direct/plen_track2/` (note: package name really is `PLEN_ISSAC`, double-S). `tasks/__init__.py` auto-imports any sibling package (`import_packages`, blacklist only `utils`/`.mdp`) — **no registry file to edit, no existing file touched.**
2. **Task IDs**: `PLEN-Track2-Flat-v0`, `PLEN-Track2-Terrain-v0`, `PLEN-Track2-Distill-v0`, `PLEN-Track2-StudentFT-v0`. Never reuse main-line IDs.
3. **Worktree/branch**: ALREADY CREATED (2026-07-19) — branch `worktree-track2`, worktree `.claude/worktrees/track2`, base `worktree-stage1-reward-rebalance` @ `1cf98d2` (that branch holds the distill/FT stack — master does NOT have it). Work there; see "Git branch strategy" above. Never edit files inside the `stage1-reward-rebalance` worktree (a live training run may be executing from it).
4. **Logs/experiments**: keep the STOCK experiment names (`plen_teacher`, `plen_student`, `plen_student_ft`) — required because `train.py:177-185` hardcodes the distill teacher-checkpoint root to `logs/rsl_rl/plen_teacher` (verified fact #12). Isolation comes from the worktree: `train.py` builds log paths CWD-relative (`train.py:145`), so runs launched from the track2 worktree land in `<track2-worktree>/logs/rsl_rl/...`, fully separate from main-line logs. TensorBoard disambiguates via logdir_spec labels (e.g. `t2_teacher:<track2>/logs/rsl_rl/plen_teacher`).
5. **PYTHONPATH trap**: the editable `PLEN_ISSAC` install points at the MAIN checkout. Every Track 2 launch must `cd` into the track2 worktree AND `export PYTHONPATH=<track2-worktree>/source/PLEN_ISSAC:$PYTHONPATH`, then verify `params/env.yaml` in the fresh run dir shows track2 values (e.g. `action_space: 18`). Silent stale-code runs are the #1 footgun.
6. **Checkpoint hygiene**: Track 2 checkpoints are dimension-incompatible with main line (obs/action sizes differ). Never `--resume` across tracks; never point `play.py --task PLEN-Track2-*` at a main-line checkpoint or vice versa.
7. **GPU exclusivity**: 8 GB total; a 1024-env run holds ~4.9 GB. Before any Track 2 GPU launch: `nvidia-smi` shows no live training pid, and user has approved.

---

## Verified recon facts (do not re-derive; cite = worktree `stage1-reward-rebalance` @ 1cf98d2)

1. **Registration**: single `gym.register("PLEN-Flat-Direct-v0")` at `tasks/direct/plen_issac/__init__.py:15-23`; auto-discovery via `import_packages` at `tasks/__init__.py:12-17`. New sibling package self-registers with zero edits.
2. **Actuators**: `ImplicitActuatorCfg` only, repo-wide. Legs (`assets/plen.py:38-72`): `effort_limit_sim=0.18`, `velocity_limit_sim=10.5`, `stiffness=20.0`, `damping=0.05`. Arms (`assets/plen.py:76-89`): same limits, `stiffness=50.0`, `damping=1.0` (held locked at zero). No `armature`/`friction` set. No `DCMotorCfg`/`DelayedPDActuatorCfg`/ActuatorNet anywhere.
3. **Joints**: 18 revolute total. Legs 12 (action space), names at `assets/plen.py:39-52`: `rb_servo_r_hip, r_hip_r_thigh, r_thigh_r_knee, r_knee_r_shin, r_shin_r_ankle, r_ankle_r_foot` + `l_*` mirrors. Arms 6 at `assets/plen.py:77-84`: `torso_r_shoulder, r_shoulder_rs_servo, re_servo_r_elbow` + `l_*` mirrors. Head fixed. `init_state pos=(0,0,0.16)`, all joints 0 (`plen.py:125-129`). Self-collisions OFF deliberately (`plen.py:115`).
4. **Env core** (`plen_issac_env_cfg.py`): `action_space=12` (:122), `observation_space=62` (:126), `state_space=114` = 62 proprio + 52 privileged (:134), `decimation=10` (:119), sim `dt=1/1000` (:137) → 100 Hz policy, `episode_length_s=20.0` (:120), `num_envs=256` default, `env_spacing=2.5` (:162).
5. **Residual action mechanics** (`plen_issac_env.py:340-366`): `target = default + amp_eff·ref(phase) + action_scale·action`, `action_scale=0.25` (cfg:192), `residual_mode=True` (cfg:417). Ref table (160,12) built from `motions/46_Walk_Forward.json` frames 2-7 (`env.py:163-291`), sampled by `_sample_ref` (:293-305). Amplitude scales with `|cmd_vx|/imitation_full_speed`, `imitation_full_speed=0.04` (cfg:382). Gains: `ref_sagittal_gain=1.4` (:386), `ref_ankle_pushoff=0.15` (:393), `ref_hip_yaw_amp=0.15` (:400), `gait_cycle_time_s=1.58` (:256), `ref_amp_ramp_s=1.0` (:418).
6. **Action pipeline** (`env.py:368-391`): delay buffer → EMA (`ema_alpha=0.6`, cfg:199) → MG90S proxy (`actuators/mg90s_proxy.py`, backlash `deadband_rad=0.0262` + slew limit, cfg:210) → `set_joint_position_target(..., joint_ids=self._leg_dof_idx)`.
7. **Obs** (`env.py:416-514`): policy 62 = commands(3) + gait clock sin/cos(2) + torso accel/gyro/proj-gravity(9) + joint_pos_rel(12) + joint_vel(12) + last_actions(12) + foot IMUs(12); per-step noise + per-episode bias (cfg:175-184). Privileged 52 = noiseless joints, `root_lin_vel_b`, gravity, push wrench, feet contact forces/flags/target-flags, added mass, COM disp, friction, restitution. **No height scan by design** (cfg:131-133).
8. **Rewards** (cfg:268-348; computed `env.py:516-740`): 26 terms; keystones `rew_forward_progress=35.0`, `rew_gait_imitation=8.0`, `rew_alive=4.0`, `rew_lin_vel_tracking=2.0`, `rew_feet_air_time=2.0` (thr 0.2 s), `rew_contact_state=1.5`, `rew_termination=-30.0`, smoothness/rate `-0.004` each, `rew_swing_contact=-2.0`, `rew_hip_yaw=-2.0`, feet/knee distance `-2.0` each.
9. **Commands & curriculum**: `command_lin_vel_x_range=(0.0,0.05)` (cfg:217), vy ±0.02, wz ±0.5 (:232-233); resampled per episode reset (`env.py:812-821`) scaled by hand-rolled per-env `_cmd_scale` curriculum (`env.py:799-810`; init 0.5, up ×1.25, down ×0.9, min 0.05, cap 1.0), logged `Curriculum/mean_cmd_scale` (:897).
10. **DR events** (cfg:27-111, custom fns `mdp/events.py`): robot-side physics material static (0.4,1.0) / dynamic (0.3,0.9) / restitution (0,0.1); base mass +(0,0.05) kg; COM ±0.01 m; PD gains ×(0.9,1.1) stiffness, ×(0.5,1.5) damping; pushes every 2-5 s ±0.1 N / ±0.004 Nm. Sensor noise + system delay in-code (cfg:175-189, `env.py:783-797`).
11. **Terrain**: flat only — `spawn_ground_plane` (`env.py:153`). No `TerrainImporterCfg`/`TerrainGeneratorCfg` usage repo-wide. Terminations (`env.py:742-766`): timeout; tilt >45° (cfg:251); torso contact >1 N; ref_deviation >3.0 after 10-step grace.
12. **Distill/FT stack** (THIS worktree only, not on master): `agents/tcn_student_teacher.py` — `CausalTCNEncoder` (4 dilated Conv1d, ch 64, k5, dil 1/2/4/8, receptive 61 ≥ history 50, embed 64); `TCNStudentNet` head `cat(frame 62, belief 64)=126 →(256,128)→ 12`, recon decoder `64→128→52`; flat student obs = `history_len(50) × frame_dim(62) = 3100`. `StudentTeacherTCN` (distill) + `PlenDistillation` (DAgger-BC + recon MSE on `critic[62:114]`) + `TCNActorCritic` (FT: actor=TCN, critic=stock [512,256,128] on 114). Registered by `register_with_rsl_rl()` injection (no rsl-rl fork). **`train.py:177-185` hardcodes distill teacher root to `logs/rsl_rl/plen_teacher`.** `make_student_ft_init.py` merges student actor + teacher critic (`--std 0.2`, out `plen_student_ft/00_init/model_0.pt`).
13. **Export/deploy contract**: `play.py` auto-exports `policy.pt` + `policy.onnx` (opset 18); TCN nets routed to `_export_tcn_policy_as_onnx` (`play.py:91`, input `zeros(1, history_len·frame_dim)`); `--dump_ref` writes `deploy_ref.npz` (ref table n×12, leg joint order, default pose, action_scale, amp/clock/EMA rules, deadbands, history dims). On-robot runtime does not exist yet (no onnxruntime/PCA9685/serial code anywhere).
14. **PPO teacher agent** (`agents/rsl_rl_ppo_cfg.py`): [512,256,128] elu actor+critic, `init_noise_std=0.5`, `entropy_coef=0.001`, lr 1e-3 adaptive (kl 0.01), RND weight 0.3, `num_steps_per_env=24`, experiment `plen_teacher`. Distill cfg: lr 1e-3, epochs 1, gradient_length 15, recon_coef 0.5, experiment `plen_student`. FT cfg: `init_noise_std=0.2`, `entropy_coef=0.002`, lr 3e-4 adaptive, RND off, experiment `plen_student_ft`.
15. **Ops recipe** (every Isaac invocation):
    ```bash
    source ~/miniforge3/etc/profile.d/conda.sh && conda activate env_isaaclab
    export TMPDIR=~/pip_tmp OMNI_KIT_ACCEPT_EULA=Y LD_LIBRARY_PATH=~/isaac_compat_libs:$LD_LIBRARY_PATH
    ```
    `--device cuda`; nohup pattern `nohup python -u scripts/rsl_rl/train.py ... > ~/isaac_logs/<name>.log 2>&1 &`; checkpoints land CWD-relative; TensorBoard :6006 must stay up (relaunch with track2 logdirs added). GUI plays: DISPLAY=:0, non-headless.
16. **Machine (dated 2026-07-19)**: RTX 4060 Laptop 8 GB; 1024 envs ≈ 4.9 GB; desktop ~0.5 GB. Champion baselines for A/B: teacher v13 `logs/rsl_rl/plen_teacher/2026-07-17_21-28-46/model_8400.pt`, student v2 `logs/rsl_rl/plen_student/2026-07-18_21-53-41/model_1799.pt` (paths relative to the stage1 worktree).

---

## Design decisions (already made — implement, don't re-litigate)

- **D1 — Fork & package.** Branch `worktree-track2` from `worktree-stage1-reward-rebalance` HEAD (captures distill/FT stack). New package `tasks/direct/plen_track2/`: **copy** `plen_issac_env.py` → `plen_track2_env.py` and `plen_issac_env_cfg.py` → `plen_track2_env_cfg.py` (rename classes `PlenTrack2Env`/`PlenTrack2EnvCfg`; full copy, not subclass — the two tracks must be free to diverge without coupling), plus own `mdp/events.py` copy and own `agents/` cfgs. **Import** (don't copy) stable shared bits: `..plen_issac.assets.plen` (`PLEN_CFG`, customized via `.replace()`), `..plen_issac.actuators.mg90s_proxy`, and the same `motions/46_Walk_Forward.json`.
- **D2 — 18-DOF action order (deploy contract).** `action[0:12]` = existing leg order exactly as `assets/plen.py:39-52`; `action[12:18]` = arms in `assets/plen.py:77-84` order (`torso_r_shoulder, r_shoulder_rs_servo, re_servo_r_elbow, torso_l_shoulder, l_shoulder_ls_servo, le_servo_l_elbow` — verify exact strings at implementation). This order is frozen for the life of Track 2 and goes into `deploy_ref.npz` v2.
- **D3 — Arm actuation params.** Arms are the same MG90S hardware → in track2 assets, `PLEN_CFG.replace()` the arm group to leg-like values: stiffness 20.0, damping 0.05, effort 0.18, velocity 10.5 (was 50/1.0 locked). Same MG90S proxy + delay + EMA path as legs (buffers sized by action dim → automatic at 18).
- **D4 — Arm reference & authority.** Ref table extends (160,12)→(160,18): legs = existing table unchanged; **shoulder-pitch joints get a ±0.12 rad sinusoid at the gait frequency, phase-opposed to the same-side hip pitch** (natural counter-swing); elbow/second shoulder joints ref = 0. Per-joint action scale replaces scalar `action_scale`: legs 0.25, arms 0.15 (lower residual authority). Dedicated arm posture penalty (quadratic from default) weight −0.5 initial. Fallback if arms destabilize training: zero arm ref + posture penalty ×2 (arms become near-frozen but still learned).
- **D5 — Dims & resume rules.** Expected dims (recount in code, assert in smoke test — do NOT hardcode blindly): policy obs 62+18=**80** (+6 pos, +6 vel, +6 last-action), privileged 52+12=**64** → state 144; from T2-P3 privileged also gains 8 height samples → 72 → state 152. TCN `frame_dim` becomes 80 (history 50 → flat 4000); recon target dim = privileged block width of the phase it's trained in. All Track 2 training **from scratch**, one exception: T2-P2 MAY warm-start from the T2-P1 final checkpoint (identical dims, only actuator model changed); everything else is fresh.
- **D6 — MG90S fidelity v2 stack (T2-P2).** Replace `ImplicitActuatorCfg` with **`DCMotorCfg`** for all 18 joints: `saturation_effort=0.19`, `effort_limit=0.18`, `velocity_limit=11.0`, stiffness 20.0, damping 0.05 (re-tune damping first if explicit-PD at dt=1 ms rings — see risks). Add: **50 Hz zero-order hold** on position targets (update target every 2nd policy step, per-env random phase offset — models the 20 ms servo PWM frame); **target quantization to 0.01 rad** (~PCA9685 pulse LSB); **torque-derate DR** ×(0.8,1.0) per episode (battery sag); **armature=2e-5** kg·m² initial guess for geartrain reflected inertia (tune); **joint friction DR** (0.003,0.02) Nm; widen command-delay randomization to 0–30 ms; keep backlash proxy (randomize deadband ×(0.5,1.5)). PLAN.md Phase 5b (real bench system-ID → fitted params or ActuatorNet) stays hardware-gated and later replaces these guesses — leave a single `MG90S_PARAMS` dataclass so the swap is one edit.
- **D7 — Terrain system (T2-P3/P4).** Replace `spawn_ground_plane` with `TerrainImporterCfg` + `TerrainGeneratorCfg`, **scaled to PLEN size** (0.16 m hip height — Isaac Lab defaults are ANYmal-scale, ÷~5): sub-terrain `size=(1.0, 1.0)` m, `border_width=0.5`, `horizontal_scale=0.02`, `vertical_scale=0.001`, 10 rows (difficulty levels) × columns = {flat, pyramid-slope up, pyramid-slope down, random-rough} (+discrete obstacles as a stretch column in T2-P4). Slope difficulty: tan 0.087 (5°) → tan 0.268 (15°) across rows. Rough noise amplitude 0.002 → 0.010 m across rows, `noise_step=0.002`. Env origins come from the terrain importer (drop `env_spacing` grid). Robot contact sensors already `activate_contact_sensors=True` — verify feet contacts fire on the mesh in smoke test.
- **D8 — Terrain curriculum, NOT distance-based.** At 2–3 cm/s a 20 s episode covers ≤0.6 m — stock walked-distance promotion can never trigger. Hand-roll per-env terrain level (mirror the `_cmd_scale` idiom, `env.py:799-810`): promote when episode mean velocity-tracking reward ratio ≥0.7 AND no fall; demote on tilt/torso-contact termination. Log `Curriculum/mean_terrain_level`.
- **D9 — Blind policy, privileged terrain.** Policy obs stays proprioception-only (deploy has no exteroception). From T2-P3, critic/privileged block adds an **8-point height scan around the feet** (RayCaster, critic-only; 2×4 grid under each foot's ground projection). The TCN recon head then forces the student belief to infer terrain from proprio history — exactly the existing belief-encoder paradigm extended to terrain.
- **D10 — Materials/friction.** One terrain mesh = one ground material, so "different materials" is realized robot-side (contact response is the pair combine): widen the existing custom material event to static (0.2,1.2), dynamic (0.15,1.0), restitution (0.0,0.3), still tracked into privileged obs. Document this limitation honestly in the design doc. Optional stretch (T2-P4): duplicate terrain importer per material zone — only if the simple approach measurably fails.
- **D11 — Speed target.** Keep training command range vx (0.0,0.05) + existing cmd curriculum (breadth helps robustness), but the **acceptance gate is fixed-command closed-loop eval at vx=0.02 and 0.03 m/s**: measured base displacement ÷ time over ≥15 s × ≥5 episodes, tracking RMSE <0.01 m/s. **Open-loop gait-probe velocity numbers are inadmissible as evidence** (falling contaminates them — standing project rule).
- **D12 — Natural-gait acceptance metrics** (T2-P5 gate, alongside the user's GUI verdict which remains final): L/R feet air-time asymmetry <20%; duty factor 0.55–0.70; stance-foot slip reward near zero; visible arm counter-swing ≤0.15 rad amplitude; base pitch oscillation <5° peak-to-peak. No AMP/adversarial imitation — out of scope, the keyframe reference + shaping suffices.
- **D13 — Distill/FT/export reuse.** `tcn_student_teacher.py` classes are dimension-parameterized — reuse them unmodified from track2 agent cfgs (`frame_dim=80`, recon dim = privileged width). Same `make_student_ft_init.py` flow (pass explicit `--teacher`/`--student` paths). Same `play.py` export path (TCN ONNX exporter is generic). `deploy_ref.npz` v2 must carry the 18-joint order + per-joint action scales — extend via the track2 env's own dump (new script if needed, no edit to `play.py`).
- **D14 — Scheduling & TensorBoard.** GPU is serialized across tracks (isolation contract #7). Estimated wall-clock at 1024 envs: flat ~2.7 s/iter (≈4.5 h / 6000 iters); terrain phases assume ~3.5–4.5 s/iter and may need 512 envs if the terrain mesh + raycaster pushes VRAM — acceptable, adjust batch via `num_steps_per_env` only if learning destabilizes. After every launch: TensorBoard :6006 alive, track2 logdirs added with `t2_*` labels.

---

## Phase plan

Each phase = its own session(s); each training phase ends with: checkpoints archived note in `TRACK2_LOG.md` (new file, running journal, created in T2-P0), TensorBoard screenshot-worthy scalars named, GUI verdict recorded verbatim, and a `TRACK2_PHASEN_DESIGN.md` written (same skeleton as `PHASE7_DESIGN.md`).

### T2-P0 — Scaffold + zero-drift regression (CPU only, no user gate needed)
**Goal**: new worktree + `plen_track2` package that registers `PLEN-Track2-Flat-v0` as an exact behavioral clone of today's flat env (still 12-DOF), proving the isolation seam before anything changes.
**Work**:
1. Worktree/branch: already created 2026-07-19 (see Git branch strategy) — just `cd` into `.claude/worktrees/track2`.
2. Create package per D1: `__init__.py` (registers the 4 task IDs; Distill/StudentFT cfg entries may raise NotImplemented until T2-P6), env/cfg copies (renamed classes, otherwise byte-identical behavior), `agents/` copies with stock experiment names, `mdp/` copy, `assets_track2.py` (imports `PLEN_CFG`, applies `.replace()` — at this phase a no-op passthrough).
3. `TRACK2_LOG.md` created with the journal skeleton.
**Gate (CPU smoke, no Isaac GPU)**: `python -c "import PLEN_ISSAC.tasks"` from the track2 worktree with PYTHONPATH set lists all 4 new IDs via `scripts/list_envs.py`; `pytest`-style dim assertions on cfg constants; `git -C <stage1-worktree> status` and `git -C <main> status` both untouched. **Kill condition**: any diff appearing in existing files → revert, redo.

### T2-P1 — 18-DOF flat walking (first Track 2 training)
**Goal**: forward walking on flat ground with all 18 joints in the action space, arms counter-swinging, no regression vs the 12-DOF gait quality.
**Work**: D2 (action order), D3 (arm actuator params), D4 (ref table 18 + per-joint scales + arm posture penalty), D5 (obs 80 / state 144; update cfg dims + every obs-cat site in the env copy; imitation/ref-deviation terms stay legs-only — arms have no keyframe ground truth). Teacher agent cfg: copy of stock PPO cfg (facts #14).
**Launch (LATER, user go + GPU free)**: from track2 worktree, `train.py --task PLEN-Track2-Flat-v0 --headless --device cuda --num_envs 1024 --max_iterations 6000 --seed 0`.
**Gates**: **+300** — alive reward dominant, no NaN, `Curriculum/mean_cmd_scale` off its floor (crash-and-burn below = arm destabilization → kill, apply D4 fallback). **+1500** — mean reward clearly positive and rising, cmd_scale >0.6. **Final** — cmd_scale ≥0.85, then GUI verdict: walks forward, arms swing subtly, **no windmilling/flailing**; A/B vs teacher v13 (fact #16 path) for gait sanity. Wall-clock ≈4.5 h.
**Risks**: arms pump energy into the torso and destroy balance (→ D4 fallback ladder); obs-dim mistakes (→ smoke asserts before GPU).

### T2-P2 — MG90S high-fidelity actuator (sim2real gap, sim side)
**Goal**: same walking quality as T2-P1 under the D6 actuator stack (torque-speed line, 50 Hz ZOH, quantization, sag, friction/armature, wider delays).
**Work**: D6 in track2 assets/env copies only; `MG90S_PARAMS` dataclass single source of truth. May warm-start from T2-P1 final (D5 exception).
**Launch (LATER)**: same recipe, `--max_iterations 4000` (warm-start) or 6000 (scratch fallback).
**Gates**: **+300** — no torque-limit oscillation (watch `rew_joint_torques`, action_rate terms). **Final** — velocity-tracking RMSE within 10% of T2-P1's; GUI A/B vs T2-P1: no new vibration/limp. **Kill**: sustained ringing at contact → halve damping guess, re-tune before burning more GPU.
**Risks**: explicit PD at dt=1 ms less stable than implicit (→ damping/solver-iteration tune, documented in design doc); ZOH aliasing against the 100 Hz policy (→ per-env random hold phase, keep EMA).

### T2-P3 — Slopes 5°–15°
**Goal**: climb/descend 5°–15° pyramids, blind.
**Work**: D7 terrain importer (flat + slope columns only), D8 curriculum, D9 privileged height scan (state → 152; **from scratch** — dims changed). Termination tilt threshold stays 45° (15° slope leaves margin).
**Launch (LATER)**: `--task PLEN-Track2-Terrain-v0 --num_envs 1024` (drop to 512 on VRAM pressure), 8000 iters budget.
**Gates**: **+500** — flat rows healthy (sanity that terrain plumbing didn't break walking). **Mid** — `Curriculum/mean_terrain_level` monotone rising. **Final** — ≥50% of envs at the 15° row without fall-demotion over a 500-iter window; GUI on 15° up AND down.
**Risks**: VRAM (mesh + raycaster) → 512 envs; feet contact sensors misbehave on trimesh → verify in a 30-s smoke play before the long run; slow-speed robot can't reach slope from spawn → spawn directly on the slope patch (terrain origins per level).

### T2-P4 — Rough ground + friction/material variety
**Goal**: walk over 2–10 mm random-rough terrain across static friction 0.2–1.2.
**Work**: add rough columns (D7), widen material DR (D10). Same dims as T2-P3 → may warm-start from T2-P3 final.
**Launch (LATER)**: same as T2-P3, 6000 iters.
**Gates**: **Final** — eval matrix {friction 0.2/0.6/1.2} × {flat/rough-max/slope-15°}: ≥80% episodes without fall termination, tracking RMSE <0.015 m/s; GUI verdict on rough-max.
**Risks**: rough amplitude vs 1 cm foot clearance — if feet trip, raise `rew_feet_clearance` weight and clearance target before touching terrain amplitude.

### T2-P5 — Natural gait polish @ 2–3 cm/s
**Goal**: lock the D12 naturalness metrics at the D11 speed band, everything above still passing.
**Work**: reward tuning only (symmetry/duty/arm-swing/pitch terms), no structural changes; warm-start from T2-P4.
**Gates**: D11 speed gate (closed-loop, fixed commands 0.02/0.03) + D12 metric table + **user GUI verdict "natural" — this one is explicitly the user's call**, capture their wording in `TRACK2_LOG.md`.

### T2-P6 — Track 2 distillation (TCN student)
**Goal**: blind student reproducing the T2-P5 teacher, terrain-aware belief via recon.
**Work**: track2 distill cfg (`frame_dim=80`, recon = privileged width incl. height scan); teacher root hardcode is satisfied because the track2 worktree's own `logs/rsl_rl/plen_teacher` holds the Track 2 teacher (isolation contract #4). DAgger + recon exactly as fact #12.
**Gates**: losses converge; GUI student-vs-teacher A/B on terrain; no speed collapse (distill at full cmd range — the main line's low-cmd_scale distillation lesson).

### T2-P7 — Student PPO fine-tune → export → hardware handoff
**Goal**: FT per main Phase 8 recipe (`make_student_ft_init.py` with explicit paths, `TCNActorCritic`), then export ONNX (opset 18, input 1×4000) + `deploy_ref.npz` v2 (D13, 18-joint contract), then **merge into the main line's Phase 9–11 Pi 5 stack** (quantization/ROS 2/validation are shared infrastructure — Track 2 rides it, doesn't fork it). Real-robot 2–3 cm/s validation happens under Phase 11's protocol on the physical terrains.
**Gates**: FT A/B (no forgetting); ONNX numerically matches TorchScript on random inputs; latency budget re-checked on Pi 5 with the 4000-dim input.

---

## Cross-phase risk register

- **Main-line interference** (worst failure): any edit to `plen_issac/`, any log dir collision, any `--resume` cross-track, GPU contention with a live main run. Mitigations are the isolation contract; check `git status` of BOTH other worktrees at every session end.
- **Arm-driven instability**: D4 fallback ladder (zero ref → double posture penalty → freeze arms at reduced stiffness and ship 12-DOF terrain track while investigating).
- **Explicit-actuator instability** (T2-P2): tune damping/solver iters on CPU/short GPU probes first; worst case keep ImplicitActuator + bolt ZOH/quantization/sag onto the mg90s_proxy stage instead (loses torque-speed coupling, still a fidelity win).
- **Terrain never promotes** (T2-P3/P4 curriculum stall): thresholds in D8 are initial guesses — tune promotion ratio before concluding the task is too hard; spawn-on-patch removes travel-distance confounds.
- **VRAM ceiling**: 512 envs is the sanctioned fallback; below that, cut raycaster resolution before cutting envs further.
- **Doc drift**: every deviation from this plan gets a dated entry in `TRACK2_LOG.md` + a one-line edit marker in the relevant design doc. This file itself is append-only after approval (add `## Amendments` section rather than rewriting history).

---

## Session etiquette (inherited house rules)

1. Ops recipe of fact #15 before any Isaac command; `TMPDIR` trap is real.
2. PYTHONPATH + `params/env.yaml` verification on EVERY run launch (isolation contract #5).
3. TensorBoard :6006 alive after every launch/restart; add track2 logdirs (`t2_*` labels).
4. GUI play (DISPLAY=:0) with the final checkpoint after every training run — the user watches it.
5. No commit, no push, no GPU >15-20 min without user go. User commits at milestones.
6. Long runs: nohup pattern, log to `~/isaac_logs/train_t2_<phase>.log`, monitor gates at the stated iteration marks, kill early on kill-conditions — don't burn 4 h on a dead run.

## Verification of THIS plan's scaffold session (T2-P0, CPU only)

```bash
# from the track2 worktree, env activated, PYTHONPATH prepended
python scripts/list_envs.py | grep Track2            # 4 IDs listed
python -m pytest source/PLEN_ISSAC -k track2 -q      # dim/cfg asserts (write them)
git -C /home/dynamix/ws/PLEN_ISAAC status --short                     # empty
git -C /home/dynamix/ws/PLEN_ISAAC/.claude/worktrees/stage1-reward-rebalance status --short  # unchanged
# Do NOT launch Isaac/GPU anything; do NOT touch any running training; do NOT commit.
```

---

## Amendments

### A1 (2026-07-21) — D15: push perturbation becomes an impulse, not a bias field. Owner phase: T2-P4.

**Trigger**: user asked to raise `push_robot.force_range` from ±0.2 N to ±0.5–0.9 N to teach
*stepping recovery* (take a catch-step after a shove, rather than merely leaning).

**Finding that changes the answer**: `mdp/events.py:push_robot_and_track` applies a **persistent**
external force that holds until the next resample (2–5 s later). It is therefore not a push at all
— it is a constant side-wind. The optimal response to a constant force is a static lean, never a
step, so raising the magnitude alone trains a *better leaner*, not a stepper.

**Magnitude sanity (robot is 0.36 kg after the mass-model correction, not ~1.5 kg)**:
| force | sustained accel | as fraction of g |
|---|---|---|
| 0.1 N (main line today) | 0.28 m/s² | 0.028 g |
| 0.2 N (Track 2 today) | 0.56 m/s² | 0.057 g |
| 0.9 N (proposed) | 2.50 m/s² | **0.25 g** |
0.25 g held for seconds ≈ standing on a permanent 14° side-slope. Stacked on T2-P3's 5–15° terrain
that is a near-certain topple, and it would stall the terrain curriculum rather than harden it.

**Decision** — three changes, in this order; the first is mandatory, the rest are pointless without it:
1. **Make the disturbance transient.** Either (a) preferred: switch to a velocity impulse — add Δv
   to the base linear velocity (Legged-Gym `push_by_setting_velocity` style), or (b) keep the force
   but hold it for a bounded window (~0.05–0.15 s) via a per-env countdown in the env's pre-physics
   step, zeroing it after. Impulse budget: Δv = F·Δt/m, so **0.9 N × 0.08 s ⇒ Δv ≈ 0.2 m/s** on
   0.36 kg — i.e. the user's 0.9 N is a *sane impulse peak* and an insane sustained bias. Target
   band **Δv 0.10 → 0.35 m/s**.
2. **Privileged obs must stay 3-wide and must decay.** `_push_force_b` / `_push_torque_b` feed the
   28-fixed privileged block (state 144). Reuse the same 3-wide slots for the impulse (Δv, or the
   force during its hold window) and **zero them when the disturbance ends** — otherwise the teacher
   reads a wrench that is no longer acting. Keeping the width identical means **no dim change and no
   forced from-scratch retrain**.
3. **Curriculum, not uniform sampling.** Ramp the peak 0.2 → 0.6 N-equivalent over training and put
   0.9 N-equivalent only in the tail of the distribution. Uniform ±0.9 means half of all wall-clock
   is spent under extreme disturbance, which prevents the gait from forming in the first place.
4. **Forgive the recovery.** During the disturbance + ~0.5 s after, relax the foot-placement /
   lateral / symmetry penalties (and ideally the reference-deviation termination). A catch-step is
   by definition off-reference; if it is penalised, the policy learns to stiffen and refuse to step.

**Acceptance evidence** (reward curves are NOT evidence here): after a lateral impulse, measure
whether the **next foot placement moves outward in the push direction** within ~1 s (foot-position
delta vs the unpushed reference stride), and the post-push settling time. Torso tilting with an
unchanged stride = still leaning, decision failed.

**Scheduling**: land this in **T2-P4** (rough ground + friction variety), *not* before T2-P1/T2-P2.
Changing the DR distribution earlier would confound the 18-DOF baseline and the MG90S A/B, both of
which are magnitude-sensitive. No dim change ⇒ T2-P4 may still warm-start from T2-P3.
