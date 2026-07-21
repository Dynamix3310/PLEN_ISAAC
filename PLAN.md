# PLEN2 Sim2Real Humanoid Walking — Full Implementation Plan

> Copied into the repo from Claude Code's local plan storage (originally at
> `~/.claude/plans/isaac-sim-issac-ai-isaac-log-rippling-emerson.md` on the machine that authored
> it) so it travels with `git clone`/`git pull` regardless of which machine or OS is being used.
> See `HANDOFF.md` for what's actually been executed so far and what changes when moving off WSL2.

## Context

The user is executing a funded research proposal ("藉由深度強化學習實現低成本齒輪驅動類人機器人之雙足行走學習：從模擬環境到實體場域之遷移 (Sim2Real) 技術研究"): train a low-cost gear-driven PLEN2 humanoid (3D-printed PETG, 12× MG90S hobby servos, ~18 revolute DOF) to walk using NVIDIA Isaac Lab, via a Teacher-Student privileged-learning RL framework (Katayama et al. 2025, arXiv:2504.00614) — foot/torso-mounted IMUs substitute for expensive torque sensors, a TCN "belief encoder" lets a proprioception-only student infer terrain/contact from IMU vibration history, an actuator-network MLP models MG90S backlash/nonlinearity for sim2real transfer, RND intrinsic reward escapes the "stand still" local optimum during teacher training, and the final policy deploys to a **Raspberry Pi 5** over ROS 2 (the written proposal says "Raspberry Pi 4B" throughout — the user has confirmed the actual deployment target is a **Pi 5**; treat every Pi-4B reference in the paper as Pi 5 in practice, since Pi 5's Cortex-A76 CPU and RP1-based GPIO differ meaningfully from Pi 4B's Cortex-A72/direct-SoC-GPIO in ways that affect Phases 9-10).

**Original repo state** (verified at plan-authoring time): the repo was at day-zero. `source/PLEN_ISSAC/` was an **unmodified Isaac Lab external-project template** — the env/reward/PPO-config files were all still the stock **cartpole** example just renamed to `PlenIssac*`. `source/PLEN_ISSAC/urdf/` is a separate, pre-existing **ROS1 catkin package `plen_ros`** (Maurice Rahme's open-source PLEN2 repo) with the real URDF/xacro/22MB of STL meshes/Gazebo launch files — this is the geometric/mass source of truth. **This has all since changed — see `HANDOFF.md` for current state; Phases 0-5a below are done.**

**Original machine state** (a Windows 11 laptop, RTX 4060 8GB VRAM, ~15.8GB RAM, WSL2 already present but nothing installed in it): both below Isaac Sim 5.1's documented minimum spec — the paper's own default of 4,096 parallel envs will not fit; everything scaled down and empirically ceiling-tested instead.

**User decisions already confirmed (do not re-ask):**
1. Install Isaac Sim/Isaac Lab **inside a Linux environment** (originally WSL2 Ubuntu; as of this handoff the user is considering/moving to native Linux dual-boot — see `HANDOFF.md`), not native Windows.
2. Target **Isaac Sim 5.1 + Isaac Lab 2.x** (latest stable, matches existing `setup.py` classifiers).
3. Scale down parallel envs (target ~128–1024 depending on empirically-found ceiling) rather than the paper's 4,096; accept slower wall-clock training to stay fully local/free.
4. Write the **full 8-step research-method roadmap now** (mapped to phases below), but **execute and verify one phase at a time** across many future sessions.
5. The user explicitly wants an autonomous "run Isaac Sim → read its logs → diagnose → fix code → re-run" loop for every phase that launches Isaac Sim, without needing hand-holding on every single error (see the sub-loop section below) — escalating to the user only before GPU-hour-significant runs or genuinely ambiguous design decisions.

---

## Dependency graph

```
Phase 0 (Linux + Isaac install) ──┬─→ Phase 1 (URDF→USD, asset cfg) ──┬─→ Phase 2 (humanoid DirectRLEnv skeleton)
                                  │                                    │        │
                                  │                                    │        ├─→ Phase 3 (reward fn)
                                  │                                    │        ├─→ Phase 4 (domain randomization)
                                  │                                    │        └─→ Phase 5a (actuator net proxy)
                                  │                                    │
                                  │        [Phase 5b (real system-ID) can run any time in parallel
                                  │         once physical hardware exists — independent of Isaac Sim]
                                  │
                                  └────────────────────────────────────▼
                                                    Phase 6 (RND + PPO teacher) — needs 2,3,4, and 5a or 5b  ⟵ YOU ARE HERE
                                                                  │
                                                                  ▼
                                                    Phase 7 (TCN belief encoder + student distillation, stage 2)
                                                                  │
                                                                  ▼
                                                    Phase 8 (student PPO fine-tune, stage 3, asymmetric actor-critic)
                                                                  │
                                                                  ▼
                                                    Phase 9 (ONNX export + quantization)
                                                                  │
                                                                  ▼
                                                    Phase 10 (ROS 2 package)  ⟵ BLOCKS on real hardware
                                                                  │
                                                                  ▼
                                                    Phase 11 (experimental validation harness)  ⟵ BLOCKS on real hardware
```

Phases 3 and 4 can be developed in parallel once Phase 2's env skeleton exists (both add terms to the same `DirectRLEnv`); merge before Phase 6. Phase 5 splits into **5a** (synthetic/analytic proxy, sim-only, unblocks Phase 6 immediately — DONE) and **5b** (real MG90S system ID, hardware-gated, drop-in replacement later — per the paper's own modularity goal, swapping 5a→5b changes only actuator-net weights, not Phase 6–9 code). Phase 10 and 11 hard-block on the physical robot + IMUs + Raspberry Pi 5 being assembled; everything through Phase 9 is sim/code-only.

---

## The "read the Isaac log and self-correct" sub-loop

Apply this inside every phase that launches Isaac Sim (0, 1, 2, 3, 4, 5a, 6, 7, 8, 9):

1. **Launch small and backgrounded.** `--headless --num_envs 4..32 --max_iterations 2..10` (or a single-shot run for one-off tools like the URDF converter). Never launch a long/real run without a clean smoke test first in the same session.
2. **Poll, don't block.** Wait for process exit or a timeout (3–5 min for a smoke test — Kit cold boot alone can take 60–120s).
3. **Read three log sources on every run:**
   - stdout/stderr of the backgrounded process (Python tracebacks, Isaac Lab `[INFO]`/`[ERROR]` lines, CUDA OOM messages, PhysX `NaN`/`inf`/"simulation diverged" warnings).
   - The Kit application log (on Linux: typically `~/.nvidia-omniverse/logs/Kit/Isaac-Sim/<kit-version>/kit_<timestamp>.log` — confirm the exact path once after first successful boot).
   - RSL-RL's own run artifacts under `logs/rsl_rl/<experiment_name>/<timestamp>/` (`params/env.yaml`, `params/agent.yaml` dumped at start — diff against intent to catch config-override bugs; TensorBoard event file for reward/loss curves once a few iterations have run).
4. **Triage pattern**: Python traceback with file/line → read, fix, re-run. `CUDA out of memory` → halve `num_envs`, record the ceiling found so later phases don't re-guess. PhysX `NaN`/`inf`/diverged → almost always a bad `ArticulationCfg` (zero/negative stiffness, colliding self-collision meshes, joint limits crossed at spawn, PD gains too stiff for `sim.dt`) — inspect `robot_cfg`/`_reset_idx`, not the RL algorithm. Gym `KeyError`/`ModuleNotFoundError` → check `gym.register` id vs `--task` string, and `agents/__init__.py` exports.
5. **Escalation gate**: only after a clean smoke test (exit 0 or a few iterations of finite, sane reward, no ERROR lines) do you scale up — and even then, **stop and check in with the user before any run expected to exceed ~15–20 GPU-minutes** on a shared/laptop GPU (re-assess this threshold if now running on a dedicated/desktop machine).
6. Record every smoke-test outcome (num_envs ceiling, iteration time, workarounds) inline as comments in the relevant cfg file, or `NOTES_INSTALL.md`, so later phases don't rediscover the same ceiling from scratch.

---

## Phase 0 — Linux + Isaac Sim/Isaac Lab installation & environment verification — ✅ DONE (on WSL2; re-verify if now on native Linux, see HANDOFF.md)

**Goal**: Working `isaacsim` + `isaaclab` + `isaaclab_rl` + `rsl-rl-lib>=3.0.1` Python 3.11 venv, with the *existing unmodified cartpole template* proven to train end-to-end.

**Verification**: `train.py --task Template-Plen-Issac-Direct-v0 --headless --num_envs 256 --max_iterations 150` completes; a checkpoint appears; `play.py` runs without error.

---

## Phase 1 — URDF→USD conversion & Isaac Lab robot asset authoring — ✅ DONE

**Goal**: A working `PLEN_CFG: ArticulationCfg` from `source/PLEN_ISSAC/urdf/plen.urdf`, 12 leg joints position-controlled, 6 arm joints locked.

**Actuated-joint ground truth** (18 revolute joints total, 12 actuated + 6 locked):
- Right leg (6): `rb_servo_r_hip`, `r_hip_r_thigh`, `r_thigh_r_knee`, `r_knee_r_shin`, `r_shin_r_ankle`, `r_ankle_r_foot`
- Left leg (6): `lb_servo_l_hip`, `l_hip_l_thigh`, `l_thigh_l_knee`, `l_knee_l_shin`, `l_shin_l_ankle`, `l_ankle_l_foot`
- Arms (6, locked not actuated): `torso_r_shoulder`, `r_shoulder_rs_servo`, `re_servo_r_elbow`, `torso_l_shoulder`, `l_shoulder_ls_servo`, `le_servo_l_elbow`

**Files created**: `assets/plen.py` (`PLEN_CFG`), `scripts/tools/convert_urdf.py`.

---

## Phase 2 — Humanoid `DirectRLEnv` rewrite — ✅ DONE

**Goal**: `action_space=12`, privileged+proprioceptive observation split (60-dim proprio / 112-dim critic), 3 IMU sensors (torso + both feet, matching Katayama et al.'s config), foot contact sensors, tilt+contact termination. Gym id renamed to `PLEN-Flat-Direct-v0`.

**Real bug found & fixed**: placeholder leg PD stiffness (2.0 Nm/rad) was far too soft — confused with MG90S stall torque. Fixed to stiffness=20.0 + `effort_limit_sim=0.18` as the real torque cap. Robot still falls quickly from the zero pose (likely not a statically-balanced stance) — acceptable at this phase per its own bar ("falling over is fine pre-Phase-3, exploding/NaN is not"); flagged as the first thing to check if Phase 6 teacher training can't learn to stand.

---

## Phase 3 — Reward function implementation — ✅ DONE

**Goal**: Full 20-term composite reward, Katayama et al. Table III.

**Two formulas corrected** (paper's literal transcription was backwards from its own stated intent, likely PDF-extraction artifacts): the feet/knee/foot-knee proximity penalties, and the action-smoothness 2nd-order difference sign.

**Known open item**: `lin_vel_tracking` reward sits at exactly 0 (paper's `exp(-1000·error²)` coefficient needs the robot to already track well, which it can't yet since it falls immediately). Implemented exactly as specified, not loosened. **Revisit in Phase 6** if it's still 0 once the robot is visibly standing/stepping via other reward terms.

---

## Phase 4 — Domain randomization — ✅ DONE

**Goal**: Full Table IV randomization (mass, COM, friction, restitution, Kp/Kd, push) + Table II observation noise/bias (encoder + IMU offsets).

**Files created**: `mdp/events.py` (custom tracked variants of mass/COM/friction/push randomization so the privileged obs sees ground truth, not a second decorrelated sample).

**Lesson learned** (see `NOTES_INSTALL.md` for full detail): EventManager "reset"-mode vs. "interval"-mode terms fire at different points relative to `__init__` — always guard env-owned tracking buffers with `hasattr` in both directions.

---

## Phase 5a — Synthetic MG90S actuator proxy — ✅ DONE

**Goal**: Backlash deadband + slew-rate limit, applied downstream of the EMA filter. Torque saturation already handled at the PhysX solver level (`effort_limit_sim`), not duplicated here.

**Files created**: `actuators/mg90s_proxy.py`.

**Note**: driven open-loop by a constant target, this settles to `target - deadband`, not exactly `target` — verified via standalone unit test to be correct backlash-operator behavior, not a bug (see module docstring + `NOTES_INSTALL.md`).

---

## Phase 5b — Real system-ID data collection (hardware-gated, not started)

**Goal**: Per the paper's actual step 1 — command real MG90S servos through trajectories under load, log command-vs-actual angle, train an MLP on the residual, export TorchScript matching `ActuatorNetMLPCfg`'s I/O contract.

**Open question for when hardware exists**: the paper doesn't specify how "actual angle" ground truth is measured for system ID (kinematic-chain-derived from the MPU6050s? external encoder? visual tracking?) — needs a real decision then, not an invented assumption.

**Gate**: BLOCKS on physical robot + assembled servos + a ground-truth angle-measurement method. Runs in parallel with Phases 6-9 (which use 5a), not sequentially before them.

---

## Phase 6 — RND + PPO teacher training — ⬅ IN PROGRESS: stage-1 balance ACHIEVED (2026-07-11)

> **Status**: after fixing the robot mass model (d406b5e), reward/exploration scales (5567c6f) and
> — the decisive one — the leg-servo damping saturating the effort cap (baaeb99), a 300-iter run
> reaches ~1820/2000 mean episode length (18 s standing under stage-1 DR + pushes, reward +34).
> See `NOTES_INSTALL.md` → "Phase 6 stage-1 findings" for the full debugging chain and open items.
> Next: stage-2 — reintroduce RND, ramp DR back toward Table IV, widen velocity commands, and run
> the full-length teacher training.

**Goal**: Train the privileged-observation teacher with PPO + RND intrinsic reward.

**Files**: `agents/rsl_rl_ppo_cfg.py` — replace cartpole placeholders (`[32,32]`, `max_iterations=150`, `experiment_name="cartpole_direct"` → already renamed to `"plen_direct"` but hidden dims/iterations still placeholder) with real values. Add `rnd_cfg: RslRlRndCfg(...)` — **verify the exact attachment point (`policy.rnd_cfg` vs `algorithm.rnd_cfg`) against the installed `isaaclab_rl`/`rsl_rl` source before writing it**; verify RND wires against the *proprioceptive* obs, not full privileged obs, by reading the installed `rsl_rl/algorithms/ppo.py`.

**Before starting, per the plan's own discipline**:
1. Re-run the num_envs ceiling sweep for the *actual humanoid* (Phase 0's sweep only covered trivial cartpole; this env has 18-body articulation + 3 IMUs + contact sensor + domain randomization, much heavier per-env).
2. Run a short calibration pass (~100-200 iterations) to measure this specific machine's iterations/minute before committing to a long run length.
3. **Check in with the user before any run expected to exceed ~15-20 minutes** — this was paused pending that conversation when this handoff was written (see `HANDOFF.md`).

**Key details**: most GPU/time-expensive phase — strict smoke-test-then-scale discipline. Watch for the "stand still" local optimum: if `r_lin`/`r_ang` stay near floor and the robot just balances, check `rnd_cfg.weight` isn't too small, and that Phase 3's coefficient-1000 issue isn't drowning exploration signal (see Phase 3's open item above).

**Verification**: TensorBoard mean episode reward trending up; `play.py --video` shows forward stepping (even if unstable); checkpoint under `logs/rsl_rl/plen_teacher/<timestamp>/`.

**Gate**: sim/code only (uses 5a unless 5b has landed).

---

## Phase 7 — TCN belief encoder + student distillation (stage 2)

**Goal**: Student with only proprioceptive input, core = causal-TCN belief encoder over ~50-step history, trained via behavior cloning against the frozen Phase 6 teacher + reconstruction loss for privileged info.

**Critical unresolved gap to check first**: the installed `rsl_rl`'s `RslRlDistillationStudentTeacherCfg` is MLP-only — no config surface for a custom TCN architecture. Before writing training code, read the installed `rsl_rl` package source to determine whether it supports registering a custom policy class by string, or whether the loop must be hand-rolled. Document the finding before proceeding — don't guess the API (Isaac Lab's RSL-RL integration moves fast; re-check against whatever version is actually installed, not what this plan assumes).

**RESOLVED + IMPLEMENTED (2026-07-17, rsl_rl 3.1.2 — see `PHASE7_DESIGN.md` for the full recon):**
the runner `eval()`s `class_name` in a namespace containing `rsl_rl`, so injected dotted names
(`"rsl_rl.modules.StudentTeacherTCN"`, `"rsl_rl.algorithms.PlenDistillation"`) work — no fork, no
hand-rolled loop. Code written: `agents/tcn_student_teacher.py` (causal-TCN student + recon-loss
distillation), `agents/rsl_rl_distill_cfg.py`, env `student_history_len` window, task id
`PLEN-Flat-Distill-v0`, `train.py` substring-gate patch. CPU smoke `scripts/rsl_rl/test_tcn_student.py`
ALL PASS (incl. bit-exact teacher load from a PPO-style checkpoint). Pending: Isaac integration
smoke (needs GPU), then the real distill run against the winning stage-2 teacher checkpoint.

**Gate**: sim/code only.

---

## Phase 8 — Student PPO fine-tune (stage 3, asymmetric actor-critic)

**Goal**: Fine-tune the distilled student with PPO — actor = TCN student (proprioception only), critic = privileged-obs MLP. Watch for catastrophic forgetting via `play.py --video` A/B comparison before/after.

**CODED + CPU-VERIFIED + GPU-SMOKE-VERIFIED, ready to launch (2026-07-19) — see `PHASE8_DESIGN.md` for the full recon/design and `HANDOFF.md` §"#1 NEXT ACTION" for the exact launch command and gates.** `TCNActorCritic(ActorCritic)` (`agents/tcn_student_teacher.py`) hosts the TCN student as the actor under stock `PPO`/`OnPolicyRunner`, critic warm-started from the teacher's `critic.*` via a pre-merge script (`make_student_ft_init.py`) so the launch needs zero `train.py` changes. CPU smoke (`test_tcn_actor_critic.py`) and an Isaac GPU smoke (5 iters, 256 envs) both passed clean. FT-init checkpoint already built at `logs/rsl_rl/plen_student_ft/00_init/model_0.pt` from the v2 distillation student (`model_1799.pt`, GUI-verified: faster + less shake than v1, still slower than the teacher — this is the pre-FT A/B baseline). Blocking only on user sign-off for the real 1024-env/1500-iter GPU run.

**Gate**: sim/code only.

---

## Phase 9 — ONNX export + quantization — ✅ SIM-SIDE DONE (2026-07-21), board latency still owed

Bundle for champion `model_1800.pt`: `deploy/plen_champion/` (fp32 / fp16 / int8_dynamic /
int8_static + `deploy_ref.npz` + `quantization_report.json` + a README with the control-loop spec
and the per-board pick: **Pi 5 → fp16, Pi 4B → fp32**). Tooling:
`scripts/rsl_rl/quantize_policy.py`, plus `--dump_obs` / `--policy_onnx` on `play.py` and
`--policy_onnx` on `cmd_speed_probe.py` so a DEPLOYMENT artifact can be flown in closed loop.
Accuracy vs fp32 on 512 real observations: fp16 0.013° of joint target, int8_static 1.45°.
Closed-loop speed/fall parity with the torch checkpoint for every variant. **The remaining gate is
the authoritative on-board latency measurement, which belongs to Phase 10.**

**Goal**: Export the final Phase 8 student to ONNX, quantize for **Raspberry Pi 5** CPU (not Pi 4B, despite what the paper says throughout — see Context above), target <20ms end-to-end latency.

**Key detail**: Pi 5's Cortex-A76 supports ARMv8.2 FP16 NEON (unlike Pi 4B's Cortex-A72) — FP16 quantization can plausibly give a genuine speedup here, not just size reduction, but verify empirically rather than assuming; benchmark FP32/FP16/INT8 all three.

**Gate**: mostly sim/code-only; authoritative latency needs the real Pi 5 (Phase 10).

---

## Phase 10 — ROS 2 package (sensor/inference/actuator nodes)

**Goal**: Build the currently-nonexistent ROS 2 package (repo only has the ROS1 `plen_ros` reference) with the paper's 3-node architecture, running on the real **Raspberry Pi 5**.

**Pi 5 GPIO caveat**: Pi 5 moved GPIO to a separate RP1 southbridge chip, breaking direct-register-access libraries like classic `RPi.GPIO`/`pigpio` — if the build drives servos straight from Pi GPIO (not via an I2C PCA9685 board), need a Pi-5-compatible library. Confirm which servo-driver approach the physical build uses before writing this node.

**Gate**: BLOCKS hard on physical robot — assembled chassis, wired IMUs, servos + driver board, Pi 5 with ROS 2.

---

## Phase 11 — Experimental validation harness

**Goal**: Implement the paper's exact eval protocol — 20 trials × 3 terrains + loaded/perturbed robustness test.

**Open question for when this phase starts**: `R_speed` and command-tracking RMSE need an independent ground-truth speed/position measurement — the paper doesn't specify one, and the robot's own IMU-derived estimate isn't independent ground truth. Likely needs external timing/video/markers.

**Gate**: BLOCKS hard on physical robot + working Phase 10 stack + physical terrain rigs.

---

## VRAM/RAM/CPU-vs-GPU-PhysX constraint call-outs

See `HANDOFF.md` for the concrete numbers found on the original WSL2 machine (8GB VRAM, CPU-PhysX fallback due to a WSL2-specific GPU-PhysX hang) — **re-verify all of this from scratch if now running on different/native-Linux hardware**, since the WSL2-specific GPU PhysX bug may simply not exist there, in which case `--device cuda` (not `--device cpu`) and much higher `num_envs` may become viable.

## Smoke-test-before-real-run checklist

1. `--headless --num_envs 4 --max_iterations 5` (or the tightest equivalent for one-off scripts) — must exit 0, no ERROR-level log lines.
2. Read stdout/stderr **and** the Kit log file for warnings even on "successful" exit.
3. `--num_envs <2–4× previous known-good ceiling>`, still-small `max_iterations` (20–50) — watch memory during the run to find this specific env's actual ceiling.
4. Only after step 3 is clean: scale to the intended real run, and for anything GPU-hour-significant, confirm with the user first.
5. After any real run: check TensorBoard reward/loss curves are sane before treating the checkpoint as usable input to the next phase.

---

## Critical files (touched across multiple phases)

- `source/PLEN_ISSAC/PLEN_ISSAC/tasks/direct/plen_issac/plen_issac_env_cfg.py` — central cfg.
- `source/PLEN_ISSAC/PLEN_ISSAC/tasks/direct/plen_issac/plen_issac_env.py` — central env logic.
- `source/PLEN_ISSAC/urdf/plen.urdf` — ground-truth joint/link source (note: mass on `rfs_link`/`lfs_link` was deliberately bumped from a Gazebo placeholder in Phase 1/2, see git history/comments).
- `source/PLEN_ISSAC/PLEN_ISSAC/tasks/direct/plen_issac/agents/rsl_rl_ppo_cfg.py` — Phase 6/7/8 training hyperparameters, RND/distillation wiring (still mostly placeholder, Phase 6's job).
- `scripts/rsl_rl/train.py` — reusable as-is for Phase 6/8 (PPO) and likely Phase 7, but trace its teacher-checkpoint-loading logic before assuming it works unmodified for distillation.
