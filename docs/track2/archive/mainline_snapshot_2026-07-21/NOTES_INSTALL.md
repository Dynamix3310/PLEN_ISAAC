# Install notes (Phase 0)

## Environment

- WSL2, distro `Ubuntu` (Ubuntu 24.04.3 LTS "noble"). Invoke from Windows via `wsl.exe -d Ubuntu -- bash -lc "..."`.
- `C:\Users\DYNAMIX\.wslconfig` sets `memory=12GB, processors=12, swap=8GB` (WSL2 defaults to ~50% of host RAM otherwise — was capping us at 7.6GB out of 15.8GB host RAM). Requires `wsl --shutdown` + restart to apply.
- Python 3.11.15 installed via deadsnakes PPA (`sudo add-apt-repository ppa:deadsnakes/ppa`) — Ubuntu 24.04 ships 3.12 by default, but Isaac Sim 5.1's pip package requires exactly 3.11. This apt step needs `sudo`; the user ran it manually in their own terminal (agent can't supply a sudo password non-interactively).
- Venv: `~/env_isaaclab` (WSL-native ext4, NOT under `/mnt/c` — much faster pip installs than the 9p-mounted Windows drive).
- Isaac Sim: `pip install "isaacsim[all,extscache]==5.1.0" --extra-index-url https://pypi.nvidia.com`. Pulls in `torch==2.7.0+cu126` as a transitive dependency automatically — this already works fine with the driver (596.49, CUDA 13.2 capable, backward compatible), no need to force the cu128-specific wheel.
- Isaac Lab: no standalone `isaaclab` PyPI package. Shallow-cloned `isaac-sim/IsaacLab` at tag `v2.3.2` to `~/IsaacLab_ref` (not committed to this repo — reference/tool source only), then ran `./isaaclab.sh --install rsl_rl` from inside the venv. This installs `isaaclab`, `isaaclab_assets`, `isaaclab_tasks`, `isaaclab_contrib`, `isaaclab_rl`, `isaaclab_mimic`, and `rsl-rl-lib==3.1.2` as editable installs pointing at `~/IsaacLab_ref/source/*`.
- `isaaclab.sh --install` itself also force-installs the pinned `torch==2.7.0+cu128` wheel (overwriting the cu126 one from isaacsim) — this is correct/expected, matches Isaac Lab's own pinning.

## Issues hit and fixes

1. **`sudo` hangs non-interactively.** `apt install python3.11` needs a real terminal for the password prompt — agent cannot supply it. User ran this one step manually; everything else (pip/git, no sudo) the agent handled autonomously.
2. **`flatdict==4.0.1` fails to build** (`ModuleNotFoundError: No module named 'pkg_resources'`) when `isaaclab` core package installs it as a dependency. Root cause: pip's isolated build environment for this legacy sdist pulls the latest PyPI `setuptools`, which has dropped bundled `pkg_resources`; our venv's own `setuptools==79.0.1` still has it. Fix: `pip install --no-build-isolation flatdict==4.0.1` first (uses the venv's own setuptools), then the `isaaclab` editable install proceeds normally.
3. **`isaaclab.sh --install rsl_rl` silently dropped the core `isaaclab` package** from the visible log — not actually a script bug; caused by piping its output through `| tail -150` in the invoking command, which discards everything but the last 150 lines *before* it reaches the log file. The core `isaaclab` package install (which happens early, alphabetically first under `source/`) got truncated away, while `isaaclab_assets`/`isaaclab_tasks` (later in the loop) survived in the tail. **Lesson: never pipe a long-running multi-package install through `tail` in the source command — use `tee` to a file instead, or redirect to a file with `>` and read separately.** Confirmed via `pip show isaaclab` coming back empty after the "successful" run; fixed by installing `~/IsaacLab_ref/source/isaaclab` directly (hitting the flatdict issue above along the way).
4. **Omniverse EULA prompt blocks any `import isaacsim`/Kit boot non-interactively** (`Unable to bootstrap inner kit kernel: EOF when reading a line`). Fix: `export OMNI_KIT_ACCEPT_EULA=Y`, added permanently to `~/.bashrc` and `~/.profile`. (Using Isaac Sim at all requires accepting NVIDIA's Omniverse EULA — this is a standard requirement of the software, not a workaround around anything the user didn't already implicitly agree to by choosing to install and use it.)
5. **`torchaudio` missing**, causing a `pip check`-style warning from `isaacsim-core` (`requires torchaudio==2.7.0, which is not installed`). Fixed: `pip install torchaudio==2.7.0 --index-url https://download.pytorch.org/whl/cu128` (matches the cu128 torch already pinned by isaaclab.sh).
6. **Benign, left alone**: `fastapi 0.115.7 requires starlette<0.46.0` but `isaaclab` pulls `starlette==0.49.1`. This is Isaac Sim's web-API extras (unrelated to RL training / our headless pipeline) — not fixed, watch for it only if a web-extension-dependent feature is used later.

## GPU PhysX does not work under this WSL2 setup — using CPU PhysX

`--headless --num_envs 4 --max_iterations 5` with the default GPU device (`cuda:0`) hung for 15+ minutes with 0% log progress, stuck (per `py-spy dump`) inside `initialize_physics` → `_warm_start` (`simulation_manager.py:237`) — PhysX GPU's warm-start/cooking step. CPU was continuously ~105-110% (not deadlocked, genuinely computing), but this is wildly beyond normal warm-start time (~seconds) even accounting for first-run CUDA JIT compilation.

Isolated by re-running with `--device cpu`: completed cleanly in ~12 seconds for 5 iterations, reward visibly improving. This points to a WSL2 + PhysX-GPU compatibility issue — web search turned up community reports of PhysX GPU pipeline failures tied to very new/bleeding-edge NVIDIA driver versions (a driver downgrade to e.g. 570.195.03 was reported to fix a similar case elsewhere) and general "GPU not detected/usable" reports for Isaac Sim under WSL2. Our driver is 596.49 (very recent, CUDA 13.2) — plausibly ahead of what this PhysX build was validated against. No official Isaac Lab/Isaac Sim doc covers a WSL2-specific fix or environment-variable workaround.

**Decision: use `--device cpu` for the simulation/physics device going forward on this machine.** This only affects `env_cfg.sim.device` (the PhysX backend) — the RL algorithm's neural-net training (`agent_cfg.device`) is untouched by `--device cpu` and still defaults to CUDA, so PPO gradient computation still uses the GPU. Best of both: physics avoids the hang, NN training stays fast.

**A driver downgrade (to something like 570.x) might fix GPU PhysX and would be worth trying if training throughput becomes a bottleneck later** — but that's a disruptive, host-wide, admin+reboot-requiring change, so it's left as an optional future investigation for the user rather than something done automatically.

### num_envs ceiling (cartpole, CPU PhysX) — re-verify for the humanoid in Phase 2

Cartpole (trivial 2-body, 1-DOF physics) has **no real ceiling found yet** on this machine with CPU PhysX:

| num_envs | max_iterations | result | throughput |
|---|---|---|---|
| 4 | 5 | clean | n/a (too small to measure) |
| 1024 | 20 | clean | ~28k-47k steps/s |
| 4096 | 15 | clean | ~51k-63k steps/s |

RAM stayed comfortable throughout (≥10GB "available" even at 4096 envs, out of 12GB allocated to WSL). This does **not** predict the humanoid's ceiling — an 18-body articulation with contact sensors and a much larger observation/action space costs far more per-env than 2-body cartpole. **Re-run this same num_envs sweep in Phase 2 once the humanoid env exists**, starting around 256-1024 and adjusting from there, per the plan's smoke-test-before-real-run checklist.

### Other gotcha for Phase 2

CPU/non-GPU simulation does **not** auto-enable cross-env collision filtering (`interactive_scene.py` WARNING: "Collision filtering can only be automatically enabled when replicate_physics=True and using GPU simulation"). On GPU sim this is automatic; on CPU sim, Phase 2's `_setup_scene` must explicitly call `scene.filter_collisions(global_prim_paths)` or make sure `env_spacing` is generous enough that spurious inter-env collisions can't happen for a ~20cm-tall biped.

## Phase 1 findings (URDF -> USD conversion)

1. **`nvidia-smi` isn't at the path Kit's GPU-foundation detection hardcodes.** Any script that boots a *rendering-capable* Kit experience (the default for tool scripts like `convert_urdf.py`, as opposed to the `isaaclab.python.headless.kit` experience `train.py`/`play.py` use) fails with `[gpu.foundation.plugin] nvidia-smi not found in '/usr/bin/'` → `No device could be created` → cascading `omni.kit.renderer`/`omni.ui` texture errors. Root cause: in this WSL2 distro, `nvidia-smi` lives at `/usr/lib/wsl/lib/nvidia-smi`, not `/usr/bin/nvidia-smi`, and Kit's check is a hardcoded literal path, not a `PATH` lookup. Fixing this properly would need a symlink at `/usr/bin/nvidia-smi`, which needs `sudo` (not attempted, same non-interactive-password blocker as Phase 0).
   - **Workaround that avoids needing the fix at all**: pass `--experience /home/<user>/IsaacLab_ref/apps/isaaclab.python.headless.kit` explicitly to any tool script (`convert_urdf.py`, one-off verification scripts, etc.) — this experience file never tries to initialize the renderer/GPU-foundation layer in the first place (matches what `train.py`/`play.py` already use), so the whole class of error is sidestepped.
   - **Net effect: no GUI/interactive rendering is available on this machine's WSL2 setup** (Vulkan-based renderer can't init, independent of the earlier GPU-PhysX issue — CUDA compute passthrough for PhysX/torch works fine, but Vulkan rendering passthrough does not). Visual inspection steps (opening a USD in the Isaac Sim GUI, `--video` capture) are **not currently available** on this machine; asset/config verification must be done programmatically (querying joint/body counts, names, limits via a throwaway script) instead. This is not a hard blocker for training (headless works fine) but means "watch the robot walk" checks require either fixing the Vulkan/renderer path later (possibly the same driver-version issue noted for GPU PhysX) or eyeballing results some other way (e.g. exporting a mesh/trajectory for offline plotting) until then.

2. **Buffered stdout is lost if a Kit app terminates abruptly.** A plain `python script.py > out.log 2>&1` run under `AppLauncher` can produce a suspiciously short log with none of the script's own `print()` output, even on a clean exit code 0 -- `simulation_app.close()` appears to tear down the process before Python's fully-buffered stdout (buffered, not line-buffered, since it's redirected to a file) gets flushed. **Fix: always run one-off/verification `AppLauncher` scripts with `python -u`** (or `print(..., flush=True)`) so output isn't silently lost.

3. URDF -> USD conversion itself (`UrdfConverterCfg`) works cleanly on CPU device once the above `--experience` workaround is applied. `merge_fixed_joints` defaults to `False` at the CLI level (`convert_urdf.py`'s own `--merge-joints` flag, not the `UrdfConverterCfg` class default of `True`) -- confirmed empirically that all 17 fixed joints in `plen.urdf` survive as distinct rigid bodies/prims post-conversion, not merged into their parents. Per-joint PD gain differentiation (12 legs vs. 6 locked arms) is **not** done at conversion time (the tool only accepts one global stiffness/damping) -- it's done afterward in Python via two separate `ImplicitActuatorCfg` groups in `PLEN_CFG` (`assets/plen.py`), which is standard Isaac Lab practice and overrides whatever uniform placeholder the USD's baked-in joint drives have.

## Phase 2 findings (humanoid DirectRLEnv)

1. **Placeholder leg PD `stiffness` was conflated with MG90S stall *torque*.** An initial `stiffness=2.0 Nm/rad` (reasoning: "MG90S is a weak servo") was far too soft -- the robot measurably tilted ~22 deg in a single 1000 Hz physics step under *zero* commanded action and terminated (>45 deg tilt) within 2 policy steps, reproducibly, every reset. Caught by the Phase 2 smoke test's suspiciously flat `Mean episode length: 2.00` across every iteration (a real random-policy fall has variance; this didn't). Root cause: stiffness (a P-gain, Nm/rad) and stall torque (a force *limit*, Nm) are different quantities -- a real servo's internal position loop is comparatively stiff up to its torque ceiling. Fixed: `stiffness=20.0`, `damping=0.6`, keeping `effort_limit_sim=0.18` as the physical torque cap (see `assets/plen.py`).
2. **That fix only partially explains the fall.** A 10x stiffness increase (2.0->20.0) barely changed the outcome (still ~22 deg tilt after 1 step), which itself is diagnostic: if the actuator were simply underpowered, more gain would show *some* improvement. Getting near-identical results points instead at the **zero joint pose not being a statically-balanced standing stance** (COM likely outside the support polygon at `joint_pos=0` for all 18 joints) -- a common humanoid-URDF gotcha (e.g. Isaac Lab's own ANYmal reference config uses non-zero default HFE/KFE angles for exactly this reason, not 0). No renderer is available on this WSL2 setup (see Phase 1 findings) to visually find a better default stance, so this is **deliberately left as-is for now** -- it's within Phase 2's own acceptance bar ("falling over is fine pre-Phase-3, exploding/NaN is not"), stable and finite (no NaN, no divergence, reproducible), and default-pose/stance tuning is naturally Phase 3 (reward shaping) or Phase 6 (actual RL training, which will visibly need to learn balance regardless) territory. **Flag for whoever picks up Phase 3/6**: if the teacher still can't learn to stand after a real reward function exists, checking whether `PLEN_CFG.init_state.joint_pos` needs non-zero hip/knee/ankle angles (bent-knee stance) should be an early hypothesis, not a late one.
3. Confirmed `state_space`/`"critic"` observation-dict-key is the correct Isaac Lab Direct-workflow convention for asymmetric actor-critic (grepped multiple reference tasks: shadow_hand, factory, forge, automate, inhand_manipulation all use this exact pattern) -- `observation_space` = the `"policy"` (proprioceptive) tensor width, `state_space` = the `"critic"` (proprioceptive+privileged) tensor width.
4. `DirectRLEnvCfg` does support `events: EventCfg | None` (manager-based event randomization) -- confirmed by reading the class source directly. Phase 4 can use `isaaclab.envs.mdp.events` functions via `EventTermCfg`, matching the ANYmal-C Direct reference task's pattern, rather than hand-rolling randomization logic.
5. The gym task id was renamed from the template's `Template-Plen-Issac-Direct-v0` to `PLEN-Flat-Direct-v0` at the end of Phase 2 (verified working under both the old and new id before/after the rename). **Any command in this file's "Verified working commands" section below that predates this note used the old id** -- substitute `PLEN-Flat-Direct-v0` when copy-pasting.

## Phase 3 findings (reward function)

1. **Corrected the feet/knee/foot-knee "distance" reward terms' direction.** The paper's Table III literally transcribes these as `exp(min(d - 0.05, 0))` with negative weight (-2.0). Verified by hand-computing this formula: for any `d >= 0.05` (safely separated) it evaluates to a *constant* -2.0, and for `d < 0.05` (too close / colliding) it evaluates to something *less* negative (e.g. -1.90 at `d=0`) -- i.e. it's backwards from the paper's own stated purpose ("penalties for self-collisions between left and right feet", Sec. III-C). Almost certainly a sign/subtraction-order artifact from PDF table extraction (common in dense two-column academic tables). Implemented instead as `exp(min(margin - d, 0))`: full penalty when `d < margin`, fading toward 0 once safely separated -- see `plen_issac_env_cfg.py`'s comment on `rew_feet_distance` for the exact reasoning, and `plen_issac_env.py`'s `proximity_violation()` helper for the implementation. Same correction applied to `rew_knee_distance` and `rew_foot_knee_distance` (same formula shape in the paper).
2. **Corrected the "action smoothness" formula's sign** from the paper's literal `(a_t - 2a_{t-1} - a_{t-2})^2` to the standard second-order finite difference `(a_t - 2a_{t-1} + a_{t-2})^2` -- the "+" version is both the well-established discrete-second-derivative formula (used everywhere in controls/robotics) and matches how the *research proposal* PDF (the paraphrased summary of this same paper, given earlier) explicitly wrote it with a "+". Same reasoning as (1): almost certainly a PDF extraction artifact in this particular source, not a deliberate design choice.
3. **`lin_vel_tracking` reward is exactly `0.000000` throughout a 60-iteration/128-env smoke test** (confirmed via parsing the TensorBoard event file directly -- no NaN in any of the 20 terms, all other terms finite and small-magnitude as expected). Root cause: the paper's `exp(-1000 * error^2)` coefficient (vs. e.g. Isaac Lab's own ANYmal-C reference convention of `exp(-error^2/0.25)`, i.e. coefficient ~4) requires velocity tracking error under roughly 0.03 m/s before it produces any non-negligible signal -- and the robot currently can't even stand (see Phase 2 finding #2), so error is never remotely that small. **This was implemented exactly as specified, not loosened** -- it's plausible this is an intentional "precision/fine-tuning bonus" that only activates once Phase 6's real teacher training (RND exploration + thousands of iterations) has bootstrapped basic standing/walking via the other 19 (mostly active) reward terms, rather than a broken hyperparameter. **Flag for Phase 6**: if mean episode reward plateaus with `lin_vel_tracking` still pinned at 0 well after the robot is visibly standing/stepping (checkable via the other terms' trends, e.g. `feet_air_time`/`contact_state` becoming non-trivial), loosen the coefficient then -- with that evidence, not before.
4. Reward terms follow the Isaac Lab Direct-workflow idiom of multiplying each per-step-rate term by `self.step_dt` (equivalent to Legged Gym's own convention of pre-scaling reward weights by `dt` once at init -- the paper explicitly says it builds on Legged Gym's reward structure). `termination` is deliberately *not* dt-scaled (a one-time penalty, not a rate), matching how Isaac Lab's own reference tasks handle terminal rewards.
5. Per-term episode-reward sums are logged to TensorBoard under `Episode_Reward/*` (`logs/rsl_rl/plen_direct/<timestamp>/`) -- inspect with a throwaway script using `tensorboard.backend.event_processing.event_accumulator.EventAccumulator` (no GUI needed, consistent with this machine having no working renderer) rather than assuming `tensorboard --logdir` will be usable interactively.

## Phase 4 findings (domain randomization)

1. **Total robot mass is ~1.5 kg** (measured directly from the converted USD via `root_physx_view.get_masses()`), close enough to the paper's EVAL-03 (1.73 kg) that Table IV's absolute randomization ranges were used directly without rescaling (e.g. "Added base mass [0.0, 0.2] kg" is ~13% of body weight here vs. ~12% for EVAL-03 -- similar order).
2. **`isaaclab.envs.mdp.events`'s mass/material/actuator-gain randomizers are classes, not plain functions** (`class randomize_rigid_body_mass(ManagerTermBase)` etc.) -- an initial `grep 'def randomize'` missed them entirely (matched only `def `, not `class `). They're still used identically via `EventTermCfg(func=mdp.randomize_rigid_body_mass, ...)` -- Isaac Lab's event system accepts either. Also found `randomize_actuator_gains` (needed for Table IV's Kp/Kd factor scaling) this way, which isn't obvious from the stock reference task configs alone.
3. **Privileged-observation ground truth requires read-back, not just applying randomization.** The paper's Table I privileged obs includes "COM displacement", "Friction coefficient", "Restitution coefficient", "Base push force/torque" -- the *teacher* needs to see the actual sampled values, not just have the physics randomized blind. Isaac Lab's stock events don't expose a clean read-back path for most of these (mass is the exception -- `root_physx_view.get_masses()` vs `data.default_mass` gives the delta directly, no custom code needed). Wrote three custom tracked variants in a new `mdp/events.py` (`randomize_com_and_track`, `randomize_friction_restitution_and_track`, `push_robot_and_track`) that perform the same physics effect as the stock functions but additionally stamp the sampled per-env value onto the environment instance (`env._com_displacement` etc.) for the privileged-obs code to read back verbatim -- guarantees the reported value matches the *actual* applied randomization exactly, rather than being a second, decorrelated sample from the same range.
4. **Real, caught-by-smoke-test bug: `AttributeError: 'PlenIssacEnv' object has no attribute '_push_force_b'`.** `EventTermCfg(mode="reset")` terms (mass, COM, friction, actuator gains) fire during the implicit reset inside `super().__init__()`, before `PlenIssacEnv.__init__`'s own body (which runs *after* the `super().__init__()` call) has a chance to declare anything -- handled by having the custom event functions lazily self-initialize their tracking buffer on first use (`_ensure_buffer` helper). But `mode="interval"` terms (the push event) do **not** fire during that implicit reset at all -- they fire on independent elapsed-sim-time, typically several seconds in. So `_push_force_b`/`_push_torque_b` genuinely did not exist yet the first time `_get_observations()` ran. Fixed by explicitly declaring all five tracked buffers in `PlenIssacEnv.__init__` -- but carefully, with a `hasattr` guard, since unconditionally zero-initializing them there would have *clobbered* the real values that "reset"-mode events had already correctly written a few lines earlier in the same `__init__` call (via `super().__init__()`). Two ordering bugs in the same feature, opposite failure modes (missing vs. clobbered) -- worth remembering the general lesson: **when mixing EventManager-populated state with env-owned buffers, never assume a fixed firing order relative to your own `__init__` body; always guard with `hasattr` in both directions.**
5. Verified (via a throwaway diagnostic instantiating the env and reading `_com_displacement`/`_friction_coeff`/`_restitution_coeff`/`_encoder_bias`/`_imu_accel_bias`/`_delay_steps`/added-mass-delta directly) that every randomized quantity is non-zero, non-trivial, and falls within its configured Table IV range -- confirms the whole tracking pipeline is wired correctly end-to-end, not just "runs without crashing."
6. A 60-iteration/64-env run covering multiple push-event intervals (2-5s each) completed with no NaN and stable per-term TensorBoard logging, confirming the noise/bias/delay/event code doesn't destabilize training mechanically (independent of whether it *helps* sim-to-real transfer, which is an empirical Phase 6 question).

## Phase 5a findings (synthetic MG90S actuator proxy)

1. **A steady-state backlash offset under a constant target is correct, not a bug.** A standalone unit test (plain `torch`, no Isaac Sim -- import the module directly via `importlib.util.spec_from_file_location` + register it in `sys.modules` *before* `exec_module`, since importing it the normal way via the `PLEN_ISSAC.tasks...` package path drags in the whole Isaac Lab import chain and fails with `ModuleNotFoundError: No module named 'pxr'` outside the Kit-bootstrapped environment) initially seemed to show the proxy failing to converge to a constant target, settling at `target - deadband_rad` instead and never getting closer. On reflection this is the mathematically correct behavior of an idealized "play"/backlash operator driven open-loop (a pure backlash element genuinely cannot close that last bit of gap without some other forcing) -- not a bug in the implementation, and physically realistic (real geared servos do have a final-positioning uncertainty band bounded by their backlash). Not a problem in the actual RL loop either: the policy is closed-loop (fresh `joint_pos` feedback every step) and is free to learn to compensate, matching the exact kind of backlash-compensating behavior the research proposal's own literature review describes ("commanding earlier to counteract the delay caused by gear backlash"). Documented directly in `mg90s_proxy.py`'s docstring so a future reader doesn't have the same "is this broken" moment.
2. Confirmed via the same unit test: within-deadband commands are fully absorbed (zero output change), large steps are correctly rate-limited to the MG90S's ~600 deg/s no-load speed spec, and sinusoid tracking shows a bounded lag/error consistent with the deadband width -- all four qualitative behaviors the proxy is meant to capture are present and bounded.
3. Torque saturation is deliberately *not* duplicated in this proxy -- it's already enforced at the PhysX solver level via `effort_limit_sim=0.18` on `PLEN_LEG_ACTUATOR_CFG` (Phase 1). The proxy only adds backlash deadband + slew-rate limiting on top, applied to the *target signal* downstream of the paper's own EMA filter (raw target -> EMA filter [control software] -> this proxy [physical servo] -> `set_joint_position_target`).
4. In-sim smoke test (4 envs, 3 iterations) confirmed clean with the proxy wired into `_apply_action` -- no NaN, no shape errors, finite reward.

## `scripts/tools/inspect_robot.py` findings

Wrote this as a permanent (not throwaway) tool for interactively/textually verifying the robot loads and each leg joint responds to commands correctly -- see its own docstring for usage.

**Real bug caught by its own smoke test**: `Articulation.find_joints(name_list)` defaults to `preserve_order=False` -- it returns joint indices sorted by the articulation's own internal joint order, **not** the order of the input name list. An initial version of this script assumed `find_joints(LEG_JOINT_NAMES)`'s result was positionally aligned with `LEG_JOINT_NAMES` (i.e. that index `i` in the result always corresponds to `LEG_JOINT_NAMES[i]`), which silently mislabeled which joint was actually being swept/displayed -- caught because the printed `[lower, upper]` limits for one joint name matched a *different* joint's actual URDF-declared limits. Fixed by looking up each joint's index individually via `robot.find_joints(single_name)` (unambiguous for a single name) rather than relying on positional correspondence in a bulk multi-name call.

**This does not affect the actual training code** in `plen_issac_env.py` -- it only ever uses `self._leg_dof_idx` as an opaque, internally-consistent set of 12 indices (for both the 12-dim action vector and observation columns), and never assumes it lines up positionally with `LEG_JOINT_NAMES`. That's a valid pattern for RL (the policy learns whatever consistent mapping exists), so this was a bug in the new inspection tool specifically, not a bug discovered in Phases 2-5a's training-critical code. Worth remembering generally: **any code that needs `find_joints(name_list)[i]` to mean "the joint named `name_list[i]`" must pass `preserve_order=True` explicitly, or look up names individually.**

## Verified working commands

```bash
wsl.exe -d Ubuntu -- bash -lc "cd '/mnt/c/Users/DYNAMIX/Desktop/+/PLEN_ISAAC' && source ~/env_isaaclab/bin/activate && python scripts/rsl_rl/train.py --task Template-Plen-Issac-Direct-v0 --headless --num_envs <N> --max_iterations <N> --device cpu"
```

Checkpoints land in `logs/rsl_rl/cartpole_direct/<timestamp>/`. Kit log for deep debugging: `~/.nvidia-omniverse/logs/omni.kit.log` / `omni.kit.extension.log` (more granular than the IsaacLab-formatted log at `/tmp/isaaclab/logs/`).

```bash
# One-off tool/verification scripts (URDF conversion, throwaway asset checks) -- always add
# --experience .../isaaclab.python.headless.kit and -u, per the Phase 1 findings above.
wsl.exe -d Ubuntu -- bash -lc "cd '/mnt/c/Users/DYNAMIX/Desktop/+/PLEN_ISAAC' && source ~/env_isaaclab/bin/activate && python -u scripts/tools/convert_urdf.py source/PLEN_ISSAC/urdf/plen.urdf source/PLEN_ISSAC/usd/plen/plen.usd --joint-stiffness 2.0 --joint-damping 0.1 --joint-target-type position --headless --device cpu --experience /home/fatibrother/IsaacLab_ref/apps/isaaclab.python.headless.kit"
```

---

## Native Linux migration (2026-07-10) — env rebuilt from scratch, GPU PhysX now works

The project moved off WSL2 to **native Ubuntu 26.04 LTS** (kernel 7.x, user `dynamix`, repo at
`/home/dynamix/ws/PLEN_ISAAC`; same laptop — MSI Katana 15 B13VFK, RTX 4060 Laptop 8GB, driver
595.71.05 / CUDA 13.2). Everything above (all robotics/RL code) carried over unchanged via git; only
the Isaac install + the converted USD had to be rebuilt. The commands above are WSL-era — see the new
run recipe below.

### Install method changed: conda, not deadsnakes venv

Ubuntu 26.04 ships **Python 3.14** and has no python3.11; Isaac Sim 5.1 needs exactly 3.11. Used
**miniforge/conda** (Isaac Lab's recommended path, no sudo, distro-independent) instead of the WSL-era
deadsnakes pip venv:
- `~/miniforge3` → `conda create -n env_isaaclab python=3.11` (3.11.15).
- `pip install "isaacsim[all,extscache]==5.1.0" --extra-index-url https://pypi.nvidia.com`
- `~/IsaacLab_ref` cloned at `v2.3.2`, `./isaaclab.sh --install rsl_rl` (→ isaaclab 0.54.2,
  isaaclab_rl 0.4.7, rsl-rl-lib 3.1.2, torch 2.7.0+cu128).
- `pip install -e source/PLEN_ISSAC`.

### Four install gotchas hit on 26.04 (all fixed without sudo)

1. **`/tmp` is a 7.5GB RAM tmpfs with `usrquota`** → pip unpacking multi-GB torch/CUDA wheels there
   overflows it and dies with `[Errno 122] 磁碟配額已滿` (EDQUOT, *disk quota* not ENOSPC — `df`
   showed 54GB free on `/`). **Fix: `export TMPDIR=~/pip_tmp`** (on the big disk) for every pip
   install AND every Kit/training run (Kit also writes shader cache to TMPDIR). This is permanent, not
   one-off.
2. **`flatdict` build fails** — same `pkg_resources` issue as WSL, but worse: the conda env's
   setuptools was ≥81 which *removed* `pkg_resources` entirely. Fix: `pip install "setuptools<81"`
   first (restores pkg_resources), then `pip install --no-build-isolation flatdict==4.0.1`.
3. **`isaaclab.sh --install` wants `sudo apt install cmake build-essential`** and dies non-interactively
   (`sudo: A terminal is required`). But the script *skips* that whole step if `cmake` is already on
   PATH. Fix: `conda install -c conda-forge cmake` (gcc/g++/make were already present) — no sudo
   needed.
4. **Missing old-ABI system libraries** — 26.04 ships newer sonames than Isaac Sim 5.1 was built
   against, so Kit plugins fail with `cannot open shared object file`: `libxml2.so.2` (26.04 has
   `.so.16`), `libicuuc.so.75` + the ICU 75 set (26.04 newer), `libGLU.so.1`. Collected old-ABI copies
   into **`~/isaac_compat_libs`** (extracted from throwaway conda-forge envs: `libxml2<2.14`, `icu=75`,
   `libglu`) and put that dir on `LD_LIBRARY_PATH` for all Isaac runs. `sudo apt install libxml2`
   would NOT help — 26.04's package provides the new `.so.16`, not the `.so.2` Isaac needs.

### The one big WSL2 blocker is GONE: GPU PhysX works natively

`--device cuda` humanoid smoke test (4 envs, 5 iters) ran in **~4 s** — no 15-min `_warm_start` hang.
Log confirms `Using device: cuda`, no NaN/ERROR. **Use `--device cuda`, not `--device cpu`, from here
on.** (The nvidia-smi-at-/usr/lib/wsl path issue is also gone — nvidia-smi is at /usr/bin — so the
WSL-era `--experience .../headless.kit` flag is no longer needed for tool scripts.)

### num_envs ceiling sweep on the REAL humanoid (GPU PhysX, RTX 4060 8GB)

All clean, no OOM/NaN. Throughput rises with parallelism; 4096 (the paper's target, previously assumed
not to fit under WSL/CPU) fits with headroom:

| num_envs | ~throughput | peak VRAM |
|---|---|---|
| 512  | ~6.9k steps/s | — |
| 1024 | ~10.7k steps/s | — |
| 2048 | ~14.4k steps/s | — |
| 4096 | ~18.6k steps/s | **~5.0 GB / 8.2 GB** (idle 0.4 GB) |

**4096 envs is a safe Phase-6 choice** (~3 GB VRAM headroom). Ceiling is higher still but no need to
push past the paper's own target.

### RTX renderer — was broken on driver 595.71.05, FIXED by switching to production driver 580

**RESOLVED 2026-07-10:** switched `nvidia-driver-595-open` → **`nvidia-driver-580-open` (580.159.03,
production branch)** via apt (prebuilt module for kernel 7.0.0-27 existed, so no DKMS/compile risk),
then rebooted. RTX rendering now works — `--video` produces valid mp4s, CUDA/PhysX unaffected. Exact
commands used:
```bash
sudo apt install -y nvidia-driver-580-open linux-modules-nvidia-580-open-7.0.0-27-generic  # removes 595
sudo reboot
# rollback if ever needed: sudo apt install -y nvidia-driver-595-open linux-modules-nvidia-595-open-7.0.0-27-generic && sudo reboot
```
The original crash (kept below for the record) — on the beta 595 driver, any renderer run SIGSEGV'd:

Any run that brings up the renderer — `--video`/`--enable_cameras`, or a non-`--headless` GUI window —
**SIGSEGVs (exit 139) inside NVIDIA's RTX renderer plugins** at Hydra-engine creation:
`librtx.scenedb.plugin.so` → `libcarb.scenerenderer-rtx.plugin.so` → `libomni.hydra.rtx.plugin.so`
(`createHydraEngine`; Python side `omni.kit.widget.viewport/.../texture.py:377 __enable_hydra_engine`).
Reproduced identically under three Vulkan configs (default; `VK_ICD_FILENAMES`=nvidia-only;
Optimus `__VK_LAYER_NV_optimus=NVIDIA_only __NV_PRIME_RENDER_OFFLOAD=1`) — so it is NOT ICD/Optimus
selection, it is the **RTX renderer vs the installed driver**.

- Installed driver is **595.71.05** (a new-feature/beta branch). Isaac Sim 5.1 wants the **Latest
  Production Branch, ≥580.65.06**. CUDA/PhysX works on 595 (stable API surface) but the RTX renderer
  does not. **This is the native-Linux analogue of the WSL renderer being broken — different cause
  (driver branch, not missing dzn), same effect: no video/GUI until fixed.**
- **Fix (user action, sudo+reboot, NOT done automatically):** install an NVIDIA *production-branch*
  driver (e.g. 580.65.06 / a 570.x–580.x production release), then re-test `... --video ...`. Risk:
  could disturb the working CUDA/PhysX — production branches are generally safe but it's a host-wide
  change, so it's the user's call.
- **Headless training is completely unaffected** (never loads the renderer). Phase 6 does not need it.
- Visual verification meanwhile: `python scripts/tools/inspect_robot.py --headless --device cuda`
  (console joint-sweep, no renderer) — confirms the robot loads (36 bodies / 18 joints) and each leg
  joint tracks position commands (thigh/knee show large error under load — the effort-limited MG90S +
  unbalanced zero pose, the known Phase-2 behavior, not a regression).

### Verified working run recipe (native Linux)

```bash
# prelude required for ALL Isaac commands (conda + TMPDIR + EULA + compat libs)
source ~/miniforge3/etc/profile.d/conda.sh && conda activate env_isaaclab
export TMPDIR=~/pip_tmp OMNI_KIT_ACCEPT_EULA=Y LD_LIBRARY_PATH=~/isaac_compat_libs:$LD_LIBRARY_PATH
cd /home/dynamix/ws/PLEN_ISAAC

# regenerate the (gitignored) USD:
python -u scripts/tools/convert_urdf.py source/PLEN_ISSAC/urdf/plen.urdf \
  source/PLEN_ISSAC/usd/plen/plen.usd --joint-stiffness 2.0 --joint-damping 0.1 \
  --joint-target-type position --headless --device cpu

# train (task id is PLEN-Flat-Direct-v0):
python scripts/rsl_rl/train.py --task PLEN-Flat-Direct-v0 --headless \
  --num_envs 4096 --max_iterations <N> --device cuda
```

---

## Phase 6 stage-1 findings (2026-07-10/11) — balance ACHIEVED after finding the real root cause

Four 300-iter validation runs. v1–v3 all plateaued at mean episode length ~45–50 steps (~0.5 s);
v4 reached **~1820/2000 steps (18 s of the 20 s cap), mean reward +34** — the robot balances under
full stage-1 DR and pushes. The journey matters more than the destination here:

### The decisive diagnostic: zero-action baselines

A trained policy that plateaus at ~45 steps means nothing until compared to *doing nothing*:
zero-action **inside the real training env** (DR active) survived ~49 steps — every "plateau" was
just the do-nothing ceiling; the policy had learned that actions can't help. Without DR the fall
was ~62 steps, **100% pitch-direction, deterministic** — yet constant ankle/hip leans up to
±0.10 rad (well past the 3° backlash deadband) changed neither timing nor direction. That ruled
out posture/COM entirely and pointed at the actuation path itself.

### Root cause: damping gain saturated the effort cap (`assets/plen.py`)

Leg actuators were Kp=20, **Kd=0.6**, effort cap 0.18 Nm. At routine settling speeds
(qdot > 0.3 rad/s), Kd·qdot alone exceeds the cap — the servo becomes a bang-bang 0.18 Nm torque
source with **zero** remaining budget for position holding (cap/Kp = 9 mrad of position authority).
A per-step trace showed joints wandering 0.15–0.27 rad off target while the robot slowly sank and
pitched over backward. Empirical sweep (zero action, no DR, 64 envs, 8 s): kd=0.6 → 64/64 fall at
~62 steps; **kd=0.05 → 64/64 still standing** (kd=0.1 also works; kd=0.2 marginal). Fixed:
damping 0.6 → **0.05**. After the fix, zero-action under full stage-1 DR survives >12 s in 255/256
envs (the one fall was roll-axis — the truly unactuated direction).

**Lesson (general):** for effort-limited servos, sanity-check `Kd·(typical qdot)` and
`Kp·(typical error)` against `effort_limit_sim` *before* blaming rewards or exploration. And when
RL plateaus, always measure the zero-action baseline in the same env — if the policy doesn't beat
it, the plant (not the reward) is usually the problem.

### Secondary fixes that were real but not sufficient (commit 5567c6f)

- **Proximity penalties had a 1 m decay length** (`exp(margin − d)` with d in meters) — at PLEN
  scale they sat at ~97% of full penalty in every reachable pose (~−0.076/step, three terms
  combined), making survival net-negative (~−0.1/step): longer episodes scored *worse*. New
  `proximity_decay_len = 0.01` m confines them to real near-misses.
- **Termination cliff −200 → −50**: at −200 the one-time penalty was ~40× the discounted alive
  return (γ=0.99), drowning all dense shaping.
- **Exploration scale**: `action_scale` 0.5 → 0.15 rad, `init_noise_std` 1.0 → 0.5 (±28°/step of
  joint jitter never let a "hold still" trajectory exist in the rollouts).
- **`lin_vel_tracking` coefficient 1000 → 250**: the paper's exp(−1000·err²) had measurably-zero
  contribution in every run since Phase 3; at 250 it finally produces gradient (0.87 of max 1.5
  by v4's end).
- **COM DR ±0.05 → ±0.01 m** (commit baaeb99): the one Table-IV term the earlier stage-1
  scale-down (18729d9) missed — ±5 cm of torso-COM shift on a 0.16 m robot made episodes
  unbalanceable from spawn.

### Open items carried to stage 2

- **`feet_distance` margin (0.05 m) looks oversized for PLEN**: by v4's end it's the dominant
  negative term (−1.87 of a possible −2/s) — the policy stands with foot origins right at ~5 cm.
  Measure the default-pose foot-origin distance and set the margin below it (or accept the
  constant bias knowingly).
- Late-run episode length oscillates 1400–1950 (not fully saturated): fine for stage 1, watch in
  stage 2.
- Stage-2 ramp-ups per the original plan: RND weight → ~2.0, DR back toward paper values (incl.
  COM), wider velocity commands, termination cliff back toward −200, possibly lower `rew_alive`.
- The MG90S proxy's 3° backlash deadband + EMA(0.8) filter strongly low-pass the *per-step*
  exploration noise (≈0.9°/step reaches the plant vs the 3° deadband). Didn't block stage-1
  balance (sustained offsets pass through), but keep in mind if stage-2 gait learning stalls.

---

## Phase 6 stage-2 findings (2026-07-11) — command tracking works; PURE-RL FOOT-LIFT DOES NOT

Where stage 2 landed after ~8 training runs (300–1500 iters each; configs in git history around
commit 3f270f9 and the working tree):

### What works (validated, committed)
- **Per-env adaptive command curriculum** (`_reset_idx`): commands scale ×1.25 per survived
  episode / ×0.9 per fall, in [0.05, 1]. Balance never sacrificed; attempt 4 reached
  cmd_scale 0.667 (~13 cm/s x-commands) with ep_len ~1550 and rare falls.
- Gait-executability fixes: gait clock 0.5→0.8 s (0.25 s swings were shorter than the actuation
  lag), EMA 0.8→0.6, backlash deadband 3°→1.5°, lin_vel_tracking coeff →50, joint_acc −1e-8.
- Anti-skate physics: friction floors 0.4/0.3 (was 0.1), stance-slip −0.3, contact-clock 2.5.

### The negative result (consistent across FOUR fresh runs)
The policy always converges to **balance + shuffle-skate**: it tracks commands by sliding,
feet never leave the ground. Reward-side levers exhausted, each individually verified live:
continuous true-lift gradient (clearance ramp above the real 0.020 m foot-origin rest height —
the naive 0.005 baseline pays full credit for standing, beware), air-time bonus with executable
0.2 s threshold, clock rewards at survival-parity (perfect gait +5/s = alive). `contact_state`
has a hard **shuffle ceiling of half the max** (planted feet match an alternating clock 50% of
the time) — only contact above that ceiling plus positive air_time proves stepping.
**Mechanism**: between shuffle and gait lies a valley of fall-prone states (weight shifted, one
foot airborne); PPO exploration dies there and retreats. RND (any weight) doesn't cross it —
standing is the least novel state, so RND actually fights balance (measured: intrinsic ~3× the
alive signal at weight 2.0 → balance never consolidated; 0.3 is tolerable).

### Feasibility probes (the useful method: open-loop scripts, no learning)
- Hand-rolled weight-shift gait: best variant survives ~2.6 s / ~3 cycles with 1.5 cm lifts →
  stepping is *mechanically possible* but marginal open-loop.
- **Official PLEN2 Walk_Forward keyframes downloaded** to `source/PLEN_ISSAC/motions/`
  (46_Walk_Forward.json; 0.1-deg units, loop frames 2–7 = 1.58 s cycle, entry frames 0–1).
  Open-loop playback falls in ~0.25 s under all 8 blind sign-convention guesses — **the
  device→URDF joint SIGN calibration is the open item** (URDF left/right axes are mirrored;
  blind sweeps insufficient). A fixed-base "hanging rig" GUI calibration script exists
  (`$CLAUDE_JOB_DIR/tmp/official_walk_calibrate.py` pattern: fix_root_link=True + spawn at
  0.35 m — NOTE: zero-gravity float does NOT work, PhysX deactivates the articulation and
  ignores drive targets).
- An imitation reward term exists in the env (`rew_gait_imitation`, exp(-20·Σ(q−q_ref)²),
  speed-scaled) but is **disabled (weight 0)** until a sign-calibrated reference exists.

### Recommended next step
GUI-calibrate the official keyframes' signs (10 min of human watching), convert them to the
imitation reference (match `gait_cycle_time_s` to the keyframes' 1.58 s cycle), re-enable
`rew_gait_imitation`, and rerun — the DeepMimic-style pattern: reference supplies the motion
shape RL can't find, RL supplies the feedback the open-loop script lacks. This deviates from
Katayama's pure-RL recipe; document it as such in the research write-up.


### Imitation-track addendum (2026-07-12, walk runs v1-v5)

The official-keyframe imitation stack was built out over five runs: sign calibration by
static-FK scoring (per-joint URDF axis normalization; rolls must NOT be right-mirrored though
pitches must -- mirrored rolls scissor the legs), keyframes limit-clamped (knee peaks 1.056 rad
vs 0.9 limit), self-collisions disabled (convex-hull thigh/torso overlap fired 30-80 N phantom
contacts + termination on every deep swing -- also the reason "servo output looked wrong" on the
hanging-rig viewer: it was a collision-explosion reset loop, not a tracking fault; real tracking
error is ~1.7 deg mean), imitation exp coeff 20->2 (dead gradient), reference amplitude scaling
full at 0.04 m/s, DeepMimic-style Reference State Initialization (0.5 of episodes spawn mid-gait,
actuator pipeline aligned to the RSI pose or the PD yanks the leg back), and finally an
amp-gated swing-phase contact penalty (-2/s per planted foot) after GUI review showed the policy
farming lift rewards by VIBRATING its feet. End state of v5: tracks ~12 cm/s commands, air-time
trend improved but no confirmed sustained swings in telemetry -- GUI review pending. Remaining
levers if still shuffling: heavier stick (-5), stick-vs-alive rebalance, or accepting shuffle
locomotion for the teacher and revisiting gait at the student/sim2real stage.


### Stage-2 BREAKTHROUGH: first true foot-lift (2026-07-12, walk v6 + long run)

**The robot lifts its feet.** After the phase-blindness fix (gait-clock sin/cos added to the
actor obs, 60->62, commit `6844a54` -- the actor previously could not see gait phase, so every
phase-locked reward was unlearnable), a **6499-iteration long run** (resume from walk-v6
`model_1499` at iter 1500, trained to 6499, ~5.7 h, 4096 envs) finally broke out of the
shuffle/vibration regime. GUI verdict: **alternating left/right single-leg stance with clear
ground clearance, balance held throughout.** Archived: `logs/stages/stage2_walking_v1/`
(final `model_6498.pt`).

Decisive insight confirmed: the "just needs more training time" hypothesis was right. Every
prior verdict was taken at <=1500 iters; foot-lift emerged only well past that. Signal
trajectory over 1500->6499: `contact_state` fell from the ~2.4 shuffle-ceiling toward ~1.0,
`swing_contact` -0.69 -> -0.15 (feet stop being planted during their clock swing),
`feet_air_time` -0.12 -> ~-0.03 (climbing; the shaped/thresholded term stays slightly negative
even with real lift, so telemetry alone under-reports it -- the GUI is the real verdict).

Quirk of record: this run trained with a leftover uncommitted `cmd_curriculum_init = 1.0`
(normally 0.1). On resume every env restarted at full command amplitude; the adaptive curriculum
self-corrected to ~0.72. Reverted to 0.1 in code after archiving (exact trained config preserved
in the archive's `git/` diff and `params/env.yaml`).

**Two residuals remain** (both GUI-observed, 2026-07-12 ~21:00):
1. **Marches in place -- little/no forward travel.** Quantified: `mean_cmd_scale` plateaued at
   ~0.72 and `lin_vel_tracking` stuck at ~0.30. Reward mass favors staying-alive + matching the
   clock contact pattern in place (`alive` 4.0, `gait_imitation` 4.0, `contact_state` 2.5) over
   actually translating (`lin_vel_tracking` only 1.5), and translating is destabilizing (ep_len
   drops when it tries), so the policy rationally steps without going anywhere and the curriculum
   stalls. Next run ("forward travel first"): raise `rew_lin_vel_tracking` (1.5 -> ~3-4) and/or
   add an explicit forward-progress term, trim in-place-friendly mass; resume from `model_6498`.
2. **Swing-foot-tip vibration** while a foot is raised (cosmetic, does not affect balance).
   `action_smoothness`/`action_rate` penalties are near-zero (-0.01); the lightly-loaded swing
   ankle/toe chatters, amplified by actuator backlash (0.0262 rad) + EMA + slew. Deferred; fix by
   a targeted smoothness/ankle-velocity penalty (careful not to over-smooth away the stepping).

## Phase 6 stage-2: forward-travel root cause found (2026-07-16) -- knee-speed plant limit

Nine reward/reference attempts (v1-v9, 2026-07-13/15) all still marched in place. The v6-v9
session GUI-diagnosed the proximate symptom: policy holds a STATIC KNEE, only actuates the ankle.
This session (no GPU used -- pure arithmetic, independently re-derived by a Plan agent from the
raw keyframe JSON, numbers matched to 2 decimals) found *why*, and it is the same failure class as
the stage-1 balance bug above: **a servo torque/damping saturation ceiling, not a reward-shaping
problem.**

**The formula** (documented in `assets/plen.py`'s own actuator comment, the same one that explains
the stage-1 Kd=0.6 bug): PhysX's implicit position drive applies
`tau = clamp(Kp*(target-q) - Kd*qdot, +-effort_limit)`. Once saturated, the joint's terminal speed
caps at `effort_limit / Kd`, independent of how far ahead the target is. At the (pre-fix)
`damping=0.05`, `effort_limit_sim=0.18`: ceiling = 0.18/0.05 = **3.6 rad/s** (2.4 rad/s at the
actuator-gain DR's old worst case, `damping_distribution_params=(0.5,1.5)`).

**The reference gait's actual per-joint speed demand** (measured this session by rebuilding
`_build_gait_ref_table`'s 160-sample table in isolation, at the trained `ref_sagittal_gain=1.4`
plus `ref_ankle_pushoff`/`ref_hip_yaw_amp`): knee peak **4.89-5.97 rad/s** (still 4.27 rad/s even
at gain 1.0, i.e. the *unamplified* official reference), hip pitch 3.43-3.46 rad/s, ankle pitch
2.97 rad/s, rolls/yaws <=1.4 rad/s.

**The knee demand is 1.4-2.5x the plant's ceiling in every configuration ever trained.** Ankle
demand is always feasible; hip is feasible only below-median damping DR draws. This exactly
predicts the observed pattern (ankle moves, hip half-moves, knee stays static) and explains why
v9's reward re-referencing (`|q-ref|` instead of `|q-default|`, which correctly stopped
*penalizing* knee motion) still didn't produce knee motion -- the constraint was never the reward
function's shape, it was physical infeasibility.

**Fix (spec'd, not yet applied -- see `HANDOFF.md` for the full validation protocol before
retraining):** `damping` 0.05 -> 0.017 (= `effort_limit_sim / velocity_limit_sim` =
0.18/10.5, which makes the saturated torque-speed line land exactly on the MG90S datasheet curve
-- more physically faithful, not a hack) + tighten `damping_distribution_params` (0.5,1.5) ->
(0.7,1.3) so the DR worst case keeps ~20% margin over the 5.97 rad/s knee demand instead of ~5%.
Validate with two cheap fixed-base/zero-action probes before spending any GPU-hours on retraining
-- full spec, thresholds, and the retrain sequencing (conservative resume first, residual-action
fallback second) are in `HANDOFF.md`, not duplicated here.

## Phase 6 stage-2: knee-speed plant-limit theory REFUTED by its own control probe (2026-07-16)

The section above is preserved as a documented negative result -- **its theory is wrong. Do not
apply the damping fix.** The pre-registered control run of the validation protocol (Probe B,
`scripts/rsl_rl/pd_track_probe.py`, fixed-base open-loop drive of the full-amplitude reference
through the real actuator path) was run at the OLD `damping=0.05` and PASSED decisively -- the
exact outcome the protocol defined as "the whole root-cause theory is wrong, stop":

| joint (worst of L/R) | amp_ratio | peak \|qdot\| | rms_err | sat_duty |
|---|---|---|---|---|
| knee | **0.950** | **5.28-7.00 rad/s** | 0.030 rad | **0.000** |
| hip pitch | 0.937 | 3.23-4.03 | 0.026 | 0.000 |
| ankle pitch | 0.919 | 2.33 | 0.027 | 0.000 |

(warm-up 1 cycle + 3 measured; sim damping verified 0.05 via actuator readback; sat_duty =
fraction of steps with |applied_torque| >= 0.175 Nm -- **zero on all 12 joints**.)

**Why the arithmetic was wrong:** `effort_limit/Kd` is where the *saturated* torque-speed line
crosses zero -- it is a speed ceiling ONLY under stall-level load (drive pinned at the 0.18 Nm
cap). Tracking a moving target instead settles at `err ~ (Kd*qdot + tau_load)/Kp`; an airborne
swing's load is ~0.01 Nm << 0.18, the clamp never engages (sat_duty 0.000 measured), and the servo
happily sustains 7 rad/s with ~0.02 rad of lag. The stage-1 Kd=0.6 bug was real but its mechanism
is different (damping term alone saturating the cap while *regulating* near err~0, destroying pose
hold); extrapolating it to a hard tracking-speed ceiling was the error. The "independent" Plan-
agent verification re-derived the same formula from the same false premise -- correlated, not
independent. The empirical control probe was the only real test, and the protocol's pre-registered
stop condition did exactly its job (saved a 3 h GPU run on a dead theory).

**Consequences:**
- `damping=0.017` + DR `(0.7,1.3)` (briefly applied to the tree ahead of protocol order) were
  REVERTED same-day to `0.05` / `(0.5,1.5)`. No training was launched. Old checkpoints remain
  valid on the unchanged plant.
- The static-knee blocker is therefore a LEARNING/REWARD-LANDSCAPE problem, not physics. Note v4
  historically TRACKED a swinging knee (its `gait_imitation` sat near ceiling at gain 1.0), so
  even the "policy can't reach |action|~3" exploration story is weakened -- the v7/v9 static knee
  looks like a basin/landscape artifact of the post-amplification lineage.
- Per the protocol's own pre-registered branch, the honest next lever is **Path B (residual action
  space)**: zero-action = perfect tracking by construction, which both removes any reachability
  question AND directly answers "does the amplified reference produce forward travel at all when
  tracked faithfully" -- see HANDOFF.md Path B spec (still valid; its motivation survives the
  plant theory's death). Needs user sign-off (~7 h from scratch).
- Tools left in the tree: `pd_track_probe.py` (working, validated); `action_reach_probe.py`
  (from the interrupted session that first saw this result: its `required`/`expl_std` outputs are
  sound, but its rollout action stats are marked UNRELIABLE in-file -- unresolved runaway issue;
  don't trust them without fixing that first). New `Episode_Reward/knee_abs_err` TensorBoard
  telemetry (mean |q-ref| over the two knees) added to the env for any future knee-tracking run.

## Stand-mode audit: phase clock & transition smoothness (2026-07-16, user-requested review)

Audited two edge risks around the reference generator ahead of Path B: (1) does the gait phase
clock freeze / get masked at zero command; (2) are stand/walk transitions smooth enough to avoid
torque-spiking target discontinuities.

**Risk 1 — CONFIRMED, worse than asked, FIXED.** Pre-fix: `_gait_phase` advanced unconditionally
and the sin/cos clock obs was never masked, so a stand-commanded robot received a strong periodic
input correlated with nothing (jitter driver, and untrained-for: cmd_x ~ U(0, 0.05·scale) almost
never samples ~0, so the policy never learned to ignore it). Worse, the audit found the clock's
REWARD side was only half command-gated: `swing_contact`/imitation/`joint_positions`/`hip_yaw`
are amp-gated, but **`contact_state` (weight 1.5) and `feet_clearance` (0.5) are phase-gated
only** — at zero command the alternating clock still declared one foot "should be airborne", so
standing on both feet earned 1/2 of contact_state while in-place marching earned 2/2: **an active
~0.75/s march incentive exactly at stand** (one more root of the march-in-place attractor, live at
every near-zero command). Fix (all gated by new cfg `stand_cmd_deadband_lin=0.005` m/s /
`stand_cmd_deadband_ang=0.05` rad/s; both 0.0 = old behavior): per-env stand mask (all three
command channels inside deadband, stateless `_standing_mask()`), phase clock FROZEN, clock obs
zeroed — (0,0) is off the unit circle every running clock lives on, so stand is a linearly
separable signature rather than an aliased frozen phase — target-contact flags forced both-stance
(contact_state now pays standing 2/2; feet_clearance's lift carrot gone at stand;
stance_feet_slip now covers both feet), and stand envs excluded from RSI. `feet_air_time` left
un-gated deliberately: its 0.2 s threshold makes stand-hops strictly negative already. OBS
CONTRACT CHANGE: pre-existing checkpoints see a shifted input at near-zero commands — meant for
from-scratch runs (Path B). Deploy rule for the Pi: cmd inside deadband -> freeze clock, publish
(0,0). Validated by `$CLAUDE_JOB_DIR/tmp/stand_smoke.py` (log `~/isaac_logs/stand_smoke.log`):
8/8 assertions PASS (stand: mask/frozen phase/zero obs/both-stance; walk: mask off/phase rate
exact/unit-circle obs/alternating flags).

**Risk 2 — already sound, no code change.** There are no discrete Stand/Step/Walk modes to
switch: commands are resampled ONLY in `_reset_idx` (verified: sole `_commands` writes), so
amplitude `amp = |cmd_x|/0.04` is per-episode constant — no mid-episode reference-amplitude step
exists. Any target discontinuity (policy or future residual feedforward) already passes a
three-stage low-pass faithful to the real servo: delay ring buffer -> EMA (`ema_alpha=0.6` per
1 kHz substep) -> MG90S proxy slew limit (10.47 rad/s = 0.0105 rad/substep max step) + backlash
(0.0262 rad), and PhysX clamps torque at `effort_limit_sim=0.18` Nm regardless. Residual-mode
(Path B) reset discontinuity is covered by the spec'd `ref_amp_ramp_s`; a new HANDOFF §4 bullet
records the stand-deadband interplay + the rule that any future mid-episode command resampling
must also ramp stand<->walk transitions.

## Phase 6 stage-2 SOLVED: v10 residual action space WALKS FORWARD (2026-07-17)

**USER GUI VERDICT: WALKS FORWARD** — first real net forward translation in ten attempts.
Path B per HANDOFF §4, implemented and trained same-day after the plant-theory refutation above:
`residual_mode=True` (target = default + amp_eff·ref(phase) + 0.25·action, zero action = track
the reference), `_sample_ref()` shared by all four reference consumers, phase advance moved ahead
of target computation, `ref_amp_ramp_s=1.0` non-RSI ramp (`_rsi_started`), `_ref_amp_eff`
consistency (reward + cull score the executed, ramped reference), stand-mode deadband machinery
(previous section). Probe/GUI scripts force `residual_mode=False`; v10 checkpoints replay with
True; never `--resume` across the flag. Residual smoke 7/7 before launch (zero-action feedforward
tracked, worst-joint amp_ratio 0.826; max imitation_err 0.013 vs the 3.0 cull; stand held).

Run `2026-07-16_23-18-37`: from scratch, 6000 iters, 4096 envs, seed 0, ~6.7 h. Gates: +300
passed (ep_len 650->1035, imitation ~45x v9, knee_abs_err 0.014-0.02 = knee tracking from the
start); +1500 kill-gate passed ~5x over threshold (forward_progress 0.065-0.098 vs the 0.016
bar); final forward_progress peaked 0.120 @ iter 2500, settled 0.06-0.10, knee_abs_err tightened
to 0.034, cmd_scale equilibrium ~0.76, noise_std 0.10. Archived
**`logs/stages/stage2_walking_v2/`** (README there: mechanism, telemetry, replay + Pi deployment
notes — the ONNX actor alone is NOT a controller under residual mode, the deploy loop must
reproduce feedforward + clock + deadband; `--dump_ref` bundling still to implement). Remaining
rough edges for the next stage: cmd curriculum sits at ~0.76 (not 1.0), late-run ep_len ~780
(falls at the equilibrium), DR still at gait-acquisition (reduced) levels — ramp toward Table IV
before calling the teacher policy done.

## v11 consolidation attempt: all-axes DR ramp + curriculum 0.75 REGRESSED (2026-07-17)

Recipe: resume v10 `model_5999`, run `2026-07-17_09-24-22`, +4000 iters budget. Changes (all in
`plen_issac_env_cfg.py`, kept on disk): `cmd_curriculum_init` 0.5->0.75, mass DR (0,0.05)->(0,0.1),
COM +-0.01->+-0.02, push 0.1N/0.004->0.2N/0.008 (friction + actuator-gain DR untouched).

Shape of failure (per-100-iter log means):
- 6100-6500: BEST numbers of the project — ep_len 1330-1430 (v10 late ~780), forward_progress
  0.19 (v10 peak 0.12), cmd_scale climbed 0.75->0.90. The DR bump alone did NOT hurt.
- 6500-8000: monotonic decline, 15 consecutive windows — ep_len 1354->286, fwd 0.19->0.022,
  cmd_scale 0.90->0.59. Killed at ~8000 per the stop-and-investigate gate (HANDOFF's own rule).

Key discriminator: cmd_scale was FALLING (curriculum making the task easier) while ep_len kept
falling too — so the decline is policy self-degradation, not command difficulty. Diagnosis:
exploration arrived DEAD from v10's 6000-iter anneal (noise_std pinned 0.10-0.11 the entire run,
entropy_coef 0.001 can't reinflate it); under 2x-harder pushes the fall-heavy rollouts drove PPO
updates that degraded the gait globally, with no noise capacity to discover corrections. Value
loss rose 0.5->1.8 across the decline (return distribution shifting under it). Same optimizer
pathology family as v4's OPTIMIZER LOCK, opposite sign (there: std blown up + LR pinned; here:
std collapsed).

Salvage: **`model_6500.pt` beats v10 final on every scalar** (ep_len 1354 vs ~780, fwd 0.1897 vs
0.12 peak, cmd_scale 0.87 vs 0.76 — under HARDER DR). GUI verdict pending (launched, user's eye).
v12 lever menu: (a) resume 6500 with checkpoint noise-std surgery back to 0.3-0.4 (the proven v5
`_stdreset` trick) and/or entropy_coef 0.001->0.003; (b) ramp ONE DR axis at a time, push first;
(c) slow the curriculum (`cmd_curriculum_up` 1.25->1.1). Lesson pre-registered for Phase 6 stage-3
and Phase 8: NEVER resume a long-annealed checkpoint into a harder distribution without
re-inflating exploration first.

Also this session: `--dump_ref` implemented in `scripts/rsl_rl/play.py` (HANDOFF §4 spec):
writes `exported/deploy_ref.npz` (ref_table 160x12 UNSCALED offsets, leg joint name order,
default pose, policy_dt, gait_cycle_time_s, action_scale, imitation_full_speed, ref_amp_ramp_s,
ema_alpha, stand deadbands, target/clock/EMA rule strings) next to policy.onnx. py_compile OK;
first real run should use whichever checkpoint wins the v11/v12 verdict.

## Phase 7 v2 distillation + Phase 8 PPO fine-tune: coded, smoke-verified, ready to launch (2026-07-19)

Full design/recon in `PHASE8_DESIGN.md`; this section records the concrete verification evidence,
in this file's usual "what was actually run and what it proved" style.

**v2 distillation fix worked exactly as designed.** v1's `Curriculum/mean_cmd_scale` had drifted to
0.34 during BC training (env cfg's adaptive curriculum walking itself down under an undertrained
student's early failures, self-consistent but skewing the training distribution toward low-speed
behavior). Fix: `PlenIssacDistillEnvCfg` gained `cmd_curriculum_frozen=True,
cmd_curriculum_init=0.89` — pin the command distribution at the teacher's own equilibrium instead
of letting DAgger-style BC (which doesn't need PPO-style curriculum self-pacing) drift it. Result:
`model_1799.pt` (run `2026-07-18_21-53-41`) ended at `mean_cmd_scale=0.89` exactly, behavior loss
0.0057, reconstruction loss 0.083 — both converged cleanly, matching v1's convergence shape but at
the correct command distribution. GUI verdict (user): "it walks faster and less shake then student
v1, but still slower then v13 teacher" — confirms the curriculum was the mechanism (student now
trained at teacher-speed commands, gait quality improved), but a genuine capacity/training-budget
gap to the teacher remains, which is exactly what Phase 8 targets.

**Phase 8 GPU smoke test** (`--task PLEN-Flat-StudentFT-v0 --num_envs 256 --max_iterations 5
--resume --load_run 00_init --checkpoint model_0.pt`, log `~/isaac_logs/phase8_gpu_smoke.log`):
- `Resolved observation sets: policy: ['student_history'], critic: ['critic']` — clean, no
  unclaimed-group error (Phase 7's analogous risk did not recur).
- **The "not a resume" load path was proven structurally, not just by inference**: the FT-init
  checkpoint (`make_student_ft_init.py`'s output) intentionally omits `optimizer_state_dict`. Had
  `TCNActorCritic.load_state_dict` mistakenly returned `True` (resume), `OnPolicyRunner.load()`
  would immediately `KeyError` trying to read that missing key. It didn't — 5 iterations ran clean
  — which is airtight proof the `False`/fresh-optimizer branch fired, not just a log-message check.
- Mean value_function loss fell 27.0 -> 13.2 -> 3.9 -> 3.0 -> 2.96 over 5 iterations — fast,
  monotonic convergence consistent with a warm-started critic (a randomly-initialized critic
  starting from the same rollout distribution would not converge this fast in 5 iterations; no
  direct random-critic control was run, but the shape matches the design hypothesis).
- `Mean action noise std` held flat at 0.20 (the merged-checkpoint reset value) across all 5
  iterations; `Curriculum/mean_cmd_scale` adaptive and stable (0.889 -> 0.865, small early
  movement, no runaway); episode length rising 20 -> 35; no NaN/Inf in any logged scalar.
- Process exited clean (`Training time: 13.3 seconds`), GPU fully freed afterward.

**Also fixed this pass**: `play.py --checkpoint <name>` bypasses `--load_run` entirely (calls
`retrieve_file_path()` directly on the string) — passing a bare filename 404s; must be a real
repo-relative or absolute path to the `.pt` file. Bit us launching the v2 distill GUI verdict
above; documented in `HANDOFF.md` Ops gotchas so it doesn't recur.

**Status: FT-init checkpoint built (`logs/rsl_rl/plen_student_ft/00_init/model_0.pt`, critic
warm-started from teacher `model_8400`, actor from `model_1799`, std reset to 0.2), GPU-smoke
verified, blocked ONLY on user sign-off for the real 1024-env/1500-iter run.** Exact launch command
+ gates: `HANDOFF.md` §"#1 NEXT ACTION".
