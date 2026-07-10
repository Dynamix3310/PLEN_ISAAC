# Session handoff — read this first

Written to let a fresh Claude Code session (e.g. after switching this machine to native Linux, or
just resuming later) pick up exactly where this one left off, without re-deriving context from
scratch. See `PLAN.md` for the full phase-by-phase plan and `NOTES_INSTALL.md` for the detailed,
timestamped technical debugging log (every bug hit and how it was fixed, with reasoning).

## UPDATE 2026-07-10 — native-Linux migration DONE, GPU PhysX works

The dual-boot happened. Now on **native Ubuntu 26.04** (user `dynamix`, repo at
`/home/dynamix/ws/PLEN_ISAAC`). The whole Isaac Sim 5.1 / Isaac Lab 2.3.2 stack was reinstalled from
scratch (via **miniforge/conda**, not deadsnakes — 26.04 ships Python 3.14), the USD was regenerated,
and **all of Phases 0-5a were re-verified on GPU PhysX**. The two headline WSL2 blockers below (GPU
PhysX hang, broken renderer path) are **gone** — `--device cuda` works and the 4096-env humanoid run
fits in ~5GB of the 8GB GPU. See `NOTES_INSTALL.md` → "Native Linux migration (2026-07-10)" for the
exact install steps, the four 26.04-specific gotchas (tmpfs `/tmp` quota, setuptools/flatdict, cmake
sudo-skip, `~/isaac_compat_libs` old-ABI libs), the num_envs sweep table, and the working run recipe.
**Everything below this box is WSL-era context — read it for the design history, but the migration
questions it poses are already answered.** Next real work: Phase 6 (see bottom).

## Status at a glance

**Done and verified (Phases 0-5a):** WSL2 Ubuntu 24.04 + Isaac Sim 5.1 + Isaac Lab 2.3.2 install,
URDF→USD conversion, full humanoid `DirectRLEnv` (obs/action space, 3 IMUs matching the Katayama
paper's foot-mounted-IMU config, contact sensors), the complete 20-term paper reward function,
full domain randomization (Table IV) + observation noise (Table II), and a synthetic MG90S
actuator proxy (backlash + slew limit). Every phase was smoke-tested clean (no NaN, no crashes) on
this machine using `--device cpu` (see "The one big WSL2-specific decision" below).

**Not started:** Phase 6 (RND + PPO teacher training) onward. This is genuinely the next step.

**Paused mid-decision:** the user was weighing whether to dual-boot this laptop to native Linux,
specifically because Isaac Sim's GUI renderer is completely broken under WSL2 (see below) — a
`git push` was requested to preserve everything before making that call. **If you're reading this
from a fresh native-Linux install, that decision has presumably already been made** — go re-read
the "What changes on native Linux" section below and act on it before resuming Phase 6.

## The one big WSL2-specific decision that may no longer apply

**GPU PhysX hangs indefinitely under this machine's WSL2 setup** (confirmed via `py-spy`: stuck in
`initialize_physics`/`_warm_start`, a PhysX GPU warm-start call) — root cause never fully
identified, but web research strongly suggested a driver-version/PhysX-build compatibility gap
specific to WSL2's GPU virtualization layer, not a problem with the code or the physical GPU itself
(CUDA compute via `torch.cuda`/`nvidia-smi` works completely normally). Every phase in this repo
was therefore built and tested with `--device cpu` (CPU PhysX), which works fine and gave strong
throughput (50-63k steps/s at 4096 trivial cartpole envs) — but is a real ceiling on how big/fast
real humanoid training can go.

**If you're now on native Linux (no WSL2 layer), re-test GPU PhysX from scratch before assuming
you still need `--device cpu`:**

```bash
python scripts/rsl_rl/train.py --task Template-Plen-Issac-Direct-v0 --headless --num_envs 4 --max_iterations 5 --device cuda
```

If this completes in seconds (not hangs for 15+ minutes), the WSL2-specific bug is gone and you
should switch to GPU PhysX for everything from here on — it will very likely let you run
dramatically higher `num_envs` and train much faster, which matters a lot for Phase 6 onward. If it
still hangs, `--device cpu` remains the fallback exactly as before.

Separately: **the GUI/Vulkan renderer was also completely broken under WSL2** (missing Mesa "dzn"
D3D12-translation driver — a known, currently-unresolved upstream WSL2+Ubuntu-24.04+NVIDIA bug, not
something we misconfigured). This blocked any visual inspection (Isaac Sim GUI, `--video` capture)
the whole session; `scripts/tools/inspect_robot.py` (console-only joint-state verification) was
built as a workaround and is a permanent, still-useful tool regardless of renderer status. **On
native Linux this should likely just work** — worth testing `python scripts/tools/inspect_robot.py
--device cuda` (no `--headless`) early on to confirm you finally have a real GUI.

## Other things that are WSL2-specific and won't apply natively

- No more `wsl.exe -d Ubuntu -- bash -lc "..."` wrapping — just run commands directly.
- No more `/mnt/c/Users/...` path prefix — the repo will presumably live at a normal native path.
- The `--experience /path/to/isaaclab.python.headless.kit` flag was needed for one-off tool scripts
  (`convert_urdf.py`, `inspect_robot.py`, etc.) specifically to dodge the broken WSL2 GPU-foundation
  detection path (see `NOTES_INSTALL.md` Phase 1 findings, the `nvidia-smi` hardcoded-path issue).
  Try without it first on native Linux; only re-add if you hit the same "GPU Foundation: Failed to
  create any GPU devices" error.
- `.wslconfig` RAM tuning (bumped WSL2 from a default 7.6GB to 12GB) is irrelevant — native Linux
  sees full system RAM automatically.
- Python 3.11 via the deadsnakes PPA may or may not be needed depending on what the native distro
  ships by default — check `python3 --version` / `apt-cache policy python3.11` first.

## What does NOT change — carries over as-is

All the actual robotics/RL code: `plen_issac_env.py`, `plen_issac_env_cfg.py`, `assets/plen.py`,
`mdp/events.py`, `actuators/mg90s_proxy.py`, the converted USD generation process
(`scripts/tools/convert_urdf.py`), the reward function, domain randomization ranges, and every
design decision documented in `PLAN.md`/`NOTES_INSTALL.md`. None of that is WSL2-specific — it's
plain Isaac Lab Python code that should behave identically on any Linux running the same Isaac Sim
5.1 / Isaac Lab 2.3.2 versions. Re-run the Phase 0-5a smoke tests once on the new setup just to
confirm (should be fast since nothing about the code changed), then move straight to Phase 6.

**Note:** `source/PLEN_ISSAC/usd/` (the converted robot USD) is gitignored and does NOT come along
via `git clone` — regenerate it with `scripts/tools/convert_urdf.py` (see `NOTES_INSTALL.md`'s
"Verified working commands" section for the exact invocation) before running anything else.

## Immediate next step (Phase 6)

Per `PLAN.md`'s own discipline, before committing to a real teacher-training run:
1. Re-run the `num_envs` ceiling sweep for the *actual humanoid* env (not just cartpole — this env
   is much heavier per-env: 18-body articulation, 3 IMU sensors, contact sensor, domain
   randomization). If GPU PhysX now works (see above), this ceiling could be dramatically higher
   than the CPU-PhysX numbers found this session.
2. Run a short calibration pass (~100-200 iterations) to measure iterations/minute on whatever
   hardware you're now on, before agreeing on a real run length with the user.
3. Then implement the actual RND + PPO teacher config (`agents/rsl_rl_ppo_cfg.py` still has
   cartpole-placeholder hidden dims/iteration counts — real tuning is explicitly Phase 6's job, not
   done yet) and get user sign-off before any run expected to exceed ~15-20 minutes.
4. Also worth an early check: is `lin_vel_tracking` reward still pinned at 0 (see `PLAN.md` Phase
   3's open item)? If so and the robot is otherwise visibly standing/stepping, that's the signal to
   revisit the paper's `exp(-1000·error²)` coefficient.

## Also unresolved as of this handoff

- **Dual-boot decision itself**: discussed disk space (~110GB free on the main NVMe, sufficient),
  boot mode (UEFI, standard), and this specific laptop model (MSI Katana 15 B13VFK, i7-13620H +
  RTX 4060 Laptop) showed no known Linux compatibility dealbreakers in a web search — but the user
  had not yet committed to actually doing it when this was written. If you're reading this on a
  freshly-dual-booted native Linux system, that answers itself.
- **Visual inspection of the robot model**: the user was mid-way through trying NVIDIA Omniverse
  USD Composer as a **native Windows app** (not inside WSL) to sidestep the broken WSL2 renderer,
  specifically to open `source/PLEN_ISSAC/usd/plen/plen.usd` and visually confirm the geometry. If
  now on native Linux, this whole workaround is probably moot — just try Isaac Sim's own GUI
  directly first.
