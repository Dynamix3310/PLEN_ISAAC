# Session handoff — read this first

Written so a fresh Claude Code session can pick up **Phase 6 (teacher training)** exactly where this
one left off. For deep history: `PLAN.md` (11-phase roadmap), `NOTES_INSTALL.md` (timestamped install
+ debugging log, incl. the completed native-Linux migration), `GUI_GUIDE.md` (Isaac Sim GUI steps).
The auto-memory index at `.../memory/MEMORY.md` (`native-linux-isaac-env`, `phase-status-plen`) has
the same state in condensed form.

> The old WSL2→native-Linux migration handoff that used to live here is **done** — that content moved
> to `NOTES_INSTALL.md` → "Native Linux migration (2026-07-10)". We are now fully on native Ubuntu
> 26.04 with **GPU PhysX working** (`--device cuda`), 4096 humanoid envs fitting in ~5.8 GB of the
> 8 GB RTX 4060 Laptop.

---

## TL;DR — where we are

Training a 0.36 kg gear-driven PLEN2 humanoid (12-DOF legs, 6 held arms, 3 IMUs) to **balance, then
walk**, via privileged Teacher-Student RL (Katayama et al. 2504.00614). We are in **Phase 6, stage 1
= "just learn to balance."** Two full teacher runs have NOT yet produced balance; this session found
and fixed the real root cause (broken mass model) and is now iterating on the reward/curriculum.

**Validation-2 (300 iters) FINISHED and also plateaued** — episode_length 24→~50 (flat, noisy),
same as validation-1. The alive reward + hip-yaw penalty + DR scale-down did not crack balance.
**Leading next hypothesis (strong): exploration is too violent** — see the decision tree.

## Environment activation (ALWAYS run this first)

```bash
source ~/miniforge3/etc/profile.d/conda.sh && conda activate env_isaaclab
export TMPDIR=~/pip_tmp OMNI_KIT_ACCEPT_EULA=Y LD_LIBRARY_PATH=~/isaac_compat_libs:$LD_LIBRARY_PATH
cd /home/dynamix/ws/PLEN_ISAAC
```
- `TMPDIR=~/pip_tmp` is mandatory — `/tmp` is a small tmpfs with a quota that breaks Isaac (EDQUOT).
- `~/isaac_compat_libs` on `LD_LIBRARY_PATH` supplies old-ABI libs (libxml2.so.2, libicuuc.so.75,
  libGLU.so.1) that Ubuntu 26.04 renamed.
- The USD (`source/PLEN_ISSAC/usd/`) is gitignored but **already regenerated and present** on this
  machine. Only re-run `scripts/tools/convert_urdf.py` if you change the URDF geometry/mass. (We
  changed only a URDF *comment* this session — no re-conversion needed.)
- NVIDIA driver must stay on **580** (production). Driver 595 beta breaks the RTX renderer.

## What this session did (all committed; user pushes manually — do NOT push)

Commits, newest first (branch `master`):
- `18729d9` **Stage-1 reward/DR fixes** (see below)
- `34b1a29` Spawn height 0.20→0.16 (feet start on ground); restored `entropy_coef=0.005`
- `d406b5e` **Mass-model fix** — the big one
- `2cffb16` (prior session) native-Linux migration + Phase 6 config

### The root cause we found
Run-1 (1500 iters) failed because the **URDF→USD converter injected a phantom 1 kg** into the
massless `base_footprint` (2/3 of the robot, at torso height), plus several leg links were 40 g
placeholders → a top-heavy **1.5 kg** robot the 0.18 Nm MG90S servos could never balance. Fixed with
real CAD masses → **0.36 kg total**. The earlier "over-exploration" theory (someone had zeroed
`entropy_coef` and RND weight) was a **red herring** — reverted.

### KEY STRUCTURAL FACT (don't forget this)
The leg has **NO roll / frontal-plane joints** — only pitch `(0,1,0)` and yaw `(0,0,1)` axes. So the
robot is **passively unstable in EVERY pose** (a crouch probe showed all bent-knee poses topple
*faster* than the zero pose), and lateral balance has no ankle/hip-roll authority. **Do not chase a
"statically stable" default pose — it doesn't exist.** Balance must be learned actively. Keep the
zero pose (user visually confirmed it; it's the most passively stable).

### Validation-1 (300 iters, corrected mass) — still failed
Survival only 0.29→0.45 s; policy **freezes**. GUI inspection by the user showed: freezes (no
positive reason to stay up), **splays hip-yaw to ±90°** (degenerate "widen base" exploit), buckles at
straight knees, falls backward.

### Stage-1 fixes in `18729d9` (this is what validation-2 tests)
- **Dense alive reward `rew_alive=5.0`** (+5/s while upright) — the ONLY positive per-step signal, so
  staying up is an active objective instead of merely avoiding the −200 fall cliff. Kills the freeze.
- **Hip-yaw penalty `rew_hip_yaw=-2.0`** (`sum(hip_yaw²)`) — kills the ±90° splay.
- **DR scaled down** for the light robot: `add_base_mass` 0.2→**0.05** kg (was +55% of total mass on
  the torso!), push force 0.3→**0.15** N, torque 0.01→**0.005**.
- Kept: zero pose, `entropy_coef=0.005`, **RND weight=0.0** (off for stage 1).
- (also fixed an illegal `--` inside a URDF XML comment.)
Code: new terms computed in `plen_issac_env.py` `_get_rewards()`; hip-yaw joint indices resolved in
`__init__` as `self._hip_yaw_local`; weights + DR in `plen_issac_env_cfg.py`. Verified by a 5-iter
smoke test (logs `Episode_Reward/alive` + `hip_yaw`, no errors).

## Check the running job (do this FIRST in the new session)

```bash
pgrep -af "train.py --task PLEN"          # still running?
LOG=~/isaac_logs/train_validation300_v2.log
grep -i "Training time" "$LOG"            # present => finished
# trajectory:
paste <(grep -oE "iteration [0-9]+" "$LOG" | awk '{print $2}') \
      <(grep "Mean episode length:" "$LOG" | awk '{print $NF}') \
      <(grep "Mean reward:" "$LOG" | awk '{print $NF}') | awk 'NR%20==0'
```
- Run dir / checkpoints: `logs/rsl_rl/plen_teacher/2026-07-10_22-50-23/` (`model_*.pt`).
- TensorBoard is running at **http://127.0.0.1:6006/** (`--logdir logs/rsl_rl/plen_teacher`, host
  127.0.0.1 only). Restart with the same flags if the machine rebooted.
- **Success criterion:** `Mean episode length` climbs into the **hundreds** (max is 2000 steps = 20 s
  @ 100 Hz). Validation-2 ended ~50, **flat** → FAILED (same as validation-1).

## Decision tree for the NEXT step (needs user sign-off before any >~15-min GPU run)

**Both 300-iter validations plateaued at ~50 steps (~0.5 s).** The decisive clue: the trained policy
(~0.5 s) survives **no longer than the no-policy passive `stand_check` (0.65–0.88 s)** — it does no
better than doing nothing, so exploration itself is likely destabilizing.

1. **TOP LEVER — shrink the exploration (do this next).** `_target_joint_pos = action_scale(0.5) *
   action + default` with `init_noise_std=1.0` ⇒ every 100 Hz step randomly offsets all 12 leg
   joints by ~**±0.5 rad (±28°)** — violent for a robot that can barely passively stand ~0.8 s. The
   policy never experiences a "hold still and survive" trajectory to learn from. Try
   **`action_scale` 0.5→~0.15** (`plen_issac_env_cfg.py`) and/or **`init_noise_std` 1.0→~0.5**
   (`agents/rsl_rl_ppo_cfg.py`) so exploration is gentle around the standing pose, then re-validate
   300 iters. Watch whether episode_length now clearly beats passive (>100–200).
2. **Second lever — soften the −200 termination cliff** (`rew_termination`, NOT dt-scaled): it
   dominates the value landscape; the dense alive/upright shaping can't steer against a −200 spike.
   Try dt-scaling it down (e.g. −20…−50). Also the `lin_vel_tracking = exp(-1000·err²)` term has
   ~zero gradient (commands are tiny ±0.05 m/s, so the task ≈ stand-still) — loosen the coefficient.
3. **If balance IS learned (episode_length into the hundreds):** move to **stage 2** — reintroduce
   RND (`rnd_cfg.weight`→~2.0, ideally decayed), **ramp DR back up** toward paper values (undo the
   stage-1 scale-downs), maybe lower `rew_alive`, widen the velocity commands, launch the full
   **1500-iter** run (re-confirm with user since the config changed).
4. Always let the user watch a checkpoint in the GUI before big decisions (`play.py`, below).

## Useful commands

```bash
# Watch a trained policy in the Isaac Sim GUI (run in the DESKTOP session, not a bg job):
python scripts/rsl_rl/play.py --task PLEN-Flat-Direct-v0 --device cuda --num_envs 16
# (auto-loads the latest logs/rsl_rl/plen_teacher/ checkpoint)

# Train (headless):
python scripts/rsl_rl/train.py --task PLEN-Flat-Direct-v0 --headless --device cuda \
    --num_envs 4096 --max_iterations 300 --seed 0

# No-policy standing check + per-body mass report (headless, no DR):
python scripts/tools/stand_check.py --headless --device cuda --seconds 4
# (drop --headless to watch it in the GUI)

# TensorBoard:
tensorboard --logdir logs/rsl_rl/plen_teacher --port 6006 --host 127.0.0.1
```
Throwaway diagnostics live in `~/isaac_logs/` and `$CLAUDE_JOB_DIR/tmp/crouch_probe.py`.
Long runs: launch with `nohup ... &` + `disown` (chained `while`-wait wrappers proved unreliable as
bg jobs — launch training directly and poll `~/isaac_logs/*.log`).

## Task / file map

- Gym task id: **`PLEN-Flat-Direct-v0`** (registered in `.../tasks/direct/plen_issac/__init__.py`).
- Env: `source/PLEN_ISSAC/PLEN_ISSAC/tasks/direct/plen_issac/plen_issac_env.py`
- Env cfg (reward weights, DR, command ranges): `.../plen_issac_env_cfg.py`
- Robot cfg (spawn pose, actuators): `.../assets/plen.py`
- Teacher RL cfg (PPO+RND, entropy, hidden dims): `.../agents/rsl_rl_ppo_cfg.py`
- URDF (masses, joints): `source/PLEN_ISSAC/urdf/plen.urdf`

## Constraints / etiquette carried over
- **Commit but never push** — the user pushes manually ("I will push by myself. No need gh").
- **Get user sign-off before any GPU run expected to exceed ~15–20 min.**
- Deploy target is **Raspberry Pi 5** (paper says Pi 4B — treat as Pi 5). Phases 5b/10/11 block on
  physical hardware (assembled robot, IMUs, Pi 5).
