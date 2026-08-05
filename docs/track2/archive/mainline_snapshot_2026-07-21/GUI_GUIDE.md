# Isaac Sim GUI & useful commands — quick guide (native-Linux setup)

Everything here assumes the native-Linux machine described in `NOTES_INSTALL.md`
(Ubuntu 26.04, conda env `env_isaaclab`, NVIDIA driver **580** — the GUI/renderer needs the 580
production driver; it crashes on the 595 beta, see NOTES).

## 0. One-time-per-terminal setup

Every Isaac command needs the conda env + three env vars. Source the helper once:

```bash
cd /home/dynamix/ws/PLEN_ISAAC
source scripts/isaac_env.sh          # activates env_isaaclab + sets TMPDIR / EULA / compat libs
```

(If you ever regenerate the machine from scratch, the compat libs live in `~/isaac_compat_libs` and
the USD in `source/PLEN_ISSAC/usd/` — see NOTES_INSTALL.md to rebuild them.)

## 1. Open the Isaac Sim GUI (see the robot, orbit/zoom the camera)

The trick is simply **omitting `--headless`** — any of these opens a live GUI window:

```bash
# A) Inspect the robot model: loads PLEN on a ground plane and sweeps each leg joint.
python scripts/tools/inspect_robot.py --device cuda

# B) Watch a TRAINED policy run (auto-loads the latest teacher checkpoint):
python scripts/rsl_rl/play.py --task PLEN-Flat-Direct-v0 --num_envs 1 --device cuda

# C) Watch live TRAINING (robot learning in real time, slower than headless):
python scripts/rsl_rl/train.py --task PLEN-Flat-Direct-v0 --num_envs 1 --device cuda
```

**Camera controls in the viewport:** scroll = zoom · right-drag (or Alt+left-drag) = orbit ·
middle-drag = pan · select the robot in the tree then press **F** = frame/focus on it.

## 2. Useful scripts (what each does)

| Command (after `source scripts/isaac_env.sh`) | What it does |
|---|---|
| `python scripts/tools/inspect_robot.py --device cuda` | Load robot, sweep each leg joint; add `--headless` for console-only, `--joint <name>` for one joint |
| `python scripts/rsl_rl/play.py --task PLEN-Flat-Direct-v0 --num_envs 1 --device cuda` | Run the latest trained policy (GUI). Add `--video --video_length 400` to also record an mp4 |
| `python scripts/rsl_rl/train.py --task PLEN-Flat-Direct-v0 --headless --num_envs 4096 --max_iterations <N> --device cuda` | Headless teacher training (fast). Logs → `logs/rsl_rl/plen_teacher/<timestamp>/` |
| `python scripts/tools/convert_urdf.py source/PLEN_ISSAC/urdf/plen.urdf source/PLEN_ISSAC/usd/plen/plen.usd --joint-stiffness 2.0 --joint-damping 0.1 --joint-target-type position --headless --device cpu` | Regenerate the (gitignored) robot USD from the URDF |
| `python scripts/list_envs.py` | List registered tasks (`PLEN-Flat-Direct-v0`) |

## 3. Record a video without a GUI (offscreen render)

```bash
python scripts/rsl_rl/play.py --task PLEN-Flat-Direct-v0 --num_envs 1 --device cuda \
  --video --video_length 400
# -> logs/rsl_rl/plen_teacher/<timestamp>/videos/play/rl-video-step-0.mp4  (open with xdg-open)
```

## 4. Monitor training (TensorBoard)

```bash
tensorboard --logdir logs/rsl_rl/plen_teacher --port 6006 --host 127.0.0.1
# then open http://localhost:6006
```
Key scalars: `Train/mean_episode_length` (survival time, max 2000), `Train/mean_reward`,
`Episode_Reward/*` (the 20 reward terms), `Policy/mean_noise_std` (should shrink as it converges),
`Rnd/mean_intrinsic_reward`, `Perf/total_fps`.

## 5. Gotchas (native-Linux, this machine)

- **Use `--device cuda`** (GPU PhysX works here). 4096 envs fit in ~5.8 GB of the 8 GB GPU.
- GUI/`--video` need driver **580** (production). If rendering ever SIGSEGVs again, check
  `nvidia-smi` — a driver update back to a beta branch would break the RTX renderer (see NOTES).
- `/tmp` is a small RAM disk — `TMPDIR` must point at `~/pip_tmp` (the env helper does this).
