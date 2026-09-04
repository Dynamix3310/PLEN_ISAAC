#!/usr/bin/env python3
"""What does the ROBOT'S ACTUAL gear slop cost the champion? Measure it, do not assume it.

WHY THIS EXISTS. On 2026-08-11 the robot was swept at +-15 deg, 0.25 Hz, two joints at a time, with
every OTHER joint commanded to hold still. The joints commanded to zero moved anyway:

```
  r_shin_r_ankle 20.65 deg   l_ankle_l_foot 13.29   l_thigh_l_knee 12.80   r_thigh_r_knee 11.50
  r_ankle_r_foot 11.32       r_hip_r_thigh  10.52   l_shin_l_ankle 10.43   l_hip_l_thigh   8.04
```

against a bench `backlash_rad` of 0.033 rad = **1.9 deg**. The machine's joints wander 4-11x the
modelled slop when their neighbours move, and a standing controller's whole job is to hold a
posture. That is a candidate root cause for "cannot stand" that owes nothing to the observation
path, the latency or the reward set -- so it should be priced before anything is retrained.

  group 0   x1   the bench value, 0.033 rad          <- THE CONTROL
  group 1   x4   the low end of what was measured
  group 2   x8   the high end

Three groups run SIMULTANEOUSLY inside one Isaac app on the same policy and the same physics, with
survival binned by dv.

TWO HONEST LIMITS. The env re-draws `_deadband_rad` on every reset (`_bench_backlash * db_scale`),
so this probe overwrites it EVERY STEP -- which also means the per-env randomisation of the slop is
switched off and each group gets a deterministic multiple of the bench vector. And a bigger deadband
in `apply_backlash_play` is not the same physical thing as a joint being shoved by its neighbour's
inertia; it is the closest knob the model has, not a reproduction of the measurement.

Usage:

  python -u scripts/track2_backlash_probe.py --headless --num_envs 384 --steps 3000 \
      --task PLEN-Track2-Stand-RealLat-v0 \
      --checkpoint $PWD/logs/rsl_rl/plen_teacher/2026-08-10_01-40-18/model_3749.pt
"""

"""Launch Isaac Sim Simulator first."""

import argparse
import re
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--task", type=str, default="PLEN-Track2-Stand-RealLat-v0")
parser.add_argument("--num_envs", type=int, default=384)
parser.add_argument("--steps", type=int, default=3000)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--mid", type=float, default=4.0, help="group 1 multiple of the bench backlash")
parser.add_argument("--high", type=float, default=8.0, help="group 2 multiple")
parser.add_argument("--bin", type=float, default=0.07)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import importlib  # noqa: E402

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import PLEN_ISSAC.tasks  # noqa: F401,E402
from PLEN_ISSAC.tasks.direct.plen_track2.agents.rsl_rl_ppo_cfg import PPORunnerCfg  # noqa: E402

_PIN_ITERS = 1.0e12


def trained_ceiling(ckpt: Path, cfg) -> tuple[float, int | None]:
    m = re.search(r"model_(\d+)\.pt$", ckpt.name)
    if not m:
        return 1.0, None
    it = int(m.group(1))
    start = float(cfg.push_curriculum_start)
    frac = min(1.0, it / max(1.0, float(cfg.push_curriculum_iters)))
    return start + (1.0 - start) * frac, it


def main() -> int:
    ckpt = Path(args_cli.checkpoint).resolve()
    if not ckpt.is_file():
        print(f"[LASH] no such checkpoint: {ckpt}")
        return 1

    _mod, _cls = gym.spec(args_cli.task).kwargs["env_cfg_entry_point"].split(":")
    cfg = getattr(importlib.import_module(_mod), _cls)()
    if not cfg.mg90s_hifi:
        print("[LASH] this task does not run the hi-fi actuator, so there is no backlash to scale")
        return 2
    scale, it = trained_ceiling(ckpt, cfg)
    n = args_cli.num_envs - (args_cli.num_envs % 3)
    cfg.scene.num_envs = n
    cfg.sim.device = args_cli.device
    cfg.seed = args_cli.seed
    cfg.push_curriculum_start = scale
    cfg.push_curriculum_iters = _PIN_ITERS

    agent_cfg = PPORunnerCfg()
    env = gym.make(args_cli.task, cfg=cfg)
    wrapped = RslRlVecEnvWrapper(env, clip_actions=getattr(agent_cfg, "clip_actions", None))
    runner = OnPolicyRunner(wrapped, agent_cfg.to_dict(), log_dir=None, device=args_cli.device)
    runner.load(str(ckpt))
    policy = runner.get_inference_policy(device=wrapped.unwrapped.device)

    e = wrapped.unwrapped
    dev = e.device
    N = e.num_envs
    grp = torch.arange(N, device=dev) % 3
    mult = torch.tensor([1.0, args_cli.mid, args_cli.high], device=dev)[grp].unsqueeze(1)
    base = e._bench_backlash.clone()
    names = ["x1 bench (control)", f"x{args_cli.mid:g} of bench", f"x{args_cli.high:g} of bench"]
    print(f"[LASH] checkpoint {ckpt.name} (iteration {it}), push pinned at {scale:.4f}")
    print(f"[LASH] {N} envs, {int((grp == 0).sum())} per group")
    print(f"[LASH] bench backlash median {float(base.median()):.4f} rad = {float(base.median()) * 57.2958:.2f} deg;"
          f" groups get x1 / x{args_cli.mid:g} / x{args_cli.high:g}")
    print(f"[LASH] the robot wandered 8.0-20.7 deg with a zero command, i.e. 4-11x the bench value")

    W = int(cfg.push_recovery_window_steps)
    ev_on = torch.zeros(N, dtype=torch.bool, device=dev)
    ev_t = torch.zeros(N, dtype=torch.long, device=dev)
    ev_dv = torch.zeros(N, device=dev)
    recs = []
    n_timeout = 0

    def close(mask, survived: bool):
        for i in mask.nonzero(as_tuple=False).flatten().tolist():
            recs.append((int(grp[i]), float(ev_dv[i]), survived))

    obs = wrapped.get_observations()
    with torch.inference_mode():
        for _ in range(args_cli.steps):
            # every step, because the env re-draws it on every reset
            e._deadband_rad[:] = base * mult
            a = policy(obs)
            obs, _, dones, _ = wrapped.step(a)
            dones = dones.to(dev).bool().flatten()
            term = e.reset_terminated.to(dev).bool().flatten()
            tout = dones & ~term

            died = ev_on & term
            if died.any():
                close(died, False)
                ev_on = ev_on & ~died
            cut = ev_on & tout
            if cut.any():
                n_timeout += int(cut.sum())
                ev_on = ev_on & ~cut
            ev_t = torch.where(ev_on, ev_t + 1, ev_t)
            fin = ev_on & (ev_t >= W)
            if fin.any():
                close(fin, True)
                ev_on = ev_on & ~fin

            fresh = (e._push_window_left >= cfg.push_recovery_window_steps) & ~dones
            if fresh.any():
                mag = e._push_force_b[:, :2].norm(dim=1)
                ok = fresh & (mag > 1e-6)
                ev_on = ev_on & ~(ok & ev_on)
                ev_on = ev_on | ok
                ev_t = torch.where(ok, torch.zeros_like(ev_t), ev_t)
                ev_dv = torch.where(ok, mag, ev_dv)

    per = [sum(1 for r in recs if r[0] == g) for g in range(3)]
    print(f"\n[LASH] {len(recs)} closed push events ({per[0]}/{per[1]}/{per[2]} per group), "
          f"{n_timeout} discarded to episode timeout, {int(ev_on.sum())} still open")

    b = args_cli.bin
    bins = sorted({round(round(r[1] / b) * b, 3) for r in recs})
    print(f"\n{'dv':>6s} | " + " | ".join(f"{x:>19s}" for x in names))
    print("-" * 7 + "+" + "+".join(["-" * 21] * 3))
    for x in bins:
        row = f"{x:6.2f} |"
        for g in range(3):
            sel = [r for r in recs if r[0] == g and abs(round(r[1] / b) * b - x) < 1e-6]
            row += f" {100 * sum(1 for r in sel if r[2]) / max(1, len(sel)):8.1f} {len(sel):10d} |" if sel \
                else f" {'--':>8s} {0:10d} |"
        print(row)
    print("-" * 7 + "+" + "+".join(["-" * 21] * 3))
    row = f"{'ALL':>6s} |"
    for g in range(3):
        sel = [r for r in recs if r[0] == g]
        row += f" {100 * sum(1 for r in sel if r[2]) / max(1, len(sel)):8.1f} {len(sel):10d} |"
    print(row)

    ok = [r for r in recs if r[0] == 0]
    base_pc = 100 * sum(1 for r in ok if r[2]) / max(1, len(ok))
    for g in (1, 2):
        sel = [r for r in recs if r[0] == g]
        v = 100 * sum(1 for r in sel if r[2]) / max(1, len(sel))
        print(f"[LASH] {names[g]:22s} {v:5.1f} % against the control's {base_pc:5.1f} %  ({v - base_pc:+.1f} points)")

    wrapped.close()
    return 0


if __name__ == "__main__":
    code = main()
    simulation_app.close()
    raise SystemExit(code)
