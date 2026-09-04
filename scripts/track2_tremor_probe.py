#!/usr/bin/env python3
"""What does the ROBOT'S REST TREMOR cost, and does the simulator have any of it?

WHY THIS EXISTS. The operator's standing complaint, repeatedly, is that the real robot shakes far
more than the simulation. On 2026-08-11 that was finally measured on both sides and the answer is
that they are right:

```
  rest tremor, per-joint standard deviation while holding a FIXED target
  simulation (track2_actuator_gate)   0.00000 - 0.00135 rad     <- essentially none
  robot, P6, 2026-07-29               0.0049  - 0.0066  rad     <- and P6 calls this the pot floor
  robot, 2026-08-11                   0.0166  - 0.0466  rad     <- 3-7x its own earlier reading
```

`bench_sysid.REST_BAND_RAD` (0.0066) is already a gate criterion, but a ONE-SIDED one: it fails a
sim that buzzes MORE than the robot. A sim with no tremor at all passes it trivially, and that is
exactly the state the simulator is in. So "the sim is missing the tremor" is established. What is
NOT established, and what this script measures, is whether that matters.

  group 0   clean                                          <- THE CONTROL
  group 1   sigma = 0.0066 rad   P6, the documented real floor
  group 2   sigma = 0.0300 rad   the middle of what the robot actually did on 2026-08-11

The tremor is injected on the ACTION, i.e. it perturbs the joint TARGET and the servo model then has
to chase it -- a hunting servo, which is what the real thing is doing. Injecting it into the
observation instead would only test half the effect: the real joint physically moves. Legs only;
the arms are a static trim on this policy and are locked at deployment anyway.

Three groups run SIMULTANEOUSLY inside one Isaac app on the same policy and the same physics, with
survival binned by dv, because the groups do not receive identical pushes.

Nothing here touches the env, so no checkpoint and no other probe changes meaning.

Usage:

  python -u scripts/track2_tremor_probe.py --headless --num_envs 384 --steps 3000 \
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
parser.add_argument("--num_envs", type=int, default=384, help="split three ways; keep it a multiple of 3")
parser.add_argument("--steps", type=int, default=3000)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--sigma_lo", type=float, default=0.0066, help="rad, P6's measured rest band")
parser.add_argument("--sigma_hi", type=float, default=0.0300, help="rad, the 2026-08-11 robot")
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
from PLEN_ISSAC.tasks.direct.plen_track2.plen_track2_env_cfg import LEG_JOINT_NAMES  # noqa: E402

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
        print(f"[TREMOR] no such checkpoint: {ckpt}")
        return 1

    _mod, _cls = gym.spec(args_cli.task).kwargs["env_cfg_entry_point"].split(":")
    cfg = getattr(importlib.import_module(_mod), _cls)()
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
    names = ["clean (control)", f"sigma {args_cli.sigma_lo:.4f}", f"sigma {args_cli.sigma_hi:.4f}"]
    n_leg = len(LEG_JOINT_NAMES)
    # target = default + action_scale * action, so a target jitter of sigma rad needs an action
    # jitter of sigma / action_scale. Legs only.
    s_leg = float(cfg.action_scale)
    sig = torch.zeros(3, device=dev)
    sig[1] = args_cli.sigma_lo / s_leg
    sig[2] = args_cli.sigma_hi / s_leg
    per_env_sigma = sig[grp].unsqueeze(1)

    print(f"[TREMOR] checkpoint {ckpt.name} (iteration {it}), push pinned at {scale:.4f}")
    print(f"[TREMOR] {N} envs, {int((grp == 0).sum())} per group; action_scale {s_leg}")
    print(f"[TREMOR] target jitter sigma: 0 / {args_cli.sigma_lo:.4f} / {args_cli.sigma_hi:.4f} rad "
          f"on the {n_leg} leg joints")
    print(f"[TREMOR] reference: sim gate measures 0.00000-0.00135, robot P6 0.0049-0.0066, "
          f"robot 2026-08-11 0.0166-0.0466")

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
            a = policy(obs)
            noise = torch.randn(N, n_leg, device=dev) * per_env_sigma
            a[:, :n_leg] = a[:, :n_leg] + noise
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
    print(f"\n[TREMOR] {len(recs)} closed push events ({per[0]}/{per[1]}/{per[2]} per group), "
          f"{n_timeout} discarded to episode timeout, {int(ev_on.sum())} still open")

    b = args_cli.bin
    bins = sorted({round(round(r[1] / b) * b, 3) for r in recs})
    print(f"\n{'dv':>6s} | " + " | ".join(f"{x:>19s}" for x in names))
    print(f"{'':>6s} | " + " | ".join(f"{'surv%':>8s} {'n':>10s}" for _ in names))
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
    base = 100 * sum(1 for r in ok if r[2]) / max(1, len(ok))
    for g in (1, 2):
        sel = [r for r in recs if r[0] == g]
        v = 100 * sum(1 for r in sel if r[2]) / max(1, len(sel))
        print(f"[TREMOR] {names[g]:22s} {v:5.1f} % against the control's {base:5.1f} %  ({v - base:+.1f} points)")

    wrapped.close()
    return 0


if __name__ == "__main__":
    code = main()
    simulation_app.close()
    raise SystemExit(code)
