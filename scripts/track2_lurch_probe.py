#!/usr/bin/env python3
"""Does the SERVO LURCH measured on 2026-08-12 explain a robot that cannot stand?

WHY THIS EXISTS. On 2026-08-12 the cause of the real robot's shaking was settled: tapping the
servo's internal potentiometer wiper and scanning it through the multiplexer/ADC disturbs the
servo's own feedback node, and the servo responds by slamming at full speed. Measured, hung, with a
CONSTANT command and no controller running:

```
  |gyro| > 0.5 rad/s        4.4 - 6.0 % of samples (one servo, ovs=1 settle=120)
  peak foot gyro            up to 8.3 rad/s, above the bench loaded speed of 6.56
  burst duration            24 - 34 ms median  (~3 control steps at 100 Hz)
  event rate                3 - 6 per second
  servos OFF                0 of 18387 samples -- the floor
  only tapped servos        arms and both hip yaws (no tap) do not do it at all
```

The fix is hardware (a unity-gain buffer per channel). Before buying it, this script answers the
question that decides whether it is worth buying: **is this disturbance, on its own, enough to stop
the champion standing?** If the policy survives it in simulation, the lurch is not the whole story
and soldering will not fix the robot.

MODEL. A lurch is NOT the Gaussian rest tremor that `track2_tremor_probe.py` injects -- that one
perturbs the target by a few milliradians and asks the servo to hunt. This one reproduces what was
measured: a joint, at random, is driven at FULL SLEW in a random direction for a few control steps,
then released. Amplitude is therefore `slew * duration` ~ 0.2 rad = 11 deg, two orders of magnitude
above the tremor. Injected on the ACTION so the joint physically moves and the servo model has to
recover, which is what the real thing does. Legs only; the arms are locked at deployment.

GROUPS run simultaneously in one Isaac app on the same policy and the same physics, survival binned
by dv because the groups do not receive identical pushes. Group 0 is the clean control -- without it
this measures nothing, which is the mistake this project has already made once.

Nothing here touches the env, so no checkpoint and no other probe changes meaning.

Usage:

  python -u scripts/track2_lurch_probe.py --headless --num_envs 4000 --steps 3000 \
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
parser.add_argument("--num_envs", type=int, default=4000, help="split five ways; keep it a multiple of 5")
parser.add_argument("--steps", type=int, default=3000)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--rates", type=str, default="0,1,2,4,8",
                    help="lurch events per second PER LEG JOINT, one per group. 4 = measured 2026-08-12")
parser.add_argument("--slew", type=float, default=6.56, help="rad/s, bench_sysid loaded speed")
parser.add_argument("--dur_ms", type=float, default=30.0, help="ms, measured burst median 24-34")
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
        print(f"[LURCH] no such checkpoint: {ckpt}")
        return 1

    rates = [float(x) for x in args_cli.rates.split(",")]
    G = len(rates)
    if rates[0] != 0.0:
        print("[LURCH] group 0 must be the clean control (rate 0). Refusing to run without it.")
        return 1

    _mod, _cls = gym.spec(args_cli.task).kwargs["env_cfg_entry_point"].split(":")
    cfg = getattr(importlib.import_module(_mod), _cls)()
    scale, it = trained_ceiling(ckpt, cfg)
    n = args_cli.num_envs - (args_cli.num_envs % G)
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
    grp = torch.arange(N, device=dev) % G
    n_leg = len(LEG_JOINT_NAMES)
    s_leg = float(cfg.action_scale)
    dt = float(cfg.sim.dt) * int(cfg.decimation)

    dur = max(1, int(round(args_cli.dur_ms * 1e-3 / dt)))
    step_rad = args_cli.slew * dt                    # how far one control step of full slew moves it
    amp_rad = step_rad * dur
    # p = probability a given leg joint STARTS a lurch on a given control step
    p_env = torch.tensor([r * dt for r in rates], device=dev)[grp].unsqueeze(1)

    names = ["clean (control)"] + [f"{r:g}/s per joint" for r in rates[1:]]
    print(f"[LURCH] checkpoint {ckpt.name} (iteration {it}), push pinned at {scale:.4f}")
    print(f"[LURCH] {N} envs, {N // G} per group; action_scale {s_leg}, control dt {dt * 1e3:.1f} ms")
    print(f"[LURCH] lurch = {args_cli.slew} rad/s for {dur} steps ({dur * dt * 1e3:.0f} ms) "
          f"= {amp_rad:.3f} rad ({amp_rad * 57.3:.1f} deg) peak excursion, random sign, per leg joint")
    print(f"[LURCH] rates per group: {rates}   (4/s = measured on the robot 2026-08-12)")

    W = int(cfg.push_recovery_window_steps)
    left = torch.zeros(N, n_leg, dtype=torch.long, device=dev)   # steps remaining in a lurch
    sign = torch.zeros(N, n_leg, device=dev)
    off = torch.zeros(N, n_leg, device=dev)                      # current target offset, rad

    ev_on = torch.zeros(N, dtype=torch.bool, device=dev)
    ev_t = torch.zeros(N, dtype=torch.long, device=dev)
    ev_dv = torch.zeros(N, device=dev)
    recs = []
    n_timeout = 0
    n_lurch = torch.zeros(G, device=dev)

    def close(mask, survived: bool):
        for i in mask.nonzero(as_tuple=False).flatten().tolist():
            recs.append((int(grp[i]), float(ev_dv[i]), survived))

    obs = wrapped.get_observations()
    with torch.inference_mode():
        for _ in range(args_cli.steps):
            a = policy(obs)

            idle = left == 0
            fire = idle & (torch.rand(N, n_leg, device=dev) < p_env)
            if fire.any():
                left = torch.where(fire, torch.full_like(left, dur), left)
                sign = torch.where(fire, torch.sign(torch.rand(N, n_leg, device=dev) - 0.5), sign)
                for g in range(G):
                    n_lurch[g] += float(fire[grp == g].sum())
            active = left > 0
            # ramp while active; snap back to the policy's target the moment it ends, which is what
            # a servo that has stopped fighting its own feedback does.
            off = torch.where(active, off + sign * step_rad, torch.zeros_like(off))
            off = off.clamp(-amp_rad, amp_rad)
            left = torch.where(active, left - 1, left)

            a[:, :n_leg] = a[:, :n_leg] + off / s_leg
            obs, _, dones, _ = wrapped.step(a)
            dones = dones.to(dev).bool().flatten()
            term = e.reset_terminated.to(dev).bool().flatten()
            tout = dones & ~term

            if dones.any():                    # a reset clears the lurch state for that env
                left[dones] = 0
                off[dones] = 0.0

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

    per = [sum(1 for r in recs if r[0] == g) for g in range(G)]
    print(f"\n[LURCH] {len(recs)} closed push events ({'/'.join(str(x) for x in per)} per group), "
          f"{n_timeout} discarded to episode timeout, {int(ev_on.sum())} still open")
    secs = args_cli.steps * dt
    print("[LURCH] lurches actually fired per group (per joint per second, check against --rates):")
    for g in range(G):
        print(f"          group {g}: {n_lurch[g] / max(1, (grp == g).sum()) / n_leg / secs:6.2f}/s")

    b = args_cli.bin
    bins = sorted({round(round(r[1] / b) * b, 3) for r in recs})
    print(f"\n{'dv':>6s} | " + " | ".join(f"{x:>19s}" for x in names))
    print(f"{'':>6s} | " + " | ".join(f"{'surv%':>8s} {'n':>10s}" for _ in names))
    print("-" * 7 + "+" + "+".join(["-" * 21] * G))
    for x in bins:
        row = f"{x:6.2f} |"
        for g in range(G):
            sel = [r for r in recs if r[0] == g and abs(round(r[1] / b) * b - x) < 1e-6]
            row += f" {100 * sum(1 for r in sel if r[2]) / max(1, len(sel)):8.1f} {len(sel):10d} |" if sel \
                else f" {'--':>8s} {0:10d} |"
        print(row)
    print("-" * 7 + "+" + "+".join(["-" * 21] * G))
    row = f"{'ALL':>6s} |"
    for g in range(G):
        sel = [r for r in recs if r[0] == g]
        row += f" {100 * sum(1 for r in sel if r[2]) / max(1, len(sel)):8.1f} {len(sel):10d} |"
    print(row)
    return 0


if __name__ == "__main__":
    code = main()
    simulation_app.close()
    raise SystemExit(code)
