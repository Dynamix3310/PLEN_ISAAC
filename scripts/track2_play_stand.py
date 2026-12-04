#!/usr/bin/env python3
"""Play a Stage D standing checkpoint IN THE GUI, with the push impulse pinned at a chosen scale.

WHY THIS EXISTS, and it is not a convenience. `scripts/rsl_rl/play.py` builds a fresh env, so
`common_step_counter` restarts at 0 and `_tick_push_windows` recomputes

    scale = push_curriculum_start + (1 - push_curriculum_start) * min(1, iters / push_curriculum_iters)

which lands back on `push_curriculum_start` = 0.3. **A GUI run through play.py therefore shoves the
robot at 30 % of the trained impulse and shows a robot that has nothing to recover from.** That is
exactly what happened on 2026-08-06: the operator reported "can't really tell whether it is being
pushed -- it just seems to hold position", and they were right, because dv peak was 0.09 m/s rather
than the 0.22 the checkpoint was trained to. Standing still under a shove that small is CORRECT
behaviour, so the run said nothing about catch-stepping either way.

**THE ACCEPTANCE dv MUST NEVER EXCEED THE MAXIMUM TRAINED dv.** That rule is in TRACK2_PLAN.md
because breaking it by accident (the A3 divisor bug) invalidated four D15 runs. A mid-training
checkpoint has a LOWER ceiling than the finished run: `model_1250.pt` out of a 2000-iteration
curriculum was only ever trained to scale 0.7375, i.e. dv 0.221, not 0.30. This script therefore
derives that ceiling from the checkpoint's own iteration number and REFUSES to exceed it, rather
than leaving it to whoever types the command. `--force` overrides, and says so loudly.

Usage:

  python -u scripts/track2_play_stand.py --checkpoint logs/.../model_1250.pt
  python -u scripts/track2_play_stand.py --checkpoint logs/.../model_1250.pt --push_scale 0.5
  python -u scripts/track2_play_stand.py --checkpoint logs/.../model_1250.pt --headless   # no window
"""

"""Launch Isaac Sim Simulator first."""

import argparse
import re
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--checkpoint", type=str, required=True, help="path to a model_*.pt")
parser.add_argument("--task", type=str, default="PLEN-Track2-Stand-v0")
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument(
    "--push_scale", type=float, default=-1.0,
    help="impulse curriculum scale to PIN. Default: the maximum this checkpoint was trained at.",
)
parser.add_argument(
    "--force", action="store_true", default=False,
    help="allow --push_scale above the checkpoint's trained ceiling. This is the D15 mistake; "
         "only use it to deliberately probe past the training distribution, and say so in the log.",
)
parser.add_argument("--real_time", action="store_true", default=True)
parser.add_argument(
    "--push_interval_s", type=float, nargs=2, default=None, metavar=("LO", "HI"),
    help="VIEWING AID ONLY: override the seconds between push impulses (the task trains at "
         "2.0-5.0). Shortening it makes the catch step easier to WATCH; it does not change the "
         "impulse itself, and it is not a training setting. Nothing measured may be quoted from a "
         "run with this set -- the policy has less time to settle between pushes than it was "
         "trained with, so survival is not comparable.",
)
parser.add_argument("--steps", type=int, default=0, help="0 = run until the window is closed.")
parser.add_argument("--seed", type=int, default=0)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import time  # noqa: E402

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import PLEN_ISSAC.tasks  # noqa: F401,E402
from PLEN_ISSAC.tasks.direct.plen_track2.agents.rsl_rl_ppo_cfg import PPORunnerCfg  # noqa: E402

# `push_curriculum_iters` is counted in PPO iterations, and one iteration is `num_steps_per_env`
# policy steps -- the A3 divisor. Pinning is done by making the ramp effectively infinite so that
# `frac` stays 0 and the scale sits exactly on `push_curriculum_start`.
_PIN_ITERS = 1.0e12


def trained_ceiling(ckpt: Path, cfg) -> tuple[float, int | None]:
    """The largest curriculum scale this checkpoint ever saw, from its own iteration number."""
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
        print(f"[PLAY] no such checkpoint: {ckpt}")
        return 1

    # Build the cfg the TASK registers. Hardcoding `PlenTrack2StandEnvCfg` here would show the
    # NoLat / HalfLat ablations at the FULL 26-42 ms transport delay -- a policy trained without
    # latency, played back with it, and no message saying so. 2026-08-07.
    import importlib
    _mod, _cls = gym.spec(args_cli.task).kwargs["env_cfg_entry_point"].split(":")
    cfg = getattr(importlib.import_module(_mod), _cls)()
    _td = tuple(cfg.hifi.transport_delay_range_ms)
    print(f"[PLAY] cfg {type(cfg).__name__}   transport_delay_range_ms "
          f"{_td[0]:.1f}-{_td[1]:.1f} ms")
    ceiling, it = trained_ceiling(ckpt, cfg)
    peak_dv = float(cfg.events.push_robot.params["velocity_range"][1])

    scale = args_cli.push_scale if args_cli.push_scale >= 0.0 else ceiling
    if scale > ceiling + 1e-9 and not args_cli.force:
        print(f"[PLAY] REFUSED: --push_scale {scale:.4f} is above this checkpoint's trained ceiling "
              f"{ceiling:.4f} (iteration {it} of a {cfg.push_curriculum_iters}-iteration curriculum).")
        print("[PLAY] Evaluating above the maximum TRAINED dv is the D15 mistake that invalidated "
              "four runs. Re-run with --force only if you mean to probe outside the training "
              "distribution, and record that you did.")
        return 2
    if scale > ceiling + 1e-9:
        print(f"[PLAY] *** --force: pushing at scale {scale:.4f} ABOVE the trained ceiling "
              f"{ceiling:.4f}. This is OUTSIDE the training distribution. ***")

    print(f"[PLAY] checkpoint      {ckpt.name}" + (f"  (iteration {it})" if it is not None else ""))
    print(f"[PLAY] trained ceiling scale {ceiling:.4f}  ->  dv peak {ceiling * peak_dv:.4f} m/s")
    print(f"[PLAY] PINNED AT      scale {scale:.4f}  ->  dv peak {scale * peak_dv:.4f} m/s")
    print(f"[PLAY] (play.py would have used {cfg.push_curriculum_start:.2f} -> "
          f"dv {cfg.push_curriculum_start * peak_dv:.4f} m/s, which is why this script exists)")

    if args_cli.push_interval_s is not None:
        lo, hi = float(args_cli.push_interval_s[0]), float(args_cli.push_interval_s[1])
        was = tuple(cfg.events.push_robot.interval_range_s)
        cfg.events.push_robot.interval_range_s = (lo, hi)
        print(f"[PLAY] *** push interval {was[0]:.1f}-{was[1]:.1f} s -> {lo:.1f}-{hi:.1f} s. "
              f"VIEWING AID: the robot gets less time to settle than it was trained with, so "
              f"survival seen here is NOT comparable to any measured number. ***")

    cfg.scene.num_envs = args_cli.num_envs
    cfg.sim.device = args_cli.device
    cfg.seed = args_cli.seed
    cfg.push_curriculum_start = scale
    cfg.push_curriculum_iters = _PIN_ITERS  # ramp never advances -> scale stays put

    agent_cfg = PPORunnerCfg()
    env = gym.make(args_cli.task, cfg=cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=getattr(agent_cfg, "clip_actions", None))

    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=args_cli.device)
    runner.load(str(ckpt))
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    # RslRlVecEnvWrapper.get_observations() returns the obs alone in this version -- do NOT unpack
    # it as a (obs, extras) pair. `scripts/rsl_rl/play.py:302` is the reference for the shape.
    obs = env.get_observations()
    dt = env.unwrapped.step_dt
    n = 0
    while simulation_app.is_running():
        t0 = time.time()
        with torch.inference_mode():
            obs, _, _, _ = env.step(policy(obs))
        n += 1
        if args_cli.steps and n >= args_cli.steps:
            break
        if args_cli.real_time:
            slack = dt - (time.time() - t0)
            if slack > 0:
                time.sleep(slack)

    env.close()
    return 0


if __name__ == "__main__":
    code = main()
    simulation_app.close()
    raise SystemExit(code)
