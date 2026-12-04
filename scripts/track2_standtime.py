#!/usr/bin/env python3
"""How long does the policy stand in simulation with NOBODY PUSHING IT?

WHY THIS EXISTS, and it is a correction
---------------------------------------
Every comparison made on 2026-09-04 leaned on "the sim survives 99 %" against "the robot falls in
about 3 seconds". **That comparison was invalid and the operator caught it by watching the GUI**,
which is exactly what the project rule says to trust over a scalar.

`track2_survival_probe.py` reports PUSH survival: for each push impulse, did the robot avoid
terminating within `push_recovery_window_steps` -- **25 steps, i.e. 0.25 seconds**. A robot that
takes a shove, holds for a quarter second and topples two seconds later scores that push as
SURVIVED. The 99 % is real, but it answers "does a push knock it straight over", not "does it
stand". `dv<=0.28 -> 100.0 %` is close to trivial under that definition: a small push does not
flatten anything inside 250 ms.

So the sim number that belongs next to the robot's hands-off seconds-to-fall has never been
measured. This measures it: no pushes at all, run until the torso tilts past `max_tilt_deg` (45
degrees) or touches something, and report the distribution of how long that took.

READ THE RESULT AGAINST THESE, NOT AGAINST 99 %
-----------------------------------------------
The robot's valid hands-off trials at ovs=0, no disturbance of any kind (2026-09-04):

    0.40  1.41  1.59  1.91  2.77  4.41  7.09  9.43  10.02      median 2.77 s

Two differences that both make the SIM look worse than a like-for-like number would, so a sim
result that still beats the robot is a real gap and not an artefact:

* the sim terminates at 45 degrees of tilt, the robot's timer at 55;
* the sim's episode is capped at `episode_length_s` (20 s), so anything still standing at the cap
  is right-censored -- reported separately as "still up", never averaged in as if it had fallen.

An episode that reaches the cap is NOT a fall and is counted as such.

USAGE
-----
  python -u scripts/track2_standtime.py \
      --checkpoint logs/rsl_rl/plen_teacher/2026-09-02_11-18-13/model_2499.pt \
      --task PLEN-Track3-Stand-NoPot-v0 --num_envs 512 --episodes 3 --headless
"""

"""Launch Isaac Sim Simulator first."""

import argparse
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--task", type=str, default="PLEN-Track3-Stand-NoPot-v0")
parser.add_argument("--num_envs", type=int, default=512)
parser.add_argument("--episodes", type=float, default=3.0,
                    help="how many episode lengths to run for")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--push-scale", type=float, default=0.0,
                    help="0 = NO PUSHES, which is the point. Raise it only deliberately.")
parser.add_argument("--friction", type=float, nargs=2, default=None, metavar=("STATIC", "DYNAMIC"))
parser.add_argument("--com", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"),
                    help="PIN the com_displacement event instead of randomising it. Units are the "
                         "EVENT's, not whole-body millimetres: on the mass-corrected task the "
                         "event moves torso+battery (43.1 % of the mass) so the whole-body shift "
                         "is 0.431 x what you ask for. Same flag and same semantics as "
                         "track2_survival_probe.py --com.")
parser.add_argument("--out", type=str, default="")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import datetime as dt  # noqa: E402
import importlib  # noqa: E402
import json  # noqa: E402

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import PLEN_ISSAC.tasks  # noqa: F401,E402
from PLEN_ISSAC.tasks.direct.plen_track2.agents.rsl_rl_ppo_cfg import PPORunnerCfg  # noqa: E402

_PIN_ITERS = 1.0e12
ROBOT = [0.40, 1.41, 1.59, 1.91, 2.77, 4.41, 7.09, 9.43, 10.02]


def main() -> int:
    ckpt = Path(args_cli.checkpoint).resolve()
    if not ckpt.is_file():
        print(f"[STAND] no such checkpoint: {ckpt}")
        return 1

    _mod, _cls = gym.spec(args_cli.task).kwargs["env_cfg_entry_point"].split(":")
    cfg = getattr(importlib.import_module(_mod), _cls)()
    cfg.scene.num_envs = args_cli.num_envs
    cfg.sim.device = args_cli.device
    cfg.seed = args_cli.seed
    cfg.push_curriculum_start = args_cli.push_scale
    cfg.push_curriculum_iters = _PIN_ITERS
    if args_cli.friction is not None:
        st, dy = float(args_cli.friction[0]), float(args_cli.friction[1])
        cfg.events.physics_material.params["static_friction_range"] = (st, st)
        cfg.events.physics_material.params["dynamic_friction_range"] = (dy, dy)
        print(f"[STAND] friction pinned static {st} dynamic {dy}")
    if args_cli.com is not None:
        cx, cy, cz = (float(v) for v in args_cli.com)
        was = dict(cfg.events.com_displacement.params["com_range"])
        cfg.events.com_displacement.params["com_range"] = {
            "x": (cx, cx), "y": (cy, cy), "z": (cz, cz)}
        print(f"[STAND] *** COM PINNED at x={cx} y={cy} z={cz} m "
              f"(was randomised over x{was['x']} y{was['y']} z{was['z']}) ***")

    print(f"[STAND] task {args_cli.task}  checkpoint {ckpt.name}")
    print(f"[STAND] push scale {args_cli.push_scale}  (0 = nobody touches it)")
    print(f"[STAND] terminates at tilt > {cfg.max_tilt_deg} deg or torso contact; "
          f"episode cap {cfg.episode_length_s} s")

    agent_cfg = PPORunnerCfg()
    env = gym.make(args_cli.task, cfg=cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=getattr(agent_cfg, "clip_actions", None))
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=args_cli.device)
    runner.load(str(ckpt))
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    u = env.unwrapped
    dev = u.device
    dt_s = float(u.step_dt)
    n_steps = int(args_cli.episodes * float(cfg.episode_length_s) / dt_s)

    alive = torch.zeros(u.num_envs, dtype=torch.long, device=dev)
    falls: list[float] = []
    censored = 0

    obs = env.get_observations()
    with torch.inference_mode():
        for _ in range(n_steps):
            obs, _, dones, _ = env.step(policy(obs))
            dones = dones.to(dev).bool().flatten()
            term = u.reset_terminated.to(dev).bool().flatten()
            alive += 1
            fell = dones & term
            if bool(fell.any()):
                falls.extend((alive[fell].float() * dt_s).tolist())
            capped = dones & ~term
            censored += int(capped.sum().item())
            alive = torch.where(dones, torch.zeros_like(alive), alive)

    # Read anything off the env BEFORE closing it: after close, `scene` is gone and touching
    # `u.num_envs` raises, which threw away a completed 512-env run once.
    n_envs = int(u.num_envs)
    env.close()

    falls.sort()
    n = len(falls)
    print()
    print("=== HANDS-OFF STANDING TIME IN SIMULATION, NO PUSHES ===")
    print("%d envs x %.0f s = %.0f robot-seconds" % (n_envs, n_steps * dt_s,
                                                     n_envs * n_steps * dt_s))
    print("%d falls, %d episodes reached the %.0f s cap and are NOT counted as falls"
          % (n, censored, float(cfg.episode_length_s)))
    if n:
        def q(f):
            return falls[min(n - 1, max(0, int(f * (n - 1))))]
        print()
        print("seconds to fall:  p10 %.2f   p25 %.2f   MEDIAN %.2f   p75 %.2f   p90 %.2f   max %.2f"
              % (q(0.10), q(0.25), q(0.50), q(0.75), q(0.90), falls[-1]))
        print("fraction of episodes that fell at all: %.1f %%" % (100.0 * n / max(1, n + censored)))
        print()
        print("for scale, the ROBOT's valid hands-off trials, ovs=0, nobody touching it:")
        print("   %s   median %.2f s" % ("  ".join("%.2f" % x for x in ROBOT),
                                         sorted(ROBOT)[len(ROBOT) // 2]))
        rob_med = sorted(ROBOT)[len(ROBOT) // 2]
        print()
        if q(0.50) > 3.0 * rob_med:
            print("SIM STANDS MUCH LONGER. The gap is real and this is the number to quote for it.")
        elif q(0.50) < 1.5 * rob_med:
            print("SIM FALLS ON A SIMILAR TIMESCALE. Then there is no large standing gap to explain,")
            print("and the 99 % push-survival figure was never evidence of one.")
        else:
            print("Sim stands somewhat longer. Read the quantiles, not the median alone.")
    else:
        print("NOTHING FELL. Every episode reached the cap.")

    out = args_cli.out or ("logs/stages/2026-09-04_track3_cmd_tracking/standtime_%s.json"
                           % dt.datetime.now().strftime("%H%M%S"))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump({"task": args_cli.task, "checkpoint": str(ckpt),
                   "push_scale": args_cli.push_scale, "friction": args_cli.friction,
                   "num_envs": n_envs, "steps": n_steps, "dt": dt_s,
                   "max_tilt_deg": float(cfg.max_tilt_deg),
                   "episode_length_s": float(cfg.episode_length_s),
                   "n_falls": n, "n_censored": censored, "falls_s": falls,
                   "robot_reference_s": ROBOT,
                   "utc": dt.datetime.now().isoformat(timespec="seconds")}, f)
    print(f"\n[STAND] -> {out}")
    return 0


if __name__ == "__main__":
    code = main()
    simulation_app.close()
    raise SystemExit(code)
