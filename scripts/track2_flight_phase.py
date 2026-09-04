#!/usr/bin/env python3
"""Does the SWING FOOT LEAVE THE GROUND in simulation, and by how much?

WHY THIS EXISTS
---------------
The operator's verdict after the robot's first hands-off standing on 2026-09-04:

    在模擬中跨步時機器人會有一段時間是懸空的,但目前實體機器人是沒看到這事發生,雙腳基本上都是
    地上。確實有左右腳輪流嘗試往前 or 往後跨步,但馬達速度很快,很像在溜冰時...

That framed the whole sim2real gap as "sim lifts the foot, the robot does not". Every hypothesis
since has assumed the first half is true. **It has never been measured.**

The leading explanation -- the actuators cannot deliver the commanded motion -- was tested on
2026-09-04 and did NOT survive. Measured with one analysis on both sides:

    robot, hung (unloaded)       gain 0.744 / 0.795   lag 100 ms
    robot, standing (loaded)     gain 0.684           lag 110 ms
    sim,   standing (loaded)     gain 0.501           lag 100 ms

Like-for-like, **the sim's actuator is the more pessimistic one** and its lag matches the robot's.
A sim that hands the policy a worse actuator than reality, and still produces stepping, cannot be
blamed for the robot's missing flight phase.

So the assumption itself is now the thing worth doubting. If the Stand task never actually lifts a
foot either -- it is a STAND task, trained to catch a push, not to walk -- then "the robot has no
flight phase" is not a sim2real gap at all, and the two remaining suspects (PETG sole friction,
mass against the URDF) are being queued to explain something that was never there.

WHAT IT MEASURES
----------------
Per policy step, per foot, from the sensors the env already carries:

    contact_sensor.data.current_air_time      seconds since this foot last touched
    contact_sensor.data.net_forces_w          contact force magnitude
    robot.data.body_pos_w[..., 2]             foot height, minus its own standing height

and reports, per foot: how often it is airborne, how many distinct lift-offs there are, how long
they last, and -- the number the operator was describing -- **how far off the ground the foot
actually gets**.

A lift-off is only counted once the foot has been clear for `--min-air` seconds, so contact
chatter and a sole rocking on one edge are not reported as steps. `--push-scale` defaults to the
checkpoint's trained ceiling: measuring this under a shove the policy never trained against would
answer a question nobody asked.

USAGE
-----
  python -u scripts/track2_flight_phase.py \
      --checkpoint logs/rsl_rl/plen_teacher/2026-09-02_11-18-13/model_2499.pt \
      --task PLEN-Track3-Stand-NoPot-v0 --secs 60 --headless
"""

"""Launch Isaac Sim Simulator first."""

import argparse
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--task", type=str, default="PLEN-Track3-Stand-NoPot-v0")
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--secs", type=float, default=60.0)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--push-scale", type=float, default=-1.0)
parser.add_argument("--min-air", type=float, default=0.03,
                    help="seconds a foot must stay clear before it counts as a lift-off")
parser.add_argument("--out", type=str, default="")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import datetime as dt  # noqa: E402
import importlib  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402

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
        print(f"[FLT] no such checkpoint: {ckpt}")
        return 1

    _mod, _cls = gym.spec(args_cli.task).kwargs["env_cfg_entry_point"].split(":")
    cfg = getattr(importlib.import_module(_mod), _cls)()
    ceiling, it = trained_ceiling(ckpt, cfg)
    scale = args_cli.push_scale if args_cli.push_scale >= 0.0 else ceiling
    if scale > ceiling + 1e-9:
        print(f"[FLT] REFUSED: push scale {scale:.4f} above trained ceiling {ceiling:.4f}")
        return 2

    print(f"[FLT] task {args_cli.task}  cfg {type(cfg).__name__}  checkpoint {ckpt.name} (it {it})")
    print(f"[FLT] push scale {scale:.4f}  ->  dv peak "
          f"{scale * float(cfg.events.push_robot.params['velocity_range'][1]):.4f} m/s")

    cfg.scene.num_envs = args_cli.num_envs
    cfg.sim.device = args_cli.device
    cfg.seed = args_cli.seed
    cfg.push_curriculum_start = scale
    cfg.push_curriculum_iters = _PIN_ITERS

    agent_cfg = PPORunnerCfg()
    env = gym.make(args_cli.task, cfg=cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=getattr(agent_cfg, "clip_actions", None))
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=args_cli.device)
    runner.load(str(ckpt))
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    u = env.unwrapped
    feet_c = u._feet_body_ids            # contact-sensor index space, [l_foot, r_foot]
    feet_r = u._feet_body_ids_robot      # articulation index space, [l_foot, r_foot]
    dt_s = float(u.step_dt)
    n_steps = int(args_cli.secs / dt_s)
    N = u.num_envs

    obs = env.get_observations()

    # Standing reference height per foot, taken after a short settle so it is the pose the policy
    # actually holds rather than the spawn pose.
    for _ in range(50):
        with torch.inference_mode():
            obs, _, _, _ = env.step(policy(obs))
    base_z = u.robot.data.body_pos_w[:, feet_r, 2].clone()          # (N, 2)

    air_frames = torch.zeros((N, 2), dtype=torch.long, device=u.device)
    total_frames = 0
    lift_count = torch.zeros((N, 2), dtype=torch.long, device=u.device)
    peak_clear = torch.zeros((N, 2), device=u.device)
    peak_air = torch.zeros((N, 2), device=u.device)
    cur_clear = torch.zeros((N, 2), device=u.device)
    was_up = torch.zeros((N, 2), dtype=torch.bool, device=u.device)
    clear_samples: list[float] = []
    air_samples: list[float] = []
    # current_air_time is ALREADY ZERO on the step the foot lands, so reading it in the falling
    # branch banks 0.000 for every lift-off. Keep the previous step's value and bank that.
    prev_air = torch.zeros((N, 2), device=u.device)
    prev_ep = u.episode_length_buf.clone()
    resets = 0

    for _k in range(n_steps):
        with torch.inference_mode():
            obs, _, _, _ = env.step(policy(obs))

        cur_ep = u.episode_length_buf
        reset_mask = cur_ep < prev_ep
        if bool(reset_mask.any()):
            resets += int(reset_mask.sum().item())
            was_up[reset_mask] = False
            cur_clear[reset_mask] = 0.0
        prev_ep = cur_ep.clone()

        air_t = u.contact_sensor.data.current_air_time[:, feet_c]           # (N, 2) seconds
        z = u.robot.data.body_pos_w[:, feet_r, 2] - base_z                  # (N, 2) metres
        up = air_t > args_cli.min_air

        air_frames += up.long()
        total_frames += 1
        cur_clear = torch.where(up, torch.maximum(cur_clear, z), cur_clear)

        rising = up & (~was_up)
        lift_count += rising.long()
        falling = (~up) & was_up
        if bool(falling.any()):
            # A lift-off just ended: bank its peak clearance and its duration.
            idx = falling.nonzero(as_tuple=False)
            for e, f in idx.tolist():
                clear_samples.append(float(cur_clear[e, f].item()))
                air_samples.append(float(prev_air[e, f].item()))
            peak_clear = torch.maximum(peak_clear, torch.where(falling, cur_clear, peak_clear))
            cur_clear = torch.where(falling, torch.zeros_like(cur_clear), cur_clear)
        peak_air = torch.maximum(peak_air, torch.where(up, air_t, peak_air))
        was_up = up
        prev_air = air_t.clone()

    env.close()

    frac = (air_frames.float() / max(1, total_frames)).mean(dim=0)
    lifts = lift_count.sum(dim=0)
    secs = total_frames * dt_s

    def pct(v):
        s = sorted(v)
        if not s:
            return None
        return {"n": len(s), "p50": s[len(s) // 2], "p90": s[int(0.9 * (len(s) - 1))],
                "max": s[-1], "min": s[0]}

    cs = pct(clear_samples)
    asp = pct(air_samples)

    print()
    print("=== FLIGHT PHASE IN SIMULATION ===")
    print("%d envs x %.1f s = %.0f robot-seconds, %d episode resets"
          % (N, secs, N * secs, resets))
    print("a foot counts as airborne once it has been clear for %.0f ms" % (args_cli.min_air * 1e3))
    print()
    print("%-10s %14s %10s %12s" % ("foot", "airborne %", "lift-offs", "per minute"))
    for i, nm in enumerate(("l_foot", "r_foot")):
        print("%-10s %13.2f%% %10d %12.1f"
              % (nm, 100.0 * float(frac[i]), int(lifts[i]),
                 60.0 * int(lifts[i]) / max(1e-6, N * secs)))
    print()
    if cs:
        print("clearance of a completed lift-off  (metres above its own standing height)")
        print("   n %d   p50 %.4f   p90 %.4f   max %.4f"
              % (cs["n"], cs["p50"], cs["p90"], cs["max"]))
        print("   i.e. p50 %.1f mm, max %.1f mm" % (cs["p50"] * 1e3, cs["max"] * 1e3))
        print("air time of a completed lift-off (s)")
        print("   n %d   p50 %.3f   p90 %.3f   max %.3f"
              % (asp["n"], asp["p50"], asp["p90"], asp["max"]))
    else:
        print("NO COMPLETED LIFT-OFF AT ALL.")
        print("The Stand policy never takes a foot off the ground in simulation either, so")
        print("'the robot has no flight phase' is not a sim2real gap -- the premise is wrong.")

    out = args_cli.out or (
        "logs/stages/2026-09-04_track3_cmd_tracking/flightphase_%s.json"
        % dt.datetime.now().strftime("%H%M%S"))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump({
            "task": args_cli.task, "checkpoint": str(ckpt), "push_scale": scale,
            "num_envs": N, "secs": secs, "robot_seconds": N * secs, "resets": resets,
            "min_air_s": args_cli.min_air,
            "airborne_fraction": [float(x) for x in frac],
            "lift_offs": [int(x) for x in lifts],
            "clearance_m": cs, "air_time_s": asp,
            "clearance_samples_m": clear_samples,
            "air_time_samples_s": air_samples,
            "utc": dt.datetime.now().isoformat(timespec="seconds"),
        }, f)
    print(f"\n[FLT] -> {out}")
    return 0


if __name__ == "__main__":
    code = main()
    simulation_app.close()
    raise SystemExit(code)
