"""Is the robot SLIDING, or is it stepping? The friction sweep cannot tell them apart on its own.

2026-09-07. `track2_chatter_probe.py` was run at five pinned ground frictions and reported fewer
debounced touchdowns as friction went DOWN (0.93 /s at static 0.30 against 2.40 /s at 1.20). Two
readings fit that:

  (a) low friction really is easier for this policy, or
  (b) at low friction the foot never breaks contact -- it just SLIDES -- so a step is never counted.

(b) is exactly the operator's word for the failure: 「很像在溜冰」. A touchdown counter cannot
separate them, because both look like "no touchdown". This probe measures the sliding directly.

Method. Every step, take the four sole corners of each foot straight out of the same
`capture_point.sole_corners_w` the reward uses, pick the LOWEST corner (the one the foot is pivoting
on), and finite-difference THAT corner's world position against its own position last step. That is
the contact point's velocity, so a foot rolling over its edge -- which this robot does constantly,
~10.8 deg on one sole edge -- contributes nothing, while a foot being dragged contributes all of it.
Gated on real load (`net_forces_w[..., 2] > --min_load_n`), never on a phase clock.

Reported per robot-second of uninterrupted standing:

  slip speed        mm/s, median over loaded samples. Big = being dragged.
  slip path         mm of ground covered per second of loaded contact. This is the "skating" number.
  sliding fraction  share of loaded time above --slip_thresh_mm_s. Big = mostly sliding, not standing.
  torso drift       net and total horizontal travel of the torso over the run, mm. A robot that
                    stays put cannot be skating anywhere, whatever the feet do.

Run:
  python -u scripts/track2_foot_slip_probe.py --checkpoint <model.pt> \
    --task PLEN-Track3-Stand-MassFix-v0 --num_envs 128 --secs 35 --push-scale 0.0 \
    --friction 0.30 0.25 --headless
"""

"""Launch Isaac Sim Simulator first."""

import argparse
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--task", type=str, default="PLEN-Track3-Stand-MassFix-v0")
parser.add_argument("--num_envs", type=int, default=128)
parser.add_argument("--secs", type=float, default=35.0)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--push-scale", type=float, default=0.0,
                    help="0 = nobody touches it. Slip under a push is recovery; slip with no push "
                         "is the defect.")
parser.add_argument("--min_load_n", type=float, default=1.0,
                    help="vertical contact force that counts as LOADED, newtons. The robot weighs "
                         "about 0.8 kg = 7.8 N, so 1 N is a real share of its weight and a "
                         "brushing contact is excluded.")
parser.add_argument("--slip_thresh_mm_s", type=float, default=20.0,
                    help="above this the contact point is called sliding rather than planted")
parser.add_argument("--friction", type=float, nargs=2, default=None, metavar=("STATIC", "DYNAMIC"),
                    help="PIN the ground friction instead of randomising it (task randomises "
                         "static 0.4-1.0 / dynamic 0.3-0.9)")
parser.add_argument("--out", type=str, default="")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import importlib  # noqa: E402
import json  # noqa: E402

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import PLEN_ISSAC.tasks  # noqa: F401,E402
from PLEN_ISSAC.tasks.direct.plen_track2 import capture_point  # noqa: E402
from PLEN_ISSAC.tasks.direct.plen_track2.agents.rsl_rl_ppo_cfg import PPORunnerCfg  # noqa: E402

_PIN_ITERS = 1.0e12


def main() -> int:
    ckpt = Path(args_cli.checkpoint).resolve()
    if not ckpt.is_file():
        print(f"[SLIP] no such checkpoint: {ckpt}")
        return 1

    _mod, _cls = gym.spec(args_cli.task).kwargs["env_cfg_entry_point"].split(":")
    cfg = getattr(importlib.import_module(_mod), _cls)()
    cfg.scene.num_envs = args_cli.num_envs
    cfg.sim.device = args_cli.device
    cfg.seed = args_cli.seed
    cfg.push_curriculum_start = args_cli.push_scale
    cfg.push_curriculum_iters = _PIN_ITERS
    if args_cli.friction is not None:
        st, dy = (float(v) for v in args_cli.friction)
        cfg.events.physics_material.params["static_friction_range"] = (st, st)
        cfg.events.physics_material.params["dynamic_friction_range"] = (dy, dy)
        print(f"[SLIP] friction pinned static {st} dynamic {dy}")

    agent_cfg = PPORunnerCfg()
    env = gym.make(args_cli.task, cfg=cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=getattr(agent_cfg, "clip_actions", None))
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=args_cli.device)
    runner.load(str(ckpt))
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    u = env.unwrapped
    dev = u.device
    dt = float(u.step_dt)
    n_steps = int(args_cli.secs / dt)
    n = u.num_envs
    thresh = args_cli.slip_thresh_mm_s / 1000.0

    print(f"\n[SLIP] task {args_cli.task}   checkpoint {ckpt.name}")
    print(f"[SLIP] push scale {args_cli.push_scale}  "
          f"({'NOBODY TOUCHES IT' if args_cli.push_scale == 0 else 'PUSHED'})")
    print(f"[SLIP] {n} envs x {args_cli.secs} s, loaded above {args_cli.min_load_n} N\n")

    def corners() -> torch.Tensor:
        return capture_point.sole_corners_w(
            u.robot.data.body_link_pos_w[:, u._feet_body_ids_robot, :],
            u.robot.data.body_link_quat_w[:, u._feet_body_ids_robot, :],
            u._cp_sole_centers,
            capture_point.SOLE_HALF_EXTENT,
        )                                                                   # (N, 2, 4, 3)

    slip_path = torch.zeros(n, device=dev)      # metres of ground covered while loaded
    slip_speed_sum = torch.zeros(n, device=dev)  # for a load-time-weighted mean
    sliding_steps = torch.zeros(n, device=dev)
    loaded_steps = torch.zeros(n, device=dev)
    alive_steps = torch.zeros(n, device=dev)
    torso_path = torch.zeros(n, device=dev)

    obs = env.get_observations()
    prev_c = corners()
    torso_start = u.robot.data.root_pos_w[:, :2].clone()
    prev_torso = torso_start.clone()

    with torch.inference_mode():
        for _ in range(n_steps):
            obs, _, dones, _ = env.step(policy(obs))
            dones = dones.to(dev).bool().flatten()

            cur_c = corners()
            fz = u.contact_sensor.data.net_forces_w[:, u._feet_body_ids, 2]      # (N, 2)
            loaded = fz > args_cli.min_load_n

            # The pivot is the lowest corner NOW; difference that same corner against where it was
            # last step, so a foot rolling over its edge contributes nothing and a dragged foot
            # contributes all of it.
            idx = cur_c[..., 2].argmin(dim=2, keepdim=True)                      # (N, 2, 1)
            gidx = idx.unsqueeze(-1).expand(-1, -1, -1, 3)                       # (N, 2, 1, 3)
            d = (cur_c.gather(2, gidx) - prev_c.gather(2, gidx)).squeeze(2)      # (N, 2, 3)
            step_slip = d[..., :2].norm(dim=-1)                                  # (N, 2) metres

            lf = loaded.float()
            slip_path += (step_slip * lf).sum(dim=1)
            slip_speed_sum += (step_slip / dt * lf).sum(dim=1)
            sliding_steps += ((step_slip / dt > thresh) & loaded).float().sum(dim=1)
            loaded_steps += lf.sum(dim=1)
            alive_steps += 1.0

            torso_now = u.robot.data.root_pos_w[:, :2]
            torso_path += (torso_now - prev_torso).norm(dim=-1)

            keep = ~dones
            kf = keep.float()
            slip_path *= kf; slip_speed_sum *= kf; sliding_steps *= kf
            loaded_steps *= kf; alive_steps *= kf; torso_path *= kf
            torso_start = torch.where(keep.unsqueeze(-1), torso_start, torso_now)

            prev_c = cur_c.clone()
            prev_torso = torso_now.clone()

    live = (alive_steps > 50) & (loaded_steps > 50)
    secs = alive_steps[live] * dt
    lsec = loaded_steps[live] * dt
    drift = (u.robot.data.root_pos_w[:, :2] - torso_start).norm(dim=-1)[live]

    speed_mm = (slip_speed_sum[live] / loaded_steps[live]) * 1000.0
    path_mm_s = (slip_path[live] / lsec) * 1000.0
    frac = sliding_steps[live] / loaded_steps[live]

    print(f"=== PUSH {args_cli.push_scale}, FRICTION "
          f"{'randomised' if args_cli.friction is None else args_cli.friction} ===")
    print(f"  envs counted: {int(live.sum().item())} of {n}, "
          f"median run {secs.median().item():.1f} s\n")
    print(f"  slip speed while LOADED        {speed_mm.median().item():8.1f} mm/s   "
          f"(p90 {speed_mm.quantile(0.9).item():.1f})   big = dragged")
    print(f"  slip PATH per loaded second    {path_mm_s.median().item():8.1f} mm/s   "
          "<- the skating number")
    print(f"  loaded time spent SLIDING      {frac.median().item() * 100:8.1f} %      "
          f"(above {args_cli.slip_thresh_mm_s:.0f} mm/s)")
    print(f"  torso net drift over the run   {drift.median().item() * 1000:8.1f} mm")
    print(f"  torso total path over the run  {(torso_path[live]).median().item() * 1000:8.1f} mm\n")
    print("  READ IT LIKE THIS: a LOW touchdown rate together with a HIGH slip path means the foot")
    print("  is not stepping less, it is sliding instead -- that is skating, and the touchdown")
    print("  counter cannot see it. A low touchdown rate with a LOW slip path is genuinely calmer.")

    out = {
        "task": args_cli.task, "checkpoint": str(ckpt), "push_scale": args_cli.push_scale,
        "friction": args_cli.friction, "min_load_n": args_cli.min_load_n,
        "slip_speed_mm_s": float(speed_mm.median()),
        "slip_speed_mm_s_p90": float(speed_mm.quantile(0.9)),
        "slip_path_mm_per_loaded_s": float(path_mm_s.median()),
        "sliding_frac": float(frac.median()),
        "torso_drift_mm": float(drift.median() * 1000.0),
        "torso_path_mm": float(torso_path[live].median() * 1000.0),
        "n_envs_counted": int(live.sum()),
    }
    env.close()
    if args_cli.out:
        Path(args_cli.out).write_text(json.dumps(out, indent=2))
        print(f"\n[SLIP] -> {args_cli.out}")
    return 0


if __name__ == "__main__":
    code = main()
    simulation_app.close()
    raise SystemExit(code)
