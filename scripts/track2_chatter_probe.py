"""Is the mincing gratuitous, or is it push recovery?

The operator watched `track2_play_stand.py` on 2026-09-06 and said 「站著的時候很抖，感覺是一直在
不斷調平衡」.  That script pins the push at the trained ceiling and fires it every 2-5 s, so what he
watched was a robot under continuous dv 0.5 m/s shoves -- and "constantly rebalancing" is the
CORRECT response to that, not a defect.

The `rew_step_chatter` screen made the same point from the other side: over a 500-iteration run the
capture point stayed inside the support polygon for 0.3 continuous seconds only ~0.7 % of the time,
so the term's gate almost never opened and it charged nothing.  But training also pushes.

This probe removes the push and asks the question directly:

    with NOBODY touching it, how much of the time is the robot settled,
    and how often does it put a foot down anyway?

`n_touchdown` alone cannot answer it -- the feet rest on one sole edge (~10.8 deg) and flicker at
~50 Hz, which is why `track2_step_timing.py` debounces on air time.  So this reports BOTH the raw
first-contact count and a debounced one, and the debounced number is the one to read.

Run:
  python -u scripts/track2_chatter_probe.py --checkpoint <model.pt> \
    --task PLEN-Track3-Stand-MassFix-v0 --num_envs 128 --secs 40 --headless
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
parser.add_argument("--secs", type=float, default=40.0)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--push-scale", type=float, default=0.0,
                    help="0 = nobody touches it, which is the point of this probe. Raise it to see "
                         "the same statistics under the condition the operator actually watched.")
parser.add_argument("--min_air_ms", type=float, default=40.0,
                    help="air shorter than this is sole-edge flicker, not a step "
                         "(same debounce as track2_step_timing.py)")
parser.add_argument("--friction", type=float, nargs=2, default=None, metavar=("STATIC", "DYNAMIC"),
                    help="PIN the ground friction instead of randomising it. The task randomises "
                         "static 0.4-1.0 / dynamic 0.3-0.9; PETG on a typical floor is about "
                         "0.30-0.45, i.e. at or below everything it trained on.")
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
from PLEN_ISSAC.tasks.direct.plen_track2.agents.rsl_rl_ppo_cfg import PPORunnerCfg  # noqa: E402

_PIN_ITERS = 1.0e12


def main() -> int:
    ckpt = Path(args_cli.checkpoint).resolve()
    if not ckpt.is_file():
        print(f"[CHAT] no such checkpoint: {ckpt}")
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
        print(f"[CHAT] friction pinned static {st} dynamic {dy}")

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
    min_air = args_cli.min_air_ms / 1000.0

    print(f"\n[CHAT] task {args_cli.task}   checkpoint {ckpt.name}")
    print(f"[CHAT] push scale {args_cli.push_scale}  ({'NOBODY TOUCHES IT' if args_cli.push_scale == 0 else 'PUSHED'})")
    print(f"[CHAT] {n} envs x {args_cli.secs} s, debounce {args_cli.min_air_ms} ms\n")

    raw_td = torch.zeros(n, device=dev)
    deb_td = torch.zeros(n, device=dev)
    settled_steps = torch.zeros(n, device=dev)
    calm_steps = torch.zeros(n, device=dev)
    alive_steps = torch.zeros(n, device=dev)

    obs = env.get_observations()
    with torch.inference_mode():
        for i in range(n_steps):
            obs, _, dones, _ = env.step(policy(obs))
            dones = dones.to(dev).bool().flatten()

            # `_cp_calm_s` and the contact state are maintained by the env's own reward pass, so
            # reading them here costs nothing and is exactly what training saw.
            calm = u._cp_calm_s
            # Exactly the quantities the reward pass uses, so the probe and training agree.
            landed = u.contact_sensor.compute_first_contact(dt)[:, u._feet_body_ids]
            last_air = u.contact_sensor.data.last_air_time[:, u._feet_body_ids]
            raw_td += landed.float().sum(dim=1)
            deb_td += (landed & (last_air >= min_air)).float().sum(dim=1)

            settled_steps += (calm > 0.0).float()
            calm_steps += (calm > float(u.cfg.step_chatter_calm_s)).float()
            alive_steps += 1.0

            keep = ~dones
            raw_td *= keep.float(); deb_td *= keep.float()
            settled_steps *= keep.float(); calm_steps *= keep.float(); alive_steps *= keep.float()

    live = alive_steps > 50   # ignore envs that just reset
    secs = alive_steps[live] * dt
    print("=== WITH THE PUSH AT "
          f"{args_cli.push_scale}, PER ROBOT-SECOND OF UNINTERRUPTED STANDING ===")
    print(f"  envs counted: {int(live.sum().item())} of {n}, "
          f"median run {secs.median().item():.1f} s")
    print()
    print(f"  raw first-contacts / s        {(raw_td[live] / secs).median().item():8.2f}"
          "   <- includes sole-edge flicker, do not quote")
    print(f"  DEBOUNCED touchdowns / s      {(deb_td[live] / secs).median().item():8.2f}"
          f"   <- real steps (air >= {args_cli.min_air_ms:.0f} ms)")
    print()
    print(f"  fraction of time capture point INSIDE the polygon at all "
          f"{(settled_steps[live] / alive_steps[live]).median().item() * 100:6.2f} %")
    print(f"  fraction of time settled for >= {float(u.cfg.step_chatter_calm_s):.2f} s        "
          f"        {(calm_steps[live] / alive_steps[live]).median().item() * 100:6.2f} %"
          "   <- what rew_step_chatter can charge")
    print()
    print("  READ IT LIKE THIS: a high debounced rate together with a high settled fraction is")
    print("  gratuitous mincing and rew_step_chatter can price it. A high rate with a LOW settled")
    print("  fraction means the robot is genuinely always recovering and the term has no grip --")
    print("  and pricing it anyway would be the rew_joint_velocities 50x mistake again.")

    out = {
        "task": args_cli.task, "checkpoint": str(ckpt), "push_scale": args_cli.push_scale,
        "friction": args_cli.friction,
        "raw_td_per_s": float((raw_td[live] / secs).median()),
        "debounced_td_per_s": float((deb_td[live] / secs).median()),
        "settled_frac": float((settled_steps[live] / alive_steps[live]).median()),
        "calm_frac": float((calm_steps[live] / alive_steps[live]).median()),
        "n_envs_counted": int(live.sum()),
    }
    env.close()
    if args_cli.out:
        Path(args_cli.out).write_text(json.dumps(out, indent=2))
        print(f"\n[CHAT] -> {args_cli.out}")
    return 0


if __name__ == "__main__":
    code = main()
    simulation_app.close()
    raise SystemExit(code)
