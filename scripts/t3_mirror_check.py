#!/usr/bin/env python3
"""Dynamic check of plen_track2/symmetry.py (2026-11-09).

Env 0 gets a smooth random action sequence a(t), env 1 gets mirror_actions(a(t)), from the same
reset. If the maps are right, obs_1(t) tracks mirror_obs(obs_0(t)) on every channel. DR and the
per-joint bench identities make the two robots not quite twins, so this reports a per-block
correlation: a wrong sign shows up as a NEGATIVE correlation, a wrong swap as ~0.

  python -u scripts/t3_mirror_check.py --headless
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="PLEN-Track3-Stand-Wide19-Phys-v0")
parser.add_argument("--steps", type=int, default=150)
parser.add_argument("--amp", type=float, default=0.6)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import PLEN_ISSAC.tasks  # noqa: F401,E402
from PLEN_ISSAC.tasks.direct.plen_track2.symmetry import mirror_actions, mirror_obs  # noqa: E402

PROPRIO = {"cmd": (0, 3), "torso_acc": (3, 6), "torso_gyro": (6, 9), "gravity": (9, 12),
           "actions": (12, 28), "l_acc": (28, 31), "l_gyro": (31, 34), "r_acc": (34, 37), "r_gyro": (37, 40)}
PRIV = {"jpos": (40, 56), "jvel": (56, 72), "linvel": (72, 75), "root_grav": (75, 78),
        "feet_force": (84, 90), "contact": (90, 92), "air": (92, 94)}


def main() -> int:
    import importlib
    mod, cls = gym.spec(args_cli.task).kwargs["env_cfg_entry_point"].split(":")
    cfg = getattr(importlib.import_module(mod), cls)()
    cfg.scene.num_envs = 2
    cfg.sim.device = args_cli.device
    cfg.events.push_robot = None
    for ev in ("physics_material", "add_base_mass", "com_displacement", "actuator_gains"):
        setattr(cfg.events, ev, None)  # identical twins as far as config allows
    for k in list(vars(cfg)):
        if k.startswith("noise_"):
            setattr(cfg, k, 0.0)
    env = gym.make(args_cli.task, cfg=cfg).unwrapped
    dev = env.device
    A = cfg.action_space
    obs, _ = env.reset()
    torch.manual_seed(0)
    a = torch.zeros(1, A, device=dev)
    o0s, o1s = [], []
    for t in range(args_cli.steps):
        a = 0.9 * a + 0.1 * torch.randn(1, A, device=dev) * args_cli.amp
        acts = torch.cat([a, mirror_actions(a)], dim=0)
        obs, *_ = env.step(acts)
        if t >= 5:
            o0s.append(obs["critic"][0].clone())
            o1s.append(obs["critic"][1].clone())
    O0 = mirror_obs(torch.stack(o0s))  # (T, 100) mirrored env-0 trajectory
    O1 = torch.stack(o1s)
    print(f"{'block':12s} {'corr':>7s} {'rms(m0)':>9s} {'rms(diff)':>9s}")
    worst = 1.0
    for name, (s, e) in {**PROPRIO, **PRIV}.items():
        x, y = O0[:, s:e].flatten(), O1[:, s:e].flatten()
        xc, yc = x - x.mean(), y - y.mean()
        c = float((xc * yc).sum() / (xc.norm() * yc.norm() + 1e-9))
        if name not in ("cmd",):
            worst = min(worst, c)
        print(f"{name:12s} {c:+7.3f} {float(x.pow(2).mean().sqrt()):9.4f} {float((x - y).pow(2).mean().sqrt()):9.4f}")
    # per-joint on the noiseless joint positions, the most informative block
    print("per-joint corr (jpos):", [round(float(torch.corrcoef(torch.stack([O0[:, 40 + j], O1[:, 40 + j]]))[0, 1]), 2)
                                     for j in range(16)])
    chans = list(range(3, 12)) + list(range(28, 40)) + list(range(72, 78)) + list(range(84, 90))
    cc = {c: round(float(torch.corrcoef(torch.stack([O0[:, c], O1[:, c]]))[0, 1]), 2) for c in chans}
    print("per-channel corr:", cc)
    print("NEGATIVE channels:", [c for c, v in cc.items() if v < 0])
    print(f"WORST BLOCK CORR {worst:+.3f}")
    env.close()
    return 0


if __name__ == "__main__":
    code = main()
    simulation_app.close()
    raise SystemExit(code)
