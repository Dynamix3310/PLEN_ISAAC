#!/usr/bin/env python3
"""Is ONE broken potentiometer wire enough to stop this robot standing? Measure it, do not assert it.

WHY THIS EXISTS. On 2026-08-11 the robot could not stand, and `l_ankle_l_foot`'s potentiometer wire
turned out to be broken (PCA9685 channel 11, CD74HC4067 input 4). A floating mux input returns
whatever the sample-and-hold kept from the previously scanned channel, so about one sample in eight
reported that joint ~54 deg away from its true angle and the velocity estimate differenced the jump.

That fault DISQUALIFIES every standing measurement taken with it. It does not automatically EXPLAIN
the failure, and the operator was right to push back on the claim: 2 of 72 observation slots is not
obviously fatal to a network that trained under sensor noise and per-episode bias. Those are two
different statements and only the first was evidenced.

So: inject the same fault into the simulator, on the GUI-confirmed champion, and read the survival
cost off a controlled comparison.

  group 0   clean                        <- THE CONTROL
  group 1   position slot corrupted      the jump alone
  group 2   position AND velocity slot   the jump plus what differencing it produces

Three groups run SIMULTANEOUSLY inside one Isaac app on the same policy and the same physics, and
survival is binned by dv, because the groups do not receive identical pushes and survival falls
steeply with impulse.

The fault is injected into the OBSERVATION the policy reads, not into the env, so nothing here
changes the meaning of any checkpoint or any other probe -- there is no cfg field to forget about.

Defaults come from the measurement:

  jump      3849 ADC counts x ~0.0140 deg/count = 53.9 deg = 0.94 rad   (`--jump_rad`)
  rate      7 of 60 samples while held static = 0.117                   (`--fault_p`)
  velocity  0.94 rad differenced over one 100 Hz step = 94 rad/s        (`--jump_vel`)

Usage:

  python -u scripts/track2_sensor_fault_probe.py --headless --num_envs 384 --steps 3000 \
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
parser.add_argument("--joint", type=str, default="l_ankle_l_foot", help="the joint whose sensor is broken")
parser.add_argument("--jump_rad", type=float, default=0.94, help="magnitude of the false reading")
parser.add_argument("--jump_vel", type=float, default=94.0, help="rad/s spike from differencing the jump")
parser.add_argument("--fault_p", type=float, default=0.117, help="fraction of steps that glitch")
parser.add_argument("--bin", type=float, default=0.07, help="dv bin width for the survival table")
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
from PLEN_ISSAC.tasks.direct.plen_track2.plen_track2_env_cfg import CTRL_JOINT_NAMES  # noqa: E402

_PIN_ITERS = 1.0e12

# The 72-wide frame: commands 3, torso acc 3, torso gyro 3, gravity 3, then the two 16-wide joint
# blocks. Asserted against the task's own observation width below rather than trusted.
POS_BASE, VEL_BASE = 12, 28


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
        print(f"[FAULT] no such checkpoint: {ckpt}")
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

    if int(cfg.observation_space) != 72 or POS_BASE + 2 * len(CTRL_JOINT_NAMES) != 44:
        print(f"[FAULT] observation layout changed (width {cfg.observation_space}); fix POS_BASE/VEL_BASE")
        return 2
    if args_cli.joint not in CTRL_JOINT_NAMES:
        print(f"[FAULT] {args_cli.joint} is not a controlled joint")
        return 2
    j = CTRL_JOINT_NAMES.index(args_cli.joint)
    pos_slot, vel_slot = POS_BASE + j, VEL_BASE + j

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
    names = ["clean (control)", "pos corrupted", "pos + vel corrupted"]
    print(f"[FAULT] checkpoint {ckpt.name} (iteration {it}), push pinned at {scale:.4f}")
    print(f"[FAULT] {N} envs, {int((grp == 0).sum())} per group")
    print(f"[FAULT] broken joint {args_cli.joint}: obs slot {pos_slot} (pos), {vel_slot} (vel)")
    print(f"[FAULT] jump {args_cli.jump_rad:+.3f} rad, vel spike {args_cli.jump_vel:+.1f} rad/s, "
          f"on {100 * args_cli.fault_p:.1f} % of steps")

    m1, m2 = grp == 1, grp == 2

    W = int(cfg.push_recovery_window_steps)
    ev_on = torch.zeros(N, dtype=torch.bool, device=dev)
    ev_t = torch.zeros(N, dtype=torch.long, device=dev)
    ev_dv = torch.zeros(N, device=dev)
    recs = []
    n_timeout = 0

    def close(mask, survived: bool):
        for i in mask.nonzero(as_tuple=False).flatten().tolist():
            recs.append((int(grp[i]), float(ev_dv[i]), survived))

    def corrupt(o):
        """One glitch draw per env per step, exactly as a floating mux input behaves: independent,
        memoryless, and it replaces the reading rather than adding noise to it."""
        hit = torch.rand(N, device=dev) < args_cli.fault_p
        h1 = hit & m1
        h2 = hit & m2
        if h1.any() or h2.any():
            sel = h1 | h2
            o[sel, pos_slot] = o[sel, pos_slot] + args_cli.jump_rad
        if h2.any():
            o[h2, vel_slot] = o[h2, vel_slot] + args_cli.jump_vel

    obs = wrapped.get_observations()
    with torch.inference_mode():
        for _ in range(args_cli.steps):
            o = obs if isinstance(obs, torch.Tensor) else obs["policy"]
            corrupt(o)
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
    print(f"\n[FAULT] {len(recs)} closed push events ({per[0]}/{per[1]}/{per[2]} per group), "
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
        print(f"[FAULT] {names[g]:22s} {v:5.1f} % against the control's {base:5.1f} %  "
              f"({v - base:+.1f} points)")

    wrapped.close()
    return 0


if __name__ == "__main__":
    code = main()
    simulation_app.close()
    raise SystemExit(code)
