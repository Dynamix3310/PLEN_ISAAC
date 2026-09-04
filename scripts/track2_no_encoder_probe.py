#!/usr/bin/env python3
"""How much does the STANDING champion depend on the potentiometers? Track 1 only asked about walking.

WHY THIS EXISTS. On 2026-09-02 the operator finally ran the hands-off standing test: **the robot
falls in under 5 seconds.** Nothing measured so far explains it -- `2026-08-21_combined_defect_probe`
ran all four measured hardware defects SIMULTANEOUSLY at their measured strengths and the champion
still survived 99.4 % at low push against a 100 % control. So the sim/real gap is somewhere the
probes have not looked, and 32 of the policy's 72 inputs are the potentiometers, which are the part
of the observation this project has the least confidence in:

```
  the wiper tap is what makes the servos slam under a CONSTANT command   (2026-08-12, 10-vs-6)
  the readings glitch 4-7 deg inside 9 ms, faster than the joint can move (2026-08-11)
  one broken wiper wire disqualified every standing measurement before   (2026-08-11)
  the disturbance scales with how long the mux dwells on the wiper        (2026-08-21, replicated)
```

Track 1's `no_encoder_ablation.py` (2026-07-24) asked the analogous question for WALKING and the
answer was a collapse: swapping measured joint state for the command chain made the policy walk
backwards and fall ~150x more. That is why twelve MG90S were opened and twelve wipers soldered. But
walking needs joint state for gait phase and foot placement; STANDING leans far harder on the IMUs,
and nobody has asked this question for the standing task.

Read it as: if `cmd_both` holds up, the pots are not load-bearing for standing and the robot could
run without them TODAY -- no training, no soldering, just stop publishing those 32 slots. If it
collapses, that is the size of the gap a from-scratch Track 3 policy would have to close on its own.

GROUPS, four, running simultaneously in one Isaac app on one policy and one physics:

```
  g0  baseline      the env's own observation, untouched
  g1  measured      CONTROL: the same substitution machinery, refilled with the measured joint
                    state. Must reproduce g0. If it does not, the substitution is broken -- wrong
                    slice, wrong sign, resets not cleared -- and every other row is meaningless.
                    This project has been burned six times by a missing control.
  g2  cmd_vel       position measured, velocity differenced from the command chain
  g3  cmd_both      both from the command chain -- the no-potentiometer robot
```

THE SUBSTITUTE is `_processed_joint_pos`, the env's own EMA'd, transport-delayed command-chain
output. That is the same signal the robot's firmware has for free (`main.py`'s `_fill_open_loop`),
so this is what a pot-less robot would actually feed the policy -- not ground truth, and not the raw
action either. Velocity is differenced from it across one control step, as the firmware would.

An open-loop estimate cannot see a servo lagging under load, sagging under the robot's weight, or
hitting a stop -- which is exactly what this measures.

Nothing here touches the env, so no checkpoint and no other probe changes meaning.

Usage:

  python -u scripts/track2_no_encoder_probe.py --headless --num_envs 4000 --steps 3000 \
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
parser.add_argument("--num_envs", type=int, default=4000, help="split four ways; keep it a multiple of 4")
parser.add_argument("--steps", type=int, default=3000)
parser.add_argument("--seed", type=int, default=0)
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
from PLEN_ISSAC.tasks.direct.plen_track2.plen_track2_env_cfg import CTRL_JOINT_NAMES  # noqa: E402

_PIN_ITERS = 1.0e12

# The 72-wide frame: commands 3, torso acc 3, torso gyro 3, gravity 3, then the two 16-wide joint
# blocks. Asserted against the task's own width below rather than trusted.
POS_BASE, VEL_BASE = 12, 28

NAMES = ["baseline", "measured (control)", "cmd_vel", "cmd_both (no pots)"]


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
        print(f"[NOENC] no such checkpoint: {ckpt}")
        return 1

    G = len(NAMES)
    _mod, _cls = gym.spec(args_cli.task).kwargs["env_cfg_entry_point"].split(":")
    cfg = getattr(importlib.import_module(_mod), _cls)()
    if getattr(cfg, "drop_joint_obs", False):
        print("[NOENC] this task already drops the joint blocks -- there is nothing to substitute.")
        return 2
    if int(cfg.observation_space) != 72 or POS_BASE + 2 * len(CTRL_JOINT_NAMES) != 44:
        print(f"[NOENC] observation layout changed (width {cfg.observation_space}); fix POS_BASE/VEL_BASE")
        return 2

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
    n_ctrl = len(CTRL_JOINT_NAMES)
    grp = torch.arange(N, device=dev) % G
    dt = float(cfg.sim.dt) * int(cfg.decimation)

    pos_sl = slice(POS_BASE, POS_BASE + n_ctrl)
    vel_sl = slice(VEL_BASE, VEL_BASE + n_ctrl)
    m_meas = (grp == 1).unsqueeze(1)
    m_cvel = (grp == 2).unsqueeze(1)
    m_both = (grp == 3).unsqueeze(1)

    print(f"[NOENC] checkpoint {ckpt.name} (iteration {it}), push pinned at {scale:.4f}")
    print(f"[NOENC] {N} envs, {N // G} per group; control dt {dt * 1e3:.1f} ms")
    print(f"[NOENC] substitute = _processed_joint_pos (the EMA'd, transport-delayed command chain),")
    print(f"[NOENC] velocity differenced from it over one control step -- what the firmware has free")
    print(f"[NOENC] groups: {NAMES}\n")

    W = int(cfg.push_recovery_window_steps)
    ev_on = torch.zeros(N, dtype=torch.bool, device=dev)
    ev_t = torch.zeros(N, dtype=torch.long, device=dev)
    ev_dv = torch.zeros(N, device=dev)
    recs = []
    n_timeout = 0
    prev_cmd = e._processed_joint_pos.clone()

    def close(mask, survived: bool):
        for i in mask.nonzero(as_tuple=False).flatten().tolist():
            recs.append((int(grp[i]), float(ev_dv[i]), survived))

    obs = wrapped.get_observations()
    with torch.inference_mode():
        for _ in range(args_cli.steps):
            cmd = e._processed_joint_pos
            cmd_rel = cmd - e._default_ctrl_joint_pos
            cmd_vel = (cmd - prev_cmd) / dt
            meas_rel = e.robot.data.joint_pos[:, e._ctrl_dof_idx] - e._default_ctrl_joint_pos
            meas_vel = e.robot.data.joint_vel[:, e._ctrl_dof_idx]

            o = obs if isinstance(obs, torch.Tensor) else obs["policy"]
            # g1: refill with the MEASURED state -- must reproduce g0 (this is the machinery check)
            o[:, pos_sl] = torch.where(m_meas, meas_rel, o[:, pos_sl])
            o[:, vel_sl] = torch.where(m_meas, meas_vel, o[:, vel_sl])
            # g2: velocity from the command chain, position still measured
            o[:, vel_sl] = torch.where(m_cvel, cmd_vel, o[:, vel_sl])
            # g3: both from the command chain -- the pot-less robot
            o[:, pos_sl] = torch.where(m_both, cmd_rel, o[:, pos_sl])
            o[:, vel_sl] = torch.where(m_both, cmd_vel, o[:, vel_sl])

            a = policy(obs)
            prev_cmd = cmd.clone()
            obs, _, dones, _ = wrapped.step(a)
            dones = dones.to(dev).bool().flatten()
            term = e.reset_terminated.to(dev).bool().flatten()
            tout = dones & ~term
            if dones.any():                     # a reset restarts the command chain from default
                prev_cmd[dones] = e._default_ctrl_joint_pos[dones] \
                    if e._default_ctrl_joint_pos.dim() == 2 else e._default_ctrl_joint_pos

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
    print(f"\n[NOENC] {len(recs)} closed push events ({'/'.join(str(x) for x in per)} per group), "
          f"{n_timeout} discarded to episode timeout, {int(ev_on.sum())} still open")

    b = args_cli.bin
    bins = sorted({round(round(r[1] / b) * b, 3) for r in recs})
    print(f"\n{'dv':>6s} | " + " | ".join(f"{x:>19s}" for x in NAMES))
    print(f"{'':>6s} | " + " | ".join(f"{'surv%':>8s} {'n':>10s}" for _ in NAMES))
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
    alls = []
    for g in range(G):
        sel = [r for r in recs if r[0] == g]
        v = 100 * sum(1 for r in sel if r[2]) / max(1, len(sel))
        alls.append(v)
        row += f" {v:8.1f} {len(sel):10d} |"
    print(row)

    print()
    if abs(alls[1] - alls[0]) > 2.0:
        print(f"[NOENC] *** THE CONTROL FAILED: 'measured' reads {alls[1]:.1f} % against baseline's "
              f"{alls[0]:.1f} %.")
        print("        The substitution machinery itself is wrong -- wrong slice, wrong sign, or the")
        print("        reset is not clearing the command history. EVERY OTHER ROW IS MEANINGLESS.")
        return 4
    print(f"[NOENC] control OK: 'measured' {alls[1]:.1f} % against baseline {alls[0]:.1f} %.")
    drop = alls[0] - alls[3]
    if drop < 5.0:
        print(f"[NOENC] VERDICT: the no-pot robot loses only {drop:.1f} points. The potentiometers are")
        print("        NOT load-bearing for standing. The taps could come off, and the deployed")
        print("        controller could stop publishing those 32 slots TODAY -- no training needed.")
    elif drop < 25.0:
        print(f"[NOENC] VERDICT: {drop:.1f} points lost. Real but not a collapse. A from-scratch")
        print("        policy that never had the inputs would very likely close most of that, since")
        print("        it would not have learned to depend on them. Train it.")
    else:
        print(f"[NOENC] VERDICT: {drop:.1f} points lost -- a collapse, as Track 1 saw for walking.")
        print("        This says nothing about whether TRAINING without the pots works; it says the")
        print("        champion leans on them hard. The from-scratch run is the only way to ask.")
    return 0


if __name__ == "__main__":
    code = main()
    simulation_app.close()
    raise SystemExit(code)
