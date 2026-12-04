#!/usr/bin/env python3
"""Do the FOUR measured defects, run TOGETHER, stop the champion standing? Nobody has ever tried.

WHY THIS EXISTS. Four separate defects have been measured on the real robot and each has been priced
ALONE, in simulation, against a clean control. Each costs a few survival points and none of them
explains a robot that cannot stand at all:

```
  servo lurch      6.56 rad/s for 30 ms, 4/s per joint        97.5 % vs 99.7 % control  (2026-08-12)
  pot glitch       a false reading, faster than the joint can move                      (2026-08-11)
  backlash         joints wander 8.0-20.7 deg = 4-11x the bench 0.033 rad               (2026-08-11)
  rest tremor      per-joint sigma 0.0166-0.0466 rad against a sim that has ~none       (2026-08-11)
```

The obvious question nobody has answered is whether they are ADDITIVE or whether the combination
falls off a cliff. This runs all four simultaneously, in one Isaac app, on one policy and one
physics, against a clean control, with survival binned by dv.

GROUPS

```
  g0  clean control                    backlash x1 bench, nothing else
  g1  lurch only, 4/s                  cross-check: must reproduce 2026-08-12's 97.5 %
  g2  ALL FOUR at the measured level   lurch 4/s, glitch 0.2/s @ 6 deg, backlash x4, tremor 0.0166
  g3  ALL FOUR at the high end         lurch 6/s, glitch 0.5/s @ 8 deg, backlash x8, tremor 0.0466
  g4  all but the lurch, measured      leave-one-out, so the lurch's share is attributable
```

g1 exists so a harness bug shows up as a disagreement with a published number rather than as a new
finding. g4 exists because "the combination is worse" is only useful if you can say what is carrying
it.

WHAT IS INJECTED, AND WHERE

* **lurch** on the ACTION, so the joint physically moves and the servo model has to recover: full
  bench slew in a random direction for 3 control steps, then released.
* **tremor** on the ACTION, so the servo hunts, which is what the real one does.
* **pot glitch** on the OBSERVATION, both the position slot and the velocity slot that differencing
  it produces. It is a false READING; the joint does not move.
* **backlash** by overwriting `_deadband_rad` every step (the env re-draws it on reset).

TAPPED JOINTS ONLY. The operator's 10-vs-6 observation is the whole basis of the lurch mechanism:
the ten servos with a potentiometer tap shake, the four arms and BOTH HIP YAWS do not. So the lurch
and the glitch fire on the ten tapped leg joints only -- `rb_servo_r_hip` and `lb_servo_l_hip` are
excluded. (`track2_lurch_probe.py` fired on all twelve; this is the corrected version, and it makes
g1 a slightly weaker dose than the 2026-08-12 table, which is the honest direction for a cross-check.)

WHERE THE GLITCH NUMBERS COME FROM. Measured from the board's own post-repair `adc` captures
(`accept_ch11_2026-08-12.jsonl`, `after_adc.jsonl`, 15 s each at ~90 Hz, holdpose):

```
  |step| >= 259 counts (3.6 deg)     0.07 - 0.53 per second per channel   -> 0.2/s measured, 0.5/s high
  largest single step                265 - 527 counts = 3.7 - 7.4 deg     -> 6 deg measured, 8 deg high
```

HONEST LIMITS, stated so nobody over-reads the table:

* Overwriting `_deadband_rad` switches OFF the env's per-env randomisation of the slop for every
  group, control included. g0 is therefore "x1 bench, deterministic", not "as trained".
* A bigger deadband is not the same physical thing as a joint being shoved by its neighbour's
  inertia. It is the closest knob the model has.
* The tremor is applied to all twelve leg joints (as `track2_tremor_probe.py` does) rather than to
  the ten tapped ones, because the 0.0166-0.0466 rad figure was read off the joints as a set.
* The joints fire their lurches and glitches INDEPENDENTLY. On the robot the mux scans them in a
  fixed order, so real events may be correlated in time. Untested either way.

Nothing here touches the env, so no checkpoint and no other probe changes meaning.

Usage:

  python -u scripts/track2_combined_defect_probe.py --headless --num_envs 4000 --steps 3000 \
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
from PLEN_ISSAC.tasks.direct.plen_track2.plen_track2_env_cfg import (  # noqa: E402
    CTRL_JOINT_NAMES,
    LEG_JOINT_NAMES,
)

_PIN_ITERS = 1.0e12

# The 72-wide frame: commands 3, torso acc 3, torso gyro 3, gravity 3, then the two 16-wide joint
# blocks. Asserted against the task's own observation width below rather than trusted.
POS_BASE, VEL_BASE = 12, 28

# The two hip yaws have no potentiometer tap and do not shake. Everything else in the leg does.
UNTAPPED = ("rb_servo_r_hip", "lb_servo_l_hip")

# name, lurch/s, glitch/s, glitch_deg, backlash multiple, tremor sigma (rad)
GROUPS = [
    ("clean (control)",   0.0, 0.00, 0.0, 1.0, 0.0000),
    ("lurch only 4/s",    4.0, 0.00, 0.0, 1.0, 0.0000),
    ("ALL FOUR measured", 4.0, 0.20, 6.0, 4.0, 0.0166),
    ("ALL FOUR high",     6.0, 0.50, 8.0, 8.0, 0.0466),
    ("all but lurch",     0.0, 0.20, 6.0, 4.0, 0.0166),
]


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
        print(f"[COMBO] no such checkpoint: {ckpt}")
        return 1

    G = len(GROUPS)
    _mod, _cls = gym.spec(args_cli.task).kwargs["env_cfg_entry_point"].split(":")
    cfg = getattr(importlib.import_module(_mod), _cls)()
    if not cfg.mg90s_hifi:
        print("[COMBO] this task does not run the hi-fi actuator, so there is no backlash to scale")
        return 2
    if int(cfg.observation_space) != 72 or POS_BASE + 2 * len(CTRL_JOINT_NAMES) != 44:
        print(f"[COMBO] observation layout changed (width {cfg.observation_space}); fix POS_BASE/VEL_BASE")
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
    grp = torch.arange(N, device=dev) % G
    n_leg = len(LEG_JOINT_NAMES)
    s_leg = float(cfg.action_scale)
    dt = float(cfg.sim.dt) * int(cfg.decimation)

    tapped = [i for i, nm in enumerate(LEG_JOINT_NAMES) if nm not in UNTAPPED]
    tap_mask = torch.zeros(n_leg, device=dev)
    tap_mask[torch.tensor(tapped, device=dev)] = 1.0
    obs_pos = torch.tensor([POS_BASE + CTRL_JOINT_NAMES.index(LEG_JOINT_NAMES[i]) for i in tapped], device=dev)
    obs_vel = torch.tensor([VEL_BASE + CTRL_JOINT_NAMES.index(LEG_JOINT_NAMES[i]) for i in tapped], device=dev)

    dur = max(1, int(round(args_cli.dur_ms * 1e-3 / dt)))
    step_rad = args_cli.slew * dt
    amp_rad = step_rad * dur

    names = [g[0] for g in GROUPS]
    p_lurch = torch.tensor([g[1] * dt for g in GROUPS], device=dev)[grp].unsqueeze(1)
    p_glitch = torch.tensor([g[2] * dt for g in GROUPS], device=dev)[grp].unsqueeze(1)
    glitch_rad = torch.tensor([g[3] / 57.2958 for g in GROUPS], device=dev)[grp].unsqueeze(1)
    glitch_vel = glitch_rad / dt          # what differencing that jump over one step produces
    lash_mult = torch.tensor([g[4] for g in GROUPS], device=dev)[grp].unsqueeze(1)
    sigma = torch.tensor([g[5] / s_leg for g in GROUPS], device=dev)[grp].unsqueeze(1)
    base_lash = e._bench_backlash.clone()

    print(f"[COMBO] checkpoint {ckpt.name} (iteration {it}), push pinned at {scale:.4f}")
    print(f"[COMBO] {N} envs, {N // G} per group; action_scale {s_leg}, control dt {dt * 1e3:.1f} ms")
    print(f"[COMBO] lurch = {args_cli.slew} rad/s for {dur} steps ({dur * dt * 1e3:.0f} ms) "
          f"= {amp_rad:.3f} rad ({amp_rad * 57.2958:.1f} deg), random sign")
    print(f"[COMBO] tapped joints ({len(tapped)}): {[LEG_JOINT_NAMES[i] for i in tapped]}")
    print(f"[COMBO] bench backlash median {float(base_lash.median()):.4f} rad "
          f"= {float(base_lash.median()) * 57.2958:.2f} deg")
    print(f"\n{'g':>2} {'group':>18} | {'lurch/s':>8} {'glitch/s':>9} {'glitch':>8} "
          f"{'backlash':>9} {'tremor':>8}")
    for g, (nm, lu, gl, gd, bl, tr) in enumerate(GROUPS):
        print(f"{g:2d} {nm:>18} | {lu:8.1f} {gl:9.2f} {gd:7.1f}d {bl:8.1f}x {tr:8.4f}")
    print()

    W = int(cfg.push_recovery_window_steps)
    left = torch.zeros(N, n_leg, dtype=torch.long, device=dev)
    sign = torch.zeros(N, n_leg, device=dev)
    off = torch.zeros(N, n_leg, device=dev)

    ev_on = torch.zeros(N, dtype=torch.bool, device=dev)
    ev_t = torch.zeros(N, dtype=torch.long, device=dev)
    ev_dv = torch.zeros(N, device=dev)
    recs = []
    n_timeout = 0
    n_lurch = torch.zeros(G, device=dev)
    n_glitch = torch.zeros(G, device=dev)

    def close(mask, survived: bool):
        for i in mask.nonzero(as_tuple=False).flatten().tolist():
            recs.append((int(grp[i]), float(ev_dv[i]), survived))

    obs = wrapped.get_observations()
    with torch.inference_mode():
        for _ in range(args_cli.steps):
            # ---- backlash: every step, because the env re-draws it on every reset
            e._deadband_rad[:] = base_lash * lash_mult

            # ---- pot glitch: a FALSE READING on the tapped joints' position and velocity slots
            o = obs if isinstance(obs, torch.Tensor) else obs["policy"]
            hit = torch.rand(N, len(tapped), device=dev) < p_glitch
            if hit.any():
                s = torch.sign(torch.rand(N, len(tapped), device=dev) - 0.5)
                o[:, obs_pos] += hit * s * glitch_rad
                o[:, obs_vel] += hit * s * glitch_vel
                for g in range(G):
                    n_glitch[g] += float(hit[grp == g].sum())

            a = policy(obs)

            # ---- lurch: full slew, random direction, tapped joints only
            idle = left == 0
            fire = idle & (torch.rand(N, n_leg, device=dev) < p_lurch) & (tap_mask > 0)
            if fire.any():
                left = torch.where(fire, torch.full_like(left, dur), left)
                sign = torch.where(fire, torch.sign(torch.rand(N, n_leg, device=dev) - 0.5), sign)
                for g in range(G):
                    n_lurch[g] += float(fire[grp == g].sum())
            active = left > 0
            off = torch.where(active, off + sign * step_rad, torch.zeros_like(off))
            off = off.clamp(-amp_rad, amp_rad)
            left = torch.where(active, left - 1, left)

            # ---- tremor: the servo hunting around its target
            noise = torch.randn(N, n_leg, device=dev) * sigma

            a[:, :n_leg] = a[:, :n_leg] + off / s_leg + noise
            obs, _, dones, _ = wrapped.step(a)
            dones = dones.to(dev).bool().flatten()
            term = e.reset_terminated.to(dev).bool().flatten()
            tout = dones & ~term

            if dones.any():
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
    print(f"\n[COMBO] {len(recs)} closed push events ({'/'.join(str(x) for x in per)} per group), "
          f"{n_timeout} discarded to episode timeout, {int(ev_on.sum())} still open")
    secs = args_cli.steps * dt
    print("[COMBO] events actually fired per group (per joint per second -- check against the table):")
    for g in range(G):
        cnt = max(1, int((grp == g).sum()))
        print(f"          group {g}: lurch {n_lurch[g] / cnt / len(tapped) / secs:5.2f}/s   "
              f"glitch {n_glitch[g] / cnt / len(tapped) / secs:5.2f}/s")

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
