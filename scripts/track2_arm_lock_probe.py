#!/usr/bin/env python3
"""Does LOCKING the four arm servos at deploy cost anything? Measured, not argued.

Item 2 of the handoff proposed holding the arms at the DEFAULT pose on the robot, on the reasoning
that the champion's arm joints read p10 = median = p90 and are therefore "pinned, not used
dynamically, so holding them at the default pose removes a static offset, not a function".

Two things that reasoning does not account for, both found from the URDF on 2026-08-09:

  1. **The static offset is not free.** The champion's +735.9 mrad right-shoulder swing carries the
     whole-body CoM +3.00 mm FORWARD, and the robot's default CoM is already 7.9 mm REAR of the
     support polygon's centre (the battery is 70 g of 356 g and sits at x = -28.5 mm). Locking at
     default therefore SHRINKS the worst-case fore-aft margin 28.3 -> 25.3 mm. In the currency this
     project killed "stand taller" with (+2.8 ms), that is -6.0 ms at a 0.5 m/s push.
  2. **The policy READS the arm joints.** `_get_observations` builds `joint_pos_rel` over
     `_ctrl_dof_idx`, all sixteen controlled joints, arms included. A locked arm that disagrees with
     the commanded arm feeds the policy a constant lie on that channel -- 736 mrad of one, where
     the encoder noise it was trained against is a few tens.

Neither is a reason not to lock. Both are reasons to measure WHICH pose to lock at, which is what
this does: three lock modes run SIMULTANEOUSLY as three groups of environments inside one Isaac
app, so they see the same policy, the same physics and the same push distribution, and they are
compared BINNED BY dv exactly as `compare4.sh` compares the latency ablations.

  group 0  free      the policy's own arm actions pass through  <- the control
  group 1  default   arm actions forced to 0     = the handoff's proposal
  group 2  mirror    both shoulders at the champion's swing, mirrored (q_l = -q_r, s = +1 from
                     ARM_MIRROR_PAIRS, confirmed kinematically to 0.000 mm)

Group 0 is the control and it is not optional: without it a difference between "default" and
"mirror" cannot be told apart from the probe's own noise. (A/B with no control has already produced
one backwards conclusion on this project -- the SwapRoll test of 2026-08-08.)

The reported quantity is SURVIVAL PER PUSH EVENT, binned by the planar |dv| actually applied: of
the pushes that landed on a live robot, what fraction did not terminate within
`push_recovery_window_steps`. That is the same quantity the dose-response table is built from, so
the answer lands in millimetres-of-margin AND in the survival units the latency work already uses.

  python -u scripts/track2_arm_lock_probe.py --checkpoint logs/.../model_3749.pt \
      --task PLEN-Track2-Stand-RealLat-v0 --headless --num_envs 384
"""

"""Launch Isaac Sim Simulator first."""

import argparse
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--task", type=str, default="PLEN-Track2-Stand-v0")
parser.add_argument("--num_envs", type=int, default=384, help="split three ways; keep it a multiple of 3")
parser.add_argument("--steps", type=int, default=4000)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--push_scale", type=float, default=-1.0, help="-1 = the checkpoint's own trained ceiling")
parser.add_argument("--force", action="store_true", help="allow push_scale above the trained ceiling (D15)")
parser.add_argument("--bin", type=float, default=0.04, help="dv bin width [m/s]")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import PLEN_ISSAC.tasks  # noqa: F401, E402
from PLEN_ISSAC.tasks.direct.plen_track2.agents.rsl_rl_ppo_cfg import PPORunnerCfg  # noqa: E402
from PLEN_ISSAC.tasks.direct.plen_track2.plen_track2_env_cfg import (  # noqa: E402
    ARM_JOINT_NAMES,
    CTRL_JOINT_NAMES,
)
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

_PIN_ITERS = 1.0e12

# Champion (2026-08-08_05-11-23/model_3749) arm medians in rad off default, from
# logs/stages/2026-08-08_lean_fix/arm_new.log. Only the right shoulder PITCH matters to the CoM
# (+2.969 mm of the +2.996 mm total); the rest are carried so "mirror" is a real pose, not a sketch.
SWING = 0.7359          # torso_r_shoulder, rad off default
ABDUCT = -0.1245        # r_shoulder_rs_servo, rad off default


def env_cfg_for(task: str):
    """Build the cfg the TASK registers -- the Stand variants differ only in transport delay, and
    instantiating the base class would measure every ablation at full latency."""
    import importlib
    mod, cls = gym.spec(task).kwargs["env_cfg_entry_point"].split(":")
    return getattr(importlib.import_module(mod), cls)()


def main() -> int:
    ckpt = Path(args_cli.checkpoint).resolve()
    cfg = env_cfg_for(args_cli.task)
    if not hasattr(cfg, "push_curriculum_start"):
        print(f"[ARMLOCK] REFUSED: {args_cli.task} is not a Stand-family task.")
        return 2
    td = tuple(cfg.hifi.transport_delay_range_ms)
    print(f"[ARMLOCK] cfg {type(cfg).__name__}   transport_delay_range_ms {td[0]:.1f}-{td[1]:.1f} ms")

    # the D15 rule in code: never probe above the dv this checkpoint was trained at
    import re
    m = re.search(r"model_(\d+)\.pt$", ckpt.name)
    it = int(m.group(1)) if m else None
    start = float(cfg.push_curriculum_start)
    ceiling = (start + (1.0 - start) * min(1.0, (it or 0) / float(cfg.push_curriculum_iters))) if it else 1.0
    scale = args_cli.push_scale if args_cli.push_scale >= 0.0 else ceiling
    if scale > ceiling + 1e-9 and not args_cli.force:
        print(f"[ARMLOCK] REFUSED: push_scale {scale:.4f} > trained ceiling {ceiling:.4f} (D15 rule).")
        return 2
    print(f"[ARMLOCK] checkpoint iter {it}   push_scale {scale:.4f} (ceiling {ceiling:.4f})")

    n = args_cli.num_envs - (args_cli.num_envs % 3)
    if n != args_cli.num_envs:
        print(f"[ARMLOCK] num_envs {args_cli.num_envs} is not a multiple of 3; using {n}")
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

    # -- the arm slots inside the 16-wide action vector, resolved by NAME (legs first by
    #    construction, but resolving by name is what survives a reordering).
    arm_slots = torch.tensor([CTRL_JOINT_NAMES.index(x) for x in ARM_JOINT_NAMES],
                             dtype=torch.long, device=dev)
    s_arm = float(cfg.action_scale_arms)
    # action = desired offset / action_scale_arms, because target = default + scale * action.
    LOCKS = {
        "default": torch.tensor([0.0, 0.0, 0.0, 0.0], device=dev) / s_arm,
        # mirror: q_l = -q_r on both pairs (ARM_MIRROR_PAIRS sign s = +1)
        "mirror": torch.tensor([+SWING, +ABDUCT, -SWING, -ABDUCT], device=dev) / s_arm,
    }
    grp = torch.arange(N, device=dev) % 3          # 0 free, 1 default, 2 mirror
    names = ["free (control)", "default lock", "mirror lock"]
    print(f"[ARMLOCK] {N} envs, {int((grp == 0).sum())} per group; action_scale_arms {s_arm}")
    print(f"[ARMLOCK] arm action slots {arm_slots.tolist()} = {ARM_JOINT_NAMES}")
    for k, v in LOCKS.items():
        print(f"[ARMLOCK]   {k:8s} action {[round(float(x), 3) for x in v]}"
              f"  = {[round(float(x) * s_arm, 4) for x in v]} rad off default")

    m_def = grp == 1
    m_mir = grp == 2

    # -- per-push-event bookkeeping. A push "survives" if the episode does not terminate within
    #    `push_recovery_window_steps` of it. Events still open when the rollout ends are DISCARDED,
    #    not counted as survivals: an unfinished window is not a survived one.
    W = int(cfg.push_recovery_window_steps)
    ev_on = torch.zeros(N, dtype=torch.bool, device=dev)
    ev_t = torch.zeros(N, dtype=torch.long, device=dev)
    ev_dv = torch.zeros(N, device=dev)
    recs = []          # (group, dv, survived)
    n_timeout = 0      # events cut short by the episode-length limit -- discarded, not failed

    def close(mask, survived: bool):
        idx = mask.nonzero(as_tuple=False).flatten()
        for i in idx.tolist():
            recs.append((int(grp[i]), float(ev_dv[i]), survived))

    rows = torch.arange(N, device=dev)
    obs = wrapped.get_observations()
    with torch.inference_mode():
        for _ in range(args_cli.steps):
            a = policy(obs)
            # THE OVERRIDE. Applied to the ACTION, i.e. upstream of quantization, transport delay
            # and the servo model, so a locked arm still pays the same command path a real one
            # does -- and the policy still READS the resulting joint position in its observation,
            # which is the whole point (see the module docstring, reason 2).
            if m_def.any():
                a[rows[m_def][:, None], arm_slots] = LOCKS["default"]
            if m_mir.any():
                a[rows[m_mir][:, None], arm_slots] = LOCKS["mirror"]
            obs, _, dones, _ = wrapped.step(a)
            dones = dones.to(dev).bool().flatten()
            # A TIMEOUT IS NOT A FALL. `dones` is termination OR episode-length limit; counting a
            # timeout as a failed recovery would penalise exactly the policies that stay alive
            # longest, which is backwards.
            term = e.reset_terminated.to(dev).bool().flatten()
            tout = dones & ~term

            # -- 1. an open event whose episode TERMINATED inside the window: a FAILURE
            died = ev_on & term
            if died.any():
                close(died, False)
                ev_on = ev_on & ~died
            # -- 1b. an open event cut short by a timeout: no verdict, discard it
            cut = ev_on & tout
            if cut.any():
                n_timeout += int(cut.sum())
                ev_on = ev_on & ~cut

            # -- 2. an open event that reached the full window alive: a SURVIVAL
            ev_t = torch.where(ev_on, ev_t + 1, ev_t)
            fin = ev_on & (ev_t >= W)
            if fin.any():
                close(fin, True)
                ev_on = ev_on & ~fin

            # -- 3. new impulses. `_push_window_left` equals its maximum only on the landing step.
            fresh = (e._push_window_left >= cfg.push_recovery_window_steps) & ~dones
            if fresh.any():
                mag = e._push_force_b[:, :2].norm(dim=1)
                ok = fresh & (mag > 1e-6)
                # a push landing on an already-open window truncates it; drop it rather than
                # attribute the outcome to either push
                ev_on = ev_on & ~(ok & ev_on)
                ev_on = ev_on | ok
                ev_t = torch.where(ok, torch.zeros_like(ev_t), ev_t)
                ev_dv = torch.where(ok, mag, ev_dv)

    print(f"\n[ARMLOCK] {len(recs)} closed push events "
          f"({sum(1 for r in recs if r[0] == 0)}/{sum(1 for r in recs if r[0] == 1)}/"
          f"{sum(1 for r in recs if r[0] == 2)} per group), "
          f"{n_timeout} discarded to episode timeout, {int(ev_on.sum())} still open at the end")

    # -- survival binned by dv. Binning is not cosmetic: the groups do not receive identical
    #    pushes, and survival falls steeply with dv, so an unbinned mean compares two different
    #    push distributions.
    b = args_cli.bin
    bins = sorted({round(round(r[1] / b) * b, 3) for r in recs})
    print(f"\n{'dv':>6s} | " + " | ".join(f"{x:>18s}" for x in names))
    print(f"{'':>6s} | " + " | ".join(f"{'surv%':>8s} {'n':>9s}" for _ in names))
    print("-" * 7 + "+" + "+".join(["-" * 20] * 3))
    tot = [[0, 0] for _ in range(3)]
    for d in bins:
        row = []
        for g in range(3):
            sel = [r for r in recs if r[0] == g and round(round(r[1] / b) * b, 3) == d]
            if not sel:
                row.append(f"{'--':>8s} {'--':>9s}")
                continue
            s = sum(1 for r in sel if r[2])
            row.append(f"{100.0 * s / len(sel):8.1f} {len(sel):9d}")
            tot[g][0] += s
            tot[g][1] += len(sel)
        print(f"{d:6.2f} | " + " | ".join(row))
    print("-" * 7 + "+" + "+".join(["-" * 20] * 3))
    print(f"{'all':>6s} | " + " | ".join(
        f"{(100.0 * t[0] / t[1] if t[1] else float('nan')):8.1f} {t[1]:9d}" for t in tot))
    print("\n  The 'all' row mixes dv distributions and is printed only as a sanity total.")
    print("  READ THE BINS. A lock that costs margin should lose to the control at HIGH dv first,")
    print("  because that is where the CoM has to travel the whole margin before the foot plants.")

    # -- where the arms actually ended up: a lock is only a lock if the servo can hold it
    jn = list(e.robot.data.joint_names)
    ai = torch.tensor([jn.index(x) for x in ARM_JOINT_NAMES], device=dev)
    q = e.robot.data.joint_pos[:, ai] - e.robot.data.default_joint_pos[:, ai]
    print("\n=== DID THE LOCK HOLD? arm joint position, mrad off default, final step ===")
    for g, nm in enumerate(names):
        v = q[grp == g]
        print(f"  {nm:16s} " + "  ".join(
            f"{ARM_JOINT_NAMES[k]}={float(v[:, k].median()) * 1000:+8.1f}" for k in range(4)))
    print("  A commanded lock the servo cannot hold is not the deploy condition it stands in for.")

    wrapped.close()
    return 0


if __name__ == "__main__":
    rc = main()
    simulation_app.close()
    raise SystemExit(rc)
