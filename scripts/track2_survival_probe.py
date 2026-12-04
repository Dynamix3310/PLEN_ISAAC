#!/usr/bin/env python3
"""Push-survival vs dv for ONE checkpoint on ITS OWN task. The cross-observation-width comparator.

WHY THIS EXISTS. Track 3 (`PLEN-Track3-Stand-NoPot-v0`, observation 40) and the Track 2 control
(`PLEN-Track2-Stand-RealLat-v0`, observation 72) cannot share an Isaac app -- the widths differ, so
the usual trick of running every arm as a group inside one process is unavailable. This runs one
checkpoint on one task and prints the same dv-binned survival table the group probes print, so two
separate runs can be laid side by side.

That is a WEAKER design than a single multi-group app and the difference matters: the two runs get
different push draws and different physics seeds. Mitigations, both of which the group probes get
for free and this one has to buy:

  * the push curriculum is PINNED (from the checkpoint's own iteration, exactly as the group probes
    do), so neither run drifts up its curriculum during the measurement;
  * survival is binned by the MEASURED impulse dv rather than reported as one number, so a run that
    happened to draw harder pushes is not penalised for it;
  * `--seed` is applied to both runs identically.

Two runs are still two samples. Read a 2-point difference as noise and a 20-point difference as
real; anything between wants more steps.

Usage:

  python -u scripts/track2_survival_probe.py --headless --num_envs 4000 --steps 3000 \
      --task PLEN-Track3-Stand-NoPot-v0 --checkpoint .../model_2500.pt
"""

"""Launch Isaac Sim Simulator first."""

import argparse
import re
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--task", type=str, required=True)
parser.add_argument("--num_envs", type=int, default=4000)
parser.add_argument("--steps", type=int, default=3000)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--bin", type=float, default=0.07)
parser.add_argument(
    "--by_dir", action="store_true", default=False,
    help="ALSO split survival by the push's DIRECTION in the body frame. Added 2026-09-07 after "
         "the operator pointed out that a wide stance widens the LATERAL support polygon and does "
         "nothing fore-aft, so one pooled number hides the case that needs the catch step. The "
         "existing tables are printed unchanged, so archived comparisons stay valid.",
)
parser.add_argument("--pin_scale", type=float, default=-1.0,
                    help="push curriculum scale to pin at. <0 derives it from the checkpoint's "
                         "iteration, which is what the group probes do. Set it EXPLICITLY and "
                         "identically when comparing checkpoints from different runs.")
parser.add_argument("--friction", type=float, nargs=2, default=None, metavar=("STATIC", "DYNAMIC"),
                    help="PIN the ground friction instead of randomising it over the training "
                         "range (static 0.4-1.0, dynamic 0.3-0.9). PETG soles on a typical floor "
                         "measure roughly 0.3-0.45 static, i.e. AT OR BELOW the bottom of what the "
                         "policy ever trained on -- a distribution violation, not a hard sample. "
                         "Pinning both to a single value removes the randomisation entirely, so "
                         "the number this produces is survival at exactly that friction.")
parser.add_argument("--window", type=int, default=0,
                    help="policy steps to watch after each push before calling it survived. "
                         "0 = the task's own push_recovery_window_steps, which is 25 -- a QUARTER "
                         "SECOND. A robot that takes a shove, holds for 250 ms and topples two "
                         "seconds later scores that push as SURVIVED, which is why the headline "
                         "99 %% does not contradict watching it fall in the GUI. Set this to 200 "
                         "for a 2 s verdict, 500 for 5 s.")
parser.add_argument("--com", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"),
                    help="PIN the torso centre-of-mass displacement [m] instead of randomising it "
                         "over the trained +-0.01 m per axis. The battery pack sits on the robot's "
                         "back, and the operator reports it leaning backwards; if that offset is "
                         "more than a centimetre it is outside anything the policy trained on.")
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
        print(f"[SURV] no such checkpoint: {ckpt}")
        return 1

    _mod, _cls = gym.spec(args_cli.task).kwargs["env_cfg_entry_point"].split(":")
    cfg = getattr(importlib.import_module(_mod), _cls)()
    derived, it = trained_ceiling(ckpt, cfg)
    scale = derived if args_cli.pin_scale < 0 else args_cli.pin_scale
    cfg.scene.num_envs = args_cli.num_envs
    cfg.sim.device = args_cli.device
    cfg.seed = args_cli.seed
    cfg.push_curriculum_start = scale
    cfg.push_curriculum_iters = _PIN_ITERS

    if args_cli.friction is not None:
        st, dy = float(args_cli.friction[0]), float(args_cli.friction[1])
        was_s = tuple(cfg.events.physics_material.params["static_friction_range"])
        was_d = tuple(cfg.events.physics_material.params["dynamic_friction_range"])
        cfg.events.physics_material.params["static_friction_range"] = (st, st)
        cfg.events.physics_material.params["dynamic_friction_range"] = (dy, dy)
        print(f"[SURV] *** FRICTION PINNED: static {was_s[0]}-{was_s[1]} -> {st}, "
              f"dynamic {was_d[0]}-{was_d[1]} -> {dy} ***")
        if st < was_s[0] or dy < was_d[0]:
            print("[SURV] *** this is BELOW the trained range. The policy never saw ground this "
                  "slippery, so a survival drop here is a distribution violation, not a "
                  "difficulty setting. ***")

    if args_cli.com is not None:
        cx, cy, cz = (float(v) for v in args_cli.com)
        was = dict(cfg.events.com_displacement.params["com_range"])
        cfg.events.com_displacement.params["com_range"] = {
            "x": (cx, cx), "y": (cy, cy), "z": (cz, cz)}
        print(f"[SURV] *** COM PINNED at x={cx} y={cy} z={cz} m "
              f"(was randomised over x{was['x']} y{was['y']} z{was['z']}) ***")
        if max(abs(cx), abs(cy), abs(cz)) > 0.01 + 1e-9:
            print("[SURV] *** this is OUTSIDE the trained +-0.01 m range. A drop here is a "
                  "distribution violation, not a difficulty setting. ***")

    if args_cli.window > 0:
        was_w = int(cfg.push_recovery_window_steps)
        cfg.push_recovery_window_steps = int(args_cli.window)
        print(f"[SURV] *** recovery window {was_w} -> {args_cli.window} steps "
              f"({was_w / 100.0:.2f} s -> {args_cli.window / 100.0:.2f} s) ***")
        print("[SURV] survival now means 'did not fall within that long of the push', so this "
              "number is NOT comparable with any run at the default 25 steps.")

    agent_cfg = PPORunnerCfg()
    env = gym.make(args_cli.task, cfg=cfg)
    wrapped = RslRlVecEnvWrapper(env, clip_actions=getattr(agent_cfg, "clip_actions", None))
    runner = OnPolicyRunner(wrapped, agent_cfg.to_dict(), log_dir=None, device=args_cli.device)
    runner.load(str(ckpt))
    policy = runner.get_inference_policy(device=wrapped.unwrapped.device)

    e = wrapped.unwrapped
    dev = e.device
    N = e.num_envs
    print(f"[SURV] task {args_cli.task}   obs {cfg.observation_space}  state {cfg.state_space}")
    print(f"[SURV] checkpoint {ckpt.name} (iteration {it}), push pinned at {scale:.4f}"
          f"{' (derived)' if args_cli.pin_scale < 0 else ' (explicit)'}")
    print(f"[SURV] {N} envs, {args_cli.steps} steps, seed {args_cli.seed}\n")

    W = int(cfg.push_recovery_window_steps)
    ev_on = torch.zeros(N, dtype=torch.bool, device=dev)
    ev_t = torch.zeros(N, dtype=torch.long, device=dev)
    ev_dv = torch.zeros(N, device=dev)
    ev_fx = torch.zeros(N, device=dev)   # body-frame x component of the impulse (fore/aft)
    ev_fy = torch.zeros(N, device=dev)   # body-frame y component (lateral)
    recs = []
    n_timeout = 0

    def close(mask, survived: bool):
        for i in mask.nonzero(as_tuple=False).flatten().tolist():
            recs.append((float(ev_dv[i]), survived, float(ev_fx[i]), float(ev_fy[i])))

    obs = wrapped.get_observations()
    with torch.inference_mode():
        for _ in range(args_cli.steps):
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
                ev_fx = torch.where(ok, e._push_force_b[:, 0], ev_fx)
                ev_fy = torch.where(ok, e._push_force_b[:, 1], ev_fy)

    print(f"[SURV] {len(recs)} closed push events, {n_timeout} discarded to episode timeout, "
          f"{int(ev_on.sum())} still open")

    b = args_cli.bin
    bins = sorted({round(round(r[0] / b) * b, 3) for r in recs})
    print(f"\n{'dv':>6s} | {'surv%':>8s} {'n':>10s}")
    print("-" * 7 + "+" + "-" * 20)
    for x in bins:
        sel = [r for r in recs if abs(round(r[0] / b) * b - x) < 1e-6]
        print(f"{x:6.2f} | {100 * sum(1 for r in sel if r[1]) / max(1, len(sel)):8.1f} {len(sel):10d}")
    print("-" * 7 + "+" + "-" * 20)
    low = [r for r in recs if r[0] <= 0.28]
    print(f"{'ALL':>6s} | {100 * sum(1 for r in recs if r[1]) / max(1, len(recs)):8.1f} {len(recs):10d}")
    print(f"{'dv<=.28':>6s}| {100 * sum(1 for r in low if r[1]) / max(1, len(low)):8.1f} {len(low):10d}"
          "     <- the band that matters: the real robot falls with NO push at all")

    if args_cli.by_dir:
        # WHY THIS EXISTS. A wider stance widens the support polygon SIDEWAYS and leaves the
        # fore-aft depth exactly as it was -- that is set by the 62.9 mm sole length, which no
        # stance change touches. Pooling every direction into one survival number therefore hides
        # the only case that still needs a catch step. Geometry, on the 2026-09-07 wide checkpoint:
        #
        #     lateral   half-width 80.4 mm  ->  0.702 m/s absorbed without stepping
        #     forward   half-depth 41.2 mm  ->  0.360
        #     backward  half-depth 21.6 mm  ->  0.189   (the CoM sits 9.76 mm behind sole centre)
        #
        # so a dv 0.25 push has to be caught if it points backwards and can be absorbed if it
        # points sideways, and one pooled percentage cannot tell those apart.
        def table(title, sel):
            if not sel:
                print(f"  {title:<26s}      --        0")
                return
            low_s = [r for r in sel if r[0] <= 0.28]
            lo = (f"{100 * sum(1 for r in low_s if r[1]) / len(low_s):8.1f}" if low_s else "      --")
            print(f"  {title:<26s} {100 * sum(1 for r in sel if r[1]) / len(sel):8.1f} {len(sel):8d}"
                  f"   {lo} {len(low_s):8d}")

        print("\n=== SPLIT BY PUSH DIRECTION (body frame) ===")
        print(f"  {'':<26s} {'surv% ALL':>8s} {'n':>8s}   {'dv<=.28':>8s} {'n':>8s}")
        table("lateral-dominant |y|>|x|", [r for r in recs if abs(r[3]) > abs(r[2])])
        table("fore-aft-dominant |x|>|y|", [r for r in recs if abs(r[2]) >= abs(r[3])])
        print()
        table("  pushed LEFT   (+y)", [r for r in recs if abs(r[3]) > abs(r[2]) and r[3] > 0])
        table("  pushed RIGHT  (-y)", [r for r in recs if abs(r[3]) > abs(r[2]) and r[3] < 0])
        table("  pushed FORWARD(+x)", [r for r in recs if abs(r[2]) >= abs(r[3]) and r[2] > 0])
        table("  pushed BACK   (-x)", [r for r in recs if abs(r[2]) >= abs(r[3]) and r[2] < 0])
        print("\n  READ IT LIKE THIS: if the lateral rows are far above the fore-aft rows, the")
        print("  stance is doing the work and the catch step is only being exercised fore-aft.")
        print("  A wider stance cannot move the fore-aft rows -- only sole LENGTH or the CoM can.")
    return 0


if __name__ == "__main__":
    code = main()
    simulation_app.close()
    raise SystemExit(code)
