"""Does `com_displacement` ACCUMULATE across episode resets?

`randomize_com_and_track` (and the stock `isaaclab.envs.mdp.events.randomize_rigid_body_com` it
copies) reads the CURRENT centre of mass and adds the sample to it:

    coms = asset.root_physx_view.get_coms().clone()
    coms[env_ids[:, None], body_ids, :3] += rand_samples
    asset.root_physx_view.set_coms(coms, env_ids)

Nothing in IsaacLab ever writes the CoM back to its default -- `set_coms` appears in exactly one
place, that event.  Its sibling `randomize_rigid_body_mass` is careful about this and restores
`asset.data.default_mass` before applying its operation; the CoM one has no such step, and its own
docstring says "recommended to use this function only during the initialization of the
environment".  It is used here at `mode="reset"`.

If that reading is right, every reset stacks another sample on the last, so the CoM performs a
RANDOM WALK whose spread grows with the number of resets an environment has had -- and a policy
that falls often gets a worse robot each time it falls, which is a positive feedback loop.

This probe settles it by measurement rather than by reading: pin the event at a known offset, reset
repeatedly, and print the torso's actual CoM each time.  Expected under the two hypotheses:

    accumulating      x grows by the pinned step on every reset
    not accumulating  x is the same value after every reset

Run:
  python -u scripts/track2_com_drift_probe.py --task PLEN-Track3-Stand-Mass-v0 \
    --num_envs 4 --resets 6 --com 0.01 0 0 --headless
"""

"""Launch Isaac Sim Simulator first."""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", type=str, default="PLEN-Track3-Stand-Mass-v0")
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--resets", type=int, default=6)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--com", type=float, nargs=3, default=[0.01, 0.0, 0.0],
                    metavar=("X", "Y", "Z"),
                    help="PIN the event at this offset so the drift is unambiguous. Use 'none' "
                         "semantics by passing the task's own range instead via --randomised.")
parser.add_argument("--randomised", action="store_true",
                    help="leave the event randomised instead of pinning it, to show the spread a "
                         "real training run actually sees")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import importlib  # noqa: E402

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import PLEN_ISSAC.tasks  # noqa: F401,E402


def main() -> int:
    _mod, _cls = gym.spec(args_cli.task).kwargs["env_cfg_entry_point"].split(":")
    cfg = getattr(importlib.import_module(_mod), _cls)()
    cfg.scene.num_envs = args_cli.num_envs
    cfg.sim.device = args_cli.device
    cfg.seed = args_cli.seed

    rng = dict(cfg.events.com_displacement.params["com_range"])
    if args_cli.randomised:
        print(f"[DRIFT] event LEFT RANDOMISED over x{rng['x']} y{rng['y']} z{rng['z']}")
        step = None
    else:
        cx, cy, cz = (float(v) for v in args_cli.com)
        cfg.events.com_displacement.params["com_range"] = {
            "x": (cx, cx), "y": (cy, cy), "z": (cz, cz)}
        print(f"[DRIFT] event PINNED at x={cx} y={cy} z={cz} m (was x{rng['x']})")
        step = cx

    bodies = cfg.events.com_displacement.params["asset_cfg"].body_names
    print(f"[DRIFT] task {args_cli.task}   event moves {bodies}")

    env = gym.make(args_cli.task, cfg=cfg)
    u = env.unwrapped
    robot = u.scene["robot"]
    names = robot.body_names
    tracked = [n for n in (bodies if isinstance(bodies, list) else [bodies]) if n in names]
    idx = [names.index(n) for n in tracked]

    def read() -> torch.Tensor:
        # (num_envs, num_bodies, 7) -> x of the tracked bodies, in metres
        return robot.root_physx_view.get_coms().clone()[:, idx, 0]

    base = read()
    print(f"\n[DRIFT] CoM x of {tracked} BEFORE any reset, per env (m):")
    print(f"        {base.cpu().numpy()}")

    print(f"\n[DRIFT] after each full reset (env 0, metres, and the change since the last row):")
    prev = base[0].clone()
    for i in range(args_cli.resets):
        env.reset()
        now = read()[0]
        d = (now - prev)
        print(f"  reset {i + 1:>2}   x = {[round(float(v), 6) for v in now]}"
              f"   delta = {[round(float(v), 6) for v in d]}")
        prev = now.clone()

    final = read()
    total = final - base
    print(f"\n[DRIFT] total change over {args_cli.resets} resets, all envs (mm):")
    print(f"        {(total * 1000).cpu().numpy()}")

    if step is not None:
        expect_acc = step * args_cli.resets * 1000
        got = float(total[0, 0]) * 1000
        print(f"\n[DRIFT] env 0, first tracked body:")
        print(f"        pinned step        {step * 1000:+.3f} mm per reset")
        print(f"        ACCUMULATING would give   {expect_acc:+.3f} mm after {args_cli.resets} resets")
        print(f"        IDEMPOTENT would give     {step * 1000:+.3f} mm regardless of reset count")
        print(f"        MEASURED                  {got:+.3f} mm")
        if abs(got - expect_acc) < abs(got - step * 1000):
            print("\n[DRIFT] VERDICT: THE OFFSET ACCUMULATES. Every reset stacks another sample.")
        else:
            print("\n[DRIFT] VERDICT: idempotent -- the offset does NOT accumulate.")

    env.close()
    return 0


if __name__ == "__main__":
    code = main()
    simulation_app.close()
    raise SystemExit(code)
