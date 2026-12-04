#!/usr/bin/env python3
"""Knife-edge robustness grid (2026-12-01).

The real robot falls on its FIRST step. In MuJoCo, B passes or fails that step depending on
sub-millimetre details (CoM 1-2 mm, right hip mount 0.5 mm, IMU 1 deg) with no monotonic trend:
the policy has no margin. So rank candidates by how many SMALL perturbations they survive, not by
one nominal run.

Each cell = one perturbation (env knobs in plen_mj.py / sim2sim.py), fitted-to-real servo, delay 1.
Metric per cell: first-step fall rate = start_falls / lives (sim2sim's Isaac protocol restarts any
life that falls before t = 3.5 s, i.e. within 2 s of the walk command -- exactly the real failure),
plus later falls during the remaining walk.

  python scripts/mujoco/knife_grid.py deploy/plen_t4_noarm_ws_B_12046 [--seeds 8] [--jobs 8]
"""
import argparse, json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY = "/home/dynamix/venvs/mj/bin/python"
FIT = dict(SIM2SIM_KV="0.01", SIM2SIM_OMEGA0="3", SIM2SIM_PLAY_SCALE="0.2", SIM2SIM_DB_SCALE="0.3",
           SIM2SIM_DEAD_SCALE="2.0", MUJOCO_GL="egl")
X, Y, DZ, P, R = "SIM2SIM_COM_X_MM", "SIM2SIM_COM_Y_MM", "SIM2SIM_RLEG_DZ_MM", "SIM2SIM_IMU_PITCH_DEG", "SIM2SIM_IMU_ROLL_DEG"
CELLS = {
    "nominal": {},
    "COMx-3": {X: -3}, "COMx-6": {X: -6}, "COMx+3": {X: 3},
    "COMy+2": {Y: 2}, "COMy-2": {Y: -2},
    "Rleg+1": {DZ: 1}, "Rleg-1": {DZ: -1},
    "IMUp+2": {P: 2}, "IMUp-2": {P: -2}, "IMUr+1": {R: 1}, "IMUr-1": {R: -1},
    "x-3,y+2": {X: -3, Y: 2}, "x-3,y-2": {X: -3, Y: -2}, "x-3,R+1": {X: -3, DZ: 1}, "x-3,R-1": {X: -3, DZ: -1},
    "x-3,p-2": {X: -3, P: -2}, "x-3,p-2,y+2": {X: -3, P: -2, Y: 2},
}


def mc_cells(n, seed=0):
    """Monte-Carlo cells: the fixed cells above came out 0 % / 100 % (seeds only change sensor noise,
    so a cell is effectively deterministic). Drawing every knob at random per cell gives a smooth
    pass rate. Same rng seed for every bundle = paired comparison."""
    import random
    rng = random.Random(seed); out = {}
    for i in range(n):
        xs = float(os.environ.get("KNIFE_X_SHIFT", "0"))   # 2026-12-02: e.g. -5 = no 74 g counterweight
        out[f"mc{i:02d}"] = {X: round(rng.uniform(-6, 3) + xs, 2), Y: round(rng.uniform(-2, 2), 2),
                             DZ: round(rng.uniform(-1, 1), 2), P: round(rng.uniform(-2, 2), 2),
                             R: round(rng.uniform(-1, 1), 2)}
    return out


def run(bundle, name, knobs, seeds, out):
    fit = {"MUJOCO_GL": "egl"} if os.environ.get("KNIFE_NOMINAL_SERVO") else FIT   # 2026-12-01: Isaac-nominal servo
    if os.environ.get("KNIFE_FIT_ONLY"):   # e.g. "KV,OMEGA0": only these fitted knobs, the rest nominal
        fit = {"MUJOCO_GL": "egl", **{f"SIM2SIM_{k}": FIT[f"SIM2SIM_{k}"] for k in os.environ["KNIFE_FIT_ONLY"].split(",")}}
    if os.environ.get("KNIFE_OMEGA0"):   # 2026-12-05: loaded-servo test (weaker/slower than the hanging steplat fit)
        fit = {**fit, "SIM2SIM_OMEGA0": os.environ["KNIFE_OMEGA0"]}
    env = dict(os.environ, **fit, **{k: str(v) for k, v in knobs.items()})
    f = out / f"{name}.json"
    subprocess.run([PY, "scripts/mujoco/sim2sim.py", "--bundle", str(bundle), "--delays", "1", "--seeds", str(seeds),
                    "--walk-s", os.environ.get("KNIFE_WALK_S", "6"), "--stall", os.environ.get("KNIFE_STALL", "0.20"), "--pband", "0.03", "--quiet", "--out", str(f)],
                   cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=open(out / f"{name}.log", "w"))
    E = json.loads(f.read_text())["episodes"]
    sf = sum(e.get("start_falls", 0) for e in E); lives = sf + sum(not e.get("never_started") for e in E)
    later = sum(e["fell"] is not None and not e.get("never_started") for e in E)
    return name, sf / max(lives, 1), later / len(E)


def main():
    a = argparse.ArgumentParser(); a.add_argument("bundle"); a.add_argument("--seeds", type=int, default=8)
    a.add_argument("--jobs", type=int, default=8); a.add_argument("--out", default=None)
    a.add_argument("--mc", type=int, default=0, help="N random cells instead of the fixed grid (seeds forced to 1)")
    a = a.parse_args()
    b = Path(a.bundle).resolve()
    out = Path(a.out or f"/mnt/windows-d/track4_logs/mujoco/knife/{b.name}"); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cells = mc_cells(a.mc, int(os.environ.get("KNIFE_SEED", "0"))) if a.mc else CELLS
    if a.mc:
        a.seeds = 1; out = out / "mc"; out.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(a.jobs) as ex:
        res = list(ex.map(lambda kv: run(b, kv[0], kv[1], a.seeds, out), cells.items()))
    first = [r[1] for r in res]; later = [r[2] for r in res]
    lines = [f"[KNIFE] {b.name}  seeds {a.seeds}  ({time.time() - t0:.0f} s)"]
    if not a.mc:
        lines += [f"[KNIFE]   {n:14s} first-step fall {100 * f:5.1f}%   later fall {100 * l:5.1f}%" for n, f, l in res]
    else:
        nf = sum(f > 0.5 for _, f, _ in res); nl = sum(f <= 0.5 and l > 0.5 for _, f, l in res)
        lines.append(f"[KNIFE] MC {len(res)} cells: first-step fall {nf}  later fall {nl}  walked {len(res) - nf - nl}")
    ok = sum(f <= 0.10 and l <= 0.25 for _, f, l in res)
    lines.append(f"[KNIFE] SUMMARY {b.name}: mean first-step {100 * sum(first) / len(first):.1f}%  worst {100 * max(first):.0f}%  "
                 f"mean later {100 * sum(later) / len(later):.1f}%  cells passed {ok}/{len(res)}")
    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    json.dump(dict(bundle=str(b), seeds=a.seeds, cells=[dict(name=n, knobs=cells[n], first=f, later=l) for n, f, l in res]),
              open(out / "summary.json", "w"), indent=1)
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
