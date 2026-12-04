#!/usr/bin/env python3
"""2026-11-27: find MuJoCo servo params (stall torque, proportional band) that match the REAL robot:
  (a) passive hold at the default pose (no policy): real stands > 10 s every time, a few fall
      backward after 15-20 s;  sim at the training values (0.12 Nm, 0.14 rad) falls within ~1 s.
  (b) h24 closed loop: real shakes at 6-7 Hz, |dcmd| ~1.7 deg/step (sim 0.28, 1.9 Hz) -- run separately
      with sim2sim.py --stall/--pband + SIM2SIM_TRACE.
Passive part here: N seeds per cell, each with a small random initial body rate (hand release), up to SECS.

  /home/dynamix/venvs/mj/bin/python scripts/mujoco/servo_calib_sweep.py --stalls 0.12,0.16,0.2,0.25 --pbands 0.14,0.07,0.035
"""
import argparse, json, sys
from multiprocessing import Pool
from pathlib import Path
import mujoco
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mg90s_np import ServoChain  # noqa: E402
from plen_mj import CTRL, PlenMj, build  # noqa: E402


def one(job):
    stall, pband, seed, delay, secs, ts = job
    rng = np.random.default_rng(seed)
    m = build(); r = PlenMj(m)
    sc = ServoChain(CTRL, transport_ms=delay, stall_nm=stall, pband_rad=pband, torque_scale=ts)
    sc.reset(np.zeros(16)); sc.set_target(np.zeros(16))
    r.d.qvel[3:5] = rng.uniform(-0.3, 0.3, 2)          # hand-release wobble, rad/s about x,y
    mujoco.mj_forward(m, r.d)
    t_fall = None; why = None; tilt_max = 0.0; tilts = []
    for k in range(int(secs / m.opt.timestep)):
        r.d.ctrl[:] = sc.torque(r.q(), r.qd()); mujoco.mj_step(m, r.d)
        tl = r.tilt_deg(); tilt_max = max(tilt_max, tl)
        if k % 100 == 0: tilts.append(tl)
        if tl > 45.0 or r.non_foot_floor_contact():
            t_fall = round((k + 1) * m.opt.timestep, 2); g = r.projected_gravity(); why = "back" if g[0] < 0 else "front"
            if abs(g[1]) > abs(g[0]): why = "side"
            break
    return dict(stall=stall, pband=pband, seed=seed, t_fall=t_fall, dir=why, tilt_max=round(tilt_max, 1),
                tilt_p50_after1s=round(float(np.median(tilts[10:])) if len(tilts) > 10 else float("nan"), 1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stalls", default="0.12,0.16,0.2,0.25"); p.add_argument("--pbands", default="0.14,0.07,0.035")
    p.add_argument("--seeds", type=int, default=6); p.add_argument("--delay-ms", type=float, default=65.0)
    p.add_argument("--secs", type=float, default=20.0); p.add_argument("--torque-scale", type=float, default=0.9)
    p.add_argument("--procs", type=int, default=6)
    a = p.parse_args()
    jobs = [(float(s), float(b), k, a.delay_ms, a.secs, a.torque_scale)
            for s in a.stalls.split(",") for b in a.pbands.split(",") for k in range(a.seeds)]
    with Pool(a.procs) as pool:
        res = pool.map(one, jobs)
    out = Path("/mnt/windows-d/track4_logs/mujoco/servo_calib_passive.json"); out.write_text(json.dumps(res, indent=1))
    print(f"{'stall':>6s} {'pband':>6s}  survive{int(a.secs)}s  >10s  falls(t, dir)")
    for s in a.stalls.split(","):
        for b in a.pbands.split(","):
            rr = [x for x in res if x["stall"] == float(s) and x["pband"] == float(b)]
            surv = sum(x["t_fall"] is None for x in rr); s10 = sum(x["t_fall"] is None or x["t_fall"] > 10 for x in rr)
            fl = sorted((x["t_fall"], x["dir"]) for x in rr if x["t_fall"] is not None)
            print(f"{float(s):6.2f} {float(b):6.3f}  {surv}/{len(rr)}       {s10}/{len(rr)}  {fl}")
    print("wrote", out)


if __name__ == "__main__":
    main()
