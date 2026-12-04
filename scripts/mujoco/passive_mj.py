#!/usr/bin/env python3
"""MuJoCo twin of isaac_passive_ref.py: spawn pose, no policy (targets = default through the full
servo chain), delay pinned; tilt every 0.1 s for 3 s, for several joint-friction / contact variants.

  /home/dynamix/venvs/mj/bin/python scripts/mujoco/passive_mj.py [--delay-ms 65]
"""
import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mg90s_np import ServoChain  # noqa: E402
from plen_mj import CTRL, PlenMj, build  # noqa: E402

VARIANTS = {"base jf0.0115": {}, "jf0": {"joint_friction": 0.0}, "jf0.03": {"joint_friction": 0.03},
            "jf0.05": {"joint_friction": 0.05}, "jf0.1": {"joint_friction": 0.1},
            "hard contact": {"solref": (0.004, 1.0)}, "mu1.0": {"friction": 1.0}}


def run(kw, delay_ms, secs, ts):
    m = build(**kw); r = PlenMj(m)
    sc = ServoChain(CTRL, transport_ms=delay_ms, torque_scale=ts); sc.reset(np.zeros(16)); sc.set_target(np.zeros(16))
    rows = []; dead = False; x0 = r.base_pos()[0]
    for k in range(int(secs / m.opt.timestep)):
        r.d.ctrl[:] = sc.torque(r.q(), r.qd()); mujoco.mj_step(m, r.d)
        if r.tilt_deg() > 45.0 or r.non_foot_floor_contact():
            dead = True
        if (k + 1) % 100 == 0:
            rows.append(dict(t=round((k + 1) * m.opt.timestep, 2), tilt=90.0 if dead else round(r.tilt_deg(), 2),
                             base_dx_mm=round(1000 * (r.base_pos()[0] - x0), 1), dead=dead))
    return rows


def main():
    p = argparse.ArgumentParser(); p.add_argument("--delay-ms", type=float, default=65.0)
    p.add_argument("--secs", type=float, default=3.0); p.add_argument("--torque-scale", type=float, default=0.9)
    a = p.parse_args()
    res = {}
    for name, kw in VARIANTS.items():
        rows = run(kw, a.delay_ms, a.secs, a.torque_scale); res[name] = rows
        pick = [rows[i] for i in (2, 4, 9, 19, 29) if i < len(rows)]
        print(f"[PASSIVE-MJ] {name:14s} " + "  ".join(f"t={r['t']}:{r['tilt']:5.1f}°" for r in pick))
    out = Path(f"/mnt/windows-d/track4_logs/mujoco/mj_passive_{int(a.delay_ms)}.json")
    out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(res, indent=1)); print("[PASSIVE-MJ] wrote", out)


if __name__ == "__main__":
    main()
