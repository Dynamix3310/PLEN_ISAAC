#!/usr/bin/env python3
"""Real-robot side of t4_sim_imu_probe.py: same rates from a t4_imu_rec.py json.
Window: from cmd_delay+0.5 s after the loop started until the torso first tilts > 45 deg (first fall).
  python3 scripts/t4_real_imu_stats.py logs/t4/realA/imurec_<tag>.json [--cmd-delay 1.5]
"""
import json, math, sys
cd = 1.5
args = [a for a in sys.argv[1:] if not a.startswith("--")]
if "--cmd-delay" in sys.argv: cd = float(sys.argv[sys.argv.index("--cmd-delay") + 1])
for p in args:
    d = json.load(open(p)); t = d["t"]; I = d["imu"]; R = d["running"]
    run = [k for k, r in enumerate(R) if r]; ts = t[run[0]]
    tilt = lambda k: math.degrees(math.acos(max(-1, min(1, I[k][0][2] / max(1e-6, math.sqrt(sum(x*x for x in I[k][0][:3])))))))
    # torso mount ~8.7 deg: use the pre-start reading as zero
    pre = [k for k in range(len(t)) if not R[k] and t[k] < ts][-20:]
    tilt0 = sum(tilt(k) for k in pre) / max(1, len(pre)) if pre else 0
    fall = next((t[k] - ts for k in run if t[k] - ts > cd and tilt(k) - tilt0 > 45), None)
    W = [k for k in run if t[k] - ts >= cd + 0.5 and (fall is None or t[k] - ts < fall)]
    G = lambda k, i: max(abs(x) for x in I[k][i][3:])
    n = max(1, len(W))
    out = dict(file=p.split("/")[-1], samples=len(W), window_s=round((t[W[-1]] - t[W[0]]) if W else 0, 2),
               lfoot_gt5=sum(G(k,1) > 5 for k in W)/n, lfoot_rail=sum(G(k,1) > 17.4 for k in W)/n,
               rfoot_gt5=sum(G(k,2) > 5 for k in W)/n, rfoot_rail=sum(G(k,2) > 17.4 for k in W)/n,
               torso_gt2=sum(G(k,0) > 2 for k in W)/n, torso_rail=sum(G(k,0) > 4.35 for k in W)/n,
               first_fall_after_cmd_s=round(fall - cd, 2) if fall else None)
    print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in out.items()}))
