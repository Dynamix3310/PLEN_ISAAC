#!/usr/bin/env python3
"""Loop latency from a STEPLAT recording (2026-11-29).

  python3 steplat_analyze.py steplat_log.npz [--imu rg|lg|tg] [--k 5] [--json out.json]

For every edge of the commanded square wave: baseline = the 30 samples before the edge (norm of the
chosen gyro, minus its mean), threshold = max(k * baseline std, --abs rad/s); the delay is the time
from the step that first SENT the new offset to the first sample whose deviation crosses the
threshold (linearly interpolated between samples). This is the full loop the policy lives in:
downlink + MCU tick + servo dead time + motion onset + IMU sample + uplink. Calibrate the small
"onset to threshold" part with the same protocol in MuJoCo (sim2sim with a known transport).
"""
import argparse, json, sys
import numpy as np
p = argparse.ArgumentParser(); p.add_argument("npz"); p.add_argument("--imu", default="rg")
p.add_argument("--k", type=float, default=5.0); p.add_argument("--abs", type=float, default=0.05)
p.add_argument("--json", default=None)
p.add_argument("--sim", action="store_true", help="time = step index x 10 ms (MuJoCo runs faster than real time)")
a = p.parse_args()
z = np.load(a.npz, allow_pickle=False); R = z["rows"]; cols = [str(c) for c in z["cols"]]
t = (R[:, cols.index("step")] * 0.01) if a.sim else (R[:, 0] - R[0, 0]); off = R[:, 1]
g = R[:, [cols.index(f"{a.imu}_{x}") for x in "xyz"]]
dt = np.diff(t); print(f"{len(t)} rows, {t[-1]:.1f} s, step dt median {1e3*np.median(dt):.2f} ms, max {1e3*dt.max():.1f} ms")
edges = np.nonzero(np.diff(off) != 0)[0] + 1
out = []
for e in edges:
    if e < 31 or e + 40 >= len(t):
        continue
    if np.max(dt[e - 31:e + 30]) > 0.05:      # a stall (warm-up gap / app pause) near the edge
        continue
    base = g[e - 30:e]; mu = base.mean(0)
    dev = np.linalg.norm(g[e:e + 40] - mu, axis=1)
    sd = np.linalg.norm(base - mu, axis=1).std() + np.linalg.norm(base - mu, axis=1).mean()
    thr = max(a.k * sd, a.abs)
    hit = np.nonzero(dev > thr)[0]
    if not len(hit):
        continue
    i = hit[0]
    if i == 0:
        td = t[e]
    else:
        f = (thr - dev[i - 1]) / max(1e-9, dev[i] - dev[i - 1]); td = t[e + i - 1] + f * (t[e + i] - t[e + i - 1])
    out.append(dict(edge_t=float(t[e]), rising=bool(off[e] != 0), delay_ms=1e3 * float(td - t[e]), thr=float(thr), peak=float(dev.max())))
d = np.array([o["delay_ms"] for o in out])
if not len(d):
    print("no usable edges"); sys.exit(1)
res = dict(n=len(d), median_ms=float(np.median(d)), p10_ms=float(np.percentile(d, 10)), p90_ms=float(np.percentile(d, 90)),
           rising_median_ms=float(np.median([o["delay_ms"] for o in out if o["rising"]] or [np.nan])),
           falling_median_ms=float(np.median([o["delay_ms"] for o in out if not o["rising"]] or [np.nan])),
           peak_median=float(np.median([o["peak"] for o in out])), imu=a.imu)
print(f"[STEPLAT] {a.imu}: {res['n']} edges  delay median {res['median_ms']:.1f} ms  p10 {res['p10_ms']:.1f}  p90 {res['p90_ms']:.1f}"
      f"  (rising {res['rising_median_ms']:.1f} / falling {res['falling_median_ms']:.1f})  peak dev {res['peak_median']:.2f} rad/s")
if a.json:
    json.dump(dict(summary=res, edges=out), open(a.json, "w"), indent=1)
