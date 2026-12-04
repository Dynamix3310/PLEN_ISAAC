#!/usr/bin/env python3
"""Command-vs-actual tracking from scripts/t4_state_rec.py: per joint lag (xcorr on 1 ms grid), gain
(regression of actual on lag-shifted command), amplitude ratio (std actual / std command), mean offset.
  python scripts/t4_track_stats.py logs/t4/realA/staterec_X.json [--t0 3.5]"""
import json, sys, argparse, numpy as np
NAMES = ["L hip yaw", "R hip yaw", "L hip roll", "R hip roll", "L hip pitch", "R hip pitch", "L knee", "R knee",
         "L ank pitch", "R ank pitch", "L ank roll", "R ank roll"]
ap = argparse.ArgumentParser(); ap.add_argument("f"); ap.add_argument("--t0", type=float, default=3.5); a = ap.parse_args()
r = [x for x in json.load(open(a.f)) if x.get("pos") and x.get("running")]
T = np.array([x["t"] for x in r]); keep = T >= T[0] + a.t0
T, P, C = T[keep], np.array([x["pos"] for x in r])[keep], np.array([x["cmd_rad"] for x in r])[keep]
g = np.arange(T[0], T[-1], 0.001)
print(f"{a.f}: {len(T)} rows over {T[-1]-T[0]:.1f} s")
print("joint         lag_ms  gain  amp_ratio  corr  offset_deg  cmd_std_deg")
res = {}
for j in range(2, 12):
    c = np.interp(g, T, C[:, j]); p = np.interp(g, T, P[:, j])
    cz, pz = c - c.mean(), p - p.mean()
    lags = range(0, 400)
    cc = [np.dot(cz[:len(cz) - k], pz[k:]) / (len(cz) - k) for k in lags]
    k = int(np.argmax(cc))
    cs, ps = cz[:len(cz) - k], pz[k:]
    gain = float(np.dot(cs, ps) / np.dot(cs, cs)); corr = float(np.corrcoef(cs, ps)[0, 1])
    res[NAMES[j]] = dict(lag_ms=k, gain=gain, amp=float(p.std() / c.std()), corr=corr,
                         offset_deg=float(np.degrees((p - c).mean())), cmd_std_deg=float(np.degrees(c.std())))
    d = res[NAMES[j]]
    print(f"{NAMES[j]:12s} {k:6d}  {gain:5.2f}  {d['amp']:8.2f}  {corr:5.2f}  {d['offset_deg']:9.1f}  {d['cmd_std_deg']:9.1f}")
lag = np.median([v["lag_ms"] for v in res.values() if v["corr"] > 0.6] or [np.nan])
print(f"median lag (corr>0.6): {lag:.0f} ms (includes ~20 ms poll + pot filter, servo response)")
