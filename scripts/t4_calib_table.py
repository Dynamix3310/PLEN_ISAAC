#!/usr/bin/env python3
"""One-line-per-file table for the plan-A calibration: real runs and sim (stall, pband) points."""
import glob, json, math, sys
import numpy as np
D = np.degrees


def row(tag, f):
    d = json.load(open(f)); r = np.array(d['trackrec']['rows']); F = d['obsrec']['fields']
    gy = F['torso_grav_y']
    amp = math.degrees(math.asin(min(1, gy['p99']))) - math.degrees(math.asin(max(-1, gy['p01'])))
    def sh(j):
        c = r[:, 1 + j]; p = r[:, 13 + j]
        k = max(range(0, 30), key=lambda k: np.corrcoef(c[:len(c) - k] if k else c, p[k:])[0, 1])
        a = c[:len(c) - k] if k else c; b = p[k:]; b = b - (b.mean() - a.mean())
        hi = a >= np.percentile(a, 90); lo = a <= np.percentile(a, 10)
        return (D((a[hi] - b[hi]).mean()) + D((b[lo] - a[lo]).mean())) / 2
    ex = d.get('extra') or {}
    sat = ex.get('torque_sat_frac_95pct_of_stall', {})
    cap = d['capture']
    secs = (r[-1, 0] - r[0, 0]) if len(r) else 0
    res = cap.get('env0_resets')
    return (f"{tag:14s} roll {amp:5.1f}  ankRollL {sh(10):4.1f}  hipRollL {sh(2):4.1f}  ankPitchL {sh(8):4.1f}"
            + (f"  | env0 resets/min {res * 60 / 59.7:4.1f}  sat% hipR {100 * sat.get('l_hip_l_thigh', 0):4.1f} ankR {100 * sat.get('l_ankle_l_foot', 0):4.1f}" if res is not None else ""))


R = 'logs/t4/realA/'
print("mean shortfall at commanded extremes (deg, both directions averaged); roll = torso roll amplitude")
for tag, f in (('REAL hung', 'real_hung_1122_184115.json'), ('REAL assist', 'real_assist_1122_190628.json'),
               ('REAL floor', 'real_floor_1122_190439.json'), ('sim s.17 p.07', 'sim_6800_vx001.json')):
    print(row(tag, R + f))
for f in sorted(glob.glob(R + 'sim_6800_s*_p*.json')):
    n = f.split('sim_6800_')[1][:-5]
    print(row('sim ' + n, f))
