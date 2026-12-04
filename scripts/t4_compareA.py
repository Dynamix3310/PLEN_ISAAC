#!/usr/bin/env python3
"""Score Track 4 "plan A" captures: real robot vs simulation, identical arithmetic on both sides.

  python scripts/t4_compareA.py REAL.json [SIM.json]

Inputs are written by deploy/t4_realA_capture.py (robot) and scripts/t4_simA.py (sim). With one
file it just scores that file.

What it prints
--------------
1. TORSO ROLL -- how far the body actually tips sideways while walking (torso gravity, degrees).
   This is the weight-shift question: a robot that cannot move its weight over the stance foot
   rolls less than the sim does.
2. PER JOINT, the ten joints with a potentiometer:
     cmd_rng / pos_rng   2nd..98th percentile travel, degrees (commanded vs achieved)
     gain                std(achieved) / std(commanded)
     lag_ms              cross-correlation peak, achieved trailing commanded
     short+ / short-     at the commanded EXTREMES (top / bottom 10 %, lag-aligned, offset
                         removed) how many degrees the joint falls SHORT of the command.
                         Positive = did not get there. This is "the ankle never reaches the angle".
   Hip roll (*_hip_*_thigh) and ankle roll (*_ankle_*_foot) are marked; those carry the lateral
   weight shift.
3. SIM ONLY: fraction of time each joint's torque sits at the stall limit.

Caveats: the two hip yaws have no potentiometer (their "measurement" is the command) and are left
out. Robot pot calibration was only fitted unloaded on the bench; a constant offset is removed, but
a wrong scale would show up as a gain error on BOTH extremes equally.
"""

from __future__ import annotations

import json
import math
import sys

import numpy as np

ROLL_JOINTS = {"l_hip_l_thigh": "hip roll L", "r_hip_r_thigh": "hip roll R",
               "l_ankle_l_foot": "ankle roll L", "r_ankle_r_foot": "ankle roll R"}
DEG = 180.0 / math.pi


def lag_steps(c: np.ndarray, p: np.ndarray, max_lag: int) -> tuple[int, float]:
    c = c - c.mean()
    p = p - p.mean()
    best, br = 0, -2.0
    for k in range(max_lag + 1):
        a, b = c[: len(c) - k], p[k:]
        d = np.linalg.norm(a) * np.linalg.norm(b)
        if d < 1e-9:
            continue
        r = float(a @ b / d)
        if r > br:
            best, br = k, r
    return best, br


def score(doc: dict) -> dict:
    if "trackrec" not in doc and "rows" in doc:      # bare GET /api/trackrec dump (2026-09 files)
        doc = {"trackrec": doc, "capture": doc.get("capture", {})}
    tr = doc["trackrec"]
    rows = np.asarray(tr["rows"], dtype=np.float64)
    n_leg = tr["n_leg"]
    names = tr["names"]
    t = rows[:, 0]
    dt = float(np.median(np.diff(t))) if len(t) > 2 else 0.01
    res = {"n": len(rows), "secs": float(t[-1] - t[0]) if len(t) else 0, "dt_ms": dt * 1e3,
           "joints": {}}
    for j in tr["measured"]:
        c = rows[:, 1 + j]
        p = rows[:, 1 + n_leg + j]
        r = {"cmd_rng": float(np.percentile(c, 98) - np.percentile(c, 2)) * DEG,
             "pos_rng": float(np.percentile(p, 98) - np.percentile(p, 2)) * DEG}
        sc = c.std()
        # pot column not moving while the command does = the instrument is off (ovs=0, dead rail),
        # NOT a joint that failed to move. Never read that as a torque result.
        r["flat"] = bool(p.std() < 2e-4 and sc > 0.01)
        r["gain"] = float(p.std() / sc) if sc > 1e-6 else float("nan")
        if sc < 0.005:
            r.update(lag_ms=float("nan"), xcorr=float("nan"), short_pos=float("nan"),
                     short_neg=float("nan"))
        else:
            k, xc = lag_steps(c, p, int(0.3 / dt))
            a, b = (c[: len(c) - k], p[k:]) if k else (c, p)
            b = b - (b.mean() - a.mean())            # remove calibration offset
            hi = a >= np.percentile(a, 90)
            lo = a <= np.percentile(a, 10)
            r.update(lag_ms=k * dt * 1e3, xcorr=xc,
                     short_pos=float((a[hi] - b[hi]).mean()) * DEG,   # >0: stopped below the top
                     short_neg=float((b[lo] - a[lo]).mean()) * DEG)   # >0: stopped above the bottom
        res["joints"][names[j]] = r
    f = doc.get("obsrec", {}).get("fields", {})
    if "torso_grav_y" in f:
        gy = f["torso_grav_y"]
        res["roll"] = {k: math.degrees(math.asin(max(-1, min(1, gy[k])))) for k in ("p01", "p50", "p99")}
        res["roll"]["amp"] = res["roll"]["p99"] - res["roll"]["p01"]
    if "torso_grav_x" in f:
        gx = f["torso_grav_x"]
        res["pitch"] = {k: math.degrees(math.asin(max(-1, min(1, gx[k])))) for k in ("p01", "p50", "p99")}
    res["extra"] = doc.get("extra")
    res["capture"] = doc.get("capture", {})
    return res


def fmt(x, w=7, d=1):
    return ("%*s" % (w, "-")) if x is None or (isinstance(x, float) and math.isnan(x)) else "%*.*f" % (w, d, x)


def main() -> int:
    docs = [json.load(open(p)) for p in sys.argv[1:3]]
    if not docs:
        print(__doc__)
        return 1
    S = [score(d) for d in docs]
    labels = [s["capture"].get("tag", "?") for s in S]
    for s, lab in zip(S, labels):
        c = s["capture"]
        print(f"[{lab}] {s['n']} rows / {s['secs']:.1f} s, dt {s['dt_ms']:.1f} ms, cmd {c.get('cmd')}, "
              f"cut {c.get('cut')}")
    print()
    print("1. TORSO ROLL while walking (degrees; amp = p99 - p01 = how far the weight swings sideways)")
    for s, lab in zip(S, labels):
        if "roll" in s:
            r = s["roll"]
            print(f"   {lab:>10}: p01 {r['p01']:+6.1f}  p50 {r['p50']:+6.1f}  p99 {r['p99']:+6.1f}   amp {r['amp']:5.1f}")
    if len(S) == 2 and "roll" in S[0] and "roll" in S[1] and S[1]["roll"]["amp"] > 1e-6:
        print(f"   robot / sim roll amplitude = {S[0]['roll']['amp'] / S[1]['roll']['amp']:.2f}")
    print()
    print("2. JOINT TRACKING (degrees). short+/short- = how far short of the commanded extreme")
    hdr = "   %-16s %-13s" % ("joint", "") + "".join(
        f" | {lab[:10]:^47}" for lab in labels)
    print(hdr)
    print("   %-30s" % "" + " | cmd_rng pos_rng  gain lag_ms  short+ short-" * len(S))
    for name in S[0]["joints"]:
        line = "   %-16s %-13s" % (name, ROLL_JOINTS.get(name, ""))
        for s in S:
            j = s["joints"].get(name)
            if j is None:
                line += " | " + " " * 45
                continue
            line += (" | " + fmt(j["cmd_rng"]) + " " + fmt(j["pos_rng"]) + " " + fmt(j["gain"], 5, 2)
                     + " " + fmt(j["lag_ms"], 6, 0) + " " + fmt(j["short_pos"]) + " " + fmt(j["short_neg"], 6))
        print(line)
    for s, lab in zip(S, labels):
        flat = [n for n, j in s["joints"].items() if j.get("flat")]
        if flat:
            print(f"   !! [{lab}] measured angle FLAT on {len(flat)} joints ({', '.join(flat[:4])}...): pot scan off"
                  " or pot rail dead -- these rows say nothing about the actuator")
    for s, lab in zip(S, labels):
        ex = s.get("extra")
        if ex:
            print()
            print(f"3. [{lab}] torque at >=95% of stall ({ex.get('stall_torque_nm')} Nm), fraction of time:")
            for n, v in ex["torque_sat_frac_95pct_of_stall"].items():
                tag = ROLL_JOINTS.get(n, "")
                print(f"   {n:16s} {tag:13s} {v * 100:5.1f} %   p99 |tau| {ex['torque_abs_p99_nm'][n]:.3f} Nm")
    return 0


if __name__ == "__main__":
    sys.exit(main())
