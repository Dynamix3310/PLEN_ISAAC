#!/usr/bin/env python3
"""Record raw IMU (torso, l_foot, r_foot) + controller state from the UNO Q while the operator runs
the policy. Read-only: never starts/stops the loop, never touches ovs (pot scan stays off).
  python3 scripts/t4_imu_rec.py --secs 30 --tag lcp15250_vx015
Output: logs/t4/realA/imurec_<tag>.json  (t, imu[N][3][6], running[N], outputs[N], tilt[N]); no numpy needed
"""
import argparse, json, time, urllib.request, os, math
A = "http://192.168.0.173:7091"
def get(p, to=1.0):
    return json.load(urllib.request.urlopen(A + p, timeout=to))
ap = argparse.ArgumentParser(); ap.add_argument("--secs", type=float, default=30); ap.add_argument("--tag", default="run")
ap.add_argument("--hz", type=float, default=60)
a = ap.parse_args()
T, I, R, O, TL, SEQ = [], [], [], [], [], []
t0 = time.time(); last_ctl = 0; ctl = {}
print(f"recording {a.secs}s ... start the policy whenever ready")
while time.time() - t0 < a.secs:
    t = time.time()
    try:
        d = get("/api/imuraw")
        if t - last_ctl > 0.2:
            ctl = get("/api/ctl"); last_ctl = t
    except Exception as e:
        print("miss", e); continue
    T.append(d["t"]); SEQ.append(d["seq"]); I.append(d["imu"])
    R.append(bool(ctl.get("running"))); O.append(bool(ctl.get("outputs"))); TL.append(ctl.get("tilt_deg"))
    dt = 1 / a.hz - (time.time() - t)
    if dt > 0: time.sleep(dt)
out = f"logs/t4/realA/imurec_{a.tag}.json"
json.dump(dict(t=T, seq=SEQ, imu=I, running=R, outputs=O, tilt=TL, err=str(ctl.get("err", ""))), open(out, "w"))
n = max(1, len(T))
print(f"saved {out}: {len(T)} samples, {len(set(SEQ))} distinct seq, running {sum(R)/n:.0%}, outputs {sum(O)/n:.0%}")
print("err:", ctl.get("err", ""))
