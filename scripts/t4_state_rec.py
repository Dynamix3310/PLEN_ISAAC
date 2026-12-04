#!/usr/bin/env python3
"""Read-only recorder of /api/state (pos, vel, cmd_rad, adc, gravity, running, outputs) for command-vs-actual
tracking (2026-11-23: real feet slide instead of lifting). No numpy.  python3 -u scripts/t4_state_rec.py --secs 25 --tag X"""
import argparse, json, time, urllib.request
p = argparse.ArgumentParser(); p.add_argument("--secs", type=float, default=25); p.add_argument("--tag", default="run")
p.add_argument("--host", default="http://192.168.0.173:7091"); a = p.parse_args()
keys = ("pos", "vel", "cmd_rad", "adc", "gravity", "running", "outputs", "cmd", "mcu_tick", "frames", "max_cmd_gap_ms")
rows, t0 = [], time.time()
while time.time() - t0 < a.secs:
    try:
        s = json.load(urllib.request.urlopen(a.host + "/api/state", timeout=1.0))
        rows.append(dict(t=time.time() - t0, **{k: s.get(k) for k in keys}))
    except Exception as e:
        rows.append(dict(t=time.time() - t0, err=str(e)))
out = f"logs/t4/realA/staterec_{a.tag}.json"
json.dump(rows, open(out, "w"))
print(f"saved {out}: {len(rows)} rows, {len(rows)/a.secs:.1f} Hz")
