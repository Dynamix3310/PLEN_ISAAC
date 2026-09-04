#!/usr/bin/env python3
"""Start the control loop and LEAVE IT RUNNING. No timer, no automatic stop.

This is the eyes-first mode: the operator picks the robot up, sets it down, pushes it, and judges
the policy by watching it. Nothing here decides anything -- it only starts the loop, then records
what the board reports so there is a trace afterwards.

It never stops the loop. The loop still stops itself if the MCU cuts the outputs, which is main.py's
own guard and is the one thing that must not be ignored: a robot whose OE line went off is held up
by servo friction, not by the policy.

    python3 deploy/track3_run_open.py            # start, then monitor until Ctrl-C
    python3 deploy/track3_run_open.py --no-start # just monitor a loop already running
    python3 deploy/track3_run_open.py --stop     # stop the loop and exit
"""

import argparse
import json
import math
import os
import sys
import time
import urllib.request

HOST = os.environ.get("PLEN_HOST", "192.168.0.173")
BASE = "http://" + HOST + ":7091"


def call(path, method="GET", timeout=5.0):
    req = urllib.request.Request(BASE + path, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as fh:
        return json.loads(fh.read().decode())


def tilt_of(accel):
    mag = math.sqrt(sum(x * x for x in accel[:3]))
    if mag < 1e-6:
        return float("nan")
    return math.degrees(math.acos(max(-1.0, min(1.0, accel[2] / mag))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ovs", type=int, default=0, choices=(0, 1))
    ap.add_argument("--no-start", action="store_true", help="monitor only, start nothing")
    ap.add_argument("--stop", action="store_true", help="stop the loop and exit")
    ap.add_argument("--every", type=float, default=2.0, help="seconds between status lines")
    ap.add_argument("--log", default="/home/dynamix/ws/PLEN_ISAAC/logs/stages/track3_open_run.jsonl")
    a = ap.parse_args()

    if a.stop:
        print(call("/api/stop", method="POST"))
        return 0

    if not a.no_start:
        s = call("/api/state")
        print("  ready=%s running=%s blockers=%s" % (s.get("ready"), s.get("running"), s.get("blockers")))
        if s.get("blockers"):
            print("!! blockers not empty -- POST /api/reinit first")
            return 1
        if s.get("running"):
            print("   the loop is ALREADY running; monitoring it instead of starting a second one")
        else:
            adc = s.get("adc") or []
            if not [x for x in adc if x and x > 6]:
                print("!! servo rail is OFF (every ADC channel reads 0)")
                return 1
            p = call("/api/pot?ovs=%d" % a.ovs, method="POST")
            print("  pot: %s" % p)
            if p.get("oversample") != a.ovs:
                print("!! asked ovs=%d, board reports %s" % (a.ovs, p.get("oversample")))
                return 1
            r = call("/api/start", method="POST")
            if not r.get("ok"):
                print("!! start failed: %s" % r)
                return 1
            print("   loop RUNNING. It will not be stopped from here.")

    print("   Ctrl-C ends the monitor. THE LOOP KEEPS RUNNING after that.")
    print("   To stop the robot:  python3 deploy/track3_run_open.py --stop")
    print()
    t0 = time.time()
    saw_outputs = False
    fh = None
    try:
        fh = open(a.log, "a")
    except Exception as exc:
        print("   (not logging: %s)" % exc)
    try:
        while True:
            el = time.time() - t0
            try:
                s = call("/api/state")
                d = call("/api/imuraw")
            except Exception as exc:
                print("  %6.1f s   board unreachable: %s" % (el, exc), flush=True)
                time.sleep(a.every)
                continue
            t = tilt_of(d["imu"][0])
            out = s.get("outputs")
            if out:
                saw_outputs = True
            note = ""
            if saw_outputs and not out:
                note = "   <== OUTPUTS CUT -- servo friction only from here, not the policy"
            if not s.get("running"):
                note += "   <== LOOP STOPPED: %s" % (s.get("err") or "?")
            print("  %6.1f s   tilt %5.1f deg   outputs %-5s running %-5s   wd_trips %s  max_gap %s ms"
                  "  overruns %s%s"
                  % (el, t, out, s.get("running"), s.get("watchdog_trips"),
                     s.get("max_cmd_gap_ms"), s.get("overruns"), note), flush=True)
            if fh:
                fh.write(json.dumps({"t": round(el, 2), "tilt": round(t, 1), "outputs": out,
                                     "running": s.get("running"), "err": s.get("err"),
                                     "wd_trips": s.get("watchdog_trips"),
                                     "max_cmd_gap_ms": s.get("max_cmd_gap_ms"),
                                     "overruns": s.get("overruns"),
                                     "steps": s.get("steps")}) + "\n")
                fh.flush()
            time.sleep(a.every)
    except KeyboardInterrupt:
        print("\n   monitor ended. THE LOOP IS STILL RUNNING.")
        print("   stop it with:  python3 deploy/track3_run_open.py --stop")
    finally:
        if fh:
            fh.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
