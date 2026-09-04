#!/usr/bin/env python3
"""Capture commanded joint angle against potentiometer-measured angle, and score the tracking.

THE QUESTION
------------
On 2026-09-04 the robot stood on the ground under policy control for the first time. The operator's
verdict was that the swing foot never clears the ground -- in simulation there is a clear flight
phase, on the robot both feet stay down and it shuffles. Two candidate causes, and they are not the
same problem:

    the foot will not LIFT     -> actuator: torque, speed, or dead time. Friction is irrelevant;
                                  no floor is slippery enough to stop a foot being raised.
    the foot SLIDES once down  -> ground friction. PETG soles.

This script measures the first one. It records what the policy asked each joint to do beside what
the joint actually did, at the real control rate, and reports three numbers per joint:

    lag_ms        cross-correlation peak between command and measurement. The bench sysid put
                  dead time at 65-96 ms median. A swing phase is only a few hundred ms long.
    gain          std(measured) / std(commanded). THE DECISIVE ONE. If the policy commands a
                  0.30 rad hip swing and the joint delivers 0.10, the foot cannot leave the
                  ground no matter how good the policy is, and no amount of retraining in a sim
                  that believes gain = 1.0 will fix it.
    rms_err       RMS of (measured - commanded) after removing the calibration offset.

WHAT IT DOES NOT MEASURE
------------------------
Only the ten joints with a wiper tap are real. Policy indices 0 and 1 are the hip yaws, which have
none: read_sensors fills them from this side's own command chain, so their lag is exactly 0 and
their gain exactly 1 by construction. The board reports the measured index list and this script
uses that list rather than assuming it.

REQUIRES the potentiometer scan to be ON (POST /api/pot?ovs=1). At ovs=0 the MCU freezes
potPos/potVel and every measured column goes flat -- which would score as gain 0.0 and look like a
catastrophic actuator failure instead of a missing input. The script refuses to run at ovs=0.

VALIDITY, same rule as the hands-off timer: `outputs` (MCU status bit 1, the OE line) must stay
True for the whole capture. `running` only means the host loop is looping; a capture taken while
the drivers are off is measuring servo friction, not the policy.

USAGE
-----
    python3 deploy/track3_track_capture.py --secs 30 --tag hung
    python3 deploy/track3_track_capture.py --secs 30 --tag hung --analyse-only <raw.json>
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import statistics
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

BOARD = os.environ.get("PLEN_BOARD", "http://192.168.0.173:7091")
LOGDIR = os.environ.get(
    "PLEN_LOGDIR", "/home/dynamix/ws/PLEN_ISAAC/logs/stages/2026-09-04_track3_cmd_tracking")

DT_NOM = 0.01          # nominal control period, s
MAX_LAG_S = 0.30       # search window for the cross-correlation peak


# ------------------------------------------------------------------------------------------------
# board I/O
# ------------------------------------------------------------------------------------------------

def call(path: str, post: bool = False, timeout: float = 20.0):
    req = urllib.request.Request(BOARD + path, method="POST" if post else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def state():
    try:
        return call("/api/state", timeout=6.0)
    except Exception:
        return {}


# ------------------------------------------------------------------------------------------------
# analysis
# ------------------------------------------------------------------------------------------------

def _demean(v):
    m = sum(v) / len(v)
    return [x - m for x in v]


def xcorr_lag(cmd, pos, dt_s, max_lag_s=MAX_LAG_S):
    """Samples of delay that best aligns `pos` to `cmd`, by peak normalised cross-correlation.

    Positive means the measurement TRAILS the command, which is the only physical direction. The
    search is one-sided for that reason: a negative peak would mean the joint moved before it was
    told to, which is either noise or a bug, and reporting it as a negative lag hides both."""
    n = len(cmd)
    max_lag = int(max_lag_s / dt_s)
    if n < max_lag * 3:
        return None, None
    c = _demean(cmd)
    p = _demean(pos)
    best_k, best_r = 0, -2.0
    for k in range(0, max_lag + 1):
        a = c[:n - k]
        b = p[k:]
        sa = math.sqrt(sum(x * x for x in a))
        sb = math.sqrt(sum(x * x for x in b))
        if sa < 1e-9 or sb < 1e-9:
            continue
        r = sum(x * y for x, y in zip(a, b)) / (sa * sb)
        if r > best_r:
            best_r, best_k = r, k
    return best_k, best_r


def analyse(raw: dict) -> dict:
    rows = raw["rows"]
    n_leg = raw["n_leg"]
    measured = raw["measured"]
    names = raw["names"]
    n = len(rows)
    if n < 50:
        return {"error": "only %d samples -- too few to say anything" % n}

    t = [r[0] for r in rows]
    dts = [t[i + 1] - t[i] for i in range(n - 1)]
    dt_med = statistics.median(dts) if dts else DT_NOM

    out = {"n": n, "secs": round(t[-1] - t[0], 2), "dt_med_ms": round(dt_med * 1e3, 2),
           "dt_p99_ms": round(sorted(dts)[int(0.99 * (len(dts) - 1))] * 1e3, 2) if dts else None,
           "joints": []}

    for p in range(n_leg):
        cmd = [r[1 + p] for r in rows]
        pos = [r[1 + n_leg + p] for r in rows]
        s_cmd = statistics.pstdev(cmd)
        s_pos = statistics.pstdev(pos)
        rec = {
            "i": p,
            "name": names[p],
            "measured": p in measured,
            "cmd_std": round(s_cmd, 4),
            "pos_std": round(s_pos, 4),
            "cmd_ptp": round(max(cmd) - min(cmd), 4),
            "pos_ptp": round(max(pos) - min(pos), 4),
            "gain": round(s_pos / s_cmd, 3) if s_cmd > 1e-6 else None,
            "offset": round(sum(pos) / n - sum(cmd) / n, 4),
        }
        # A joint the policy is barely moving has no lag to measure; saying "0 ms" there would be a
        # lie dressed as a measurement.
        if s_cmd < 0.005:
            rec["lag_ms"] = None
            rec["xcorr"] = None
            rec["note"] = "command nearly constant (std %.4f rad) -- lag undefined" % s_cmd
        else:
            k, r = xcorr_lag(cmd, pos, dt_med)
            rec["lag_ms"] = round(k * dt_med * 1e3, 1) if k is not None else None
            rec["xcorr"] = round(r, 3) if r is not None else None
            # Error against the command shifted by the measured lag: charging the servo for its
            # own dead time twice would double-count it.
            k = k or 0
            a = cmd[:n - k] if k else cmd
            b = pos[k:] if k else pos
            off = sum(b) / len(b) - sum(a) / len(a)
            rec["rms_err"] = round(
                math.sqrt(sum((y - x - off) ** 2 for x, y in zip(a, b)) / len(a)), 4)
        out["joints"].append(rec)
    return out


def report(a: dict) -> str:
    if "error" in a:
        return "ANALYSIS FAILED: " + a["error"]
    L = []
    L.append("samples %d over %.1f s   dt median %.2f ms, p99 %.2f ms"
             % (a["n"], a["secs"], a["dt_med_ms"], a["dt_p99_ms"] or -1))
    L.append("")
    L.append("%-3s %-18s %5s %8s %8s %7s %7s %8s %8s"
             % ("i", "joint", "tap", "cmd_ptp", "pos_ptp", "gain", "lag_ms", "xcorr", "rms_err"))
    for j in a["joints"]:
        L.append("%-3d %-18s %5s %8.3f %8.3f %7s %7s %8s %8s"
                 % (j["i"], j["name"], "yes" if j["measured"] else "NO",
                    j["cmd_ptp"], j["pos_ptp"],
                    "-" if j["gain"] is None else "%.3f" % j["gain"],
                    "-" if j.get("lag_ms") is None else "%.0f" % j["lag_ms"],
                    "-" if j.get("xcorr") is None else "%.2f" % j["xcorr"],
                    "-" if j.get("rms_err") is None else "%.4f" % j["rms_err"]))
    real = [j for j in a["joints"] if j["measured"] and j.get("lag_ms") is not None]
    L.append("")
    if real:
        g = sorted(j["gain"] for j in real if j["gain"] is not None)
        lg = sorted(j["lag_ms"] for j in real)
        L.append("across the %d tapped joints the policy is actually moving:" % len(real))
        L.append("  gain    median %.3f   min %.3f   max %.3f" % (g[len(g) // 2], g[0], g[-1]))
        L.append("  lag_ms  median %.0f     min %.0f     max %.0f"
                 % (lg[len(lg) // 2], lg[0], lg[-1]))
        L.append("")
        L.append("gain is the number that decides the swing-foot question: 1.0 = the joint goes")
        L.append("where it was told; 0.3 = it delivers a third of the commanded travel, and the")
        L.append("foot cannot clear the ground however good the policy is.")
    else:
        L.append("no tapped joint had enough command variation to score. Was the robot commanded")
        L.append("to stand perfectly still, or is the scan off (ovs=0)?")
    return "\n".join(L)


# ------------------------------------------------------------------------------------------------
# capture
# ------------------------------------------------------------------------------------------------

def capture(secs: float, tag: str, settle: float) -> dict:
    print("preflight")
    st = state()
    if not st:
        raise SystemExit("no answer from /api/state -- is the app running?")
    if not st.get("ready"):
        raise SystemExit("board not ready: blockers=%s err=%r"
                         % (st.get("blockers"), st.get("err")))
    if st.get("blockers"):
        raise SystemExit("blockers: %s" % st["blockers"])
    if st.get("running"):
        raise SystemExit("the control loop is ALREADY running. Refusing to start a second one; "
                         "stop it first (POST /api/stop) so this capture owns the run.")

    pot = call("/api/pot", post=True)
    if int(pot.get("oversample", 0)) < 1:
        raise SystemExit("oversample=%s -- the potentiometer scan is OFF, so every measured column "
                         "would be frozen. POST /api/pot?ovs=1 first." % pot.get("oversample"))
    print("  ready, no blockers, oversample=%s settle=%sus"
          % (pot["oversample"], pot.get("settle_us")))

    print("starting the control loop")
    # Check the reply. start_walking() returns {"ok": false, "error": ...} for a refused start --
    # a blocker, a warm-up failure, or the t10_enable RPC timing out (seen once on 2026-09-04).
    # Swallowing it costs a full settle timeout and reports the wrong cause.
    r = call("/api/start", post=True)
    if not r.get("ok"):
        raise SystemExit("start refused: %s" % (r.get("error") or r))

    # Wait for the drivers to actually come up before arming. The first frames the loop sees were
    # captured before t10_enable landed and still read OE off; arming on those and then enforcing
    # `outputs` would void the capture instantly.
    t0 = time.time()
    while time.time() - t0 < settle:
        if state().get("outputs"):
            break
        time.sleep(0.1)
    else:
        call("/api/stop", post=True)
        raise SystemExit("outputs never came on within %.1f s -- t10_enable did not land" % settle)
    print("  outputs live after %.1f s" % (time.time() - t0))

    armed = call("/api/trackrec?secs=%.1f" % secs, post=True)
    print("armed: budget %d rows, measured joints %s" % (armed["budget"], armed["measured"]))

    t_end = time.time() + secs + 1.0
    cut = None
    while time.time() < t_end:
        time.sleep(0.25)
        s = state()
        if not s:
            continue
        if not s.get("outputs"):
            cut = "outputs went off (OE) at %.1f s" % (secs + 1.0 - (t_end - time.time()))
            break
        if not s.get("running", True):
            cut = "control loop stopped: %s" % (s.get("err") or "?")
            break

    # STOP THE LOOP BEFORE DUMPING. The dump serialises >1 MB of JSON on the board, and the board
    # is CPython: the GIL stalls the control thread for as long as that takes. Dumping first pushed
    # max_cmd_gap_ms from 10 at idle to 102, against a 150 ms watchdog -- 48 ms of margin, for
    # nothing. The rows live in TRK_REC and survive the stop, so there is no reason to pay it.
    fin = state()
    print("stopping the loop, then dumping")
    call("/api/stop", post=True)
    raw = call("/api/trackrec", timeout=90.0)

    raw["capture"] = {
        "tag": tag,
        "utc": dt.datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "requested_secs": secs,
        "cut": cut,
        "oversample": pot["oversample"],
        "settle_us": pot.get("settle_us"),
        "final_state": {k: fin.get(k) for k in
                        ("outputs", "running", "err", "steps", "overruns", "watchdog_trips",
                         "max_cmd_gap_ms", "cmd_gaps_over_wd", "infer_ms", "step_ms", "i2c_err")},
    }
    if cut:
        print("!! %s -- capture is VOID for tracking purposes" % cut)
    return raw


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--secs", type=float, default=30.0)
    ap.add_argument("--tag", default="run")
    ap.add_argument("--settle", type=float, default=4.0,
                    help="seconds to wait for outputs before giving up")
    ap.add_argument("--analyse-only", metavar="RAW_JSON",
                    help="skip the board, re-score a saved capture")
    a = ap.parse_args()

    if a.analyse_only:
        raw = json.load(open(a.analyse_only))
        print(report(analyse(raw)))
        return 0

    raw = capture(a.secs, a.tag, a.settle)

    os.makedirs(LOGDIR, exist_ok=True)
    stamp = dt.datetime.now().strftime("%H%M%S")
    path = os.path.join(LOGDIR, "trackrec_%s_%s.json" % (a.tag, stamp))
    with open(path, "w") as f:
        json.dump(raw, f)
    print("raw -> %s  (%d rows, %.1f KB)"
          % (path, len(raw["rows"]), os.path.getsize(path) / 1024))
    print()

    res = analyse(raw)
    txt = report(res)
    print(txt)
    with open(path.replace(".json", "_report.txt"), "w") as f:
        f.write(txt + "\n")
    fs = raw["capture"]["final_state"]
    print()
    print("board: steps %s  overruns %s  watchdog_trips %s  max_cmd_gap_ms %s  infer_ms %.2f"
          % (fs.get("steps"), fs.get("overruns"), fs.get("watchdog_trips"),
             fs.get("max_cmd_gap_ms"), fs.get("infer_ms") or 0.0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
