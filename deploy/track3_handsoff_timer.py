#!/usr/bin/env python3
"""Hands-off time-to-fall for the PLEN standing test. One trial per run.

WHY THIS EXISTS. The only valid standing metric is how many seconds the robot stays up with NOBODY
TOUCHING IT (2026-08-12: tilt and overrun statistics measured the operator's hand twice in one day).
A stopwatch in your hand is fine, but you have to look away from the robot to read it, and the
moment you steady the robot the number is worthless. So the timer reads the torso IMU instead: it
starts the control loop, watches the gravity vector, and stops the clock when the torso has been
past `--fall-deg` for `--dwell` seconds.

It measures the same thing your eyes do. YOUR EYES ARE STILL THE VERDICT -- if the number and what
you saw disagree, what you saw wins, and say so.

    python3 deploy/track3_handsoff_timer.py --watch      # live tilt, starts nothing
    python3 deploy/track3_handsoff_timer.py              # one timed trial
    python3 deploy/track3_handsoff_timer.py --tag t3_1   # same, tagged in the trace file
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


def tilt_deg(accel):
    """Angle between the torso's measured gravity and straight up (z). 0 = upright."""
    ax, ay, az = accel[0], accel[1], accel[2]
    mag = math.sqrt(ax * ax + ay * ay + az * az)
    if mag < 1e-6:
        return float("nan"), 0.0
    return math.degrees(math.acos(max(-1.0, min(1.0, az / mag)))), mag


def torso_tilt():
    d = call("/api/imuraw")
    return tilt_deg(d["imu"][0])


def imu_health(seconds=2.5):
    """All three IMUs must be MOVING, not just present.

    A presence bit reads green while a sensor returns frozen values, and the left foot does this on
    its own every so often -- the AD0 time-multiplexing is timing-sensitive, and loop()'s automatic
    retry only fires while `imuInitOk` is false, so a sensor that dropped out AFTER coming up once
    is never retried. It happened twice inside twenty minutes on 2026-09-04. The policy eats
    l_foot_acc and l_foot_gyro directly, so a frozen foot feeds it fiction.
    """
    seen = [[set(), set(), set()] for _ in range(3)]
    mags = [[] for _ in range(3)]
    t0 = time.time()
    n = 0
    last_seq = None
    while time.time() - t0 < seconds:
        try:
            d = call("/api/imuraw")
        except Exception:
            time.sleep(0.02)
            continue
        # HTTP polling is slower than the MCU's frame rate, so the same frame comes back more than
        # once. Counting duplicates as evidence of life would hide a frozen sensor, and counting
        # them as evidence of death would condemn a healthy one -- dedupe on the frame counter.
        if d.get("seq") == last_seq:
            time.sleep(0.01)
            continue
        last_seq = d.get("seq")
        n += 1
        for i, v in enumerate(d["imu"]):
            mags[i].append(math.sqrt(sum(x * x for x in v[:3])))
            for j in range(3):
                seen[i][j].add(v[3 + j])
        time.sleep(0.02)
    ok = True
    for name, i in zip(("torso", "l_foot", "r_foot"), range(3)):
        dis = min(len(s) for s in seen[i])
        mag = sum(mags[i]) / max(len(mags[i]), 1)
        bad = []
        # A hung, motionless robot legitimately gives a gyro only a handful of distinct values, so
        # the test cannot be "lots of variety". The observed failure is unmistakable and needs no
        # margin: a dead axis returns EXACTLY ONE value for thousands of frames, while its healthy
        # neighbours on the same board return dozens.
        if n >= 10 and dis < 3:
            bad.append("FROZEN (%d distinct in %d frames)" % (dis, n))
        if not (7.5 <= mag <= 12.0):
            bad.append("accel magnitude %.2f, expected ~9.8" % mag)
        print("  %-7s |a| %5.2f  gyro distinct %-4d %s" % (name, mag, dis, "  ".join(bad)))
        if bad:
            ok = False
    if not ok:
        print("!! POST /api/reinit and run this again. If reinit does not fix it, app stop/start.")
    return ok


def preflight(want_ovs):
    s = call("/api/state")
    print("  ready=%s  running=%s  blockers=%s" % (s.get("ready"), s.get("running"), s.get("blockers")))
    if not s.get("ready"):
        print("!! not ready -- check /api/state")
        return False
    if s.get("blockers"):
        print("!! blockers are not empty -- POST /api/reinit, then app stop/start if that fails")
        return False
    if s.get("running"):
        print("!! the control loop is already running -- POST /api/stop first")
        return False
    adc = s.get("adc") or []
    live = [a for a in adc if a and a > 6]
    if not live:
        print("!! every ADC channel reads 0 -- the servo rail is OFF. The Track 3 policy does not")
        print("   read the joints, but the robot cannot stand without servo power.")
        return False
    p = call("/api/pot?ovs=%d" % want_ovs, method="POST")
    print("  pot: %s" % p)
    if p.get("oversample") != want_ovs:
        print("!! asked for oversample %d, board reports %s" % (want_ovs, p.get("oversample")))
        return False
    if want_ovs == 0:
        print("   scanning OFF -- potPos/potVel are frozen. Correct for Track 3 (no joint inputs),")
        print("   FATAL for the Track 2 champion. Set ovs=1 before rolling back.")
    return imu_health()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fall-deg", type=float, default=55.0, help="torso tilt that counts as fallen")
    ap.add_argument("--dwell", type=float, default=0.30, help="seconds past fall-deg before it counts")
    ap.add_argument("--max", type=float, default=90.0, help="give up and stop after this many seconds")
    ap.add_argument("--hz", type=float, default=20.0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--start-deg", type=float, default=14.0,
                    help="refuse to start if the torso is already leaning more than this; "
                         "upright on this robot reads about 8-10 deg, not 0")
    ap.add_argument("--ovs", type=int, default=0, choices=(0, 1),
                    help="0 = stop scanning the pots entirely (needs the potScanOn firmware, and is "
                         "only safe for a policy with no joint inputs); 1 = scan as usual")
    ap.add_argument("--prepose", type=float, default=0.0,
                    help="seconds to hold the DEFAULT POSE under power before releasing into the "
                         "policy. Lets the robot stand itself up instead of being hand-posed while "
                         "limp, which is what put trial g2 at 18.5 deg and past the gate")
    ap.add_argument("--trackrec", type=float, default=0.0,
                    help="also record command-vs-measurement for this many seconds from the "
                         "moment the policy takes over. Needs ovs>=1. Read it back with "
                         "GET /api/trackrec after the trial")
    ap.add_argument("--watch", action="store_true", help="print live tilt and exit on Ctrl-C")
    ap.add_argument("--trace",
                    default="/home/dynamix/ws/PLEN_ISAAC/logs/stages/track3_handsoff_trace.jsonl")
    a = ap.parse_args()

    if a.watch:
        print("live torso tilt -- 0 deg = upright. Ctrl-C to stop. Nothing is started.")
        try:
            while True:
                t, m = torso_tilt()
                print("\r  tilt %6.1f deg   |g| %5.2f m/s2   " % (t, m), end="", flush=True)
                time.sleep(0.1)
        except KeyboardInterrupt:
            print()
        return 0

    # --trackrec needs the wiper scan ON, and --ovs defaults to 0 because standing wants it OFF.
    # Left silent, the combination records ten frozen columns and scores gain 0.000 on every tapped
    # joint -- which reads as a total actuator failure rather than as a missing input. It did
    # exactly that once. Refuse instead.
    if a.trackrec > 0 and a.ovs == 0:
        print("!! --trackrec %.0f with --ovs 0: the scan would be OFF and potPos frozen, so every"
              % a.trackrec)
        print("   measured column reads a constant and gain scores 0.000. Pass --ovs 1.")
        print("   (The timing itself would still be valid, but ovs=1 shakes ~3.5x more, so the")
        print("    seconds are NOT comparable with the ovs=0 trials.)")
        return 1

    print("== pre-flight ==")
    if not preflight(a.ovs):
        return 1

    preposed = False
    if a.prepose > 0:
        # Let the ROBOT stand itself up. Hand-posing a limp machine is what put one trial at
        # 18.5 deg, past the gate, with the operator's hands the only thing that had ever held it
        # square. holdpose energises the servos at the default pose WITHOUT running the policy;
        # the targets probe is what feeds the MCU watchdog meanwhile, which is why main.py refuses
        # holdpose without it.
        print()
        print("== pre-pose ==  driving to the default pose, holding %.1f s" % a.prepose)
        print("   HANDS OFF ALREADY -- the servos are about to take the weight")
        r = call("/api/noopprobe?on=1&m=targets&hz=100", method="POST")
        if not r.get("on"):
            print("!! could not start the targets probe: %s" % r)
            return 1
        r = call("/api/holdpose", method="POST")
        if not r.get("outputs"):
            call("/api/noopprobe?on=0", method="POST")
            print("!! holdpose did not enable the outputs: %s" % r)
            return 1
        # Print the tilt while it holds, so the pose can be straightened against the number that
        # the gate will actually judge -- rather than finding out afterwards that it was 30 deg.
        # Holding a pose keeps the LEGS right; it does not stand a leaning body up, so this is the
        # window in which the robot has to be set square.
        t_end = time.time() + a.prepose
        while True:
            left = t_end - time.time()
            if left <= 0:
                break
            tl, mg = torso_tilt()
            if left <= 2.0:
                print("   %4.1f s left  tilt %5.1f deg   <-- HANDS OFF NOW" % (left, tl),
                      flush=True)
            else:
                print("   %4.1f s left  tilt %5.1f deg   %s"
                      % (left, tl, "ok" if tl <= a.start_deg else "TOO FAR -- straighten it"),
                      flush=True)
            time.sleep(0.5)
        preposed = True

    t0_tilt, mag = torso_tilt()
    print("  torso tilt right now: %.1f deg  (|g| %.2f)" % (t0_tilt, mag))
    # Trials are only comparable if they start from the same pose. Upright on this robot reads about
    # 8-10 deg, not 0 -- that is the torso IMU's mounting angle. A trial started at 20.6 deg fell in
    # 0.52 s on 2026-09-04 and measured the starting lean, not the policy.
    if t0_tilt > a.start_deg:
        print("!! starting tilt %.1f deg is past the %.1f deg gate -- the robot is already leaning,"
              % (t0_tilt, a.start_deg))
        print("   and the trial would measure the lean, not the policy. Stand it up straighter.")
        print("   `--watch` shows live tilt; upright on this robot reads about 8-10 deg.")
        if preposed:
            call("/api/noopprobe?on=0", method="POST")
        return 1

    print()
    if preposed:
        # The probe and the control loop both write t10_targets, so the probe must stop before the
        # loop starts -- and nothing feeds the watchdog in between, which cuts OE after 50 ms. Both
        # calls are issued from here, back to back, so the gap is one HTTP round trip rather than a
        # human's reaction time.
        print("== RELEASING INTO THE POLICY ==")
        call("/api/noopprobe?on=0", method="POST")
    else:
        print("== HANDS OFF NOW ==  starting the control loop in 5 s; do not touch the robot")
        for i in range(5, 0, -1):
            print("   %d..." % i, flush=True)
            time.sleep(1.0)

    r = call("/api/start", method="POST")
    t0 = time.time()
    if not r.get("ok"):
        print("!! start failed: %s" % r)
        return 1
    print("   loop running, clock started")

    if a.trackrec > 0:
        # Record command-vs-measurement DURING the fall. The hung capture measured the actuator
        # unloaded, which is its best case; the swing foot fails while the legs carry body weight,
        # and this is the only condition where that is true. Armed after the loop starts so the
        # window covers the run itself, and it needs the pot scan on (ovs>=1) or every measured
        # column is frozen.
        try:
            _tr = call("/api/trackrec?secs=%.1f" % a.trackrec, method="POST")
            print("   trackrec armed: %.0f s, budget %s rows" % (a.trackrec, _tr.get("budget")))
        except Exception as exc:
            print("   trackrec arm FAILED (%s) -- the timing is still valid" % exc)

    period = 1.0 / a.hz
    past_since = None
    fell_at = None
    peak = 0.0
    samples = []
    # The policy eats l_foot_acc and l_foot_gyro. That sensor froze four times on 2026-09-04, and a
    # frozen one keeps returning a plausible-looking constant, so a trial can look clean while the
    # policy was fed a constant foot. Watch it DURING the run, not only before.
    lf_seen = [set(), set(), set()]
    tty = sys.stdout.isatty()
    last_print = 0.0
    cut_at = None
    cut_why = ""
    saw_outputs = False
    arm_grace = 2.0
    last_state = {}
    next_state = 0.0
    try:
        while True:
            now = time.time()
            el = now - t0
            if el > a.max:
                break

            # THE CHECK THIS TIMER WAS MISSING. Torso tilt alone says a limp robot propped up by its
            # own servo friction is "standing" -- on 2026-09-04 it scored a limp robot at 60 s and
            # the operator's eyes caught it. `outputs` is status bit 1, the MCU's OE line, and
            # main.py's own comment calls it the only truthful answer to whether the servos are
            # being driven. `running` only means the host loop is looping.
            if now >= next_state:
                next_state = now + 0.25
                try:
                    last_state = call("/api/state")
                except Exception:
                    last_state = {}
                if last_state:
                    # Arm the check only once outputs have actually been seen live, exactly as
                    # main.py's own guard does. The first frames the loop sees were captured before
                    # t10_enable landed and still read OE off; enforcing on those voids the trial at
                    # 0.00 s, which is what happened on the first run of this check.
                    if last_state.get("outputs"):
                        saw_outputs = True
                    elif saw_outputs:
                        cut_at, cut_why = el, "MCU cut the outputs (OE off)"
                        break
                    elif el > arm_grace:
                        cut_at = el
                        cut_why = ("the outputs never came on within %.1f s -- t10_enable did not "
                                   "land" % arm_grace)
                        break
                    if not last_state.get("running", True):
                        cut_at = el
                        cut_why = "the control loop stopped: %s" % (last_state.get("err") or "?")
                        break

            try:
                d = call("/api/imuraw")
                t, m = tilt_deg(d["imu"][0])
                for j in range(3):
                    lf_seen[j].add(d["imu"][1][3 + j])
            except Exception:
                time.sleep(period)
                continue
            peak = max(peak, t)
            samples.append((round(el, 3), round(t, 1)))
            if t > a.fall_deg:
                if past_since is None:
                    past_since = now
                elif now - past_since >= a.dwell:
                    fell_at = past_since - t0
                    break
            else:
                past_since = None
            if tty:
                print("\r   t %6.2f s   tilt %6.1f deg   peak %5.1f   " % (el, t, peak),
                      end="", flush=True)
            elif el - last_print >= 5.0:
                last_print = el
                print("   t %6.2f s   tilt %6.1f deg   peak %5.1f" % (el, t, peak), flush=True)
            time.sleep(period)
    except KeyboardInterrupt:
        print("\n   interrupted by hand -- this trial is VOID (a touched trial measures the hand)")
        call("/api/stop", method="POST")
        return 2
    finally:
        print()

    call("/api/stop", method="POST")

    lf_distinct = min(len(s) for s in lf_seen)
    if lf_distinct < 3:
        print("!! l_foot gyro took %d distinct values during the run -- it was FROZEN, so the policy"
              % lf_distinct)
        print("   was fed a constant left foot. This trial does NOT measure the intended setup.")
    else:
        print("   l_foot stayed alive during the run (%d distinct gyro values)" % lf_distinct)

    try:
        fin = call("/api/state")
    except Exception:
        fin = last_state or {}
    print("   watchdog_trips %s   max_cmd_gap_ms %s   cmd_gaps_over_wd %s   steps %s   overruns %s"
          % (fin.get("watchdog_trips"), fin.get("max_cmd_gap_ms"), fin.get("cmd_gaps_over_wd"),
             fin.get("steps"), fin.get("overruns")))

    if cut_at is not None:
        print("== VOID at %.2f s ==  %s" % (cut_at, cut_why))
        print("   The robot was NOT being driven after this point. Whatever it did next it did on")
        print("   servo friction alone, so this is NOT a time-to-fall. Fix the link, then re-run.")
        result = cut_at
        verdict = "VOID -- outputs cut"
    elif fell_at is None:
        print("== STILL UP after %.0f s ==  peak tilt %.1f deg, driven the whole time" % (a.max, peak))
        result = a.max
        verdict = "no fall within max"
    else:
        print("== FELL at %.2f s ==  peak tilt %.1f deg" % (fell_at, peak))
        result = fell_at
        verdict = "fell"

    try:
        os.makedirs(os.path.dirname(a.trace), exist_ok=True)
        with open(a.trace, "a") as fh:
            fh.write(json.dumps({
                "when": time.strftime("%Y-%m-%d %H:%M:%S"), "tag": a.tag,
                "seconds": round(result, 2), "verdict": verdict, "ovs": a.ovs,
                "fall_deg": a.fall_deg, "dwell": a.dwell,
                "peak_deg": round(peak, 1), "start_tilt_deg": round(t0_tilt, 1),
                "l_foot_distinct": lf_distinct, "cut_why": cut_why,
                "watchdog_trips": fin.get("watchdog_trips"),
                "max_cmd_gap_ms": fin.get("max_cmd_gap_ms"),
                "cmd_gaps_over_wd": fin.get("cmd_gaps_over_wd"),
                "overruns": fin.get("overruns"), "steps": fin.get("steps"),
                "trace": samples,
            }) + "\n")
        print("   appended to %s" % a.trace)
    except Exception as exc:
        print("   (trace not written: %s)" % exc)

    print()
    print("   Your eyes are the verdict. If it looked different from this number, say so.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
