#!/usr/bin/env python3
"""What does the pot oversampling knob cost in servo shake? A/B it properly, on the robot.

WHY THIS EXISTS. On 2026-08-21 the board was found running at `oversample = 4`, not the 1 the
handoff says was shipped: `main.py`'s startup call to `t10_set_pot(1, -1, -1)` times out every so
often and falls back silently to the sketch default. Nothing reports it -- `/api/state` does not
carry `oversample`, so a session can measure a whole evening at double the disturbance and never
know.

2026-08-12's dose-response (one servo, hung, holdpose, 25 s each) says the knob matters:

```
  ovs=1 settle=120     6.00 % of samples over 0.5 rad/s
  ovs=8 settle=120    15.11 %
```

but it also says the SAME setting re-measured reads 6.00 % and 4.42 % -- a +-20-25 % spread on a
single 25 s capture. So one A against one B proves nothing. This alternates A/B/A/B/A/B and reports
each run plus the per-condition median, which is what that spread requires.

METRIC, chosen to match 2026-08-12 so the numbers can be compared: every per-axis gyro reading from
all three IMUs (3 sensors x 3 axes per frame), and the fraction of them over 0.5 rad/s. p99, max and
RMS over the same pool. The IMUs share nothing with the potentiometers, which is the entire reason
they are the instrument here.

PRECONDITIONS:

* robot HUNG and UNTOUCHED, and given time to stop swinging -- a swinging body shows on every IMU
  at once and would be counted as shake. The script refuses to start if the limp floor is not clean.
* all three IMUs alive AND actually producing data. A cold boot can leave a sensor whose presence
  bit reads green returning frozen values (seen 2026-08-21: accel magnitude 0.45 and 81.15 m/s2
  against the ~9.8 it must be). The script checks the accel magnitude, not the blocker list.
* servo power ON.

The servos are energised at the DEFAULT pose for the duration (~3 minutes) and released at the end
by switching the targets probe off, which lets the MCU watchdog trip and the outputs go limp. That
happens in a `finally`, so it also happens on Ctrl-C or any error.

Usage:

  python3 scripts/track2_pot_ovs_ab.py                       # 1,4,1,4,1,4 x 25 s
  python3 scripts/track2_pot_ovs_ab.py --seq 1,4 --dur 40 --out shake.jsonl
"""

import argparse
import http.client
import json
import math
import statistics
import sys
import time

NAMES = ["torso", "l_foot", "r_foot"]
THR = 0.5                 # rad/s, 2026-08-12's threshold
BASELINE = 1              # both knobs ship at 1; the board must be left there
REPLY_KEY = {"ovs": "oversample", "rail": "rail_div"}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="192.168.0.173")
    p.add_argument("--port", type=int, default=7091)
    p.add_argument("--seq", default="1,4,1,4,1,4", help="knob values, in run order")
    p.add_argument("--knob", default="ovs", choices=("ovs", "rail"),
                   help="ovs = per-channel oversampling; rail = how often mux channel 12 (an "
                        "UNWIRED, floating input) is visited. Both default to 1 on the board.")
    p.add_argument("--dur", type=float, default=25.0, help="seconds per run (2026-08-12 used 25)")
    p.add_argument("--settle", type=int, default=120, help="us, held fixed across the sweep")
    p.add_argument("--out", default=None, help="optional .jsonl of every captured frame")
    return p.parse_args()


class Board:
    def __init__(self, host, port):
        self.host, self.port = host, port
        self.c = None
        self._connect()

    def _connect(self):
        if self.c is not None:
            try:
                self.c.close()
            except Exception:  # noqa: BLE001
                pass
        self.c = http.client.HTTPConnection(self.host, self.port, timeout=8)

    def req(self, method, path, retries=3):
        for _ in range(retries):
            try:
                self.c.request(method, path)
                return json.loads(self.c.getresponse().read())
            except Exception:  # noqa: BLE001
                self._connect()
        raise RuntimeError(f"board did not answer {method} {path}")

    def get(self, path):
        return self.req("GET", path)

    def post(self, path):
        return self.req("POST", path)


def capture(board, dur, sink=None, tag=""):
    """Unique uplink frames only -- polling is faster than the 100 Hz push, so `seq` de-dupes."""
    seen, rows, t0 = None, [], time.time()
    while time.time() - t0 < dur:
        d = board.get("/api/imuraw")
        if d.get("seq") != seen:
            seen = d["seq"]
            rows.append(d["imu"])
            if sink is not None:
                sink.write(json.dumps({"ovs": tag, **d}) + "\n")
    return rows, len(rows) / (time.time() - t0)


def stats(rows):
    vals = sorted(abs(r[i][3 + k]) for r in rows for i in range(3) for k in range(3))
    n = len(vals)
    if n == 0:
        return None
    return {
        "n": n,
        "frac": 100.0 * sum(1 for v in vals if v > THR) / n,
        "p99": vals[int(0.99 * n)],
        "max": vals[-1],
        "rms": math.sqrt(sum(v * v for v in vals) / n),
    }


def accel_ok(rows):
    """Every IMU must read ~1 g. Catches the frozen-sensor false green."""
    bad = []
    for i, nm in enumerate(NAMES):
        m = sorted(math.sqrt(sum(v * v for v in r[i][:3])) for r in rows)
        med = m[len(m) // 2]
        if not (7.0 < med < 13.0):
            bad.append(f"{nm} accel {med:.2f} m/s2")
    return bad


def frozen(rows, min_frac=0.05):
    """Which IMUs stopped producing new numbers DURING the run.

    Added 2026-08-21 after a block was lost to it: three consecutive 25 s captures at different
    settings returned byte-identical statistics (11.11 % = exactly 1/9 of the axes, p99 == max ==
    1.369). The start-of-run accel check cannot see a sensor that dies halfway, so every run is now
    checked on its own frames. A live MPU6050 at +-1000 deg/s has an LSB of 5.3e-4 rad/s, so a
    healthy 2000-frame capture has thousands of distinct values; a stuck one has a handful."""
    bad = []
    for i, nm in enumerate(NAMES):
        tup = {tuple(r[i][3:]) for r in rows}
        if len(tup) < max(3, int(min_frac * len(rows))):
            bad.append(f"{nm} gyro took only {len(tup)} distinct values in {len(rows)} frames")
    return bad


def main():
    a = parse_args()
    seq = [int(x) for x in a.seq.split(",")]
    board = Board(a.host, a.port)

    st = board.get("/api/state")
    if st["blockers"]:
        print(f"[OVS] blockers: {st['blockers']}")
        print("[OVS] holdpose will be refused. POST /api/reinit, or app stop / app start.")
        return 2
    live = [x for x in st["adc"] if x >= 0]
    if not live or max(live) < 1500:
        print("[OVS] servo power is OFF (adc all near zero). Switch it on.")
        return 2

    print("[OVS] checking the limp floor -- hung, untouched, servos powered but not driven")
    rows, hz = capture(board, 6.0)
    bad = accel_ok(rows)
    if bad:
        print(f"[OVS] IMU DATA IS NOT LIVE: {'; '.join(bad)} (must be ~9.8 m/s2).")
        print("[OVS] A presence bit can read green while the sensor returns frozen values.")
        print("[OVS] app stop / app start, then re-check. Aborting.")
        return 2
    floor = stats(rows)
    print(f"[OVS] floor: {floor['frac']:.2f} % over {THR} rad/s, max {floor['max']:.3f}, "
          f"{floor['n']} samples at {hz:.0f} Hz")
    if floor["frac"] > 1.0:
        print("[OVS] the robot is still moving with the servos LIMP. Let it stop swinging first.")
        return 2

    sink = open(a.out, "w") if a.out else None
    runs = []
    energised = False
    try:
        r = board.post("/api/noopprobe?m=targets")
        if not r.get("on"):
            print(f"[OVS] targets probe did not start: {r}")
            return 2
        r = board.post("/api/holdpose")
        if not r.get("outputs"):
            print(f"[OVS] holdpose refused: {r}")
            return 2
        energised = True
        print(f"[OVS] servos energised at the default pose. {len(seq)} runs x {a.dur:.0f} s\n")
        time.sleep(2.0)                       # let the joints arrive before measuring

        for k, ovs in enumerate(seq):
            got = board.post(f"/api/pot?{a.knob}={ovs}&settle={a.settle}")
            if int(got[REPLY_KEY[a.knob]]) != ovs:
                print(f"[OVS] asked {a.knob}={ovs}, board reports {got}")
                return 2
            time.sleep(1.0)
            rows, hz = capture(board, a.dur, sink, tag=str(ovs))
            s = stats(rows)

            # Three guards, each of which cost a whole block on 2026-08-21 before it existed.
            bad = accel_ok(rows) + frozen(rows)
            if bad:
                print(f"[OVS] run {k + 1}: SENSOR DIED MID-RUN -- {'; '.join(bad)}")
                print("[OVS] aborting; every run from here would be fiction. app stop / app start.")
                return 3
            if s["p99"] == s["max"]:
                print(f"[OVS] run {k + 1}: degenerate distribution (p99 == max == {s['max']:.3f}). "
                      "Aborting.")
                return 3
            if not board.get("/api/state")["outputs"]:
                print(f"[OVS] run {k + 1}: OUTPUTS WENT LIMP during the run (watchdog?). Aborting.")
                return 3

            runs.append((ovs, s))
            print(f"[OVS] run {k + 1}/{len(seq)}  {a.knob}={ovs}   {s['frac']:6.2f} % >{THR}   "
                  f"p99 {s['p99']:5.3f}   max {s['max']:6.3f}   rms {s['rms']:5.3f}   "
                  f"({len(rows)} frames at {hz:.0f} Hz)")
    finally:
        try:
            board.post(f"/api/pot?{a.knob}={BASELINE}&settle={a.settle}")
            print(f"\n[OVS] restored {a.knob}={BASELINE} settle={a.settle} us")
        except Exception as exc:  # noqa: BLE001
            print(f"[OVS] *** could not restore the pot knobs: {exc!r}")
        if energised:
            try:
                board.post("/api/noopprobe?m=targets&on=0")
                print("[OVS] targets probe off -- the MCU watchdog releases the outputs in ~50 ms")
            except Exception as exc:  # noqa: BLE001
                print(f"[OVS] *** COULD NOT RELEASE THE SERVOS: {exc!r}")
                print("[OVS] *** do it by hand: curl -X POST "
                      f"'http://{a.host}:{a.port}/api/noopprobe?m=targets&on=0'")
        if sink:
            sink.close()
            print(f"[OVS] frames -> {a.out}")

    print(f"\n{a.knob:>5} | " + " | ".join(f"{'run ' + str(i + 1):>8}"
                                          for i in range(max(seq.count(v) for v in set(seq))))
          + " |   median")
    print("-" * 6 + "+" + "-" * 60)
    med = {}
    for ovs in sorted(set(seq)):
        fr = [s["frac"] for v, s in runs if v == ovs]
        med[ovs] = statistics.median(fr)
        print(f"{ovs:5d} | " + " | ".join(f"{x:8.2f}" for x in fr) + f" |  {med[ovs]:7.2f} %")
    print(f"\n[OVS] limp floor {floor['frac']:.2f} %")

    if len(med) == 2:
        lo, hi = sorted(med)
        d = med[hi] - med[lo]
        rel = med[hi] / med[lo] if med[lo] > 0 else float("inf")
        spread = {v: (max(s["frac"] for w, s in runs if w == v)
                      - min(s["frac"] for w, s in runs if w == v)) for v in med}
        print(f"[OVS] {a.knob}={hi} is {d:+.2f} points ({rel:.2f}x) over {a.knob}={lo}")
        print(f"[OVS] within-condition spread: {a.knob}={lo} {spread[lo]:.2f} pts, "
              f"{a.knob}={hi} {spread[hi]:.2f} pts")
        if abs(d) > max(spread.values()):
            print(f"[OVS] VERDICT: the difference EXCEEDS the within-condition spread. Real.")
            print(f"[OVS]          {a.knob}={hi} differs from {a.knob}={lo} by {d:.2f} points.")
        else:
            print("[OVS] VERDICT: the difference is INSIDE the run-to-run spread. Not separable")
            print("[OVS]          at this sample size -- raise --dur or add more alternations")
            print("[OVS]          before claiming either way.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n[OVS] interrupted. RELEASE THE SERVOS IF THE FINALLY BLOCK DID NOT:")
        print("        curl -X POST 'http://192.168.0.173:7091/api/noopprobe?m=targets&on=0'")
        sys.exit(130)
