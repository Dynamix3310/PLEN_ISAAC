#!/usr/bin/env python3
"""Does buffering a wiper BEFORE the multiplexer stop that leg shaking? Left leg against right.

WHY THIS EXISTS. On 2026-08-21 the servo shake was narrowed to one surviving mechanism by
elimination. Five competing explanations died, each to a control:

```
  ADC sample-and-hold charge      a unity-gain buffer AFTER the mux left the ovs dose-response
                                  at 2.28x against 2.23x -- i.e. changed nothing
  a big capacitor on SIG          measured under 2 nF; the specified 100 nF was never fitted
  the floating mux channel 12     rail_div 1 -> 64 changed nothing
  a long tick / MCU overruns      predrain reproduced ovs=8's tick AND its overruns, and the
                                  shake went DOWN, from 2.38 % to 0.90 %
  the ovs=4 startup bug           n=9 against n=9, not separable
```

What survives is that the shake scales with how long the mux DWELLS on a wiper (two independent
knobs, replicated), so the disturbance arrives through the mux connection itself -- the shared SIG
node and its channel-to-channel crosstalk. The only fix for that is a buffer BEFORE the mux, one per
channel, which is what this measures.

THE DESIGN. The five LEFT leg wipers (mux C0-C4) now go through op-amps before reaching the mux;
the five RIGHT leg wipers (C5, C6, C8, C9, C10) are untouched. Both feet carry an IMU, and those
IMUs share nothing with the potentiometers. So the two legs are measured SIMULTANEOUSLY, in the same
run, on the same robot, at the same battery voltage -- there is no cross-session drift to argue
about. 2026-08-12 already showed the feet separate cleanly: with only the right leg powered, 98.8 %
of events were right-dominant.

The `ovs` knob is swept as well, because it is the mechanism's own signature. If the buffers work:

```
  right foot (raw)        rises steeply with ovs, as it always has
  left foot  (buffered)   stays flat near the limp floor
```

A left foot that tracks the right one means the disturbance does not arrive through the mux, and
five sessions of elimination have to start again somewhere else.

Preconditions as ever: hung, untouched, servo power on, all three IMUs actually producing data.
Guards run after every run -- a sensor that dies or an output that goes limp aborts rather than
quietly producing fiction.

Usage:

  python3 scripts/track2_leg_buffer_ab.py                  # 1,8,1,8,8,1,8,1 x 25 s
  python3 scripts/track2_leg_buffer_ab.py --seq 1,1,1,1 --dur 40
"""

import argparse
import http.client
import json
import math
import statistics
import sys
import time

NAMES = ["torso", "l_foot", "r_foot"]
BUFFERED, RAW = 1, 2          # index into NAMES: left leg is buffered, right leg is the control
THR = 0.5


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="192.168.0.173")
    p.add_argument("--port", type=int, default=7091)
    p.add_argument("--seq", default="1,8,1,8,8,1,8,1", help="oversample values, in run order")
    p.add_argument("--dur", type=float, default=25.0)
    p.add_argument("--settle", type=int, default=120)
    p.add_argument("--out", default=None)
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

    def get(self, p):
        return self.req("GET", p)

    def post(self, p):
        return self.req("POST", p)


def capture(board, dur, sink=None, tag=""):
    seen, rows, t0 = None, [], time.time()
    while time.time() - t0 < dur:
        d = board.get("/api/imuraw")
        if d.get("seq") != seen:
            seen = d["seq"]
            rows.append(d["imu"])
            if sink is not None:
                sink.write(json.dumps({"ovs": tag, **d}) + "\n")
    return rows, len(rows) / (time.time() - t0)


def per_sensor(rows, i):
    """Fraction of THIS sensor's three gyro axes over the threshold, plus p99 and max."""
    v = sorted(abs(r[i][3 + k]) for r in rows for k in range(3))
    n = len(v)
    return {"frac": 100.0 * sum(1 for x in v if x > THR) / n, "p99": v[int(0.99 * n)],
            "max": v[-1]}


def guards(rows):
    bad = []
    for i, nm in enumerate(NAMES):
        m = sorted(math.sqrt(sum(x * x for x in r[i][:3])) for r in rows)
        if not (7.0 < m[len(m) // 2] < 13.0):
            bad.append(f"{nm} accel {m[len(m) // 2]:.2f}")
        if len({tuple(r[i][3:]) for r in rows}) < max(3, int(0.05 * len(rows))):
            bad.append(f"{nm} gyro frozen")
    return bad


def main():
    a = parse_args()
    seq = [int(x) for x in a.seq.split(",")]
    board = Board(a.host, a.port)

    st = board.get("/api/state")
    if st["blockers"]:
        print(f"[LEG] blockers: {st['blockers']} -- POST /api/reinit, or app stop / app start.")
        return 2
    lv = [x for x in st["adc"] if x >= 0]
    if not lv or max(lv) < 1500:
        print("[LEG] servo power is OFF.")
        return 2

    rows, _ = capture(board, 6.0)
    g = guards(rows)
    if g:
        print(f"[LEG] IMU not live: {g}")
        return 2
    fl = {i: per_sensor(rows, i) for i in range(3)}
    print(f"[LEG] limp floor   l_foot {fl[BUFFERED]['frac']:.2f} %   "
          f"r_foot {fl[RAW]['frac']:.2f} %   torso {fl[0]['frac']:.2f} %")
    if max(fl[BUFFERED]["frac"], fl[RAW]["frac"]) > 1.0:
        print("[LEG] robot still moving with the servos LIMP. Let it stop swinging.")
        return 2

    sink = open(a.out, "w") if a.out else None
    runs, energised = [], False
    try:
        if not board.post("/api/noopprobe?m=targets").get("on"):
            print("[LEG] targets probe did not start")
            return 2
        r = board.post("/api/holdpose")
        if not r.get("outputs"):
            print(f"[LEG] holdpose refused: {r}")
            return 2
        energised = True
        print(f"[LEG] servos energised. {len(seq)} runs x {a.dur:.0f} s")
        print("[LEG] LEFT leg is buffered before the mux; RIGHT leg is raw.\n")
        time.sleep(2.0)

        for k, ovs in enumerate(seq):
            got = board.post(f"/api/pot?ovs={ovs}&settle={a.settle}")
            if int(got["oversample"]) != ovs:
                print(f"[LEG] asked ovs={ovs}, got {got}")
                return 2
            time.sleep(1.0)
            rows, hz = capture(board, a.dur, sink, tag=str(ovs))
            g = guards(rows)
            if g:
                print(f"[LEG] run {k + 1}: SENSOR DIED MID-RUN -- {g}. Aborting.")
                return 3
            if not board.get("/api/state")["outputs"]:
                print(f"[LEG] run {k + 1}: OUTPUTS WENT LIMP during the run. Aborting.")
                return 3
            b, w = per_sensor(rows, BUFFERED), per_sensor(rows, RAW)
            runs.append((ovs, b, w))
            print(f"[LEG] run {k + 1}/{len(seq)}  ovs={ovs}   "
                  f"LEFT(buffered) {b['frac']:6.2f} %  max {b['max']:6.3f}   |   "
                  f"RIGHT(raw) {w['frac']:6.2f} %  max {w['max']:6.3f}   ({len(rows)} fr, {hz:.0f} Hz)")
    finally:
        try:
            board.post(f"/api/pot?ovs=1&settle={a.settle}")
            print("\n[LEG] restored ovs=1 settle=120 us")
        except Exception as exc:  # noqa: BLE001
            print(f"[LEG] *** could not restore pot knobs: {exc!r}")
        if energised:
            try:
                board.post("/api/noopprobe?m=targets&on=0")
                print("[LEG] targets probe off -- servos released")
            except Exception as exc:  # noqa: BLE001
                print(f"[LEG] *** COULD NOT RELEASE SERVOS: {exc!r}")
        if sink:
            sink.close()
            print(f"[LEG] frames -> {a.out}")

    print(f"\n{'ovs':>4} | {'LEFT (buffered)':>17} | {'RIGHT (raw)':>17} | {'ratio R/L':>10}")
    print("-" * 5 + "+" + "-" * 19 + "+" + "-" * 19 + "+" + "-" * 11)
    for ovs in sorted({o for o, _, _ in runs}):
        lb = [b["frac"] for o, b, _ in runs if o == ovs]
        rw = [w["frac"] for o, _, w in runs if o == ovs]
        ml, mr = statistics.median(lb), statistics.median(rw)
        print(f"{ovs:4d} | {ml:8.2f} % (n={len(lb)}) | {mr:8.2f} % (n={len(rw)}) | "
              f"{mr / ml if ml > 0 else float('inf'):10.2f}")
    print(f"     | limp floor {fl[BUFFERED]['frac']:.2f} % | "
          f"limp floor {fl[RAW]['frac']:.2f} % |")

    hi = max(seq)
    lb_hi = statistics.median([b["frac"] for o, b, _ in runs if o == hi])
    rw_hi = statistics.median([w["frac"] for o, _, w in runs if o == hi])
    lb_lo = statistics.median([b["frac"] for o, b, _ in runs if o == min(seq)])
    rw_lo = statistics.median([w["frac"] for o, _, w in runs if o == min(seq)])
    print()
    if rw_hi > 2 * lb_hi and lb_hi < 2 * lb_lo:
        print("[LEG] VERDICT: the BUFFERED leg does not follow the raw leg up the ovs sweep.")
        print("      Buffering the wiper before the mux removes the disturbance. The mechanism is")
        print("      settled and the ten-channel build is justified.")
    elif abs(rw_hi - lb_hi) < 0.25 * max(rw_hi, lb_hi):
        print("[LEG] VERDICT: both legs behave the SAME. Buffering before the mux changed nothing,")
        print("      so the disturbance does NOT arrive through the mux connection. Do not buy more")
        print("      op-amps -- the surviving hypothesis is wrong and the search restarts.")
    else:
        print("[LEG] VERDICT: partial separation. Report both columns and add alternations before")
        print("      committing to the full build.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n[LEG] interrupted. RELEASE THE SERVOS IF THE FINALLY BLOCK DID NOT:")
        print("        curl -X POST 'http://192.168.0.173:7091/api/noopprobe?m=targets&on=0'")
        sys.exit(130)
