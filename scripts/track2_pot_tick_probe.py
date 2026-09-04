#!/usr/bin/env python3
"""Is the `oversample` dose-response an ANALOG effect, or just the MCU tick blowing its budget?

WHY THIS EXISTS. On 2026-08-21 the shake was shown to scale with how long the multiplexer dwells on
a wiper: oversampling 1 -> 8 costs 2.3x, replicated twice. Three analog explanations were then
killed -- the ADC's sample-and-hold (a unity-gain buffer after the mux changed the ratio from 2.23
to 2.28, i.e. not at all), a large capacitor on SIG (measured under 2 nF, so it was never fitted),
and the unwired floating mux channel 12 (skipping it with rail_div 64 changed nothing).

But oversampling does something else nobody has controlled for: it makes the TICK LONGER. Ten
channels x 7 extra conversions x 37.4 us is ~2.6 ms added to a tick whose loaded budget is already
8.5 ms. A tick that overruns starves the host's targets probe, and the MCU watchdog releases the
outputs -- servos go limp and then grab again, which IS a lurch. `watchdog_trips` reached 4 and
`max_cmd_gap_ms` read 10037 on this board today, but nobody recorded WHICH runs produced them.

If ovs=8 produces watchdog activity or tick overruns and ovs=1 does not, the dose-response is an
artefact of the command path and every analog conclusion drawn from it has to be re-examined.

The MCU counters are read a few times per run so the sampling itself adds almost no bridge traffic.
`max_cmd_gap_ms` and the trip counters are cumulative, so what matters is the DELTA across a run.

Preconditions are the same as `track2_pot_ovs_ab.py`: hung, untouched, servo power on, all three
IMUs actually producing data.

Usage:

  python3 scripts/track2_pot_tick_probe.py                 # 1,8,1,8 x 25 s
  python3 scripts/track2_pot_tick_probe.py --seq 1,8 --dur 40
"""

import argparse
import http.client
import json
import math
import statistics
import sys
import time

NAMES = ["torso", "l_foot", "r_foot"]
THR = 0.5
COUNTERS = ["watchdog_trips", "mcu_overruns", "overruns", "cmd_gaps_over_wd", "i2c_err",
            "gaps", "bad", "rx_discard"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="192.168.0.173")
    p.add_argument("--port", type=int, default=7091)
    p.add_argument("--seq", default="1,8,1,8", help="knob values, in run order")
    p.add_argument("--knob", default="ovs", choices=("ovs", "predrain"),
                   help="ovs lengthens the tick AND lengthens the mux dwell -- the two are "
                        "confounded. predrain lengthens the tick ONLY (each Bridge.update() call "
                        "costs ~1.1 ms and touches neither the ADC nor the mux), so it is the "
                        "control that separates them.")
    p.add_argument("--dur", type=float, default=25.0)
    p.add_argument("--settle", type=int, default=120)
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


def run_one(board, dur):
    """Capture IMU frames while sampling the MCU's own health counters twice a second."""
    st0 = board.get("/api/state")
    seen, rows, ticks, t0, nxt = None, [], [], time.time(), 0.0
    while True:
        el = time.time() - t0
        if el >= dur:
            break
        if el >= nxt:
            nxt = el + 2.0
            s = board.get("/api/state")
            ticks.append((s["mcu_tick_us"], s["max_cmd_gap_ms"], s["outputs"]))
        d = board.get("/api/imuraw")
        if d.get("seq") != seen:
            seen = d["seq"]
            rows.append(d["imu"])
    st1 = board.get("/api/state")
    return rows, ticks, st0, st1


def stats(rows):
    vals = sorted(abs(r[i][3 + k]) for r in rows for i in range(3) for k in range(3))
    n = len(vals)
    return {"n": n, "frac": 100.0 * sum(1 for v in vals if v > THR) / n,
            "p99": vals[int(0.99 * n)], "max": vals[-1]}


def live(rows):
    bad = []
    for i, nm in enumerate(NAMES):
        m = sorted(math.sqrt(sum(v * v for v in r[i][:3])) for r in rows)
        if not (7.0 < m[len(m) // 2] < 13.0):
            bad.append(f"{nm} accel {m[len(m) // 2]:.2f}")
        if len({tuple(r[i][3:]) for r in rows} ) < 3:
            bad.append(f"{nm} gyro frozen")
    return bad


def main():
    a = parse_args()
    seq = [int(x) for x in a.seq.split(",")]
    board = Board(a.host, a.port)

    st = board.get("/api/state")
    if st["blockers"]:
        print(f"[TICK] blockers: {st['blockers']} -- POST /api/reinit or app stop/start.")
        return 2
    lv = [x for x in st["adc"] if x >= 0]
    if not lv or max(lv) < 1500:
        print("[TICK] servo power is OFF.")
        return 2

    rows, _, _, _ = run_one(board, 5.0)
    if live(rows):
        print(f"[TICK] IMU not live: {live(rows)}")
        return 2
    f = stats(rows)
    print(f"[TICK] limp floor {f['frac']:.2f} % over {THR} rad/s, max {f['max']:.3f}")
    if f["frac"] > 1.0:
        print("[TICK] robot still moving with servos limp. Let it settle.")
        return 2

    out, energised = [], False
    try:
        if not board.post("/api/noopprobe?m=targets").get("on"):
            print("[TICK] targets probe did not start")
            return 2
        r = board.post("/api/holdpose")
        if not r.get("outputs"):
            print(f"[TICK] holdpose refused: {r}")
            return 2
        energised = True
        print(f"[TICK] servos energised. {len(seq)} runs x {a.dur:.0f} s\n")
        time.sleep(2.0)

        for k, ovs in enumerate(seq):
            if a.knob == "ovs":
                got = board.post(f"/api/pot?ovs={ovs}&settle={a.settle}")
                ok = int(got["oversample"]) == ovs
            else:
                got = board.post(f"/api/predrain?n={ovs}")
                ok = int(got["n"]) == ovs
            if not ok:
                print(f"[TICK] asked {a.knob}={ovs}, got {got}")
                return 2
            time.sleep(1.0)
            rows, ticks, st0, st1 = run_one(board, a.dur)
            bad = live(rows)
            s = stats(rows)
            dc = {c: st1.get(c, 0) - st0.get(c, 0) for c in COUNTERS}
            tk = [t[0] for t in ticks]
            gap = st1["max_cmd_gap_ms"] - st0["max_cmd_gap_ms"]
            limp = sum(1 for t in ticks if not t[2])
            out.append((ovs, s, dc, tk, gap, limp, bad))
            print(f"[TICK] run {k + 1}/{len(seq)}  {a.knob}={ovs}   shake {s['frac']:6.2f} %   "
                  f"tick median {statistics.median(tk):5.0f} us  max {max(tk):5.0f} us")
            print(f"         counters this run: "
                  + "  ".join(f"{c}+{dc[c]}" for c in COUNTERS if dc[c]) or "         counters: all zero")
            print(f"         max_cmd_gap grew {gap:+d} ms;  outputs seen LIMP in {limp}/{len(ticks)} polls"
                  + (f";  SENSOR: {bad}" if bad else ""))
    finally:
        try:
            board.post(f"/api/pot?ovs=1&settle={a.settle}")
            board.post("/api/predrain?n=0")
            print("\n[TICK] restored ovs=1 settle=120 us, predrain=0")
        except Exception as exc:  # noqa: BLE001
            print(f"[TICK] *** could not restore the knobs: {exc!r}")
        if energised:
            try:
                board.post("/api/noopprobe?m=targets&on=0")
                print("[TICK] targets probe off -- servos released")
            except Exception as exc:  # noqa: BLE001
                print(f"[TICK] *** COULD NOT RELEASE SERVOS: {exc!r}")

    print(f"\n{a.knob:>8} {'shake%':>8} {'tick med':>9} {'tick max':>9} {'wd trips':>9} "
          f"{'mcu ovr':>8} {'gap+ms':>7} {'limp':>5}")
    for ovs, s, dc, tk, gap, limp, _ in out:
        print(f"{ovs:8d} {s['frac']:8.2f} {statistics.median(tk):9.0f} {max(tk):9.0f} "
              f"{dc['watchdog_trips']:9d} {dc['mcu_overruns']:8d} {gap:7d} {limp:5d}")

    hi = [o for o in out if o[0] == max(seq)]
    lo = [o for o in out if o[0] == min(seq)]
    trips_hi = sum(o[2]["watchdog_trips"] + o[2]["mcu_overruns"] for o in hi)
    trips_lo = sum(o[2]["watchdog_trips"] + o[2]["mcu_overruns"] for o in lo)
    sh_hi = statistics.median([o[1]["frac"] for o in hi])
    sh_lo = statistics.median([o[1]["frac"] for o in lo])
    tk_hi = statistics.median([statistics.median(o[3]) for o in hi])
    tk_lo = statistics.median([statistics.median(o[3]) for o in lo])
    print(f"\n[TICK] shake {sh_lo:.2f} % -> {sh_hi:.2f} %   tick {tk_lo:.0f} -> {tk_hi:.0f} us   "
          f"overrun+trip events {trips_lo} -> {trips_hi}")

    if a.knob == "predrain":
        # predrain moves the tick WITHOUT touching the mux, so it isolates the confound.
        print("\n[TICK] predrain lengthens the tick only -- the ADC and the mux are untouched.")
        if sh_hi - sh_lo > 2.0:
            print("[TICK] VERDICT: a LONGER TICK ALONE reproduces the shake. The oversampling")
            print("       dose-response was measuring the tick, not the wiper. The analog story")
            print("       is unsupported and the op-amps would not have helped. Chase the tick.")
        elif sh_hi - sh_lo < 1.0:
            print("[TICK] VERDICT: a longer tick on its own does NOT reproduce the shake. The tick")
            print("       and its overruns are innocent, so the oversampling effect really is the")
            print("       mux dwelling on the wiper. Next: buffer ONE LEG before the mux, with the")
            print("       other leg as the within-run control.")
        else:
            print("[TICK] VERDICT: partial -- the tick explains some of it. Neither story is clean;")
            print("       add alternations before spending money either way.")
    elif trips_hi == 0 and trips_lo == 0:
        print("[TICK] VERDICT: ZERO watchdog trips and ZERO MCU overruns at BOTH settings, so the")
        print("       dose-response is not a command-path artefact.")
    else:
        print(f"[TICK] VERDICT: {trips_hi} overrun/trip events at the high setting against "
              f"{trips_lo} at the low one.")
        print("       The knob changes the tick AND the mux dwell together, so this sweep cannot")
        print("       attribute the shake to either. Re-run with --knob predrain to separate them.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n[TICK] interrupted. RELEASE THE SERVOS IF THE FINALLY BLOCK DID NOT:")
        print("        curl -X POST 'http://192.168.0.173:7091/api/noopprobe?m=targets&on=0'")
        sys.exit(130)
