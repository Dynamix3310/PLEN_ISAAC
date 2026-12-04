#!/usr/bin/env python3
"""Is there a LARGE capacitor on the mux SIG node? Free, board-only, ~3 minutes.

WHY THIS EXISTS. The shaking was traced to the act of measuring the potentiometer (2026-08-12), but
the MECHANISM is still open, and the two candidates want different fixes:

```
  A. a big cap on SIG      the mux connects a cap still holding the PREVIOUS channel's voltage to
                           this channel's wiper, and it dumps charge into the servo's feedback node
                           FIX: unsolder one capacitor. Free.
  B. the ADC's own S/H     every conversion pulls a small charge packet out of the wiper
                           FIX: a unity-gain buffer per channel. ~NT$400 and a small board.
```

`HARDWARE_ESP32.md` section 2 specifies a 100 nF on SIG, but it specifies it *together with* a
divider that the operator has confirmed was never built (the wiper never exceeds 3.3 V, so no
attenuation was needed). So the cap may not be there either. Nobody has looked.

THE TEST. Settle time is the delay between selecting a mux channel and converting. If a big cap is
present, RC is 0.2-0.6 ms against a 120 us settle, so the node has NOT arrived and each reading is
dragged toward the PREVIOUS channel in scan order. Lengthening settle lets it arrive.

That gives a SIGNED prediction, which is much sharper than "did the readings move":

```
  reading_i(t) ~= true_i + k(t) * (prev_i - true_i),      k = exp(-t/RC)
  delta_i = reading_i(600us) - reading_i(120us) = (k120 - k600) * (true_i - prev_i)
```

so **delta_i must have the same sign as (adc_i - adc_{i-1})**, and its size must scale with that
gap. With RC = 0.2 ms and the gaps this robot actually has (up to 3800 counts) the deltas would be
hundreds to ~1900 counts -- unmissable. With only mux + trace capacitance (~100 pF, RC ~0.2 us) both
readings are fully settled and delta is noise, uncorrelated with the gap.

SCAN ORDER is the capture's own array order: the sketch loops policy index 0..11 and skips the two
untapped hip yaws (array slots 0 and 1, which read -1), so slot i is always converted immediately
after slot i-1. Slot 2's predecessor is the rail channel, which is read once at the top of the same
block, so slot 2 is reported but excluded from the correlation.

PRECONDITIONS, and the run is void without them:

* servo power ON and the robot holding a pose (`/api/noopprobe?m=targets` then `/api/holdpose`).
  The wiper voltage only exists when the servo is powered, and static joints are what make the
  channel-to-channel gaps constant.
* a CHARGED battery. This exact test was run once before and voided when servo power collapsed
  mid-run (`main.py` L1978). The script re-reads the baseline at the end and refuses to report if
  the two baselines disagree.
* hung or on the ground, either is fine -- this measures the electrical path, not balance.

Restores settle to 120 us on the way out, including on Ctrl-C.

Usage:

  python3 scripts/track2_pot_settle_test.py                      # 120 / 600 / 20 / 120, 15 s each
  python3 scripts/track2_pot_settle_test.py --dur 25 --host 192.168.0.173
"""

import argparse
import http.client
import json
import statistics
import sys
import time

BASELINE = 120          # us, the shipped value; the script must leave the board here
N_SLOTS = 12            # the frame's joint slots; 0 and 1 are the untapped hip yaws


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="192.168.0.173")
    p.add_argument("--port", type=int, default=7091)
    p.add_argument("--dur", type=float, default=15.0, help="seconds per settle setting")
    p.add_argument("--settles", default="120,600,20,120",
                   help="us, in order. First and last should both be the baseline")
    p.add_argument("--out", default=None, help="optional .jsonl to keep the raw samples")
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
        self.c = http.client.HTTPConnection(self.host, self.port, timeout=5)

    def req(self, method, path, retries=3):
        for _ in range(retries):
            try:
                self.c.request(method, path)
                return json.loads(self.c.getresponse().read())
            except Exception:  # noqa: BLE001
                self._connect()
        raise RuntimeError(f"board did not answer {method} {path}")

    def get(self, path, retries=3):
        return self.req("GET", path, retries)

    def set_settle(self, us):
        """Only `settle` is passed; ovs and rail are omitted so the board keeps them.

        `/api/pot` lives in main.py's do_POST, not do_GET -- a GET returns {"error": "not found"}.
        """
        r = self.req("POST", f"/api/pot?settle={int(us)}")
        got = int(r.get("settle_us", -1))
        if got != int(us):
            raise RuntimeError(f"asked for settle={us} us, board reports {got}")
        return r


def capture(board, dur, sink=None, tag=""):
    rows, t0 = [], time.time()
    while time.time() - t0 < dur:
        d = board.get("/api/state")
        row = {"t": round(time.time() - t0, 4), "adc": d.get("adc"),
               "rail": d.get("rail"), "frames": d.get("frames")}
        if row["adc"] is None:
            raise RuntimeError("/api/state has no `adc` -- is the app running?")
        rows.append(row)
        if sink is not None:
            sink.write(json.dumps({"settle": tag, **row}) + "\n")
    el = time.time() - t0
    return rows, len(rows) / el


def medians(rows):
    out = {}
    for ch in range(N_SLOTS):
        v = sorted(r["adc"][ch] for r in rows)
        out[ch] = v[len(v) // 2] if v else None
    out["rail"] = statistics.median(r["rail"] for r in rows)
    return out


def main():
    a = parse_args()
    settles = [int(x) for x in a.settles.split(",")]
    board = Board(a.host, a.port)

    st = board.get("/api/state")
    if st.get("adc") is None:
        print("[SETTLE] /api/state has no `adc`. Start the app first:")
        print("           arduino-app-cli app start user:t10_walk_app")
        return 2
    live = [i for i in range(N_SLOTS) if st["adc"][i] >= 0]
    print(f"[SETTLE] board {a.host}:{a.port}, {len(live)} live pot slots: {live}")
    if len(live) != 10:
        print(f"[SETTLE] expected 10 tapped joints, got {len(live)}. Check the harness before trusting this.")
    if max(st["adc"][i] for i in live) < 1500:
        print("[SETTLE] every channel reads near zero -- SERVO POWER IS OFF. This test needs it ON,")
        print("         holding a pose (/api/noopprobe?m=targets then /api/holdpose). Aborting.")
        return 2

    sink = open(a.out, "w") if a.out else None
    runs = []
    try:
        for us in settles:
            r = board.set_settle(us)
            time.sleep(0.5)                       # let a few ticks run at the new setting
            rows, hz = capture(board, a.dur, sink, tag=str(us))
            m = medians(rows)
            runs.append((us, m, len(rows), hz))
            print(f"[SETTLE] settle={us:4d} us  (ovs={r.get('oversample')})  {len(rows):5d} samples "
                  f"at {hz:5.1f} Hz   rail median {m['rail']:.0f}")
    finally:
        try:
            board.set_settle(BASELINE)
            print(f"[SETTLE] restored settle={BASELINE} us")
        except Exception as exc:  # noqa: BLE001
            print(f"[SETTLE] *** COULD NOT RESTORE settle={BASELINE} us: {exc!r} -- do it by hand:")
            print(f"           curl -X POST 'http://{a.host}:{a.port}/api/pot?settle={BASELINE}'")
        if sink:
            sink.close()
            print(f"[SETTLE] raw samples -> {a.out}")

    base = runs[0][1]
    print(f"\n{'slot':>5} {'prev':>8} {'gap':>8} | " +
          " | ".join(f"{'d@' + str(us):>8}" for us, _, _, _ in runs[1:]))
    print(f"{'':>5} {'':>8} {'(this-prev)':>8} | " +
          " | ".join(f"{'counts':>8}" for _ in runs[1:]))
    print("-" * 24 + "+" + "+".join(["-" * 10] * (len(runs) - 1)))

    pairs = []                       # (gap, delta) for the 600 us run, correlation input
    for ch in live:
        prev = base.get(ch - 1)
        gap = None if (ch - 1 not in live or prev is None) else base[ch] - prev
        row = f"{ch:5d} {('--' if prev is None else prev):>8} {('--' if gap is None else f'{gap:+d}'):>8} |"
        for k, (us, m, _, _) in enumerate(runs[1:], start=1):
            d = m[ch] - base[ch]
            row += f" {d:+8d} |"
            if us == 600 and gap is not None:
                pairs.append((gap, d))
        print(row)

    # void check: the two baseline runs must agree, or servo power moved under the test
    if len(runs) > 1 and runs[-1][0] == settles[0]:
        drift = [runs[-1][1][ch] - base[ch] for ch in live]
        worst = max(abs(x) for x in drift)
        mean = sum(drift) / len(drift)
        print(f"\n[SETTLE] baseline repeat: worst channel drift {worst:+d} counts, "
              f"mean {mean:+.0f} (a large COMMON shift = the battery sagged, run is void)")
        if abs(mean) > 300:
            print("[SETTLE] *** MEAN DRIFT > 300 COUNTS. Servo supply moved during the test. VOID.")
            print("[SETTLE] *** Charge the battery and run it again.")
            return 3

    if len(pairs) >= 4:
        gs = [p[0] for p in pairs]
        ds = [p[1] for p in pairs]
        try:
            r = statistics.correlation(gs, ds)
        except Exception:  # noqa: BLE001
            r = float("nan")
        slope = sum(g * d for g, d in pairs) / max(1e-9, sum(g * g for g in gs))
        print(f"\n[SETTLE] settle 120 -> 600 us, against the scan-order gap (this - previous):")
        print(f"           correlation r = {r:+.3f}   slope = {slope:+.3f} counts per count of gap")
        print(f"           n = {len(pairs)} channels, |delta| median "
              f"{statistics.median(abs(d) for d in ds):.0f} counts")
        print()
        if slope > 0.10 and r > 0.6:
            print("[SETTLE] VERDICT: a LARGE capacitance sits on the mux SIG node.")
            print("         Readings move AWAY from the previously scanned channel when the mux is")
            print("         given more time, which is charge sharing and nothing else.")
            print("         -> find the cap on SIG (spec'd 100 nF) and remove it. Free. Re-run this")
            print("            test and then the holdpose /api/imuraw shake measurement.")
            print(f"         -> implied RC is roughly {slope:.2f} of the gap still uncorrected at 120 us.")
        elif abs(slope) < 0.03:
            print("[SETTLE] VERDICT: NO large capacitance on SIG. Readings are fully settled at 120 us.")
            print("         The disturbance is then the ADC's own sample-and-hold pulling charge out")
            print("         of the wiper, plus the wiper sitting on the shared SIG node while")
            print("         connected. Neither is fixable by removing a part.")
            print("         -> the buffer is the fix. Buy ONE op-amp first and put it AFTER the mux")
            print("            (kills the S/H half); go to ten buffers before the mux only if that")
            print("            is not enough.")
        else:
            print("[SETTLE] VERDICT: inconclusive -- the effect is real but small, or the gaps are")
            print("         too uniform to separate. Re-run with the robot in a pose that spreads")
            print("         the channels out (jog a few joints away from the default), and raise")
            print("         --dur. Do not buy anything on this result.")
    else:
        print("\n[SETTLE] not enough consecutive live channels to correlate. Check the harness.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n[SETTLE] interrupted -- restore the baseline by hand if the line above did not:")
        print("           curl -X POST 'http://192.168.0.173:7091/api/pot?settle=120'")
        sys.exit(130)
