"""T4 (App Lab version) -- MPU <-> MCU latency over the RouterBridge RPC, in three phases.

Phase 1  full request/response at the real control-loop payload size (12 targets down,
         43 int16 up: seq + 12 joint angles + 12 velocities + 3 IMUs).
Phase 2  the same call shape with a near-empty payload. If phase 1 and phase 2 cost the same,
         the time is a fixed cost (router hop, poll interval) and trimming the protocol is
         pointless. If phase 2 is much cheaper, the payload is worth optimising.
Phase 3  one-way pushes at 100 Hz, counted on the MCU. A blocking round trip serialises the two
         processors; the real loop does not have to. This measures whether a pipelined design
         sustains 100 Hz without loss, at the cost of one cycle of latency.

Run from App Lab's Run button, or:
    arduino-app-cli app start ~/ArduinoApps/plen_t4_bridge
    arduino-app-cli app logs  ~/ArduinoApps/plen_t4_bridge

Budget (10 ms control period, HARDWARE_ESP32.md section 5): inference measured 2.5 ms p95 on this
board (T3), so the bridge has roughly 7 ms before the loop overruns -- but sensor reading on the
MCU happens inside the round trip, so aim well under that.
"""

from __future__ import annotations

import inspect
import statistics
import time

from arduino.app_utils import App, Bridge

HZ = 100.0
WARMUP = 200
PHASE_SECONDS = 20.0


def _result(rpc):
    """RouterBridge's Python API has moved between returning a value and returning a future-like
    object. Accept both so this test does not depend on which one this image ships."""
    if hasattr(rpc, "result"):
        r = rpc.result
        return r() if callable(r) else r
    return rpc


def _stats(label: str, samples: list[float], failed: int, err_kinds: dict[str, int]) -> float:
    if not samples:
        print(f"[T4] {label}: no successful calls ({failed} failed)", flush=True)
        for kind, count in sorted(err_kinds.items(), key=lambda kv: -kv[1]):
            print(f"[T4]     {count:5d}x  {kind}", flush=True)
        return float("inf")
    samples.sort()
    p50 = samples[len(samples) // 2]
    p95 = samples[int(0.95 * len(samples))]
    print(f"[T4] {label}: mean {statistics.fmean(samples):.3f}  p50 {p50:.3f}  p95 {p95:.3f}  "
          f"max {samples[-1]:.3f} ms   n={len(samples)}  failed={failed}", flush=True)
    for kind, count in sorted(err_kinds.items(), key=lambda kv: -kv[1]):
        print(f"[T4]     {count:5d}x  {kind}", flush=True)
    return p95


def _measure(label: str, call, seconds: float) -> float:
    """Drive `call(seq)` at HZ for `seconds`, returning p95 round-trip in ms."""
    period = 1.0 / HZ
    n = int(seconds * HZ)
    samples: list[float] = []
    err_kinds: dict[str, int] = {}
    failed = 0

    t_next = time.perf_counter()
    for i in range(n):
        seq = i & 0x7F  # keep it a MessagePack positive fixint; see the note in sketch.ino
        t0 = time.perf_counter()
        try:
            call(seq)
        except Exception as exc:  # noqa: BLE001
            failed += 1
            key = f"{type(exc).__name__}: {str(exc)[:90]}"
            err_kinds[key] = err_kinds.get(key, 0) + 1
        else:
            samples.append((time.perf_counter() - t0) * 1e3)

        t_next += period
        slack = t_next - time.perf_counter()
        if slack > 0:
            time.sleep(slack)
        else:
            t_next = time.perf_counter()  # overran; resync rather than accumulate debt

    return _stats(label, samples, failed, err_kinds)


def _read_stats() -> tuple[int, int] | None:
    try:
        s = _result(Bridge.call("plen_get_stats"))
        return int(s[0]), int(s[1])
    except Exception as exc:  # noqa: BLE001
        print(f"[T4] plen_get_stats unavailable: {exc!r}", flush=True)
        return None


def run_test() -> None:
    targets = [0] * 12

    # The Python side can start before the MCU has registered its methods with the router, so the
    # warmup doubles as a wait: 200 attempts x 20 ms = up to 4 s of tolerance for that race.
    print(f"[T4] warmup {WARMUP} calls (also waits up to 4 s for MCU registration)...", flush=True)
    ok = 0
    for i in range(WARMUP):
        try:
            _result(Bridge.call("plen_pingpong", i & 0x7F, targets))
            ok += 1
        except Exception as exc:  # noqa: BLE001 -- first contact, anything can happen
            if i == 0:
                print(f"[T4] first call raised: {exc!r}", flush=True)
            if ok == 0:
                time.sleep(0.02)  # not registered yet -- back off instead of hammering
    if ok == 0:
        print("[T4] no successful call during warmup. Is the sketch running and Bridge.begin() called?")
        return
    print(f"[T4] warmup ok ({ok}/{WARMUP}); three phases of {PHASE_SECONDS:.0f}s at {HZ:.0f} Hz",
          flush=True)

    p95_full = _measure("phase1 full payload  ",
                        lambda s: _result(Bridge.call("plen_pingpong", s, targets)),
                        PHASE_SECONDS)
    p95_tiny = _measure("phase2 empty payload ",
                        lambda s: _result(Bridge.call("plen_ping_tiny", s)),
                        PHASE_SECONDS)

    # phase 3: one-way pushes, counted on the MCU
    before = _read_stats()
    sent = 0
    notify = getattr(Bridge, "notify", None)
    if before is None:
        print("[T4] phase3 skipped: cannot read MCU counters", flush=True)
    elif notify is None:
        print("[T4] phase3 skipped: this Bridge has no notify() -- one-way push unavailable "
              "from Python; the MCU->MPU direction would have to carry the loop instead", flush=True)
    else:
        n = int(PHASE_SECONDS * HZ)
        period = 1.0 / HZ
        send_ms: list[float] = []
        t_next = time.perf_counter()
        for i in range(n):
            t0 = time.perf_counter()
            try:
                notify("plen_target_push", i & 0x7F, targets)
                sent += 1
            except Exception as exc:  # noqa: BLE001
                if i == 0:
                    print(f"[T4] notify raised: {exc!r}", flush=True)
            send_ms.append((time.perf_counter() - t0) * 1e3)
            t_next += period
            slack = t_next - time.perf_counter()
            if slack > 0:
                time.sleep(slack)
            else:
                t_next = time.perf_counter()
        time.sleep(0.5)  # let the tail drain before reading the counter
        after = _read_stats()
        send_ms.sort()
        if after:
            arrived = after[1] - before[1]
            loss = 100.0 * (sent - arrived) / sent if sent else 100.0
            print(f"[T4] phase3 one-way push : sent {sent}  arrived {arrived}  loss {loss:.1f}%  "
                  f"send-call p95 {send_ms[int(0.95 * len(send_ms))]:.3f} ms", flush=True)

    # verdict
    print("[T4] ---- verdict ----", flush=True)
    if p95_tiny != float("inf") and p95_full != float("inf"):
        overhead = min(p95_tiny, p95_full)
        payload_cost = p95_full - p95_tiny
        print(f"[T4] fixed cost ~{overhead:.2f} ms, payload adds ~{payload_cost:.2f} ms", flush=True)
        if payload_cost > 0.5 * p95_full:
            print("[T4] payload-dominated: trimming the protocol (drop joint velocities, pack as "
                  "raw bytes) is worth doing", flush=True)
        else:
            print("[T4] overhead-dominated: protocol trimming will NOT help. Either pipeline with "
                  "one-way pushes (phase 3), or bypass the router with a dedicated UART", flush=True)
    budget = 10.0 - 2.5  # control period minus measured inference p95 (T3)
    print(f"[T4] round-trip budget is ~{budget:.1f} ms; phase1 p95 = {p95_full:.2f} ms", flush=True)


_done = False


def loop_once() -> None:
    """App.run(user_loop=...) calls this repeatedly, Arduino-style. The measurement is one-shot,
    so run it on the first call and idle afterwards -- press Stop in App Lab when the numbers
    are printed."""
    global _done
    if _done:
        time.sleep(1.0)
        return
    _done = True
    run_test()
    print("[T4] measurement finished -- press Stop", flush=True)


def _start() -> None:
    """App.run's keyword has changed across App Lab versions (`user_loop` in current docs,
    `user_thread` in older ones). Pick whichever this image actually has instead of guessing."""
    params = inspect.signature(App.run).parameters
    if "user_loop" in params:
        App.run(user_loop=loop_once)
    elif "user_thread" in params:
        App.run(user_thread=run_test)
    else:
        print(f"[T4] unexpected App.run signature: {list(params)} -- running standalone", flush=True)
        run_test()


_start()
