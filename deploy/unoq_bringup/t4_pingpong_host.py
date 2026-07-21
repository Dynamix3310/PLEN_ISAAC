#!/usr/bin/env python3
"""T4 -- Linux <-> MCU round-trip latency, at the real packet sizes.

This is the one genuine unknown of the UNO Q plan. A 1-byte ping would flatter the result, so this
sends a 30-byte downlink frame and expects the 90-byte uplink frame defined in HARDWARE_ESP32.md
section 5 -- same headers, same seq byte, same CRC-16/CCITT -- at 100 Hz.

    pip3 install pyserial
    python3 t4_pingpong_host.py --list          # show candidate devices
    python3 t4_pingpong_host.py --port /dev/ttyACM0 --seconds 60

Flash t4_pingpong_mcu.ino to the STM32 side first.

Pass criteria (budget from HARDWARE_ESP32.md section 5, 10 ms period):
  * p95 round trip < 2 ms  -> comfortable, plan stands.
  * p95 2-5 ms             -> workable but re-do the time budget; sensor reads plus inference plus
                              this must stay inside 10 ms.
  * p95 > 5 ms, or dropped/corrupt frames  -> the single-board plan loses its main advantage.
  * dropped frames must be 0. A CRC error under zero electrical noise means a framing bug.

NOTE: if Arduino App Lab exposes the two brains to each other through its own Python bridge rather
than a serial device, keep this measurement and this packet layout and swap only the transport --
replace open_port()/txrx() and leave the statistics alone so the numbers stay comparable.
"""

from __future__ import annotations

import argparse
import glob
import statistics
import struct
import sys
import time

try:
    import serial  # pyserial
except ImportError:
    raise SystemExit("pyserial missing:  pip3 install pyserial")

DOWN_HDR = b"\x5a\xa5"   # host -> MCU, 30 bytes
UP_HDR = b"\xa5\x5a"     # MCU -> host, 90 bytes
DOWN_LEN = 30
UP_LEN = 90


def crc16_ccitt(data: bytes, crc: int = 0xFFFF) -> int:
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return crc


def build_down(seq: int, targets_rad: list[float], mode: int = 0) -> bytes:
    """Downlink frame: hdr(2) seq(1) 12x int16 target(24) mode(1) crc16(2) = 30 bytes."""
    body = struct.pack("<B", seq)
    body += struct.pack("<12h", *[int(round(v * 10000.0)) for v in targets_rad])
    body += struct.pack("<B", mode)
    return DOWN_HDR + body + struct.pack("<H", crc16_ccitt(body))


def parse_up(frame: bytes) -> tuple[int, int] | None:
    """Returns (seq, status) or None if the frame is malformed."""
    if len(frame) != UP_LEN or not frame.startswith(UP_HDR):
        return None
    body, crc_rx = frame[2:-2], struct.unpack("<H", frame[-2:])[0]
    if crc16_ccitt(body) != crc_rx:
        return None
    return body[0], body[-1]


def candidates() -> list[str]:
    out = []
    for pat in ("/dev/ttyACM*", "/dev/ttyUSB*", "/dev/ttyAMA*", "/dev/ttyS[0-9]"):
        out += sorted(glob.glob(pat))
    return out


def read_frame(ser: "serial.Serial", deadline: float) -> bytes | None:
    """Resynchronising reader: hunts for the 2-byte header, then takes a fixed-length frame."""
    buf = bytearray()
    while time.perf_counter() < deadline:
        b = ser.read(1)
        if not b:
            continue
        buf += b
        if len(buf) >= 2 and bytes(buf[-2:]) == UP_HDR:
            rest = ser.read(UP_LEN - 2)
            if len(rest) == UP_LEN - 2:
                return UP_HDR + rest
            return None
        if len(buf) > 4 * UP_LEN:
            return None
    return None


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port")
    p.add_argument("--baud", type=int, default=1000000, help="ignored by native-USB CDC links")
    p.add_argument("--hz", type=float, default=100.0)
    p.add_argument("--seconds", type=float, default=60.0)
    p.add_argument("--list", action="store_true", help="print candidate devices and exit")
    p.add_argument("--timeout-ms", type=float, default=50.0, help="also the watchdog window in firmware")
    args = p.parse_args()

    if args.list or not args.port:
        print("candidate serial devices:")
        for c in candidates() or ["(none found -- is the MCU sketch flashed and the bridge enabled?)"]:
            print("  ", c)
        if not args.port:
            sys.exit(0 if args.list else 1)

    ser = serial.Serial(args.port, args.baud, timeout=args.timeout_ms / 1000.0)
    time.sleep(2.0)  # some links reset the MCU on open
    ser.reset_input_buffer()

    period = 1.0 / args.hz
    n = int(args.seconds * args.hz)
    targets = [0.0] * 12
    rtt, dropped, corrupt, mismatched = [], 0, 0, 0
    status_bits = 0

    print(f"{args.port}: {n} exchanges at {args.hz:.0f} Hz "
          f"({DOWN_LEN} B down / {UP_LEN} B up)", flush=True)
    t_next = time.perf_counter()
    for i in range(n):
        seq = i & 0xFF
        t0 = time.perf_counter()
        ser.write(build_down(seq, targets))
        ser.flush()
        frame = read_frame(ser, t0 + args.timeout_ms / 1000.0)
        t1 = time.perf_counter()
        if frame is None:
            dropped += 1
        else:
            parsed = parse_up(frame)
            if parsed is None:
                corrupt += 1
            elif parsed[0] != seq:
                mismatched += 1
            else:
                rtt.append((t1 - t0) * 1e3)
                status_bits |= parsed[1]

        t_next += period
        slack = t_next - time.perf_counter()
        if slack > 0:
            time.sleep(slack)
        else:
            t_next = time.perf_counter()

    if not rtt:
        raise SystemExit(f"no valid replies at all ({dropped} dropped, {corrupt} corrupt). "
                         "Wrong port, wrong baud, or the sketch is not running.")

    rtt.sort()
    p50, p95, p99 = rtt[len(rtt) // 2], rtt[int(0.95 * len(rtt))], rtt[int(0.99 * len(rtt))]
    print(f"\nround trip  mean {statistics.fmean(rtt):.3f}  p50 {p50:.3f}  p95 {p95:.3f}  "
          f"p99 {p99:.3f}  max {rtt[-1]:.3f} ms   (n={len(rtt)})")
    print(f"dropped {dropped}   crc-fail {corrupt}   seq-mismatch {mismatched}   "
          f"status bits seen 0b{status_bits:08b}")

    if p95 < 2.0:
        verdict = "PASS -- inside the 2 ms target, single-board plan stands"
    elif p95 < 5.0:
        verdict = "TIGHT -- redo the section 5 time budget with this number before committing"
    else:
        verdict = "FAIL -- bridge too slow; the UNO Q loses its advantage over Pi 5 + ESP32"
    if dropped or corrupt or mismatched:
        verdict += "\nALSO: frames were lost or corrupt on a bench link with no noise -- framing bug, fix first."
    print(verdict)


if __name__ == "__main__":
    main()
