#!/usr/bin/env python3
"""T3 -- can this board hold a 100 Hz control loop for minutes without thermal throttling?

T2 measures a cold burst. This runs the real controller loop (`pi5_run.py --dry-run`) for several
minutes while sampling thermal zones and CPU frequency, because a fanless Qualcomm board under
sustained load is exactly where the surprise lives.

    python3 t3_soak.py                          # 5 minutes, policy_fp32.onnx
    python3 t3_soak.py --minutes 15 --model policy_fp16.onnx

Pass criteria:
  * pi5_run reports overruns 0/N (or a handful out of tens of thousands).
  * scaling_cur_freq does not sag below ~80 % of scaling_max_freq in the second half.
  * temperature plateaus rather than climbing to the end of the run.

If frequency sags: the fix is a heatsink, not a code change. Re-run T2 hot to see the real budget.
Nothing here touches hardware -- sensors are faked, no servo commands leave the board.
"""

from __future__ import annotations

import argparse
import pathlib
import statistics
import subprocess
import sys
import threading
import time

HERE = pathlib.Path(__file__).resolve().parent
BUNDLE = HERE.parent / "plen_champion"


def read_int(path: pathlib.Path) -> int | None:
    try:
        return int(path.read_text().strip())
    except (OSError, ValueError):
        return None


def thermal_zones() -> list[tuple[str, pathlib.Path]]:
    zones = []
    for z in sorted(pathlib.Path("/sys/class/thermal").glob("thermal_zone*")):
        try:
            label = (z / "type").read_text().strip()
        except OSError:
            label = z.name
        if (z / "temp").exists():
            zones.append((f"{z.name}:{label}", z / "temp"))
    return zones


def cpu_freqs() -> list[tuple[str, pathlib.Path, int | None]]:
    out = []
    for d in sorted(pathlib.Path("/sys/devices/system/cpu").glob("cpu[0-9]*/cpufreq")):
        cur = d / "scaling_cur_freq"
        if cur.exists():
            out.append((d.parent.name, cur, read_int(d / "scaling_max_freq")))
    return out


class Monitor(threading.Thread):
    def __init__(self, period: float = 1.0):
        super().__init__(daemon=True)
        self.period = period
        self.stop_flag = threading.Event()
        self.zones = thermal_zones()
        self.cpus = cpu_freqs()
        self.temp_samples: dict[str, list[float]] = {n: [] for n, _ in self.zones}
        self.freq_samples: dict[str, list[int]] = {n: [] for n, _, _ in self.cpus}
        self.t0 = time.time()

    def run(self) -> None:
        next_print = 0.0
        while not self.stop_flag.is_set():
            for name, path in self.zones:
                v = read_int(path)
                if v is not None:
                    self.temp_samples[name].append(v / 1000.0)
            for name, path, _ in self.cpus:
                v = read_int(path)
                if v is not None:
                    self.freq_samples[name].append(v)
            elapsed = time.time() - self.t0
            if elapsed >= next_print:
                hot = max((s[-1] for s in self.temp_samples.values() if s), default=float("nan"))
                slow = min((s[-1] for s in self.freq_samples.values() if s), default=0)
                print(f"  [{elapsed:6.0f}s] hottest {hot:5.1f} C   lowest cur_freq {slow / 1000:.0f} MHz",
                      flush=True)
                next_print = elapsed + 30.0
            time.sleep(self.period)

    def summary(self) -> None:
        print("\n-- thermal --")
        for name, samples in self.temp_samples.items():
            if not samples:
                continue
            half = len(samples) // 2
            print(f"  {name:<28} start {samples[0]:5.1f}  peak {max(samples):5.1f}  "
                  f"end {samples[-1]:5.1f}  2nd-half mean {statistics.fmean(samples[half:]):5.1f} C")
        print("-- cpu frequency --")
        throttled = False
        for name, samples in self.freq_samples.items():
            if not samples:
                continue
            fmax = next((m for n, _, m in self.cpus if n == name), None)
            half = len(samples) // 2
            late = statistics.fmean(samples[half:])
            tag = ""
            if fmax:
                ratio = late / fmax
                tag = f"  ({ratio * 100:.0f}% of max)"
                if ratio < 0.8:
                    tag += "  <-- THROTTLING"
                    throttled = True
            print(f"  {name:<8} min {min(samples) / 1000:6.0f}  2nd-half mean {late / 1000:6.0f} MHz{tag}")
        if throttled:
            print("\nVERDICT: sustained clocks dropped below 80% of max -- add a heatsink and re-run T2 hot.")
        else:
            print("\nVERDICT: no sustained throttling observed.")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--minutes", type=float, default=5.0)
    p.add_argument("--model", default="policy_fp32.onnx", help="fp32 on Cortex-A53 (see T2)")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--bundle", default=str(BUNDLE))
    args = p.parse_args()

    bundle = pathlib.Path(args.bundle)
    runner = bundle / "pi5_run.py"
    if not runner.exists():
        raise SystemExit(f"{runner} not found -- copy the whole plen_champion/ bundle to the board")

    cmd = [sys.executable, str(runner), "--dry-run", "--model", args.model,
           "--threads", str(args.threads), "--duration", str(args.minutes * 60.0), "--cmd_vx", "0.04"]
    print("running:", " ".join(cmd), flush=True)

    mon = Monitor()
    mon.start()
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=str(bundle), text=True, capture_output=True)
    mon.stop_flag.set()
    mon.join(timeout=3.0)

    print(f"\n-- pi5_run output ({time.time() - t0:.0f}s) --")
    print(proc.stdout.strip() or "(no stdout)")
    if proc.returncode != 0:
        print("STDERR:", proc.stderr.strip()[-2000:])
        print(f"\npi5_run exited {proc.returncode} -- fix that before reading the thermal numbers.")
    mon.summary()


if __name__ == "__main__":
    main()
