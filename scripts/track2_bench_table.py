#!/usr/bin/env python3
"""Re-derive the frozen bench system-ID table from the 2026-07-29 motor-data report and diff it.

`source/PLEN_ISSAC/PLEN_ISSAC/tasks/direct/plen_track2/bench_sysid.py` freezes the ten measured
joints' numbers in code, because the measurement artefacts live in the MAIN checkout (outside this
worktree) and are untracked -- an import-time dependency on them would make Track 2 unbuildable the
moment one moves. This script is the other half of that bargain: run it whenever the bench is
re-swept, and it tells you exactly which frozen number drifted.

**Source changed on 2026-07-29.** It used to read `plen_pot_calibration.json`. That file was
deliberately NOT re-exported by the 2026-07-29 run -- it is now a 2026-07-26 artefact -- and the
current numbers live in `plen_motor_data_report.txt`, the machine-generated output of
`deploy/unoq_bringup/t9_trace_report.py` (which re-reads `plen_servo_traces.jsonl`, so a better
estimator can be re-run without touching the robot). This script parses that report.

One field is deliberately NOT checked: `t10_s`. The 2026-07-29 report does not re-derive it, so the
frozen value is still the 2026-07-26 one and there is nothing current to compare it against. It is
also not gated on anywhere.

No Isaac, no GPU, no torch -- plain Python.

  python -u scripts/track2_bench_table.py
  python -u scripts/track2_bench_table.py --report /path/to/plen_motor_data_report.txt
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

DEFAULT_REPORT = Path("/home/dynamix/ws/PLEN_ISAAC/plen_motor_data_report.txt")
DEFAULT_ROM = Path("/home/dynamix/ws/PLEN_ISAAC/plen_rom_limits.json")

# CH2's loaded speed is the one field the frozen table deliberately does NOT take from this report:
# that channel's potentiometer was intermittent during the run (a bad wiper/mux contact attenuating
# it ~50x for 1 min 43 s), so its 2.11 rad/s is contaminated and the 2026-07-26 value stands.
SPEED_EXEMPT = {"r_thigh_r_knee"}


def _parse(report: str) -> dict[str, dict[str, float]]:
    """Pull every quantity the frozen table claims out of the report's own tables."""
    out: dict[str, dict[str, float]] = {}

    def put(joint: str, field: str, value: float) -> None:
        out.setdefault(joint, {})[field] = value

    # dead time / t90 / loaded speed:  " 1 r_hip_r_thigh   40.1 (was  91.0)  118.0  4.57 (was 4.446)"
    for m in re.finditer(
        r"^\s*(\d+)\s+(\S+)\s+([\d.]+) \(was\s+[\d.?]+\)\s+([\d.]+)\s+([\d.]+) \(was",
        report, re.M,
    ):
        _, joint, dead, t90, speed = m.groups()
        put(joint, "dead_time_s", float(dead) / 1000.0)
        put(joint, "t90_s", float(t90) / 1000.0)
        put(joint, "loaded_speed_rad_s", float(speed))

    # backlash:  " 1 r_hip_r_thigh    0.0666     3.814      0.0547    6"
    blk = report.split("backlash_rad")[-1].split("=====")[0] if "backlash_rad" in report else ""
    for m in re.finditer(r"^\s*(\d+)\s+(\S+)\s+([\d.]+)\s+[\d.]+\s+[\d.]+\s+\d+\s*$", blk, re.M):
        put(m.group(2), "backlash_rad", float(m.group(3)))

    # servo deadband:  " 1 r_hip_r_thigh   2.968   1.061   0.0185   1.09x"
    dbk = report.split("servo_error_deadband_rad")[-1].split("=====")[0] if \
        "servo_error_deadband_rad" in report else ""
    for m in re.finditer(r"^\s*(\d+)\s+(\S+)\s+[\d.]+\s+-?[\d.]+\s+(-?[\d.]+)\s+-?[\d.]+x\s*$",
                         dbk, re.M):
        val = float(m.group(3))
        if val > 0:  # a negative corrected deadband means the lash correction over-shot; median wins
            put(m.group(2), "servo_deadband_rad", val)

    # sine total lag:  "  CH1 r_hip_r_thigh" ... "-> total phase lag: median 63.6 ms"
    cur = None
    for line in report.splitlines():
        m = re.match(r"\s*CH(\d+)\s+(\S+)\s*$", line)
        if m:
            cur = m.group(2)
        m2 = re.search(r"total phase lag: median ([\d.]+) ms", line)
        if m2 and cur:
            put(cur, "sine_total_lag_s", float(m2.group(1)) / 1000.0)

    return out


def _check_rom(mod, path: Path) -> int:
    """Same bargain for the T11 range-of-motion table: frozen in code, diffed against its JSON.

    `MEASURED_TRAVEL_RAD` must equal the JSON's `measured_rad`, `ROM_LIMIT_RAD` its `suggested_rad`
    (legs only), and `ROM_PULSE_CLIPPED` must agree with the raw marked degrees. That last one is
    checked against the DEGREES rather than the JSON's own `clipped_by_pulse_range`, because the
    flag is wrong for CH15 -- its `marked_hi_deg` is 0, hard against the pulse bound, and the flag
    still says false.
    """
    import json

    if not path.is_file():
        print(f"[SKIP] ROM file not found: {path}; the frozen T11 table stands")
        return 0
    doc = json.loads(path.read_text())
    bad = 0
    seen: set[str] = set()
    for ch in doc["channels"]:
        n = ch["urdf_joint"]
        seen.add(n)
        for field, frozen_map in (("measured_rad", mod.MEASURED_TRAVEL_RAD),
                                  ("command_reachable_rad", mod.COMMAND_REACHABLE_RAD),
                                  ("suggested_rad", mod.ROM_LIMIT_RAD)):
            frozen = frozen_map.get(n)
            if frozen is None:
                # ROM_LIMIT_RAD deliberately omits the four sign-unverified arm channels.
                if field == "suggested_rad" and n in mod.ROM_SIGN_UNVERIFIED:
                    continue
                print(f"[FAIL] {n}: absent from {field}'s frozen table")
                bad += 1
                continue
            for k in (0, 1):
                if abs(float(frozen[k]) - float(ch[field][k])) > 5e-4:
                    print(f"[FAIL] {n}.{field}[{k}]: frozen={frozen[k]:.6g} "
                          f"json={ch[field][k]:.6g}")
                    bad += 1
        lo_d, hi_d = ch["marked_lo_deg"], ch["marked_hi_deg"]
        at_bound = {d: (d in (0, 180)) for d in (lo_d, hi_d)}
        # rad-lower comes from whichever mark converts to the smaller radian value
        sign = ch["sign"]
        rad_lo_deg = lo_d if (lo_d - ch["default_deg"]) * sign <= (hi_d - ch["default_deg"]) * sign else hi_d
        rad_hi_deg = hi_d if rad_lo_deg == lo_d else lo_d
        want = (at_bound[rad_lo_deg], at_bound[rad_hi_deg])
        got = mod.ROM_PULSE_CLIPPED.get(n, (False, False))
        if tuple(got) != want:
            print(f"[FAIL] {n}: ROM_PULSE_CLIPPED frozen={tuple(got)} from-degrees={want}")
            bad += 1
    for n in mod.MEASURED_TRAVEL_RAD:
        if n not in seen:
            print(f"[FAIL] {n}: in MEASURED_TRAVEL_RAD but no such channel in {path.name}")
            bad += 1
    if not bad:
        print(f"[OK]   ROM table matches {path.name}: {len(seen)} channel(s), "
              f"{len(mod.ROM_LIMIT_RAD)} written to sim, "
              f"{len(mod.ROM_SIGN_UNVERIFIED)} held back (sign unverified)")
    return bad


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    ap.add_argument("--rom", type=Path, default=DEFAULT_ROM)
    args = ap.parse_args()

    # Load the module BY PATH, not by package import: `import PLEN_ISSAC...` drags in isaaclab and
    # therefore `pxr`, and this script is deliberately runnable without Isaac Sim.
    import importlib.util

    _mod_path = (
        Path(__file__).resolve().parents[1]
        / "source/PLEN_ISSAC/PLEN_ISSAC/tasks/direct/plen_track2/bench_sysid.py"
    )
    _spec = importlib.util.spec_from_file_location("_bench_sysid", _mod_path)
    _bench_mod = importlib.util.module_from_spec(_spec)
    # register before exec: @dataclass resolves annotations through sys.modules[cls.__module__]
    sys.modules["_bench_sysid"] = _bench_mod
    _spec.loader.exec_module(_bench_mod)
    BENCH = _bench_mod.BENCH

    if not args.report.is_file():
        print(f"[SKIP] motor-data report not found: {args.report}")
        print("       The frozen table stands; nothing to compare against.")
        return 0

    live = _parse(args.report.read_text())
    print(f"[INFO] {args.report} carries measurements for {len(live)} joint(s)")

    # tolerances are absolute, in each field's own units -- tight, because both sides are just
    # rounded copies of the same estimator output
    TOL = {
        "dead_time_s": 5e-5,
        "loaded_speed_rad_s": 5e-3,
        "backlash_rad": 5e-5,
        "t90_s": 5e-5,
        "sine_total_lag_s": 5e-5,
        "servo_deadband_rad": 5e-5,
    }

    mismatches = 0
    for name, fields in sorted(live.items()):
        row = BENCH.get(name)
        if row is None:
            print(f"[FAIL] {name}: measured in the report but absent from BENCH")
            mismatches += 1
            continue
        if not row.measured:
            print(f"[FAIL] {name}: BENCH marks it a GUESS, but the report has real data for it")
            mismatches += 1
        for field, value in sorted(fields.items()):
            if field == "loaded_speed_rad_s" and name in SPEED_EXEMPT:
                print(f"[NOTE] {name}.{field}: report {value:.6g} IGNORED (intermittent pot); "
                      f"frozen {getattr(row, field):.6g} is the 2026-07-26 value, as intended")
                continue
            frozen = getattr(row, field)
            if abs(frozen - value) > TOL[field]:
                print(f"[FAIL] {name}.{field}: frozen={frozen:.6g} report={value:.6g}")
                mismatches += 1

        # feedback_lag_s is DERIVED, not printed by the report: sine total minus step dead time,
        # floored at 0. Check the arithmetic rather than the value, so a change to either input
        # cannot silently leave the derived column behind.
        if {"sine_total_lag_s", "dead_time_s"} <= set(fields):
            want = max(0.0, fields["sine_total_lag_s"] - fields["dead_time_s"])
            if abs(row.feedback_lag_s - want) > 5e-4:
                print(f"[FAIL] {name}.feedback_lag_s: frozen={row.feedback_lag_s:.6g} "
                      f"derived={want:.6g} (sine total - dead time, floored at 0)")
                mismatches += 1

    for name, row in BENCH.items():
        if row.measured and name not in live:
            print(f"[FAIL] {name}: BENCH claims it is measured, but the report has nothing for it")
            mismatches += 1

    mismatches += _check_rom(_bench_mod, args.rom)

    if mismatches:
        print(f"\nBENCH TABLE STALE -- {mismatches} mismatch(es). Update bench_sysid.py.")
        return 1
    print(f"\nBENCH TABLE MATCHES -- {len(live)} measured joint(s), "
          f"{sum(1 for r in BENCH.values() if not r.measured)} guessed row(s) left alone.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
