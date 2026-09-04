#!/usr/bin/env python3
"""Add a `potScanOn` switch to the T10 sketch so the MCU can stop scanning the potentiometers.

DRY RUN BY DEFAULT. Nothing is written and nothing is flashed unless you pass --apply.

WHY. The servo shake is caused by the act of MEASURING -- the multiplexer connecting a wiper and the
ADC converting on it. Every control that has been run says so:

```
  servos off                      0 of 18387 samples over 0.5 rad/s      needs the servos powered
  arms + both hip yaws            do not shake at all                    they have no wiper tap
  oversample 1 -> 8               2.29x, zero overlap, replicated twice  scales with scanning
  predrain (same tick, same overruns, no extra scanning)  shake HALVED   the tick is innocent
  a buffer between mux and ADC    dose-response unchanged (2.23 -> 2.28) not the ADC's S/H
  buffers before the mux, one leg -56 % but not gone                     one path of two
```

But the decisive experiment -- stop scanning entirely and see if the shake goes to the servos-off
floor -- CANNOT BE RUN on the current firmware. `ovs` clamps to a minimum of 1, `rail_div` only
gates mux channel 12 (which was never wired), and `potSample()`'s loop is unconditional.

WHAT THIS CHANGES: three edits, about six lines, no new RPC method.

  1. a `potScanOn` flag next to `potRailDiv`
  2. one early return at the top of `potSample()`
  3. `t10_set_pot`'s `ovs` argument gains the value 0, meaning "stop scanning". It reports
     `oversample = 0` back, so `POST /api/pot` is how you both set and confirm it -- main.py needs
     no change at all.

DANGER, and it is not hypothetical. With scanning off, `potPos` and `potVel` FREEZE at their last
values. A Track 3 policy does not care (it has no joint inputs at all). **The champion and every
other Track 2 policy would be reading a stuck joint state**, which is worse than noise. So `ovs=0`
is for the Track 3 bundle, or for `holdpose` diagnostics where no control loop runs. Anything else
must set it back to 1 first.

Boot behaviour is unchanged: main.py's startup already calls `t10_set_pot(1, -1, -1)`, which turns
scanning on.

Usage:

  python3 deploy/track3_potscan_patch.py                 # dry run, show the three edits
  python3 deploy/track3_potscan_patch.py --apply         # write, with a .bak alongside
  python3 deploy/track3_potscan_patch.py --revert        # restore from the .bak
"""

import argparse
import shutil
import sys
from pathlib import Path

DEFAULT_SKETCH = Path(
    "/home/dynamix/ws/PLEN_ISAAC/.claude/worktrees/track1/"
    "deploy/unoq_bringup/t10_walk_app/sketch/sketch.ino"
)

EDITS = [
    (
        "1. the flag",
        'static uint8_t  potRailDiv    = 1;      /* read the rail every Nth tick; 1 = every tick (old) */\n',
        'static uint8_t  potRailDiv    = 1;      /* read the rail every Nth tick; 1 = every tick (old) */\n'
        '/* 0 = do not scan the potentiometers AT ALL: the mux is never addressed and the ADC never\n'
        ' * converts on a wiper. The shake is caused by that scanning (logs/stages/2026-08-21_ovs_ab),\n'
        ' * and before this flag there was no way to switch it off and confirm it. potPos/potVel FREEZE\n'
        ' * while it is 0 -- fine for a policy with no joint inputs, fatal for one that has them. */\n'
        'static uint8_t  potScanOn     = 1;\n',
    ),
    (
        "2. the early return",
        'static void potSample(float dtS) {\n',
        'static void potSample(float dtS) {\n'
        '  if (!potScanOn) return;   /* nothing touches a wiper this tick */\n',
    ),
    (
        "3. ovs == 0 means stop scanning, and is reported back",
        '  if (ovs > 0)       potOversample = (uint8_t)(ovs > 16 ? 16 : ovs);\n',
        '  if (ovs == 0)      potScanOn = 0;                 /* stop scanning; potPos/potVel freeze */\n'
        '  else if (ovs > 0) { potScanOn = 1;\n'
        '                      potOversample = (uint8_t)(ovs > 16 ? 16 : ovs); }\n',
    ),
    (
        "4. report scanning state in the reply, so /api/pot can confirm it",
        '  out.push_back((int32_t)potOversample);\n',
        '  out.push_back(potScanOn ? (int32_t)potOversample : 0);   /* 0 = scanning is OFF */\n',
    ),
]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sketch", type=Path, default=DEFAULT_SKETCH)
    p.add_argument("--apply", action="store_true", help="actually write the file")
    p.add_argument("--revert", action="store_true", help="restore from the .bak this made")
    a = p.parse_args()

    bak = a.sketch.with_suffix(a.sketch.suffix + ".bak_potscan")

    if a.revert:
        if not bak.is_file():
            print(f"[PATCH] no backup at {bak}")
            return 1
        shutil.copy2(bak, a.sketch)
        print(f"[PATCH] restored {a.sketch} from {bak}")
        return 0

    if not a.sketch.is_file():
        print(f"[PATCH] no such sketch: {a.sketch}")
        return 1
    src = a.sketch.read_text()

    if "potScanOn" in src:
        print("[PATCH] this sketch already has potScanOn -- nothing to do.")
        return 0

    out = src
    for label, old, new in EDITS:
        n = out.count(old)
        if n != 1:
            print(f"[PATCH] edit '{label}' matches {n} times, expected exactly 1.")
            print("        The sketch has drifted. Fix the anchor text before applying.")
            print(f"        anchor: {old.strip()[:90]}")
            return 2
        out = out.replace(old, new, 1)
        print(f"[PATCH] {label}")
        for line in new.splitlines():
            mark = "+" if line not in old.splitlines() else " "
            print(f"          {mark} {line}")
        print()

    if not a.apply:
        print("[PATCH] DRY RUN -- nothing written. Re-run with --apply to write the file.")
        print("[PATCH] Flashing is still a separate, manual step:")
        print("          arduino-app-cli app stop  user:t10_walk_app")
        print("          arduino-app-cli app start user:t10_walk_app")
        print("        and afterwards POST /api/pot to confirm what actually took.")
        return 0

    shutil.copy2(a.sketch, bak)
    a.sketch.write_text(out)
    print(f"[PATCH] written. Backup at {bak}")
    print("[PATCH] NOT flashed. Review the file, then stop/start the app to reflash.")
    print("[PATCH] After flashing, verify with:  curl -X POST 'http://192.168.0.173:7091/api/pot'")
    print("        oversample 1 = scanning on, 0 = scanning off.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
