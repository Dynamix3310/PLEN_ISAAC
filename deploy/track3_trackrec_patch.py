#!/usr/bin/env python3
"""Add an in-loop command-vs-measurement recorder to the board's main.py.

WHY
---
2026-09-04's first hands-off standing trials ended with the operator's verdict:

    在模擬中跨步時機器人會有一段時間是懸空的,但目前實體機器人是沒看到這事發生,雙腳基本上
    都是地上。確實有左右腳輪流嘗試往前 or 往後跨步,但馬達速度很快...

The swing foot never clears the ground. That is an actuator-tracking question -- does a joint
reach the angle the policy asked for, and how late? -- and answering it needs the COMMANDED angle
next to the MEASURED one, at the real control rate.

Neither existing endpoint can do it:

  /api/obsrec   records the policy's observation (measurement only, no command) and returns
                per-field quantiles, not a time series.
  /api/state    is a cache-only read, but HTTP polling tops out near 14 Hz -- main.py's own
                comment says so. A 65-96 ms dead time is invisible at that rate.

So the recording has to happen inside the control loop, which means patching main.py.

WHAT IT CHANGES
---------------
Four edits, all additive. No existing line changes behaviour; the only insertion into the hot path
is one call that returns immediately unless armed, exactly like the OBS_REC.feed() call already
sitting three lines above it.

  1. class TrackRecorder + TRK_REC global, next to ObsRecorder
  2. one TRK_REC.feed(sensors, target) in DriveLoop._step, after the command is issued
  3. GET  /api/trackrec  -> dump the rows
  4. POST /api/trackrec?secs=N -> arm

THE TRAP THIS PATCH ENCODES
---------------------------
Policy indices 0 and 1 are the two hip yaws. They have no wiper tap (POLICY_TO_MUX is None for
both), so read_sensors fills them from this side's own command chain via _fill_open_loop. Their
"measurement" IS the command: their apparent lag is exactly zero by construction and their apparent
tracking is perfect. Ten joints are really measured. dump() returns that index list so no analysis
downstream can forget it.

USAGE
-----
    python3 deploy/track3_trackrec_patch.py <main.py> [-o <out.py>]

Writes the patched copy to <out.py> (default: alongside, suffixed .trackrec). Never edits in place
and never touches the board -- pushing and backing up is the caller's job.
"""

from __future__ import annotations

import argparse
import sys

# ------------------------------------------------------------------------------------------------
# 1. the recorder itself, inserted immediately before `OBS_REC = ObsRecorder()`
# ------------------------------------------------------------------------------------------------

ANCHOR_CLASS = "OBS_REC = ObsRecorder()\n"

CLASS_SRC = '''class TrackRecorder:
    """Record COMMANDED joint angle against POTENTIOMETER-MEASURED angle, per control step.

    ADDITIVE, 2026-09-04. Why this exists and ObsRecorder does not answer it: the operator's
    verdict after the first hands-off standing trials was that the swing foot never leaves the
    ground, while simulation shows a clear flight phase. That is a tracking question -- does the
    joint go where it was told, and how late -- so it needs the COMMAND, which the observation does
    not contain, beside the measurement, at the real 100 Hz. Polling /api/state over HTTP tops out
    near 14 Hz and cannot see a 65-96 ms dead time at all.

    ONLY TEN JOINTS ARE REAL HERE. Policy indices 0 and 1 are the hip yaws and have no wiper tap,
    so read_sensors fills them from this side's own command chain (_fill_open_loop): their
    "measurement" IS the command, their lag is exactly zero by construction, and their tracking
    looks perfect no matter what the servo does. dump() hands back the measured index list so the
    analysis cannot quietly average them in.

    Needs the potentiometer scan ON (ovs>=1). At ovs=0 the MCU freezes potPos/potVel and every
    measured column goes flat -- which would read as infinitely bad tracking rather than as a
    missing input. dump() cannot detect that; the caller must check.

    Bounded up front, like ObsRecorder: a fixed sample budget allocated at arm time, so a forgotten
    recorder cannot grow without limit on a board with a robot standing on it."""

    def __init__(self):
        self.rows: list[list[float]] = []
        self.want = 0
        self.t0 = 0.0
        self.secs = 0.0

    def arm(self, secs: float) -> int:
        # Capped at 120 s rather than ObsRecorder's 300: each row here is 37 numbers against its 28,
        # and the whole thing comes back over HTTP as one JSON body.
        self.secs = max(1.0, min(120.0, float(secs)))
        self.want = int(self.secs * 110)          # control rate is ~100 Hz; leave headroom
        self.rows = []
        self.t0 = time.perf_counter()
        return self.want

    @property
    def active(self) -> bool:
        return self.want > 0 and len(self.rows) < self.want and \\
            (time.perf_counter() - self.t0) < self.secs

    def feed(self, s: dict, target) -> None:
        if not self.active:
            return
        # Rounded to 5 decimals (1e-5 rad = 0.0006 deg) purely to keep the JSON body small; the
        # quantity being measured is tens of milliseconds and degrees.
        self.rows.append([round(time.perf_counter() - self.t0, 5)]
                         + [round(float(v), 5) for v in target]
                         + [round(float(v), 5) for v in s["joint_pos"]]
                         + [round(float(v), 5) for v in s["joint_vel"]])

    def dump(self) -> dict:
        n = len(self.rows)
        el = max(1e-3, time.perf_counter() - self.t0)
        return {"n": n,
                "secs": round(el, 1),
                "hz": round(n / el, 1) if n else 0.0,
                "active": self.active,
                "n_leg": N_LEG,
                # Indices with a real wiper tap. Everything else is an echo of the command.
                "measured": [p for p in range(N_LEG) if POLICY_TO_MUX[p] is not None],
                "names": list(POLICY_JOINT_NAMES),
                "cols": ("t, cmd[0..%d], pos[0..%d], vel[0..%d]"
                         % (N_LEG - 1, N_LEG - 1, N_LEG - 1)),
                "rows": self.rows}


TRK_REC = TrackRecorder()


'''

# ------------------------------------------------------------------------------------------------
# 2. one call in the control loop, after the command has actually been issued
# ------------------------------------------------------------------------------------------------

ANCHOR_FEED = """        self.io.write_joint_commands(self.ctrl.servo_substeps(target))
        self.steps += 1
"""

FEED_SRC = """        self.io.write_joint_commands(self.ctrl.servo_substeps(target))
        # ADDITIVE 2026-09-04: command beside measurement, for the swing-foot tracking question.
        # Placed AFTER the write so the timestamp is the moment the command was actually issued,
        # and returns immediately unless armed -- same shape as OBS_REC.feed() above.
        TRK_REC.feed(sensors, target)
        self.steps += 1
"""

# ------------------------------------------------------------------------------------------------
# 3. GET
# ------------------------------------------------------------------------------------------------

ANCHOR_GET = """        elif path == "/api/obsrec":
            self._json(OBS_REC.summary())
"""

GET_SRC = """        elif path == "/api/obsrec":
            self._json(OBS_REC.summary())
        elif path == "/api/trackrec":
            # ADDITIVE 2026-09-04. The raw time series, not a summary: lag is a cross-correlation
            # over the whole trace and cannot be recovered from quantiles.
            self._json(TRK_REC.dump())
"""

# ------------------------------------------------------------------------------------------------
# 4. POST
# ------------------------------------------------------------------------------------------------

ANCHOR_POST = """                n = OBS_REC.arm(float(q.get("secs", ["60"])[0]))
                self._json({"armed": True, "secs": OBS_REC.secs, "budget": n})
"""

POST_SRC = """                n = OBS_REC.arm(float(q.get("secs", ["60"])[0]))
                self._json({"armed": True, "secs": OBS_REC.secs, "budget": n})
            elif u.path == "/api/trackrec":
                # ADDITIVE 2026-09-04. Arm the command-vs-measurement recorder. Requires the
                # potentiometer scan to be on (POST /api/pot?ovs=1) -- at ovs=0 the measured
                # columns are frozen and the result is meaningless, not merely noisy.
                n = TRK_REC.arm(float(q.get("secs", ["30"])[0]))
                self._json({"armed": True, "secs": TRK_REC.secs, "budget": n,
                            "measured": [p for p in range(N_LEG)
                                         if POLICY_TO_MUX[p] is not None]})
"""

EDITS = (
    ("recorder class + global", ANCHOR_CLASS, CLASS_SRC + ANCHOR_CLASS),
    ("control-loop feed", ANCHOR_FEED, FEED_SRC),
    ("GET /api/trackrec", ANCHOR_GET, GET_SRC),
    ("POST /api/trackrec", ANCHOR_POST, POST_SRC),
)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("main_py")
    ap.add_argument("-o", "--out")
    a = ap.parse_args()

    src = open(a.main_py, encoding="utf-8").read()

    if "class TrackRecorder" in src:
        print("already patched -- 'class TrackRecorder' is present. Refusing to double-apply.",
              file=sys.stderr)
        return 2

    for name, anchor, replacement in EDITS:
        hits = src.count(anchor)
        if hits != 1:
            print("anchor for %r matched %d times, expected exactly 1. Refusing to guess."
                  % (name, hits), file=sys.stderr)
            return 3
        src = src.replace(anchor, replacement, 1)
        print("applied: %s" % name)

    out = a.out or (a.main_py + ".trackrec")
    open(out, "w", encoding="utf-8").write(src)
    print("wrote %s" % out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
