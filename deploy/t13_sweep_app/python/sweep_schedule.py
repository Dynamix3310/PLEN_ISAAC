"""T13 sweep schedule -- the ONE definition of the motion, shared by the robot and the simulator.

The board app (`main.py`, next to this file) and the simulator script
(`.claude/worktrees/track2/scripts/track2_supine_sweep.py`) both import this module, so the two
sides cannot drift apart: same joints, same order, same amplitudes, same periods, same timeline.
Pure stdlib on purpose -- it has to run on the UNO Q's Python and inside Isaac's conda env alike.

Conventions
-----------
* Joint angle = the policy/URDF joint angle relative to the calibration zero, in degrees.
  servo_deg = default_deg + sign * joint_deg            (rad_per_deg is exactly pi/180 on all 16)
* default_deg / sign are the board's CURRENT calibration (T10 `plen_pot_calibration.json` as of
  2026-09-21, knees overridden by the operator to R 135 / L 50).
* servo_lo / servo_hi are T11's MARKED mechanical stops (plen_rom_limits.json, 2026-07-29), in servo
  degrees -- invariant to later default changes -- shrunk by MARGIN_DEG.
* Each sweep is a sine that starts and ends at the zero pose. Where +-amp would cross a stop, that
  HALF of the sine is scaled down (amp_pos / amp_neg); the other half keeps the full amplitude.
"""

from __future__ import annotations

import math

MARGIN_DEG = 3.0

# (ch, zh name, URDF/policy joint, default_deg, sign, marked_lo_deg, marked_hi_deg)
_TABLE = [
    (0, "右髖偏航", "rb_servo_r_hip", 85, -1, 30, 160),
    (1, "右髖翻滾", "r_hip_r_thigh", 60, 1, 30, 85),
    (2, "右髖俯仰", "r_thigh_r_knee", 95, 1, 35, 145),
    (3, "右膝", "r_knee_r_shin", 135, 1, 0, 165),
    (4, "右踝俯仰", "r_shin_r_ankle", 135, 1, 60, 180),
    (5, "右踝翻滾", "r_ankle_r_foot", 107, 1, 0, 135),
    (6, "左髖偏航", "lb_servo_l_hip", 110, -1, 5, 140),
    (7, "左髖翻滾", "l_hip_l_thigh", 75, 1, 50, 115),
    (8, "左髖俯仰", "l_thigh_l_knee", 120, 1, 20, 180),
    (9, "左膝", "l_knee_l_shin", 50, 1, 25, 160),
    (10, "左踝俯仰", "l_shin_l_ankle", 115, 1, 45, 160),
    (11, "左踝翻滾", "l_ankle_l_foot", 95, 1, 65, 180),
]

CHANNELS = []
for _ch, _zh, _joint, _def, _sign, _lo, _hi in _TABLE:
    _slo, _shi = _lo + MARGIN_DEG, min(_hi, 180) - MARGIN_DEG
    # joint-space room on each side of zero
    if _sign > 0:
        _room_pos, _room_neg = _shi - _def, _def - _slo
    else:
        _room_pos, _room_neg = _def - _slo, _shi - _def
    CHANNELS.append({
        "ch": _ch, "zh": _zh, "joint": _joint, "default_deg": _def, "sign": _sign,
        "servo_lo": _slo, "servo_hi": _shi,
        "room_pos_deg": max(0.0, _room_pos), "room_neg_deg": max(0.0, _room_neg),
    })

# (period_s, cycles): slow -> fast. 0.6 s at 30 deg peaks at 314 deg/s = 5.5 rad/s, right at the
# measured loaded speed of these servos (4.45-9.13 rad/s), so the last block is where a speed
# model that is wrong shows up.
DEFAULT_BLOCKS = ((3.0, 2), (1.0, 2), (0.6, 3))
LEAD_S = 1.0     # hold zero before a joint's first block
GAP_S = 0.5      # hold zero between blocks
TAIL_S = 1.0     # hold zero after a joint's last block

# QUICK: one 1.5 s cycle per joint, short holds -- 12 joints in 25.2 s. For a fast look.
QUICK = {"blocks": ((1.5, 1),), "lead": 0.3, "gap": 0.0, "tail": 0.3}


def build(amp_deg: float = 30.0, blocks=DEFAULT_BLOCKS, channels=None, quick: bool = False,
          lead: float = LEAD_S, gap: float = GAP_S, tail: float = TAIL_S) -> list[dict]:
    """The full timeline: a list of segments, each {t0, dur, kind, ch, ...}. Holds included."""
    if quick:
        blocks, lead, gap, tail = QUICK["blocks"], QUICK["lead"], QUICK["gap"], QUICK["tail"]
    chans = [c for c in CHANNELS if channels is None or c["ch"] in channels]
    segs: list[dict] = []
    t = 0.0
    for c in chans:
        a_pos = min(amp_deg, c["room_pos_deg"])
        a_neg = min(amp_deg, c["room_neg_deg"])
        segs.append({"t0": t, "dur": lead, "kind": "hold", "ch": c["ch"]})
        t += lead
        for i, (period, cycles) in enumerate(blocks):
            if i and gap > 0:
                segs.append({"t0": t, "dur": gap, "kind": "hold", "ch": c["ch"]})
                t += gap
            segs.append({
                "t0": t, "dur": period * cycles, "kind": "sweep", "ch": c["ch"],
                "joint": c["joint"], "zh": c["zh"], "period": period, "cycles": cycles,
                "amp_pos_deg": a_pos, "amp_neg_deg": a_neg,
            })
            t += period * cycles
        segs.append({"t0": t, "dur": tail, "kind": "hold", "ch": c["ch"]})
        t += tail
    return segs


def total_s(segs: list[dict]) -> float:
    return segs[-1]["t0"] + segs[-1]["dur"] if segs else 0.0


def segment_at(segs: list[dict], t: float) -> dict | None:
    for s in segs:
        if s["t0"] <= t < s["t0"] + s["dur"]:
            return s
    return None


def sweep_offset_deg(seg: dict, t_in_seg: float) -> float:
    """Joint-space offset [deg] of a sweep segment, t_in_seg seconds after it starts."""
    if t_in_seg < 0.0 or t_in_seg >= seg["dur"]:
        return 0.0
    s = math.sin(2.0 * math.pi * t_in_seg / seg["period"])
    return (seg["amp_pos_deg"] if s >= 0.0 else seg["amp_neg_deg"]) * s


def joint_offsets_deg(segs: list[dict], t: float) -> dict[int, float]:
    """{ch: joint offset deg} at absolute time t. Every channel not sweeping is at 0."""
    out = {c["ch"]: 0.0 for c in CHANNELS}
    seg = segment_at(segs, t)
    if seg is not None and seg["kind"] == "sweep":
        out[seg["ch"]] = sweep_offset_deg(seg, t - seg["t0"])
    return out


def label(seg: dict | None, t: float) -> str:
    """One ASCII line for the video overlay / log, identical on both sides."""
    if seg is None:
        return f"t={t:6.2f}s  done"
    c = CHANNELS[seg["ch"]]
    if seg["kind"] == "hold":
        return f"t={t:6.2f}s  CH{seg['ch']} {c['joint']}  hold"
    k = int((t - seg["t0"]) // seg["period"]) + 1
    return (f"t={t:6.2f}s  CH{seg['ch']} {c['joint']}  T={seg['period']:.1f}s  "
            f"cycle {min(k, seg['cycles'])}/{seg['cycles']}  "
            f"+{seg['amp_pos_deg']:.0f}/-{seg['amp_neg_deg']:.0f} deg")


if __name__ == "__main__":
    segs = build()
    for c in CHANNELS:
        print(f"CH{c['ch']:<2} {c['joint']:<16} default {c['default_deg']:>3} sign {c['sign']:+d}  "
              f"room +{c['room_pos_deg']:.0f}/-{c['room_neg_deg']:.0f} deg")
    print(f"{len(segs)} segments, total {total_s(segs):.1f} s; quick {total_s(build(quick=True)):.1f} s")
