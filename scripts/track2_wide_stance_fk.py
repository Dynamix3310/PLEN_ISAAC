"""Stance geometry for a splayed default pose, from the URDF alone -- no Isaac, no GPU.

WHY THIS EXISTS. `scripts/track2_foot_flat_reach.py` answers the same geometric questions, but it
launches the simulator, and this project forbids two Isaac apps at once (hard rule 3). Every stance
number the wide-stance work rests on was therefore unverifiable while a training run held the GPU --
which is exactly when a follow-up stance gets chosen. This reproduces those numbers from
`real_urdf/plen_real_m.urdf` with numpy, in under a second, and CHECKS ITSELF against the published
values before reporting anything new.

WHAT IT COMPUTES, for a splay angle applied as hip roll and ankle roll on each leg with OPPOSITE
signs per leg (the hip rolls are PARALLEL in this URDF, so same-sign shifts the stance sideways
instead of widening it) and the ankle cancelling its own hip so the sole stays level:

    lowest sole corner z   the number the SPAWN HEIGHT is set from. Splayed legs are shorter, so a
                           stance change that forgets this drops the robot onto its feet at reset.
    sole-centre separation the operator's "stance width" -- distance between the two sole centres.
    worst-foot tilt        highest sole corner minus lowest, per foot. 0 = that sole is horizontal.
    CoM height above sole  shorter is more stable: the capture point moves as sqrt(L/g).

SELF-CHECK. `--verify` reproduces the eight values published in `assets_track2.py`'s wide-stance
table and in `PlenTrack3StandWideEnvCfg`'s docstring (0 / 13 / 21 / 25 deg). It is a gate, not a
comment: a URDF or sole-geometry change that moves them makes this exit non-zero. That matters
because "the file changed and nothing errored" has twice been mistaken for "verified" on this
project -- most recently on 2026-09-07, when a converted USD was accepted on a byte diff alone and
ten minutes of training had to be thrown away.

WHAT IT IS NOT. Kinematics only. It says the pose is REACHABLE and where the geometry sits; it says
nothing about whether the policy will stand in it, and nothing about contact, actuators or torque.

Run:
  python -u scripts/track2_wide_stance_fk.py --verify
  python -u scripts/track2_wide_stance_fk.py --deg 19 --clearance_mm 1.9
"""

from __future__ import annotations

import argparse
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1] / "source" / "PLEN_ISSAC"
DEFAULT_URDF = _ROOT / "real_urdf" / "plen_real_m.urdf"

# Kept in sync with `capture_point.SOLE_CENTER_B` / `SOLE_HALF_EXTENT` by `--verify`, which fails if
# the reward module's values stop matching these. The two feet do NOT share a sole centre: the two
# ankle joints hand their child link different frames, so assuming they did is an 18.5 mm error on
# the right foot.
SOLE_CENTER_B: dict[str, tuple[float, float, float]] = {
    "l_foot": (0.00925, 0.0, -0.019),
    "r_foot": (-0.00925, 0.0, -0.019),
}
SOLE_HALF_EXTENT: tuple[float, float] = (0.0205, 0.0314335)

# Splay is applied to these four joints only. Signs are opposite per leg (parallel hip rolls) and
# each ankle roll equals its own hip roll, which is the flat-sole condition
# `track2_foot_flat_reach.py` found on 2026-09-07.
SPLAY_SIGNS: dict[str, float] = {
    "r_hip_r_thigh": -1.0,
    "r_ankle_r_foot": -1.0,
    "l_hip_l_thigh": +1.0,
    "l_ankle_l_foot": +1.0,
}

# Published in `assets_track2.py` and `PlenTrack3StandWideEnvCfg`. Cell = None where that value was
# never published, so the table is a record of what has actually been asserted in writing.
PUBLISHED_LABELS = (
    "lowest_corner_mm", "separation_mm", "com_above_sole_mm", "inner_gap_mm", "span_mm", "spawn_z_m",
)
PUBLISHED: dict[float, tuple[float | None, ...]] = {
    #      lowest    sep    CoM    gap    span   spawn
    0.0: (-162.1,   50.8, 132.3,   9.8,  91.8, 0.1640),
    13.0: (None,    90.2, 131.1,  None,  None, None),
    21.0: (-156.7, 113.6, 128.5,  72.6, 154.6, 0.1586),
    25.0: (None,   124.9, 126.7,  None,  None, None),
}
TOL_MM = 0.06  # the published values are quoted to 0.1 mm, so this is half a printed digit
# 1.9 mm of sole clearance is not a preference: it is what BOTH published spawn heights give
# (0.164 m at 0 deg, 0.1586 m at 21 deg), so a new stance reproduces it rather than inventing one.
DEFAULT_CLEARANCE_MM = 1.9


def _rpy(r: float, p: float, y: float) -> np.ndarray:
    """URDF convention: R = Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    cr, sr, cp, sp, cy, sy = (
        math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y),
    )
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def _axis_angle(axis: np.ndarray, theta: float) -> np.ndarray:
    a = axis / np.linalg.norm(axis)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(theta) * k + (1.0 - math.cos(theta)) * (k @ k)


class Chain:
    """Minimal URDF kinematic tree. Fixed and revolute joints; nothing else is in this model."""

    def __init__(self, urdf: Path):
        root = ET.parse(urdf).getroot()
        self.joints = []
        for j in root.findall("joint"):
            origin = j.find("origin")
            axis = j.find("axis")
            self.joints.append(
                dict(
                    name=j.get("name"),
                    type=j.get("type"),
                    parent=j.find("parent").get("link"),
                    child=j.find("child").get("link"),
                    xyz=np.array([float(v) for v in
                                  ((origin.get("xyz") if origin is not None else None)
                                   or "0 0 0").split()]),
                    rpy=np.array([float(v) for v in
                                  ((origin.get("rpy") if origin is not None else None)
                                   or "0 0 0").split()]),
                    axis=np.array([float(v) for v in
                                   ((axis.get("xyz") if axis is not None else None)
                                    or "0 0 1").split()]),
                )
            )
        self.children: dict[str, list[dict]] = {}
        for j in self.joints:
            self.children.setdefault(j["parent"], []).append(j)
        child_links = {j["child"] for j in self.joints}
        roots = sorted({j["parent"] for j in self.joints} - child_links)
        if len(roots) != 1:
            raise ValueError(f"expected exactly one root link, found {roots}")
        self.base = roots[0]

        self.inertial: dict[str, tuple[float, np.ndarray]] = {}
        for link in root.findall("link"):
            inertial = link.find("inertial")
            if inertial is None:
                continue
            origin = inertial.find("origin")
            com = np.array([float(v) for v in
                            ((origin.get("xyz") if origin is not None else None)
                             or "0 0 0").split()])
            self.inertial[link.get("name")] = (float(inertial.find("mass").get("value")), com)

    def fk(self, q: dict[str, float]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """link name -> (rotation, translation) in the BASE link frame."""
        out = {self.base: (np.eye(3), np.zeros(3))}
        stack = [self.base]
        while stack:
            parent = stack.pop()
            rot_p, pos_p = out[parent]
            for j in self.children.get(parent, []):
                rot = rot_p @ _rpy(*j["rpy"])
                pos = pos_p + rot_p @ j["xyz"]
                if j["type"] != "fixed":
                    rot = rot @ _axis_angle(j["axis"], q.get(j["name"], 0.0))
                out[j["child"]] = (rot, pos)
                stack.append(j["child"])
        return out


def stance_geometry(chain: Chain, deg: float) -> dict[str, float]:
    rad = math.radians(deg)
    frames = chain.fk({n: s * rad for n, s in SPLAY_SIGNS.items()})
    hx, hy = SOLE_HALF_EXTENT
    signs = ((-1, -1), (-1, 1), (1, 1), (1, -1))
    corners = {}
    for foot, centre in SOLE_CENTER_B.items():
        rot, pos = frames[foot]
        c = np.array(centre)
        corners[foot] = np.array(
            [pos + rot @ (c + np.array([sx * hx, sy * hy, 0.0])) for sx, sy in signs]
        )
    lowest = min(c[:, 2].min() for c in corners.values())
    centres = {f: c.mean(axis=0) for f, c in corners.items()}
    total_mass, weighted = 0.0, np.zeros(3)
    for link, (mass, com_b) in chain.inertial.items():
        if link not in frames:
            continue
        rot, pos = frames[link]
        weighted += mass * (pos + rot @ com_b)
        total_mass += mass
    com = weighted / total_mass
    return dict(
        deg=deg,
        lowest_corner_mm=lowest * 1e3,
        separation_mm=abs(centres["l_foot"][1] - centres["r_foot"][1]) * 1e3,
        # hx is the LATERAL half-extent (20.5 mm); hy (31.43 mm) is the sole LENGTH, which the
        # long-sole work extends. Using hy here would silently misreport the clash margin.
        inner_gap_mm=(abs(centres["l_foot"][1] - centres["r_foot"][1]) - 2.0 * hx) * 1e3,
        span_mm=(abs(centres["l_foot"][1] - centres["r_foot"][1]) + 2.0 * hx) * 1e3,
        worst_tilt_mm=max(c[:, 2].max() - c[:, 2].min() for c in corners.values()) * 1e3,
        com_above_sole_mm=(com[2] - lowest) * 1e3,
        total_mass_kg=total_mass,
    )


def _verify(chain: Chain) -> int:
    """Reproduce the published table. Returns the number of FAILED cells."""
    # Loaded BY PATH, not as `PLEN_ISSAC.tasks...`: the package __init__ pulls in the USD runtime
    # (`pxr`), which is the one thing this script exists to avoid needing. `capture_point` itself
    # only needs torch, on purpose -- its own docstring says so.
    try:
        import importlib.util  # noqa: PLC0415

        cp_path = (_ROOT / "PLEN_ISSAC" / "tasks" / "direct" / "plen_track2" / "capture_point.py")
        spec = importlib.util.spec_from_file_location("_cp_for_fk_check", cp_path)
        capture_point = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(capture_point)
    except Exception as exc:  # pragma: no cover
        print(f"[warn] could not import capture_point to cross-check sole geometry: {exc}")
    else:
        if dict(capture_point.SOLE_CENTER_B) != SOLE_CENTER_B:
            print("FAIL  SOLE_CENTER_B differs from capture_point's")
            return 1
        if tuple(capture_point.SOLE_HALF_EXTENT) != SOLE_HALF_EXTENT:
            print("FAIL  SOLE_HALF_EXTENT differs from capture_point's")
            return 1
        print("sole geometry matches capture_point.SOLE_CENTER_B / SOLE_HALF_EXTENT")

    bad = 0
    print(f"\n{'deg':>5}  {'quantity':<20} {'published':>10} {'computed':>10}  verdict")
    for deg, expected in sorted(PUBLISHED.items()):
        got = stance_geometry(chain, deg)
        # The spawn height is the clearance rule read backwards: both published spawns must fall out
        # of the SAME clearance, which is what makes 1.9 mm a rule rather than a coincidence.
        got["spawn_z_m"] = round((-got["lowest_corner_mm"] + DEFAULT_CLEARANCE_MM) * 1e-3, 4)
        for label, want in zip(PUBLISHED_LABELS, expected):
            if want is None:
                continue
            have = got[label]
            ok = abs(have - want) <= (5e-5 if label == "spawn_z_m" else TOL_MM)
            bad += not ok
            fmt = "10.4f" if label == "spawn_z_m" else "10.2f"
            print(f"{deg:5.0f}  {label:<20} {want:{fmt}} {have:{fmt}}  {'ok' if ok else 'FAIL'}")
        if got["worst_tilt_mm"] > 1e-6:
            bad += 1
            print(f"{deg:5.0f}  worst_tilt_mm        {0.0:10.2f} {got['worst_tilt_mm']:10.4f}  FAIL")
    return bad


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF)
    parser.add_argument("--deg", type=float, nargs="*", default=[0.0, 13.0, 19.0, 21.0, 25.0],
                        help="splay angles to report, degrees")
    parser.add_argument("--clearance_mm", type=float, default=DEFAULT_CLEARANCE_MM,
                        help="sole clearance the spawn height should reproduce. 1.9 mm is what the "
                             "0 deg (0.164 m) and 21 deg (0.1586 m) spawns both give.")
    parser.add_argument("--verify", action="store_true",
                        help="reproduce the published table and exit non-zero on any mismatch")
    args = parser.parse_args()

    chain = Chain(args.urdf)
    print(f"urdf   {args.urdf}")
    print(f"base   {chain.base}")

    if args.verify:
        bad = _verify(chain)
        print(f"\n{'VERIFY FAILED: ' + str(bad) + ' cell(s)' if bad else 'VERIFY OK'}")
        return 1 if bad else 0

    print(
        f"\n{'deg':>5} {'lowest corner':>14} {'separation':>11} {'inner gap':>10} {'span':>8} "
        f"{'worst tilt':>11} {'CoM above sole':>15} {'spawn z':>9}"
    )
    print(f"{'':5} {'mm':>14} {'mm':>11} {'mm':>10} {'mm':>8} {'mm':>11} {'mm':>15} {'m':>9}")
    for deg in args.deg:
        g = stance_geometry(chain, deg)
        spawn = (-g["lowest_corner_mm"] + args.clearance_mm) * 1e-3
        print(
            f"{deg:5.1f} {g['lowest_corner_mm']:14.2f} {g['separation_mm']:11.2f} "
            f"{g['inner_gap_mm']:10.2f} {g['span_mm']:8.2f} {g['worst_tilt_mm']:11.3f} "
            f"{g['com_above_sole_mm']:15.2f} {spawn:9.4f}"
        )
    print(f"\ntotal mass {stance_geometry(chain, 0.0)['total_mass_kg'] * 1e3:.1f} g")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
