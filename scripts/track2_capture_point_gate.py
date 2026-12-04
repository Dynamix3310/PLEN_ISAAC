#!/usr/bin/env python3
"""Stage C gate: is the capture-point objective the thing we think it is, BEFORE any training.

TRACK2_PLAN.md Stage C: "before anything else, the anti-farming check: write a synthetic lateral
root velocity and verify `dist(xi, S)` is finite, grows monotonically with the injected velocity,
and is unchanged when a foot is lifted without being replanted."

That is the cheapest possible way not to repeat v2, which died paying for outward foot VELOCITY --
the term fired at 0.045 while net displacement stayed 0.003 m. So this gate runs on SYNTHETIC
inputs, with no simulator, no GPU, no checkpoint and no training curve to read tea leaves from:

  python -u scripts/track2_capture_point_gate.py            # checks A-H, seconds, no Isaac
  python -u scripts/track2_capture_point_gate.py --isaac    # + checks I-K, needs the simulator

  A  sole geometry is still the URDF's                 (provenance, like track2_bench_table.py)
  B  self-zeroes at rest                               (the term must not be a standing tax)
  C  finite and monotone in injected lateral velocity  (PLAN's check, both signs)
  D  no deadzone, and the far-field slope is 1/omega   (v1 died on a 0.035 m deadzone)
  E  UNCHANGED when an airborne foot is moved          (PLAN's check -- the anti-farming property)
  F  distance agrees with a closed-form reference      (the direction discretisation is honest)
  G  a flight phase is finite and explicit
  H  Stage D actuation budget, recomputed from bench_sysid's frozen tables

  I  every purged reward term's episode sum is exactly 0 over a 200-step rollout   (PLAN's gate)
  J  the standing pose's CoM height, omega and rest distance, MEASURED             (settles H's h)
  K  the capture-point term's own episode sum is finite and non-positive

WHAT CHECK E DOES AND DOES NOT PROVE. It proves the SUPPORT side is unfarmable: an airborne foot is
masked out of the hull, so moving it changes `dist` by exactly zero, bit for bit. It does NOT say
the whole reward is blind to a swinging leg -- the leg's mass moves the whole-body CoM and its
momentum moves the CoM velocity, and both feed `xi`. That coupling is real LIPM physics (it is how
a person uses a leg swing to arrest a fall), it is bounded by the leg's mass fraction, and swinging
a leg OUTWARD moves `xi` outward, which this term CHARGES for. It is not a farm. Stated here
because "the foot term is unfarmable" is exactly the kind of claim that gets over-read later.
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FAIL: list[str] = []
CHECKS = 0


def _load_by_path(name: str, rel: str):
    """Import a module BY PATH. `import PLEN_ISSAC...` drags in isaaclab; checks A-H must not."""
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def ok(cond: bool, label: str, detail: str = "") -> bool:
    global CHECKS
    CHECKS += 1
    if not cond:
        FAIL.append(f"{label}{(' -- ' + detail) if detail else ''}")
    print(f"  [{'PASS' if cond else 'FAIL'}] {label}" + (f"    {detail}" if detail else ""))
    return cond


# --------------------------------------------------------------------------------------------
# A -- sole geometry provenance
# --------------------------------------------------------------------------------------------
def check_a(cp) -> None:
    print("\nA. SOLE GEOMETRY vs real_urdf/plen_real.urdf")
    urdf = REPO / "source/PLEN_ISSAC/real_urdf/plen_real.urdf"
    root = ET.parse(urdf).getroot()
    got: dict[str, tuple[tuple[float, ...], tuple[float, ...]]] = {}
    for link in root.iter("link"):
        if link.get("name") not in ("l_foot", "r_foot"):
            continue
        col = link.find("collision")
        box = col.find("geometry/box")
        origin = col.find("origin")
        got[link.get("name")] = (
            tuple(float(v) for v in origin.get("xyz").split()),
            tuple(float(v) for v in box.get("size").split()),
        )

    ok(set(got) == {"l_foot", "r_foot"}, "both feet carry a collision box", f"found {sorted(got)}")
    ok(got["l_foot"][1] == got["r_foot"][1], "the two sole boxes are the same SIZE",
       f"l={got['l_foot'][1]} r={got['r_foot'][1]}")
    # They are NOT at the same place in their own frames, and pretending otherwise is an 18.5 mm
    # error on the right foot. Assert the mirror explicitly so a future symmetric export is caught.
    ok(abs(got["l_foot"][0][0] + got["r_foot"][0][0]) < 1e-12
       and abs(got["l_foot"][0][0]) > 1e-6,
       "the sole boxes are MIRRORED in x in their own link frames",
       f"l x={got['l_foot'][0][0]:+.5f}  r x={got['r_foot'][0][0]:+.5f}")

    for name in ("l_foot", "r_foot"):
        (ox, oy, oz), (sx, sy, sz) = got[name]
        want_center = (ox, oy, oz - sz / 2.0)  # the BOTTOM face is what touches the ground
        ok(
            all(abs(a - b) < 1e-9 for a, b in zip(cp.SOLE_CENTER_B[name], want_center)),
            f"SOLE_CENTER_B['{name}'] matches that box's bottom face",
            f"code {cp.SOLE_CENTER_B[name]} vs urdf {tuple(round(v, 9) for v in want_center)}",
        )
    (_, _, _), (sx, sy, sz) = got["l_foot"]
    want_half = (sx / 2.0, sy / 2.0)
    ok(
        all(abs(a - b) < 1e-12 for a, b in zip(cp.SOLE_HALF_EXTENT, want_half)),
        "SOLE_HALF_EXTENT matches the URDF box size",
        f"code {cp.SOLE_HALF_EXTENT} vs urdf {want_half}",
    )
    print(f"      sole {sx * 1000:.1f} x {sy * 1000:.1f} mm, thickness {sz * 1000:.1f} mm")


# --------------------------------------------------------------------------------------------
# synthetic rig shared by B-G: two flat feet, +-STANCE_Y apart, soles on z=0
# --------------------------------------------------------------------------------------------
STANCE_Y = 0.035  # half the lateral foot separation [m], PLEN's default stance
COM_H = 0.15      # CoM height above the soles [m]; check J measures the real one


def _rig(torch, n: int, com_xy=(0.0, 0.0), com_v=(0.0, 0.0), feet_xy=None, active=(1.0, 1.0)):
    """Two feet, identity orientation, soles at z=0. Returns (com_pos, com_vel, corners, active).

    ``feet_xy`` is where each SOLE RECTANGLE'S CENTRE lands, so the checks can talk about foot
    placement without carrying the link-frame offset around.
    """
    cp = _rig.cp
    centers = [cp.SOLE_CENTER_B["l_foot"], cp.SOLE_CENTER_B["r_foot"]]
    if feet_xy is None:
        feet_xy = [(0.0, +STANCE_Y), (0.0, -STANCE_Y)]
    # place each LINK origin so that foot's sole centre lands on feet_xy at z = 0
    foot_pos = torch.tensor(
        [[[x - c[0], y - c[1], -c[2]] for (x, y), c in zip(feet_xy, centers)]], dtype=torch.float64
    ).expand(n, 2, 3).clone()
    quat = torch.zeros(n, 2, 4, dtype=torch.float64)
    quat[..., 0] = 1.0
    corners = cp.sole_corners_w(foot_pos, quat, centers, cp.SOLE_HALF_EXTENT)
    com = torch.tensor([[com_xy[0], com_xy[1], COM_H]], dtype=torch.float64).expand(n, 3).clone()
    vel = torch.tensor([[com_v[0], com_v[1], 0.0]], dtype=torch.float64).expand(n, 3).clone()
    act = torch.tensor([list(active)], dtype=torch.float64).expand(n, 2).clone()
    return com, vel, corners, act


def check_b(cp, torch, dirs) -> None:
    print("\nB. SELF-ZEROES AT REST")
    com, vel, corners, act = _rig(torch, 1)
    out = cp.capture_point_distance(com, vel, corners, act, dirs)
    ok(float(out["dist"][0]) == 0.0, "CoM over the feet, zero velocity -> dist is exactly 0",
       f"dist={float(out['dist'][0]):.3e} m")
    ok(abs(float(out["h"][0]) - COM_H) < 1e-12, "h is CoM height above the SOLE plane",
       f"h={float(out['h'][0]):.4f} m")
    w = float(out["omega"][0])
    ok(abs(w - math.sqrt(9.81 / COM_H)) < 1e-9, "omega = sqrt(g/h)",
       f"omega={w:.4f} rad/s, 1/omega={1000.0 / w:.1f} ms")
    # the term must also be zero across the whole polygon, not just at its centre
    xs = torch.linspace(-0.015, 0.015, 7, dtype=torch.float64)
    worst = 0.0
    for x in xs:
        for y in torch.linspace(-STANCE_Y, STANCE_Y, 7, dtype=torch.float64):
            c, v, cr, a = _rig(torch, 1, com_xy=(float(x), float(y)))
            worst = max(worst, float(cp.capture_point_distance(c, v, cr, a, dirs)["dist"][0]))
    ok(worst == 0.0, "dist is 0 everywhere inside the double-support polygon",
       f"max over a 7x7 grid = {worst:.3e} m")


def check_c(cp, torch, dirs) -> None:
    print("\nC. FINITE AND MONOTONE IN AN INJECTED LATERAL VELOCITY")
    for sign, name in ((+1.0, "+y (toward the left foot)"), (-1.0, "-y (toward the right foot)")):
        # out to 1.2 m/s: the hull edge sits at v = 0.54 m/s, so this exercises well past it rather
        # than only nicking the boundary
        vs = torch.linspace(0.0, 1.20, 241, dtype=torch.float64)
        d = []
        for v in vs:
            c, vel, cr, a = _rig(torch, 1, com_v=(0.0, sign * float(v)))
            d.append(float(cp.capture_point_distance(c, vel, cr, a, dirs)["dist"][0]))
        dt = torch.tensor(d, dtype=torch.float64)
        ok(bool(torch.isfinite(dt).all()), f"finite over v_y 0..1.20 m/s, {name}")
        diffs = dt[1:] - dt[:-1]
        ok(bool((diffs >= -1e-15).all()), f"monotone non-decreasing, {name}",
           f"min step {float(diffs.min()):+.3e} m")
        ok(d[-1] > d[0], f"actually grows, {name}", f"{d[0]:.4f} -> {d[-1]:.4f} m")


def check_d(cp, torch, dirs) -> None:
    print("\nD. NO DEADZONE, AND THE FAR-FIELD SLOPE IS 1/omega")
    omega = math.sqrt(9.81 / COM_H)
    edge = STANCE_Y + cp.SOLE_HALF_EXTENT[1]          # hull edge, lateral [m]
    # the smallest injected velocity that puts xi even 1 mm outside must pay something
    v_edge = edge * omega
    for over in (0.001, 0.002, 0.005):
        c, vel, cr, a = _rig(torch, 1, com_v=(0.0, (edge + over) * omega))
        d = float(cp.capture_point_distance(c, vel, cr, a, dirs)["dist"][0])
        ok(d > 0.0, f"xi {over * 1000:.0f} mm outside the hull pays immediately", f"dist={d:.5f} m")
    # far field: d(dist)/d(v) must be 1/omega, which is what makes the term a real capture-point
    # objective rather than a shaped surrogate
    v1, v2 = v_edge + 0.20, v_edge + 0.30
    d1 = float(cp.capture_point_distance(*_rig(torch, 1, com_v=(0.0, v1)), dirs)["dist"][0])
    d2 = float(cp.capture_point_distance(*_rig(torch, 1, com_v=(0.0, v2)), dirs)["dist"][0])
    slope = (d2 - d1) / (v2 - v1)
    ok(abs(slope - 1.0 / omega) / (1.0 / omega) < 1e-6, "far-field slope == 1/omega",
       f"{slope:.6f} vs {1.0 / omega:.6f} s")


def check_e(cp, torch, dirs) -> None:
    print("\nE. UNCHANGED WHEN AN AIRBORNE FOOT MOVES  (the anti-farming property)")
    # right foot lifted; left foot alone supports. xi pushed out to the RIGHT, i.e. toward where a
    # farming policy would want to wave the free foot.
    base = None
    seen = []
    for fy in [-0.20, -0.12, -0.06, -0.035, 0.0, 0.06, 0.20]:
        for fx in [-0.10, 0.0, 0.10]:
            c, vel, cr, a = _rig(
                torch, 1,
                com_v=(0.0, -0.30),
                feet_xy=[(0.0, +STANCE_Y), (fx, fy)],
                active=(1.0, 0.0),
            )
            d = float(cp.capture_point_distance(c, vel, cr, a, dirs)["dist"][0])
            seen.append(d)
            if base is None:
                base = d
    spread = max(seen) - min(seen)
    ok(spread == 0.0, "moving the AIRBORNE foot anywhere changes dist by exactly 0",
       f"21 placements, spread {spread:.3e} m, dist {base:.5f} m")

    # and replanting it -- the thing the policy is actually supposed to do -- must pay
    c, vel, cr, a = _rig(
        torch, 1, com_v=(0.0, -0.30),
        feet_xy=[(0.0, +STANCE_Y), (0.0, -0.075)], active=(1.0, 1.0),
    )
    planted = float(cp.capture_point_distance(c, vel, cr, a, dirs)["dist"][0])
    ok(planted < base, "PLANTING that same foot outward does reduce dist",
       f"airborne {base:.5f} -> planted {planted:.5f} m  (paid {base - planted:.5f})")

    # the v2 failure in its own terms: outward foot VELOCITY with no net displacement pays nothing
    fast = float(cp.capture_point_distance(
        *_rig(torch, 1, com_v=(0.0, -0.30), feet_xy=[(0.0, +STANCE_Y), (0.0, -0.30)],
              active=(1.0, 0.0)), dirs)["dist"][0])
    ok(fast == base, "a foot flung 30 cm out but still airborne pays exactly nothing",
       f"{fast:.5f} == {base:.5f} m")


def check_f(cp, torch, dirs, n_dirs: int) -> None:
    print("\nF. DISTANCE vs A CLOSED-FORM REFERENCE (single foot = one rectangle)")
    hx, hy = cp.SOLE_HALF_EXTENT
    worst_rel, worst_abs = 0.0, 0.0
    for gx in torch.linspace(-0.15, 0.15, 21, dtype=torch.float64):
        for gy in torch.linspace(-0.15, 0.15, 21, dtype=torch.float64):
            c, vel, cr, a = _rig(
                torch, 1, com_xy=(float(gx), float(gy)),
                feet_xy=[(0.0, 0.0), (0.0, 0.0)], active=(1.0, 0.0),
            )
            got = float(cp.capture_point_distance(c, vel, cr, a, dirs)["dist"][0])
            # exact point-to-axis-aligned-rectangle distance. `_rig` centres the sole rectangle ON
            # feet_xy = (0, 0), so the reference rectangle is centred there too -- subtracting the
            # link-frame offset here as well would double-count it (it did, on the first run: 9.75
            # mm of "discretisation error" that was entirely this line).
            dx = max(abs(float(gx)) - hx, 0.0)
            dy = max(abs(float(gy)) - hy, 0.0)
            want = math.hypot(dx, dy)
            worst_abs = max(worst_abs, abs(got - want))
            if want > 1e-6:
                worst_rel = max(worst_rel, abs(got - want) / want)
    bound = 1.0 - math.cos(math.pi / n_dirs)
    ok(worst_rel <= bound + 1e-9,
       f"within the cos(pi/K) discretisation bound at K={n_dirs}",
       f"worst relative error {worst_rel * 100:.3f} % vs bound {bound * 100:.3f} %")
    ok(worst_abs < 1.5e-3, "worst absolute error is sub-millimetre-ish",
       f"{worst_abs * 1000:.3f} mm over a 441-point grid")


def check_g(cp, torch, dirs) -> None:
    print("\nG. FLIGHT PHASE")
    c, vel, cr, a = _rig(torch, 1, com_v=(0.0, 0.10), active=(0.0, 0.0))
    out = cp.capture_point_distance(c, vel, cr, a, dirs, flight_distance=0.30)
    d = float(out["dist"][0])
    ok(math.isfinite(d), "no foot in contact -> dist is finite", f"dist={d:.4f} m")
    ok(d == 0.30, "and equals the explicit flight_distance, not an accident of the hull")
    ok(not bool(out["in_contact"][0]), "in_contact reports the flight phase for telemetry")


# --------------------------------------------------------------------------------------------
# H -- Stage D actuation budget, recomputed from the frozen bench tables
# --------------------------------------------------------------------------------------------
def check_h(bench, com_h: float | None = None) -> None:
    print("\nH. STAGE D ACTUATION BUDGET, recomputed from bench_sysid")
    g, leg = 9.81, 0.133
    transport, h = 0.034, com_h if com_h else 0.16
    omega = math.sqrt(g / h)
    inv = 1.0 / omega
    src = "MEASURED at the standing pose (check J)" if com_h else "base_height_target, NOT the CoM"
    print(f"      h = {h:.4f} m ({src});  1/omega = {inv * 1000:.1f} ms;  transport {transport * 1000:.0f} ms")

    hips = ("r_hip_r_thigh", "l_hip_l_thigh")
    caps = sorted(bench.LARGE_AMP_SPEED_RAD_S.values())
    med_cap = (caps[len(caps) // 2 - 1] + caps[len(caps) // 2]) / 2 if len(caps) % 2 == 0 else caps[len(caps) // 2]
    print(f"      median LARGE-amplitude cap {med_cap:.2f} rad/s "
          f"(bench_sysid.MEDIAN_LARGE_AMP_SPEED_RAD_S = {bench.MEDIAN_LARGE_AMP_SPEED_RAD_S})")

    print("\n      (i) as TRACK2_PLAN.md/NEXT_AGENT_PROMPT compose it: dtheta/cap + dead + transport")
    print("       dv   xi[cm]  dtheta   travel   +dead   +transport   vs 1/omega")
    for dv in (0.10, 0.20, 0.30):
        xi = dv / omega
        dth = math.asin(min(xi / leg, 1.0))
        travel = dth / med_cap
        dead = sum(bench.FREQ_FIT[j][1] for j in hips) / 2.0 / 1000.0
        tot = travel + dead + transport
        print(f"      {dv:.2f}  {xi * 100:6.2f}  {dth:6.3f}  {travel * 1000:6.1f}  "
              f"{(travel + dead) * 1000:6.1f}   {tot * 1000:8.1f}     {'OK' if tot < inv else 'OVER'}")

    print("\n      (ii) from the ROBOT'S OWN t90 at the amplitude the move actually is")
    print("           -- STEP_T90_BY_AMP_MS already CONTAINS the dead time, so this is ONE measured")
    print("              number instead of two composed ones, and the cap is not misapplied.")
    print("       dv   xi[cm]  dtheta   deg    joint            t90[ms]  +transport   vs 1/omega")
    smallest = min(min(bench.STEP_T90_BY_AMP_MS[j]) for j in hips)
    extrapolated = False
    for dv in (0.10, 0.20, 0.30):
        xi = dv / omega
        dth = math.asin(min(xi / leg, 1.0))
        deg = math.degrees(dth)
        for j in hips:
            amps = sorted(bench.STEP_T90_BY_AMP_MS[j])
            amp = min(amps, key=lambda a: abs(a - deg))
            t90 = bench.STEP_T90_BY_AMP_MS[j][amp] / 1000.0
            tot = t90 + transport
            below = deg < smallest
            extrapolated |= below
            print(f"      {dv:.2f}  {xi * 100:6.2f}  {dth:6.3f}  {deg:5.1f}  {j:16s} "
                  f"{t90 * 1000:6.1f}   {tot * 1000:8.1f}     {'OK' if tot < inv else 'OVER'}"
                  f"   ({'BELOW the smallest measured amplitude, ' if below else 'nearest measured amplitude '}"
                  f"{amp} deg)")

    floor = min(bench.STEP_T90_BY_AMP_MS[j][smallest] for j in hips) / 1000.0 + transport
    print(f"\n      THE BUDGET IS DOMINATED BY A FIXED LATENCY FLOOR, NOT BY dv.")
    print(f"      Every dv above needs 16 deg or less, so all of them land in the SAME 15 deg t90")
    print(f"      cell: the t90 column does not move at all between dv 0.10 and dv 0.30. The floor")
    print(f"      is {floor * 1000:.1f} ms (best hip roll's 15 deg t90 + {transport * 1000:.0f} ms transport) against")
    print(f"      1/omega = {inv * 1000:.1f} ms, and shrinking dv does not buy any of it back.")
    print(f"      => dv is the WRONG knob. What moves this budget is latency: transport (the UART")
    print(f"         tail, already on the critical path) and the servo's own dead time. That is a")
    print(f"         Stage D/E conclusion, not a reason to pick a smaller acceptance dv.")
    if extrapolated:
        print(f"      => the sub-{smallest} deg rows are EXTRAPOLATED. The bench never measured a step")
        print(f"         below {smallest} deg, so those t90 values are an upper bound of unknown")
        print(f"         tightness. A sub-{smallest} deg step sweep is the one measurement that would")
        print(f"         settle whether the floor really is flat all the way down.")

    print("\n      NOTE the cap in (i) is LARGE_AMP_SPEED_RAD_S, measured where a cap BINDS (60-90")
    print("      deg). These catch steps are 5-16 deg moves, where it does not bind -- bench_sysid")
    print("      says so itself: 'a cap should be fitted where a cap BINDS, not averaged with")
    print("      amplitudes where it never does'. (ii) is the honest column. This gate PRINTS both")
    print("      and gates NEITHER: the acceptance dv is a Stage D decision for the operator.")
    print("      And 1/omega is a DIVERGENCE TIME CONSTANT, not a cliff -- overrunning it means the")
    print("      step has to be bigger, not that the robot has already fallen. Treat 'OVER' as 'the")
    print("      one-time-constant reading does not fit', which is what it literally is.")


# --------------------------------------------------------------------------------------------
def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n_dirs", type=int, default=32, help="support-function directions (K).")
    p.add_argument("--isaac", action="store_true", help="also run checks I-K (needs the simulator).")
    p.add_argument("--num_envs", type=int, default=64)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--task", type=str, default="PLEN-Track2-Flat-HiFi-v0")
    p.add_argument("--device", type=str, default="cpu")
    args = p.parse_args()

    sim_app = None
    if args.isaac:
        # launch BEFORE torch is imported anywhere, the same order every Isaac script here uses
        from isaaclab.app import AppLauncher

        launch = argparse.Namespace(headless=True, device=args.device)
        AppLauncher.add_app_launcher_args(argparse.ArgumentParser())
        sim_app = AppLauncher(launch).app

    import torch

    cp = _load_by_path(
        "_capture_point", "source/PLEN_ISSAC/PLEN_ISSAC/tasks/direct/plen_track2/capture_point.py"
    )
    bench = _load_by_path(
        "_bench_sysid", "source/PLEN_ISSAC/PLEN_ISSAC/tasks/direct/plen_track2/bench_sysid.py"
    )
    _rig.cp = cp
    dirs = cp.support_directions(args.n_dirs, torch.device("cpu"), torch.float64)

    print("=" * 96)
    print(f"STAGE C CAPTURE-POINT GATE   K={args.n_dirs} directions, float64, no simulator")
    print("=" * 96)
    check_a(cp)
    check_b(cp, torch, dirs)
    check_c(cp, torch, dirs)
    check_d(cp, torch, dirs)
    check_e(cp, torch, dirs)
    check_f(cp, torch, dirs, args.n_dirs)
    check_g(cp, torch, dirs)

    com_h = None
    if args.isaac:
        com_h = run_isaac_stage(args, cp, torch)
    check_h(bench, com_h)

    print("\n" + "=" * 96)
    if FAIL:
        print(f"CAPTURE-POINT GATE FAILED -- {len(FAIL)} of {CHECKS} checks:")
        for f in FAIL:
            print(f"  * {f}")
    else:
        print(f"CAPTURE-POINT GATE PASSED -- {CHECKS}/{CHECKS} checks.")
    print("=" * 96)

    if sim_app is not None:
        sim_app.close()
    return 1 if FAIL else 0


def run_isaac_stage(args, cp, torch) -> float:
    """Checks I-K. Only reached with the simulator up."""
    import gymnasium as gym

    import PLEN_ISSAC.tasks  # noqa: F401
    from PLEN_ISSAC.tasks.direct.plen_track2 import plen_track2_env_cfg as t2cfg

    cfg = {
        "PLEN-Track2-Flat-HiFi-v0": t2cfg.PlenTrack2HiFiEnvCfg,
        "PLEN-Track2-Flat-v0": t2cfg.PlenTrack2EnvCfg,
        "PLEN-Track2-Stand-v0": t2cfg.PlenTrack2StandEnvCfg,
        "PLEN-Track2-Stand-NoLat-v0": t2cfg.PlenTrack2StandNoLatencyEnvCfg,
    }[args.task]()
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = args.device
    cfg.seed = 0
    cfg.events.push_robot = None  # a shove would move the very quantities being measured

    env = gym.make(args.task, cfg=cfg).unwrapped
    dev = env.device
    env.reset()

    print(f"\nI. PURGED / INERT REWARD TERMS over {args.steps} steps at ZERO command")
    n_act = env.action_space.shape[-1] if hasattr(env.action_space, "shape") else 16
    zero = torch.zeros(env.num_envs, n_act, device=dev)
    for k in env._episode_sums:
        env._episode_sums[k].zero_()
    for _ in range(args.steps):
        env._commands.zero_()          # Stage D pins commands to zero; make the gate do the same
        env.step(zero)
        env._commands.zero_()

    must_be_zero = ["feet_air_time", "forward_progress", "foot_placement"]
    for key in must_be_zero:
        if key not in env._episode_sums:
            ok(True, f"'{key}' is gone from _episode_sums entirely (deleted, not disabled)")
            continue
        s = env._episode_sums[key]
        worst = float(s.abs().max())
        ok(worst == 0.0, f"'{key}' episode sum is exactly 0 at zero command",
           f"max |sum| = {worst:.3e}")

    print("\nJ. STANDING POSE, MEASURED  (this is what h in the LIPM budget must be)")
    mass = env.robot.root_physx_view.get_masses().to(dev)
    com_pos, com_vel = cp.com_state(
        env.robot.data.body_com_pos_w, env.robot.data.body_com_lin_vel_w, mass
    )
    feet = env._feet_body_ids_robot
    corners = cp.sole_corners_w(
        env.robot.data.body_link_pos_w[:, feet, :],
        env.robot.data.body_link_quat_w[:, feet, :],
        env._cp_sole_centers,  # the env's own ordered [l_foot, r_foot] list, not the dict
        cp.SOLE_HALF_EXTENT,
    )
    contact = (env.contact_sensor.data.net_forces_w[:, env._feet_body_ids, 2] > 0.1).float()
    dirs = cp.support_directions(args.n_dirs, dev, com_pos.dtype)
    out = cp.capture_point_distance(com_pos, com_vel, corners, contact, dirs)

    base_z = float(env.robot.data.root_pos_w[:, 2].mean())
    com_z = float(com_pos[:, 2].mean())
    h = float(out["h"].mean())
    w = float(out["omega"].mean())
    total_mass = float(mass[0].sum())
    print(f"      total mass          {total_mass * 1000:8.1f} g")
    print(f"      base   z            {base_z:8.4f} m   (base_height_target = {cfg.base_height_target})")
    print(f"      CoM    z            {com_z:8.4f} m   (base - CoM = {(base_z - com_z) * 1000:+.1f} mm)")
    print(f"      h = CoM above sole  {h:8.4f} m")
    print(f"      omega               {w:8.3f} rad/s   1/omega = {1000.0 / w:6.1f} ms")
    print(f"      rest dist(xi, S)    {float(out['dist'].mean()) * 1000:8.2f} mm  "
          f"(max over envs {float(out['dist'].max()) * 1000:.2f} mm)")
    ok(float(out["dist"].max()) < 0.005,
       "the nominal standing pose is NOT a permanent capture-point tax",
       f"max {float(out['dist'].max()) * 1000:.2f} mm over {args.num_envs} envs")
    ok(abs(base_z - com_z) > 1e-4,
       "CoM and base differ, i.e. using root_pos_w WOULD have been a first-order error",
       f"{(base_z - com_z) * 1000:+.1f} mm")

    print("\nK. CAPTURE-POINT EPISODE SUM")
    if "capture_point" in env._episode_sums:
        s = env._episode_sums["capture_point"]
        ok(bool(torch.isfinite(s).all()), "finite over the rollout")
        ok(float(s.max()) <= 0.0, "non-positive (it is a penalty)",
           f"mean {float(s.mean()):.4f}, min {float(s.min()):.4f}, max {float(s.max()):.4f}")
    else:
        ok(False, "'capture_point' is in _episode_sums", "term not wired into the env")

    env.close()
    return h


if __name__ == "__main__":
    sys.exit(main())
