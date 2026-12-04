#!/usr/bin/env python3
"""Simplified leg-length models for PLEN-M (2026-11-25, operator: "can a simple model show whether
longer legs lift the foot higher / stop the sole scuffing, and find the best adjustment?").

CPU only, no Isaac. Three models, run on URDFs with thigh+shin extended by e/2 each
(scripts/t4_make_leg_urdf.py logic, imported):

  1. KINEMATICS  -- swing leg, torso fixed, swing sole kept flat and |dx| small: joint angles needed
     for the gait's 25 mm swing height, the margin to the URDF joint limits, and the max flat lift.
  2. STATICS     -- single support on the right foot: lateral weight shift by the parallel
     hip-roll/ankle-roll pair until the whole-body COM sits over the stance sole, swing foot lifted
     25 mm. Gravity torque on each stance joint, and its GRAVITY STIFFNESS dtau/dq (finite difference,
     stance foot held fixed). A joint whose gravity stiffness exceeds the servo's holding stiffness
     (stall / proportional band) cannot hold still by itself: without policy correction it falls.
  3. DYNAMICS    -- the single-support body as an inverted pendulum about the stance ankle
     (M, COM height h, inertia I from model 2) on a servo = saturated spring-damper
     (k = stall/pband, c = k * kv), commanded by a delayed PD policy (100 Hz, zero-order hold).
     Grid over policy gains: is ANY gain stable at a given transport delay, and the largest delay
     that still has a stable gain. Strong servo = 0.17 Nm / 0.07 rad, weak = 0.12 Nm / 0.14 rad.

  python scripts/t4_leg_model.py            # table on stdout + logs/t4/leg_model.json
"""
import importlib.util, io, json, math, os, sys, xml.etree.ElementTree as ET
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(ROOT, "source/PLEN_ISSAC/real_urdf/plen_real_m.urdf")
G = 9.81
SERVOS = {"strong": (0.17, 0.07), "weak": (0.12, 0.14)}   # (stall Nm, proportional band rad)
KV = 0.030                                                  # phys_vel_feedback_s
SWING_H = 0.025                                             # Slow32 gait_swing_height_m

spec = importlib.util.spec_from_file_location("mk", os.path.join(HERE, "t4_make_leg_urdf.py"))
mk = importlib.util.module_from_spec(spec); spec.loader.exec_module(mk)


def leg_urdf(extra_mm):
    tree = ET.parse(SRC); root = tree.getroot()
    for s in ("l", "r"):
        mk.extend(root, f"{s}_knee", [f"{s}_knee_{s}_shin", f"{s}_knee_knee_servo"], extra_mm / 2 * 1e-3)
        mk.extend(root, f"{s}_shin", [f"{s}_shin_{s}_ankle"], extra_mm / 2 * 1e-3)
    return root


# ---------------------------------------------------------------- URDF forward kinematics
def rpy_R(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def axis_R(a, t):
    a = a / np.linalg.norm(a); K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(t) * K + (1 - math.cos(t)) * K @ K


def rom_limits():
    """T11 measured travel, shrunk by 0.05 rad and clipped to the command path (bench_sysid.ROM_LIMIT_RAD).
    Training applies these at runtime (cfg.rom_limit_override = "suggested"), NOT the URDF <limit>s."""
    import ast
    src = open(os.path.join(ROOT, "source/PLEN_ISSAC/PLEN_ISSAC/tasks/direct/plen_track2/bench_sysid.py")).read()
    for node in ast.parse(src).body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            t = node.targets[0] if isinstance(node, ast.Assign) else node.target
            if getattr(t, "id", None) == "ROM_LIMIT_RAD":
                return ast.literal_eval(node.value)
    raise KeyError("ROM_LIMIT_RAD")


class Robot:
    def __init__(self, root, use_rom=True):
        v = lambda s: np.array([float(x) for x in s.split()])
        self.links = {}
        for L in root.findall("link"):
            m = L.find("inertial/mass")
            if m is None:
                continue
            o = L.find("inertial/origin"); it = L.find("inertial/inertia")
            self.links[L.get("name")] = dict(
                m=float(m.get("value")), c=v(o.get("xyz")) if o is not None else np.zeros(3),
                I=np.diag([float(it.get(k)) for k in ("ixx", "iyy", "izz")]) if it is not None else np.zeros((3, 3)))
            col = L.find("collision")
            if col is not None and col.find("geometry/box") is not None:
                self.links[L.get("name")]["box"] = (v(col.find("origin").get("xyz")), v(col.find("geometry/box").get("size")))
        self.joints = {}; self.children = {}
        for j in root.findall("joint"):
            o = j.find("origin"); a = j.find("axis"); li = j.find("limit")
            d = dict(parent=j.find("parent").get("link"), child=j.find("child").get("link"), type=j.get("type"),
                     p=v(o.get("xyz")), R=rpy_R(*v(o.get("rpy"))), axis=v(a.get("xyz")) if a is not None else None,
                     lim=(float(li.get("lower")), float(li.get("upper"))) if li is not None else None)
            self.joints[j.get("name")] = d; self.children.setdefault(d["parent"], []).append(j.get("name"))
        self.root = "base_footprint"
        if use_rom:
            for n, lim in rom_limits().items():
                if n in self.joints:
                    self.joints[n]["lim"] = tuple(lim)

    def fk(self, q):
        """world (= root) pose of every link and every joint axis."""
        T = {self.root: (np.eye(3), np.zeros(3))}; J = {}
        stack = [self.root]
        while stack:
            pl = stack.pop(); Rp, pp = T[pl]
            for jn in self.children.get(pl, []):
                j = self.joints[jn]; R = Rp @ j["R"]; p = pp + Rp @ j["p"]
                if j["type"] == "revolute":
                    J[jn] = (p, R @ j["axis"])
                    R = R @ axis_R(j["axis"], q.get(jn, 0.0))
                T[j["child"]] = (R, p); stack.append(j["child"])
        return T, J

    def subtree(self, link):
        out = {link}; stack = [link]
        while stack:
            for jn in self.children.get(stack.pop(), []):
                c = self.joints[jn]["child"]; out.add(c); stack.append(c)
        return out

    def sole(self, T, foot):
        """4 world corners of the foot box's bottom face (face chosen at q=0, see __init__ of Model)."""
        c, s = self.links[foot]["box"]; R, p = T[foot]
        return np.array([p + R @ (c + np.array(sx) * s / 2) for sx in self.sole_idx[foot]])

    def com(self, T, links=None):
        ms = 0.0; acc = np.zeros(3)
        for n, L in self.links.items():
            if links is not None and n not in links:
                continue
            R, p = T[n]; acc += L["m"] * (p + R @ L["c"]); ms += L["m"]
        return acc / ms, ms


def setup(rb):
    """classify leg joints by their world axis at q=0 and pick each foot's sole face."""
    T, J = rb.fk({})
    rb.sole_idx = {}
    for foot in ("r_foot", "l_foot"):
        c, s = rb.links[foot]["box"]; R, p = T[foot]
        corners = [(sx, sy, sz) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
        zs = [(p + R @ (c + np.array(k) * s / 2))[2] for k in corners]
        zmin = min(zs); rb.sole_idx[foot] = [k for k, z in zip(corners, zs) if z < zmin + 1e-6]
        assert len(rb.sole_idx[foot]) == 4, (foot, zs)
    legs = {}
    for side in ("r", "l"):
        names = [n for n in rb.joints if rb.joints[n]["type"] == "revolute" and (
            n.startswith(f"{side}b_servo") or n.startswith(f"{side}_hip") or n.startswith(f"{side}_thigh")
            or n.startswith(f"{side}_knee_{side}") or n.startswith(f"{side}_shin") or n.startswith(f"{side}_ankle"))]
        # chain order = order of appearance root->foot
        order = []; link = f"{side}b_servo"
        while True:
            nxt = [n for n in rb.children.get(link, []) if rb.joints[n]["type"] == "revolute" and n in names]
            fixed = [n for n in rb.children.get(link, []) if rb.joints[n]["type"] == "fixed" and "sensor" not in n and "knee_servo" not in n]
            if nxt:
                order.append(nxt[0]); link = rb.joints[nxt[0]]["child"]
            elif fixed:
                link = rb.joints[fixed[0]]["child"]
            else:
                break
        role = {}
        for n in order:
            a = J[n][1]; k = int(np.argmax(np.abs(a)))
            role.setdefault("xyz"[k], []).append(n)
        # z -> yaw; x -> roll (hip, ankle); y -> pitch (hip, knee, ankle)
        legs[side] = dict(order=order, yaw=role["z"][0], hip_roll=role["x"][0], ankle_roll=role["x"][-1],
                          hip_pitch=role["y"][0], knee=role["y"][1], ankle_pitch=role["y"][2],
                          sign={n: float(np.sign(J[n][1][int(np.argmax(np.abs(J[n][1])))])) for n in order})
    rb.legs = legs
    return T


def sole_tilt(rb, T, foot):
    c = rb.sole(T, foot); n = np.cross(c[1] - c[0], c[2] - c[0]); n /= np.linalg.norm(n)
    n = n if n[2] > 0 else -n
    return math.atan2(n[0], n[2]), math.atan2(n[1], n[2])      # (pitch-ish, roll-ish)


# ---------------------------------------------------------------- model 1: swing kinematics
def crouch_q(rb, side, c):
    """knees-bent stance in world sense: thigh forward c, knee 2c, ankle c (foot stays under the hip)."""
    L = rb.legs[side]; sg = L["sign"]
    return {L["hip_pitch"]: -c * sg[L["hip_pitch"]], L["knee"]: 2 * c * sg[L["knee"]], L["ankle_pitch"]: -c * sg[L["ankle_pitch"]]}


def model1(rb, crouch=0.0, dxmax=0.010, side="l"):
    """swing leg from the crouch pose: max lift with the sole flat (|tilt| < 1 deg) and the foot within
    dxmax of where it stood; and the smallest knee change that reaches SWING_H."""
    L = rb.legs[side]; foot = f"{side}_foot"; sg = L["sign"]
    q0 = crouch_q(rb, side, crouch)
    T0, _ = rb.fk(q0); s0 = rb.sole(T0, foot); z0 = s0[:, 2].min(); x0 = s0[:, 0].mean()
    hp, kn, ap = L["hip_pitch"], L["knee"], L["ankle_pitch"]
    lim = lambda n: rb.joints[n]["lim"]
    best = None; need = None
    for a in np.linspace(-1.4, 1.4, 113):            # hip pitch, world sense (+ = foot back)
        for b in np.linspace(-0.7, 1.6, 93):          # knee, world sense (+ = natural flexion)
            q = {hp: a * sg[hp], kn: b * sg[kn], ap: -(a + b) * sg[ap]}
            if any(not (lim(n)[0] - 1e-9 <= q[n] <= lim(n)[1] + 1e-9) for n in (hp, kn, ap)):
                continue
            T, _ = rb.fk(q); s = rb.sole(T, foot)
            lift = s[:, 2].min() - z0; dx = s[:, 0].mean() - x0
            if abs(sole_tilt(rb, T, foot)[0]) > 0.018 or abs(dx) > dxmax:
                continue
            marg = min(min(q[n] - lim(n)[0], lim(n)[1] - q[n]) for n in (hp, kn, ap))
            if best is None or lift > best["lift_mm"] / 1e3:
                best = dict(lift_mm=lift * 1e3, hip=a, knee=b, ankle=-(a + b), margin_rad=marg)
            dk = abs(b - 2 * crouch)
            if lift >= SWING_H and (need is None or dk < need["dknee"]):
                need = dict(knee=b, hip=a, ankle=-(a + b), dknee=dk, margin_rad=marg, dx_mm=dx * 1e3)
    target = need if need else best
    return dict(max_flat_lift_mm=best["lift_mm"], max_lift_pose=best, for_25mm=need,
                swing_pose=dict(hip=target["hip"], knee=target["knee"], ankle=target["ankle"]),
                swing_lift_mm=min(best["lift_mm"], SWING_H * 1e3))


# ---------------------------------------------------------------- model 2: single-support statics
def anchored(rb, q, foot):
    """FK re-expressed with the stance foot's sole flat at the origin (world z up)."""
    T, J = rb.fk(q)
    Rf, pf = T[foot]; c = rb.sole(T, foot); ctr = c.mean(0)
    # world frame = torso-root frame rotated so the sole is level: use the q=0 sole orientation as reference
    Rref = rb._sole_R0[foot]
    A = Rref @ Rf.T                                  # rotation taking current foot attitude to the q=0 one
    tr = lambda p: A @ (p - ctr)
    T2 = {n: (A @ R, tr(p)) for n, (R, p) in T.items()}
    J2 = {n: (tr(p), A @ a) for n, (p, a) in J.items()}
    return T2, J2


def grav_torques(rb, T, J, stance_side):
    out = {}
    for jn in rb.legs[stance_side]["order"]:
        p, a = J[jn]; sub = rb.subtree(rb.joints[jn]["child"])
        tau = np.zeros(3)
        for n, L in rb.links.items():
            if n in sub:
                continue
            R, pc = T[n]; r = pc + R @ L["c"] - p
            tau += np.cross(r, np.array([0, 0, -L["m"] * G]))
        out[jn] = float(tau @ a)
    return out


def model2(rb, m1, crouch=0.0):
    st, sw = "r", "l"; Ls, Lw = rb.legs[st], rb.legs[sw]; foot = "r_foot"
    T0, _ = rb.fk({}); rb._sole_R0 = {f: T0[f][0] for f in ("r_foot", "l_foot")}
    swing = m1["swing_pose"]; sgw = Lw["sign"]
    q_sw = {Lw["hip_pitch"]: swing["hip"] * sgw[Lw["hip_pitch"]], Lw["knee"]: swing["knee"] * sgw[Lw["knee"]],
            Lw["ankle_pitch"]: swing["ankle"] * sgw[Lw["ankle_pitch"]]}
    q_sw.update(crouch_q(rb, st, crouch))

    def pose(phi):
        q = dict(q_sw)
        for L in (Ls, Lw):     # parallel shift: hip roll +phi, ankle roll -phi (world sense) on both legs
            q[L["hip_roll"]] = phi * L["sign"][L["hip_roll"]]
            q[L["ankle_roll"]] = -phi * L["sign"][L["ankle_roll"]]
        return q

    def com_y(phi):
        T, _ = anchored(rb, pose(phi), foot); return rb.com(T)[0][1]

    lo, hi = -0.6, 0.6
    flo = com_y(lo)
    for _ in range(60):
        mid = (lo + hi) / 2; fm = com_y(mid)
        if (fm > 0) == (flo > 0):
            lo, flo = mid, fm
        else:
            hi = mid
    phi = (lo + hi) / 2; q = pose(phi)
    T, J = anchored(rb, q, foot); com, M = rb.com(T)
    tau = grav_torques(rb, T, J, st)
    kg = {}
    for jn in Ls["order"]:
        d = 1e-3; q2 = dict(q); q2[jn] = q2.get(jn, 0.0) + d
        T2, J2 = anchored(rb, q2, foot)
        # stance foot fixed, joint jn rotated: re-anchor keeps the foot, so everything above it moves
        kg[jn] = (grav_torques(rb, T2, J2, st)[jn] - tau[jn]) / d
    # rigid-body inertia about the stance ankle-roll axis, for model 3
    pa, aa = J[Ls["ankle_roll"]]; Iroll = 0.0
    for n, L in rb.links.items():
        if n in rb.subtree(rb.joints[Ls["ankle_roll"]]["child"]):
            continue
        R, pc = T[n]; r = pc + R @ L["c"] - pa; rp = r - (r @ aa) * aa
        Iroll += L["m"] * (rp @ rp) + aa @ (R @ L["I"] @ R.T) @ aa
    sub_ar = rb.subtree(rb.joints[Ls["ankle_roll"]]["child"])
    cA, mA = rb.com(T, {n for n in rb.links if n not in sub_ar})
    h_roll = float((cA - pa) @ np.array([0, 0, 1.0]))
    names = {Ls["hip_roll"]: "hip_roll", Ls["hip_pitch"]: "hip_pitch", Ls["knee"]: "knee",
             Ls["ankle_pitch"]: "ankle_pitch", Ls["ankle_roll"]: "ankle_roll", Ls["yaw"]: "hip_yaw"}
    return dict(mass_kg=M, com_h_mm=com[2] * 1e3, shift_roll_deg=math.degrees(phi),
                tau_Nm={names[k]: v for k, v in tau.items()}, kgrav_Nm_rad={names[k]: v for k, v in kg.items()},
                pend=dict(m=mA, h=h_roll, I=Iroll))


# ---------------------------------------------------------------- model 3: delayed pendulum on a servo
def pend_stable(m, h, I, stall, pband, delay_s, kp, kd, x0=0.02, t_end=2.0, dt=1e-3):
    k = stall / pband; c = k * KV
    n_del = int(round(delay_s / dt)); hist = [0.0] * (n_del + 1)
    th, om = x0, 0.0; cmd = 0.0; step = int(round(0.01 / dt)); peak = abs(x0)
    for i in range(int(t_end / dt)):
        if i % step == 0:                                   # policy tick, 100 Hz, zero-order hold
            cmd = -(kp * th + kd * om)
        hist.append(cmd); hist.pop(0)                       # transport delay, one entry per sim step
        cmd_now = hist[0]
        tau = max(-stall, min(stall, k * (cmd_now - th) - c * om))
        al = (m * G * h * math.sin(th) + tau) / I
        om += al * dt; th += om * dt; peak = max(peak, abs(th))
        if abs(th) > 0.5:
            return False, peak
    return abs(th) < 0.2 * x0 and abs(om) < 0.05, peak


def model3(p, servo, delays=(0.0, 0.026, 0.042, 0.06, 0.09, 0.12)):
    stall, pband = SERVOS[servo]
    gains = [(kp, kd) for kp in np.linspace(0, 3, 16) for kd in np.linspace(0, 0.3, 7)]
    res = {}
    for d in delays:
        ok = [g for g in gains if pend_stable(p["m"], p["h"], p["I"], stall, pband, d, *g)[0]]
        res[f"{d*1e3:.0f}ms"] = len(ok) / len(gains)
    # recoverable tilt: largest initial tilt (deg) a stable gain at 42 / 90 ms brings back
    rec = {}
    for d in (0.042, 0.09):
        best = 0.0
        for x0 in np.radians([1, 2, 3, 4, 6, 8, 10, 12, 15]):
            if any(pend_stable(p["m"], p["h"], p["I"], stall, pband, d, kp, kd, x0=x0)[0]
                   for kp, kd in gains[::2]):
                best = math.degrees(x0)
        rec[f"{d*1e3:.0f}ms"] = best
    return dict(k_servo=stall / pband, k_grav=p["m"] * G * p["h"], stable_gain_frac=res, recover_deg=rec,
                tilt_sat_deg=math.degrees(math.asin(min(1.0, stall / (p["m"] * G * p["h"])))),
                T_fall_ms=1e3 * math.sqrt(p["I"] / (p["m"] * G * p["h"])))


def main():
    extras = [0, 10, 20, 30]; crouches = [0.0, 0.2, 0.4, 0.6]
    out = {}
    print("legs  crouch | max-lift  knee-for-25mm | COMh  hip_roll ankle_roll knee  (tau Nm / k_grav Nm/rad)")
    for e in extras:
        rb = Robot(leg_urdf(e)); setup(rb)
        for c in crouches:
            m1 = model1(rb, c); m2 = model2(rb, m1, c)
            key = f"+{e:g}mm_c{c:.2f}"; out[key] = dict(model1=m1, model2=m2)
            f = m1["for_25mm"]; t = m2["tau_Nm"]; k = m2["kgrav_Nm_rad"]
            kn = f"{math.degrees(f['dknee']):5.1f}deg" if f else "  n/a  "
            print(f"+{e:2g}mm {math.degrees(c):4.0f}deg | {m1['max_flat_lift_mm']:5.1f}mm  {kn} | {m2['com_h_mm']:5.1f}"
                  f"  {t['hip_roll']:+.3f}/{k['hip_roll']:+.2f}  {t['ankle_roll']:+.3f}/{k['ankle_roll']:+.2f}"
                  f"  {t['knee']:+.3f}/{k['knee']:+.2f}  ap {t['ankle_pitch']:+.3f}/{k['ankle_pitch']:+.2f}"
                  f"  hp {t['hip_pitch']:+.3f}/{k['hip_pitch']:+.2f}")
            if c == 0.0:
                out[key]["model3"] = {sv: model3(m2["pend"], sv) for sv in SERVOS}
                for sv, r in out[key]["model3"].items():
                    print(f"      [3] {sv:6s} k_servo {r['k_servo']:.2f} k_grav {r['k_grav']:.2f} Tfall {r['T_fall_ms']:.0f}ms"
                          f" sat {r['tilt_sat_deg']:.1f}deg stable {r['stable_gain_frac']} recover {r['recover_deg']}")
    os.makedirs(os.path.join(ROOT, "logs/t4"), exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, "logs/t4/leg_model.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
