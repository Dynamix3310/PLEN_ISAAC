#!/usr/bin/env python3
"""Make a PLEN-M URDF with longer legs (2026-11-24, operator: "the servos are crammed, the step is short
and the swing foot scuffs the ground -- would longer legs help?").

  python scripts/t4_make_leg_urdf.py --thigh-mm 5 --shin-mm 5 --out source/PLEN_ISSAC/real_urdf/plen_real_m_leg10.urdf

thigh = link `{l,r}_knee` (hip-pitch axis -> knee axis, 28.1 mm); shin = link `{l,r}_shin` (knee axis ->
ankle-pitch axis, 33.75 mm). An extension of e moves the child joint (and the knee servo riding on the
thigh's knee end) e further along the link's own x axis, lengthens the collision box by e and shifts
it, and adds a printed PETG spacer of SPACER_KG_PER_M * e at the middle of the link (com and inertia
updated). Visual meshes are left alone (only the 3D-print step changes them)."""
import argparse, xml.etree.ElementTree as ET

SPACER_KG_PER_M = 0.24     # ~0.24 g/mm: the printed thigh is 6.7 g over 28 mm

def vec(s): return [float(x) for x in s.split()]
def fmt(v): return " ".join(f"{x:.6g}" for x in v)

def extend(root, link, joints_moved, e):
    if e == 0.0:
        return
    for jn in joints_moved:
        j = root.find(f"joint[@name='{jn}']"); o = j.find("origin"); xyz = vec(o.get("xyz"))
        sgn = 1.0 if xyz[0] >= 0 else -1.0
        xyz[0] += sgn * e; o.set("xyz", fmt(xyz))
    L = root.find(f"link[@name='{link}']")
    jx = vec(root.find(f"joint[@name='{joints_moved[0]}']").find("origin").get("xyz"))[0]
    sgn = 1.0 if jx >= 0 else -1.0
    col = L.find("collision"); co = col.find("origin"); cxyz = vec(co.get("xyz")); cxyz[0] += sgn * e / 2; co.set("xyz", fmt(cxyz))
    box = col.find("geometry/box"); sz = vec(box.get("size")); sz[0] += e; box.set("size", fmt(sz))
    ine = L.find("inertial"); m0 = float(ine.find("mass").get("value")); io = ine.find("origin"); c0 = vec(io.get("xyz"))
    ms = SPACER_KG_PER_M * e
    # spacer centred halfway along the (new) link, on the link's x axis
    cs = [sgn * (abs(jx) - e / 2) * 0 + sgn * abs(jx) / 2, c0[1], c0[2]]
    c0n = [c0[0] + sgn * e, c0[1], c0[2]] if link.endswith("_knee") else [c0[0] + sgn * e / 2, c0[1], c0[2]]
    m1 = m0 + ms
    c1 = [(m0 * a + ms * b) / m1 for a, b in zip(c0n, cs)]
    io.set("xyz", fmt(c1)); ine.find("mass").set("value", f"{m1:.6f}")
    it = ine.find("inertia")
    # spacer as a slender rod of length e about its centre + parallel-axis terms (y, z axes); x ~ unchanged
    rod = ms * e * e / 12.0
    d0 = [a - b for a, b in zip(c0n, c1)]; ds = [a - b for a, b in zip(cs, c1)]
    for ax, (i, k) in (("ixx", (1, 2)), ("iyy", (0, 2)), ("izz", (0, 1))):
        base = float(it.get(ax))
        add = m0 * (d0[i] ** 2 + d0[k] ** 2) + ms * (ds[i] ** 2 + ds[k] ** 2) + (rod if ax != "ixx" else 0.0)
        it.set(ax, f"{base + add:.6e}")

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--src", default="source/PLEN_ISSAC/real_urdf/plen_real_m.urdf")
    ap.add_argument("--thigh-mm", type=float, default=0.0); ap.add_argument("--shin-mm", type=float, default=0.0)
    ap.add_argument("--out", required=True); a = ap.parse_args()
    tree = ET.parse(a.src); root = tree.getroot()
    for s in ("l", "r"):
        extend(root, f"{s}_knee", [f"{s}_knee_{s}_shin", f"{s}_knee_knee_servo"], a.thigh_mm * 1e-3)
        extend(root, f"{s}_shin", [f"{s}_shin_{s}_ankle"], a.shin_mm * 1e-3)
    tree.write(a.out, xml_declaration=True, encoding="utf-8")
    print(f"wrote {a.out}: thigh +{a.thigh_mm} mm, shin +{a.shin_mm} mm, legs +{a.thigh_mm + a.shin_mm} mm")

if __name__ == "__main__":
    main()
