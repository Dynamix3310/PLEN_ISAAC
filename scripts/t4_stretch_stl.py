#!/usr/bin/env python3
"""Lengthen a printed PLEN leg bracket by cutting it at a plane and bridging the gap with the extruded
cross-section (2026-11-24). Needs trimesh + shapely + rtree + manifold3d (NOT in the Isaac env; a
scratch venv works). Every output is checked: watertight, single body, volume = original + section area x e.

  python scripts/t4_stretch_stl.py IN.stl OUT.stl --axis x --at 7.0 --mm 5

Measured on the operator's print files (PLAN2_project/stl, left leg; the right-leg files were checked
with the same sections):
  kneeBracket       hip-pitch eye at x=0, knee-servo horn hole at x=28.0 (sim thigh 28.1 mm).
                    x=7 cuts only the two side arms (2 x ~30 mm^2) -> thigh.
  servoBracketShin  servo pivots at x=-19.4 and x=14.4: 33.8 mm (sim shin 33.75 mm).
                    x=-10 cuts only the top and bottom plates (2 x 64 mm^2) -> shin."""
import argparse, numpy as np, trimesh

def stretch(m, axis, at, e):
    n = np.zeros(3); n[axis] = 1.0; o = np.zeros(3); o[axis] = at
    lo = m.slice_plane(o, -n, cap=True); hi = m.slice_plane(o, n, cap=True)
    hi.apply_translation(n * e)
    s = m.section(plane_origin=o, plane_normal=n)
    p2, T = s.to_2D()
    # to_2D's frame: its z axis is the plane normal (sign may be either way)
    zdir = T[:3, 2]; sgn = 1.0 if np.dot(zdir, n) > 0 else -1.0
    parts = [lo, hi]
    area = 0.0
    for poly in p2.polygons_full:
        area += poly.area
        pr = trimesh.creation.extrude_polygon(poly, e)
        if sgn < 0:
            pr.apply_translation([0, 0, -e])
        pr.apply_transform(T)
        parts.append(pr)
    out = trimesh.boolean.union(parts, engine="manifold")
    return out, area

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("inp"); ap.add_argument("out")
    ap.add_argument("--axis", default="x"); ap.add_argument("--at", type=float, required=True); ap.add_argument("--mm", type=float, required=True)
    a = ap.parse_args(); ax = "xyz".index(a.axis)
    m = trimesh.load(a.inp)
    out, area = stretch(m, ax, a.at, a.mm)
    dv = out.volume - m.volume
    nb = len(out.split(only_watertight=False))
    ok = out.is_watertight and nb == 1 and abs(dv - area * a.mm) < 0.02 * area * a.mm + 1.0
    out.export(a.out)
    print(f"{a.out}: extent {np.round(m.extents,1).tolist()} -> {np.round(out.extents,1).tolist()}, section {area:.1f} mm^2, "
          f"dV {dv:.1f} (expect {area*a.mm:.1f}) mm^3, watertight {out.is_watertight}, bodies {nb} -> {'OK' if ok else 'CHECK'}")
    return 0 if ok else 1

if __name__ == "__main__":
    raise SystemExit(main())
