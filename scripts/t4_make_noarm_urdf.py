#!/usr/bin/env python3
"""PLEN-M without arms and head (2026-11-25, operator: "train a robot with no arms and no head").

The simplified model (scripts/t4_leg_model.py) puts the single-support stance hip-roll load at 0.145 Nm
with an upright torso -- 121 % of the weak servo's 0.12 Nm stall -- and 0.120 Nm without the arms
(160 g incl. the two shoulder servos on the torso). The arm JOINTS stay so the action/observation layout
and the deploy mapping do not change; every arm link, the two torso-mounted shoulder servos and the head
get MASS_KG each (inertia scaled by the same factor), i.e. the parts are physically gone but the joints
still exist with a near-massless load. Joint armature (kept by the actuator cfg) keeps them stable.

  python scripts/t4_make_noarm_urdf.py --out source/PLEN_ISSAC/real_urdf/plen_real_m_noarm.urdf"""
import argparse, xml.etree.ElementTree as ET

GONE = ["head", "rt_servo", "lt_servo",
        "r_shoulder", "rs_servo", "r_arm", "re_servo", "r_elbow", "r_hand",
        "l_shoulder", "ls_servo", "l_arm", "le_servo", "l_elbow", "l_hand"]
MASS_KG = 0.0005

ap = argparse.ArgumentParser(); ap.add_argument("--src", default="source/PLEN_ISSAC/real_urdf/plen_real_m.urdf")
ap.add_argument("--out", required=True); a = ap.parse_args()
tree = ET.parse(a.src); root = tree.getroot(); removed = 0.0
for n in GONE:
    ine = root.find(f"link[@name='{n}']/inertial"); m = ine.find("mass"); m0 = float(m.get("value"))
    f = MASS_KG / m0; removed += m0 - MASS_KG; m.set("value", f"{MASS_KG:.6f}")
    it = ine.find("inertia")
    for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz"):
        if it.get(k) is not None:
            it.set(k, f"{float(it.get(k)) * f:.6e}")
tree.write(a.out, xml_declaration=True, encoding="utf-8")
print(f"wrote {a.out}: {len(GONE)} links -> {MASS_KG*1e3:.1f} g each, {removed*1e3:.0f} g removed")
