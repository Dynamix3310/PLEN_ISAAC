"""MuJoCo model of the Track 4 NoArm PLEN-M, built from the SAME URDF the Isaac USD was converted from
(`real_urdf/plen_real_m_noarm.urdf`, 620.6 g), plus the env's runtime overrides:

  * floating base at (0, 0, 0.164) (assets_track2.PLEN_TRACK2_SPAWN_Z), all 16 joints at 0
  * joint position limits = bench_sysid.ROM_LIMIT_RAD (the env rewrites the URDF's after init)
  * armature 2e-5, joint friction = mean of the env's per-episode draw (0.003-0.02 -> 0.0115),
    no joint spring/damper (zero-gain IdealPD: the servo model supplies all torque)
  * robot <-> floor contacts only (USD: self_collision false), convex-hull meshes (USD: convex_hull)
  * floor friction = mean of the env's per-episode material draw (static 0.4-1.0, dynamic 0.3-0.9)
  * IMUs at the torso / lfs_link / rfs_link body origins (env ImuCfg prims, no offset):
    accelerometer (specific force, +9.81 z at rest, like Isaac's gravity-biased lin_acc_b) and gyro
  * dt 1 ms (env sim.dt), the servo chain runs every physics step, policy every 10
"""
from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

from mg90s_np import bench_sysid

ROOT = Path(__file__).resolve().parents[2]
# 2026-11-29: SIM2SIM_URDF=plen_real_m.urdf runs the WITH-ARMS robot (800 g) to test no-arm policies with arms on
import os as _os
URDF = ROOT / "source/PLEN_ISSAC/real_urdf" / _os.environ.get("SIM2SIM_URDF", "plen_real_m_noarm.urdf")
CTRL = ["rb_servo_r_hip", "r_hip_r_thigh", "r_thigh_r_knee", "r_knee_r_shin", "r_shin_r_ankle", "r_ankle_r_foot",
        "lb_servo_l_hip", "l_hip_l_thigh", "l_thigh_l_knee", "l_knee_l_shin", "l_shin_l_ankle", "l_ankle_l_foot",
        "torso_r_shoulder", "r_shoulder_rs_servo", "torso_l_shoulder", "l_shoulder_ls_servo"]
IMU_BODIES = {"torso": "torso", "l_foot": "lfs_link", "r_foot": "rfs_link"}
SPAWN_Z = 0.164


def build(friction: float = 0.65, joint_friction: float = 0.0115, armature: float = 2e-5,
          dt: float = 1e-3, solref: tuple | None = None) -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(str(URDF))
    spec.compiler.balanceinertia = True      # r_foot violates A+B>=C; PhysX accepts it, MuJoCo will not
    spec.compiler.fusestatic = False          # keep lfs_link / rfs_link as bodies for the IMU sites
    spec.option.timestep = dt
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    base = spec.body("base_footprint")
    base.add_freejoint(name="root")
    base.pos = [0.0, 0.0, SPAWN_Z]
    for j in spec.joints:
        if j.name in bench_sysid.ROM_LIMIT_RAD:
            j.range = list(bench_sysid.ROM_LIMIT_RAD[j.name]); j.limited = mujoco.mjtLimited.mjLIMITED_TRUE
        if j.type == mujoco.mjtJoint.mjJNT_HINGE:
            j.armature = armature; j.frictionloss = joint_friction; j.damping = [0.0, 0.0, 0.0]; j.stiffness = [0.0, 0.0, 0.0]
    for g in spec.geoms:
        g.contype = 1; g.conaffinity = 0; g.friction = [friction, 0.005, 0.0001]
        if solref is not None:
            g.solref = list(solref)
    fl = spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05])
    fl.contype = 0; fl.conaffinity = 1; fl.friction = [friction, 0.005, 0.0001]
    spec.worldbody.add_light(pos=[0, 0, 1.5], dir=[0, 0, -1])
    for k, b in IMU_BODIES.items():
        s = spec.body(b).add_site(name=f"imu_{k}", pos=[0, 0, 0])
        spec.add_sensor(name=f"acc_{k}", type=mujoco.mjtSensor.mjSENS_ACCELEROMETER,
                        objtype=mujoco.mjtObj.mjOBJ_SITE, objname=s.name)
        spec.add_sensor(name=f"gyro_{k}", type=mujoco.mjtSensor.mjSENS_GYRO,
                        objtype=mujoco.mjtObj.mjOBJ_SITE, objname=s.name)
    # 2026-11-30 SIM2SIM_COM_X_MM: move the WHOLE-BODY CoM fore/aft by this many mm (+ = forward),
    # done by shifting the torso's own CoM by dx * M_total / m_torso.
    if _os.environ.get("SIM2SIM_COM_X_MM"):
        tb = spec.body("torso"); mt = sum(b.mass for b in spec.bodies)
        dx = float(_os.environ["SIM2SIM_COM_X_MM"]) * 1e-3 * mt / tb.mass
        tb.ipos = [tb.ipos[0] + dx, tb.ipos[1], tb.ipos[2]]
    # 2026-11-30 SIM2SIM_COM_Y_MM: same, sideways (+ = robot's LEFT, body +y).
    if _os.environ.get("SIM2SIM_COM_Y_MM"):
        tb = spec.body("torso"); mt = sum(b.mass for b in spec.bodies)
        dy = float(_os.environ["SIM2SIM_COM_Y_MM"]) * 1e-3 * mt / tb.mass
        tb.ipos = [tb.ipos[0], tb.ipos[1] + dy, tb.ipos[2]]
    # 2026-12-01 SIM2SIM_RLEG_DZ_MM: right leg's hip mount (rb_servo on the torso) raised by this many mm
    # (+ = right leg attaches higher = effectively shorter right leg).
    if _os.environ.get("SIM2SIM_RLEG_DZ_MM"):
        rb = spec.body("rb_servo"); dz = float(_os.environ["SIM2SIM_RLEG_DZ_MM"]) * 1e-3
        rb.pos = [rb.pos[0], rb.pos[1], rb.pos[2] + dz]
    for n in CTRL:
        a = spec.add_actuator(name=n, target=n, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        a.gainprm[0] = 1.0; a.biastype = mujoco.mjtBias.mjBIAS_NONE; a.ctrllimited = mujoco.mjtLimited.mjLIMITED_FALSE
    return spec.compile()


class PlenMj:
    """State access in CTRL order + the three IMUs, Isaac conventions."""

    def __init__(self, model: mujoco.MjModel):
        self.m = model; self.d = mujoco.MjData(model)
        self.qadr = np.array([model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in CTRL])
        self.vadr = np.array([model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in CTRL])
        self.sadr = {}
        for k in IMU_BODIES:
            for t in ("acc", "gyro"):
                sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, f"{t}_{k}")
                self.sadr[f"{t}_{k}"] = model.sensor_adr[sid]
        self.torso = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso")
        self.base = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_footprint")
        self.feet = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, b) for b in ("r_foot", "l_foot")]
        self.floor = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.foot_geoms = [set(np.nonzero(model.geom_bodyid == b)[0]) |
                           set(np.nonzero(model.geom_bodyid == model.body(n).id)[0])
                           for b, n in zip(self.feet, ("rfs_link", "lfs_link"))]
        self.reset()

    def reset(self):
        mujoco.mj_resetData(self.m, self.d)
        mujoco.mj_forward(self.m, self.d)

    def q(self): return self.d.qpos[self.qadr].copy()
    def qd(self): return self.d.qvel[self.vadr].copy()

    def sensor(self, name): a = self.sadr[name]; return self.d.sensordata[a:a + 3].copy()

    def projected_gravity(self, body="torso"):
        R = self.d.xmat[self.torso].reshape(3, 3)
        return R.T @ np.array([0.0, 0.0, -1.0])

    def base_pos(self): return self.d.xpos[self.base].copy()

    def tilt_deg(self):
        g = self.projected_gravity()
        return float(np.degrees(np.arccos(np.clip(-g[2], -1.0, 1.0))))

    def foot_contact(self):
        """(right, left): any of the foot's geoms touching the floor."""
        out = [False, False]
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            g = {c.geom1, c.geom2}
            if self.floor in g:
                o = (g - {self.floor}).pop() if len(g) > 1 else None
                for k in range(2):
                    if o in self.foot_geoms[k]:
                        out[k] = True
        return out

    def non_foot_floor_contact(self):
        feet = self.foot_geoms[0] | self.foot_geoms[1]
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            if self.floor in (c.geom1, c.geom2):
                o = c.geom2 if c.geom1 == self.floor else c.geom1
                if o not in feet:
                    return self.m.body(self.m.geom_bodyid[o]).name
        return None

    def floor_contact_bodies(self):
        """names of non-foot bodies touching the floor"""
        feet = self.foot_geoms[0] | self.foot_geoms[1]; out = set()
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            if self.floor in (c.geom1, c.geom2):
                o = c.geom2 if c.geom1 == self.floor else c.geom1
                if o not in feet:
                    out.add(self.m.body(self.m.geom_bodyid[o]).name)
        return out

    def foot_z(self):
        return np.array([self.d.xpos[b][2] for b in self.feet])

    def foot_x(self):
        return np.array([self.d.xpos[b][0] for b in self.feet])
