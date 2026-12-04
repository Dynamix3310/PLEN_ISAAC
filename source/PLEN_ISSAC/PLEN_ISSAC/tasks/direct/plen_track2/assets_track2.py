# Copyright (c) 2026, PLEN_ISAAC project.
# SPDX-License-Identifier: BSD-3-Clause

"""Track 2 robot asset config.

Imports the shared `PLEN_CFG` from `plen_issac` (D1: stable shared bits are imported, not
copied) and applies Track 2's own `.replace()` overrides on top -- `plen_issac/assets/plen.py` is
never touched.

T2-P1 (D3): the 6 arm joints are the SAME MG90S hardware as the legs, so their actuator group is
re-`replace()`d from the main line's "hold locked at the zero pose" gains (stiffness 50.0,
damping 1.0) down to the leg gains (stiffness 20.0, damping 0.05). Effort/velocity limits were
already leg-identical (0.18 Nm / 10.5 rad/s). This is what turns the arms from scenery into a
controllable part of the 18-DOF action space; no URDF/USD change is needed (they were always
revolute and always simulated).
"""

import math
from pathlib import Path

from isaaclab.actuators import DCMotorCfg, IdealPDActuatorCfg

from ..plen_issac.assets.plen import PLEN_ARM_ACTUATOR_CFG as _PLEN_ARM_ACTUATOR_CFG
from ..plen_issac.assets.plen import PLEN_CFG as _PLEN_CFG
from ..plen_issac.assets.plen import PLEN_LEG_ACTUATOR_CFG as _PLEN_LEG_ACTUATOR_CFG
from .actuators_hifi import MG90S_PARAMS

# 2026-07-28 (Stage A3): FOUR arm joints, not six -- both elbows are `type="fixed"` in
# real_urdf/plen_real.urdf now (present on the robot but unwired, so they must be immobile).
# The main line's `PLEN_ARM_ACTUATOR_CFG` still names all six, and an actuator group whose
# `joint_names_expr` cannot be resolved aborts articulation setup, so Track 2 must carry its own
# list. This is also the single source of truth the cfg's ARM_JOINT_NAMES must agree with -- the
# smoke gate asserts they match.
PLEN_TRACK2_ARM_JOINT_NAMES = [
    "torso_r_shoulder",
    "r_shoulder_rs_servo",
    "torso_l_shoulder",
    "l_shoulder_ls_servo",
]

# D3: arms get the leg servo model. Same MG90S part, so the same PD gains -- the main line's
# stiffness 50 / damping 1.0 existed only to freeze them stiffly at the zero pose.
PLEN_TRACK2_ARM_ACTUATOR_CFG = _PLEN_ARM_ACTUATOR_CFG.replace(
    joint_names_expr=list(PLEN_TRACK2_ARM_JOINT_NAMES),
    stiffness=_PLEN_LEG_ACTUATOR_CFG.stiffness,
    damping=_PLEN_LEG_ACTUATOR_CFG.damping,
    effort_limit_sim=_PLEN_LEG_ACTUATOR_CFG.effort_limit_sim,
    velocity_limit_sim=_PLEN_LEG_ACTUATOR_CFG.velocity_limit_sim,
)

# Track 2 drives its OWN robot description (operator decision 2026-07-27), converted from
# `source/PLEN_ISSAC/real_urdf/plen_real.urdf` -- see that file's header for the two corrections it
# carries (hip-roll servo box lowered 4 mm to match the measured hardware, hip-roll limits widened
# to a symmetric +-0.55 rad). The main line keeps `usd/plen/plen.usd` untouched, because its
# champion checkpoint is on the physical robot right now and must not be rebased under it.
#
# `.replace()` deep-copies, so `_PLEN_CFG` itself is not mutated -- the smoke test asserts this,
# since a shared-config mutation would silently rebase Track 1 from inside Track 2.
# .../PLEN_ISSAC/PLEN_ISSAC/tasks/direct/plen_track2/assets_track2.py -> parents[4] == PLEN_ISSAC.
# NOT parents[5] like plen.py uses: that file sits one directory deeper (assets/).
_TRACK2_PROJECT_ROOT = Path(__file__).resolve().parents[4]
PLEN_TRACK2_USD_PATH = str(_TRACK2_PROJECT_ROOT / "usd_real" / "plen" / "plen.usd")

# Lowering the hip roll takes the whole leg (thigh through foot sole) down with it, so the sole sits
# 4 mm further below the base than the main line's 0.16 m spawn assumed. Without this the feet start
# ~1 mm inside the ground plane. Same ~3 mm reset clearance as before, just measured on the new FK.
PLEN_TRACK2_SPAWN_Z = 0.164

PLEN_CFG = _PLEN_CFG.replace(
    spawn=_PLEN_CFG.spawn.replace(usd_path=PLEN_TRACK2_USD_PATH),
    init_state=_PLEN_CFG.init_state.replace(pos=(0.0, 0.0, PLEN_TRACK2_SPAWN_Z)),
    actuators={
        "legs": _PLEN_LEG_ACTUATOR_CFG,
        "arms": PLEN_TRACK2_ARM_ACTUATOR_CFG,
    },
)

##
# T2-P2 (D6): high-fidelity MG90S -- explicit DC-motor actuators for all 18 joints.
##
# The T2-P1 configs above are ImplicitActuatorCfg: PhysX solves the PD internally and simply CLIPS
# the torque at `effort_limit_sim`, i.e. the servo can deliver its full stall torque at any speed.
# A real MG90S cannot -- available torque falls linearly from stall toward the no-load speed, which
# is exactly what starves a fast swing leg near the end of its stroke. `DCMotorCfg` computes the PD
# torque in Python each substep and clips it against that four-quadrant torque-speed line, so the
# coupling is modeled rather than assumed away.
#
# `effort_limit_sim`/`velocity_limit_sim` are the PhysX-side clamps, set to the saturation values so
# the SIM never binds tighter than the actuator model itself -- the model must be what limits.
# Per-joint groups are kept separate (legs/arms) so a later phase can diverge their parameters, but
# both currently read the same MG90S_PARAMS: it is the same part in both places.


def _hifi_actuator_cfg(joint_names: list[str]) -> DCMotorCfg:
    p = MG90S_PARAMS
    return DCMotorCfg(
        joint_names_expr=list(joint_names),
        saturation_effort=p.saturation_effort,
        effort_limit=p.effort_limit,
        velocity_limit=p.velocity_limit,
        effort_limit_sim=p.saturation_effort,
        velocity_limit_sim=p.velocity_limit,
        stiffness=p.stiffness,
        damping=p.damping,
        armature=p.armature,
    )


PLEN_TRACK2_LEG_HIFI_ACTUATOR_CFG = _hifi_actuator_cfg(_PLEN_LEG_ACTUATOR_CFG.joint_names_expr)
PLEN_TRACK2_ARM_HIFI_ACTUATOR_CFG = _hifi_actuator_cfg(PLEN_TRACK2_ARM_JOINT_NAMES)

# 2026-07-28, Stage A3 -- THIS CONFIG WAS BROKEN. It was built as
# `_PLEN_CFG.replace(actuators=...)`, i.e. re-derived from the MAIN LINE's config with only the
# actuators overridden: no `spawn=`, no `init_state=`. So `PLEN-Track2-Flat-HiFi-v0` silently
# loaded the main line's OLD walled USD (0.15 rad hip-roll abduction) and spawned at 0.16 m, while
# `PLEN-Track2-Flat-v0` used the corrected robot -- two "Track 2" tasks on two different robots,
# with nothing in the smoke gate to catch it (the isolation guard only checked `PLEN_CFG`).
# It is now derived from Track 2's own `PLEN_CFG`, so the USD path and spawn height can never
# diverge from it again, and the smoke gate checks BOTH configs.
PLEN_CFG_HIFI = PLEN_CFG.replace(
    actuators={
        "legs": PLEN_TRACK2_LEG_HIFI_ACTUATOR_CFG,
        "arms": PLEN_TRACK2_ARM_HIFI_ACTUATOR_CFG,
    },
)

##
# MASS-CORRECTED ROBOT (2026-09-05). Additive: `PLEN_CFG` and `PLEN_CFG_HIFI` above are untouched,
# so every existing checkpoint keeps its meaning.
##
# The URDF above models 10 of the robot's 18 servos and none of its electronics, wiring or
# fasteners: 356 g against a scale reading of 800 g. `plen_real_m.urdf` adds the missing 444 g --
# the 8 leg servos, 13.6 -> 15 g on the 10 that were modelled, the rear stack (UNO Q, perfboard,
# DC-DC) on the battery link, PCA9685 + multiplexer + the 74 g counterweight on the chest face,
# and wiring/fasteners spread over every link in proportion to its own mass. Geometry is
# unchanged -- the converted base USD is byte-identical in size to the original -- so the spawn
# height carries over. Full derivation and the parts list are in `BOM.md`.
#
# CONSEQUENCE: a policy trained here is NOT comparable to one trained on `PLEN_CFG`. It is a
# 2.25x heavier robot whose legs carry 2.94x the mass, which is the point.
PLEN_TRACK2_M_USD_PATH = str(_TRACK2_PROJECT_ROOT / "usd_real" / "plen_m" / "plen_m.usd")

PLEN_M_CFG = PLEN_CFG.replace(spawn=PLEN_CFG.spawn.replace(usd_path=PLEN_TRACK2_M_USD_PATH))
PLEN_M_CFG_HIFI = PLEN_CFG_HIFI.replace(
    spawn=PLEN_CFG_HIFI.spawn.replace(usd_path=PLEN_TRACK2_M_USD_PATH)
)


##
# WIDE DEFAULT STANCE (2026-09-07). Same robot, same USD, same actuators -- only where it STANDS.
##
# The mincing is not a reward problem. Three reward terms were tried against it on 2026-09-06/07
# and all three failed, the last one (`rew_ankle_hip_flat`) by doing exactly what it promised --
# it flattened the soles from 4.28 mm of tilt to 0.11 mm and the stepping got 56 % WORSE. So the
# remaining explanation is the one nobody has attacked: the robot has almost no static balance to
# stand in. `track2_chatter_probe.py` puts the capture point inside the support polygon 18.1 % of
# the time for the old champion and 2.07 % for the new one, with NOBODY pushing.
#
# The lever is the support polygon itself, and it is free. `track2_foot_flat_reach.py` swept hip
# roll +-35 deg against ankle roll +-45 deg on 2026-09-07 and found BOTH SOLES PERFECTLY FLAT
# (0.000 mm worst-foot tilt) at every sole-centre separation up to 139 mm, with the ankles never
# near a limit. The condition is simply "each ankle roll equals its own hip roll" -- the hip rolls
# are PARALLEL in this URDF, so splaying the stance needs OPPOSITE signs per leg.
#
#   hip/ankle   sole-centre sep   inner gap   worst-foot tilt   CoM height
#        0 deg       50.8 mm        9.8 mm       0.000 mm        132.3 mm   <- today's default
#       13            90.2         49.2          0.000           131.1
#       21           113.6         72.6          0.000           128.5      <- THIS
#       25           124.9         83.9          0.000           126.7
#
# 21 deg was chosen over 25 because `r_hip_r_thigh`'s limit is -27.14 deg: 21 leaves 6 deg of hip
# roll for the catch step to throw a foot sideways with, and 25 leaves 2. The catch step is already
# latency-limited (landing 160 ms against a 125 ms budget, 2026-09-06); taking its remaining travel
# away would trade a known problem for a worse one.
#
# The CoM drops 132.3 -> 128.5 mm as a side effect of splaying the legs. That is more than moving
# the 205 g battery down 15 mm would buy, and it costs nothing.
#
# SPAWN HEIGHT MUST COME DOWN WITH IT. Splayed legs are shorter: the lowest sole corner sits at
# -156.7 mm instead of -162.1 mm in the base frame, so the stock 0.164 m spawn would drop the feet
# from 1.9 mm of clearance to 7.3 mm and the robot would free-fall onto them at every reset.
# 0.1586 m restores the same 1.9 mm.
#
# ADDITIVE: nothing above is touched, so every existing checkpoint keeps its meaning.
PLEN_TRACK2_WIDE_STANCE_DEG = 21.0
PLEN_TRACK2_WIDE_SPAWN_Z = 0.1586

_WIDE_RAD = math.radians(PLEN_TRACK2_WIDE_STANCE_DEG)

# Every one of the 16 actuated joints is listed explicitly rather than leaning on a ".*" pattern
# plus overrides: two patterns matching the same joint is exactly the kind of silent resolution
# order this project has been bitten by, and the list is short enough to be its own documentation.
PLEN_TRACK2_WIDE_JOINT_POS: dict[str, float] = {
    "torso_r_shoulder": 0.0,
    "r_shoulder_rs_servo": 0.0,
    "torso_l_shoulder": 0.0,
    "l_shoulder_ls_servo": 0.0,
    "rb_servo_r_hip": 0.0,
    "r_hip_r_thigh": -_WIDE_RAD,      # hip rolls are PARALLEL in this URDF: opposite signs splay
    "r_thigh_r_knee": 0.0,
    "r_knee_r_shin": 0.0,
    "r_shin_r_ankle": 0.0,
    "r_ankle_r_foot": -_WIDE_RAD,     # ankle roll = its own hip roll  =>  that sole is flat
    "lb_servo_l_hip": 0.0,
    "l_hip_l_thigh": +_WIDE_RAD,
    "l_thigh_l_knee": 0.0,
    "l_knee_l_shin": 0.0,
    "l_shin_l_ankle": 0.0,
    "l_ankle_l_foot": +_WIDE_RAD,
}

_WIDE_INIT = PLEN_M_CFG.init_state.replace(
    pos=(0.0, 0.0, PLEN_TRACK2_WIDE_SPAWN_Z), joint_pos=dict(PLEN_TRACK2_WIDE_JOINT_POS)
)
PLEN_M_WIDE_CFG = PLEN_M_CFG.replace(init_state=_WIDE_INIT)
PLEN_M_WIDE_CFG_HIFI = PLEN_M_CFG_HIFI.replace(init_state=_WIDE_INIT)


##
# LONGER SOLE (2026-09-07). The wide stance's blind spot, and the only direction left.
##
# Widening the stance widened the LATERAL support polygon 91.9 -> 160.8 mm and could not touch the
# fore-aft depth at all: that is the 62.9 mm sole LENGTH, which no joint angle changes. Measured on
# the wide checkpoint, the CoM velocity absorbable without stepping is
#
#     sideways  0.702 m/s      (half-width 80.4 mm)
#     forward   0.360          (half-depth 41.2 mm)
#     backward  0.189          (half-depth 21.6 mm -- the CoM sits 9.76 mm BEHIND the sole centre)
#
# so backward is what runs out first, by a factor of 3.7 against sideways. `plen_real_m_longsole.urdf`
# adds 20 mm of sole ENTIRELY AT THE BACK (box y 62.867 -> 82.867 mm, centre +10 mm in link y, which
# the FK confirms is world -x on BOTH feet). Backward half-depth 21.6 -> 41.6 mm, absorbable
# backward velocity 0.189 -> 0.363 m/s -- nearly double, for a part that is a bigger print.
#
# The 4 mm sole box and the 2 mm force-sensor pad are BOTH lengthened: their bottom faces are
# coincident at -162.06 mm, so both touch the ground and changing only one would leave a stub.
#
# Mass is deliberately left alone. The extra PETG is about 4 g per foot against 19.5 g, and holding
# it fixed keeps the comparison against the wide checkpoint a one-variable test of the GEOMETRY.
# If the longer sole earns its place, put the mass in before anything is printed.
PLEN_TRACK2_LONGSOLE_EXTRA_M = 0.020
PLEN_TRACK2_LONGSOLE_USD_PATH = str(
    _TRACK2_PROJECT_ROOT / "usd_real" / "plen_m_longsole" / "plen_m_longsole.usd"
)

##
# NARROWER WIDE STANCE, 19 deg (2026-09-07 evening). The operator's call, on the GUI.
##
# `2026-09-07_14-40-30_wide21` improved every scalar -- no stepping at all with nobody pushing
# (1.67 -> 0.00 touchdowns/s), capture point inside the support polygon 18.1 -> 98.5 %, sole slip
# 47.0 -> 1.7 mm/s, torso drift over 35 s 137 -> 2.9 mm -- and the operator watched it and said:
#
#     "現在確實站穩，且不會斗來斗去，但缺點就是看起來跨太大步了"
#     "接步看起來失效了"
#     "站姿還是太開，可能要改 +-19 度再訓一趟"
#
# (Stands steadily and stops wobbling, but the stride looks far too wide; the catch step looks
# absent; still too splayed -- try +-19 deg.) Hard rule 6: the eyes are the verdict, and this is the
# eighth time on this project they have overturned the scalars.
#
# 19 deg is not a hedge, it is the width the operator named -- 107.87 mm of sole-centre separation
# against the 113.63 mm of 21 deg, and 108 mm is what they asked for. What it buys, all from
# `scripts/track2_wide_stance_fk.py` (pure URDF kinematics, no simulator, and it reproduces all 16
# published wide-stance values before reporting a new one):
#
#   hip/ankle   sole-centre sep   inner gap   worst tilt   CoM height   hip-roll headroom
#        0 deg       50.85 mm       9.85 mm     0.000 mm     132.27 mm     27.14 deg
#       19          107.87         66.87       0.000        129.25         8.14      <- THIS
#       21          113.63         72.63       0.000        128.47         6.14
#
# Both soles are still exactly flat (the ankle cancels its own hip), the feet still cannot clash,
# and the CoM still drops -- 3.02 mm of the 3.80 mm that 21 deg bought, i.e. 79 % of the benefit for
# 91 % of the ADDED width (57.02 mm of extra separation over the zero pose against 62.78 mm).
# The headroom column is the reason to prefer it beyond the operator's eye:
# `r_hip_r_thigh` stops at -27.14 deg in the USD, and the catch step throws a foot sideways with
# whatever hip roll is left. 21 deg leaves 6.14 deg, 19 leaves 8.14 -- a third more travel for the
# motion the operator says has gone missing. It does not FIX the catch step (that is latency:
# landing at 160 ms against a 125 ms budget, settled 2026-09-06), but it stops squeezing it.
#
# SPAWN HEIGHT, again. Splayed legs are shorter, so the lowest sole corner rises -162.06 -> -157.69
# mm and the spawn must come down with it. 0.1596 m reproduces the SAME 1.9 mm of clearance that
# both 0.164 m at 0 deg and 0.1586 m at 21 deg give -- the FK gate checks that rule against both
# published spawns rather than taking 1.9 mm on trust.
#
# ADDITIVE: the 21 deg constants above are untouched, so `wide21` and tonight's two long-sole runs
# keep their meaning exactly.
PLEN_TRACK2_WIDE19_STANCE_DEG = 19.0
PLEN_TRACK2_WIDE19_SPAWN_Z = 0.1596


def _wide_stance_joint_pos(stance_rad: float) -> dict[str, float]:
    """The 16 default joint angles for a splayed stance. Hip rolls are PARALLEL in this URDF, so the
    two legs take OPPOSITE signs to splay; each ankle roll equals its own hip roll, which is what
    keeps that sole flat. Every joint is listed rather than pattern-matched, for the same reason the
    21 deg dict above lists them: two patterns resolving onto one joint is a silent failure mode
    this project has already paid for.
    """
    return {
        "torso_r_shoulder": 0.0,
        "r_shoulder_rs_servo": 0.0,
        "torso_l_shoulder": 0.0,
        "l_shoulder_ls_servo": 0.0,
        "rb_servo_r_hip": 0.0,
        "r_hip_r_thigh": -stance_rad,
        "r_thigh_r_knee": 0.0,
        "r_knee_r_shin": 0.0,
        "r_shin_r_ankle": 0.0,
        "r_ankle_r_foot": -stance_rad,
        "lb_servo_l_hip": 0.0,
        "l_hip_l_thigh": +stance_rad,
        "l_thigh_l_knee": 0.0,
        "l_knee_l_shin": 0.0,
        "l_shin_l_ankle": 0.0,
        "l_ankle_l_foot": +stance_rad,
    }


# Positive evidence that the helper is the same construction as the hand-written 21 deg dict, rather
# than an assumption that it is. Cheap, runs at import, and fails loudly if either drifts.
assert _wide_stance_joint_pos(_WIDE_RAD) == PLEN_TRACK2_WIDE_JOINT_POS, (
    "_wide_stance_joint_pos no longer reproduces PLEN_TRACK2_WIDE_JOINT_POS"
)

PLEN_TRACK2_WIDE19_JOINT_POS: dict[str, float] = _wide_stance_joint_pos(
    math.radians(PLEN_TRACK2_WIDE19_STANCE_DEG)
)

_WIDE19_INIT = PLEN_M_CFG.init_state.replace(
    pos=(0.0, 0.0, PLEN_TRACK2_WIDE19_SPAWN_Z), joint_pos=dict(PLEN_TRACK2_WIDE19_JOINT_POS)
)
PLEN_M_WIDE19_CFG = PLEN_M_CFG.replace(init_state=_WIDE19_INIT)
PLEN_M_WIDE19_CFG_HIFI = PLEN_M_CFG_HIFI.replace(init_state=_WIDE19_INIT)

PLEN_M_LONG_WIDE19_CFG = PLEN_M_CFG.replace(
    spawn=PLEN_M_CFG.spawn.replace(usd_path=PLEN_TRACK2_LONGSOLE_USD_PATH),
    init_state=_WIDE19_INIT,
)
PLEN_M_LONG_WIDE19_CFG_HIFI = PLEN_M_CFG_HIFI.replace(
    spawn=PLEN_M_CFG_HIFI.spawn.replace(usd_path=PLEN_TRACK2_LONGSOLE_USD_PATH),
    init_state=_WIDE19_INIT,
)


PLEN_M_LONG_WIDE_CFG = PLEN_M_CFG.replace(
    spawn=PLEN_M_CFG.spawn.replace(usd_path=PLEN_TRACK2_LONGSOLE_USD_PATH), init_state=_WIDE_INIT
)
PLEN_M_LONG_WIDE_CFG_HIFI = PLEN_M_CFG_HIFI.replace(
    spawn=PLEN_M_CFG_HIFI.spawn.replace(usd_path=PLEN_TRACK2_LONGSOLE_USD_PATH),
    init_state=_WIDE_INIT,
)

__all__ = [
    "PLEN_CFG",
    "PLEN_M_WIDE_CFG",
    "PLEN_M_WIDE_CFG_HIFI",
    "PLEN_M_LONG_WIDE_CFG",
    "PLEN_M_LONG_WIDE_CFG_HIFI",
    "PLEN_M_WIDE19_CFG",
    "PLEN_M_WIDE19_CFG_HIFI",
    "PLEN_M_LONG_WIDE19_CFG",
    "PLEN_M_LONG_WIDE19_CFG_HIFI",
    "PLEN_TRACK2_WIDE19_STANCE_DEG",
    "PLEN_TRACK2_WIDE19_SPAWN_Z",
    "PLEN_TRACK2_WIDE19_JOINT_POS",
    "PLEN_TRACK2_LONGSOLE_EXTRA_M",
    "PLEN_TRACK2_LONGSOLE_USD_PATH",
    "PLEN_TRACK2_WIDE_STANCE_DEG",
    "PLEN_TRACK2_WIDE_SPAWN_Z",
    "PLEN_TRACK2_WIDE_JOINT_POS",
    "PLEN_CFG_HIFI",
    "PLEN_M_CFG",
    "PLEN_M_CFG_HIFI",
    "PLEN_TRACK2_M_USD_PATH",
    "PLEN_TRACK2_ARM_ACTUATOR_CFG",
    "PLEN_TRACK2_ARM_JOINT_NAMES",
    "PLEN_TRACK2_ARM_HIFI_ACTUATOR_CFG",
    "PLEN_TRACK2_LEG_HIFI_ACTUATOR_CFG",
]


##
# "physical" servo model (2026-11-05) -- see `Mg90sHiFiCfg.servo_model`.
##
# The env computes the joint torque itself (`mg90s_physical_step`) and hands it over as an effort
# target, so the actuator is a zero-gain IdealPD: no spring, no damper, a clip at the stall torque.
# The torque-speed line lives in the servo model, not here, so it is not applied twice. Armature is
# kept on the joint for explicit-integration stability (see `phys_motor_inertia`).


def _phys_actuator_cfg(joint_names: list[str]) -> IdealPDActuatorCfg:
    p = MG90S_PARAMS
    return IdealPDActuatorCfg(
        joint_names_expr=list(joint_names),
        stiffness=0.0,
        damping=0.0,
        effort_limit=p.saturation_effort,
        effort_limit_sim=p.saturation_effort,
        velocity_limit_sim=3.0 * p.velocity_limit,  # the motor model bounds speed; a backdriven joint may exceed it
        armature=p.armature,
    )


_PHYS_ACTUATORS = {
    "legs": _phys_actuator_cfg(_PLEN_LEG_ACTUATOR_CFG.joint_names_expr),
    "arms": _phys_actuator_cfg(PLEN_TRACK2_ARM_JOINT_NAMES),
}
PLEN_M_CFG_PHYS = PLEN_M_CFG_HIFI.replace(actuators=_PHYS_ACTUATORS)
PLEN_M_WIDE19_CFG_PHYS = PLEN_M_WIDE19_CFG_HIFI.replace(actuators=_PHYS_ACTUATORS)


##
# LONGER LEGS (2026-11-24, Track 4). Operator: the servos are crammed, the step is short and the swing
# foot scuffs -- would longer legs help? `scripts/t4_make_leg_urdf.py` lengthens the thigh (hip pitch ->
# knee) and shin (knee -> ankle pitch) of `plen_real_m.urdf` by equal amounts; the USDs are converted
# with `scripts/tools/convert_urdf.py ... --joint-stiffness 2.0 --joint-damping 0.1` (as plen_m). At the
# 0-deg stance the legs hang straight, so the spawn height rises by the full extension.
def _leg_cfg_phys(total_mm: int):
    usd = str(_TRACK2_PROJECT_ROOT / "usd_real" / f"plen_m_leg{total_mm}" / f"plen_m_leg{total_mm}.usd")
    z = PLEN_M_CFG_PHYS.init_state.pos[2] + total_mm * 1e-3
    return PLEN_M_CFG_PHYS.replace(
        spawn=PLEN_M_CFG_PHYS.spawn.replace(usd_path=usd),
        init_state=PLEN_M_CFG_PHYS.init_state.replace(pos=(0.0, 0.0, z)),
    )


PLEN_M_LEG10_CFG_PHYS = _leg_cfg_phys(10)
PLEN_M_LEG20_CFG_PHYS = _leg_cfg_phys(20)

# NO ARMS, NO HEAD (2026-11-25, operator). `scripts/t4_make_noarm_urdf.py`: arm links, the two
# torso-mounted shoulder servos and the head at 0.5 g each (179 g removed, 800 -> 621 g); the arm
# joints stay so the 16-DOF action layout is unchanged. Model: single-support stance hip roll
# 0.145 -> ~0.12 Nm with an upright torso (weak stall 0.12). Same legs, same spawn height.
PLEN_M_NOARM_CFG_PHYS = PLEN_M_CFG_PHYS.replace(
    spawn=PLEN_M_CFG_PHYS.spawn.replace(
        usd_path=str(_TRACK2_PROJECT_ROOT / "usd_real" / "plen_m_noarm" / "plen_m_noarm.usd")
    ),
)
