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

from pathlib import Path

from isaaclab.actuators import DCMotorCfg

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

__all__ = [
    "PLEN_CFG",
    "PLEN_CFG_HIFI",
    "PLEN_M_CFG",
    "PLEN_M_CFG_HIFI",
    "PLEN_TRACK2_M_USD_PATH",
    "PLEN_TRACK2_ARM_ACTUATOR_CFG",
    "PLEN_TRACK2_ARM_JOINT_NAMES",
    "PLEN_TRACK2_ARM_HIFI_ACTUATOR_CFG",
    "PLEN_TRACK2_LEG_HIFI_ACTUATOR_CFG",
]
