# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for the PLEN2-based low-cost gear-driven humanoid (MG90S servos).

USD generated from ``source/PLEN_ISSAC/urdf/plen.urdf`` via ``scripts/tools/convert_urdf.py``
(Phase 1). Not committed to the repo (``.gitignore`` excludes ``*.usd*``) -- regenerate locally
before first use.
"""

from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

# source/PLEN_ISSAC/PLEN_ISSAC/tasks/direct/plen_issac/assets/plen.py -> parents[5] == source/PLEN_ISSAC
_PROJECT_ROOT = Path(__file__).resolve().parents[5]
PLEN_USD_PATH = str(_PROJECT_ROOT / "usd" / "plen" / "plen.usd")

##
# Configuration - Actuators.
##
# Both groups are placeholder PD gains pending Phase 5's actuator-net system ID; the USD's own
# joint-drive gains (set uniformly at conversion time) are overridden per-group here.

# 12 leg joints -- the paper's actual RL action space (target joint angle, position control).
# MG90S datasheet: stall torque ~1.8 kgf*cm (~0.18 Nm) @4.8V, no-load speed ~600 deg/s (~10.5 rad/s).
# Note: stiffness/damping (a P/D *gain*, Nm/rad) is not the same quantity as stall torque (a
# force *limit*, Nm) -- an early placeholder conflated the two (stiffness=2.0) and produced a
# joint too soft to resist gravity at all: the robot measurably tilted ~22 deg in a single physics
# step under zero action and fell within ~2 policy steps (caught by Phase 2's smoke test). A real
# digital/analog hobby servo's internal position loop is comparatively stiff up to its torque
# limit, so this now models that as high stiffness capped by the real effort_limit_sim, pending
# Phase 5's actual system-ID replacement.
PLEN_LEG_ACTUATOR_CFG = ImplicitActuatorCfg(
    joint_names_expr=[
        "rb_servo_r_hip",
        "r_hip_r_thigh",
        "r_thigh_r_knee",
        "r_knee_r_shin",
        "r_shin_r_ankle",
        "r_ankle_r_foot",
        "lb_servo_l_hip",
        "l_hip_l_thigh",
        "l_thigh_l_knee",
        "l_knee_l_shin",
        "l_shin_l_ankle",
        "l_ankle_l_foot",
    ],
    effort_limit_sim=0.18,
    velocity_limit_sim=10.5,
    stiffness=20.0,
    # damping was 0.6, which saturated the 0.18 Nm effort cap on velocity alone (Kd*qdot > cap for
    # qdot > 0.3 rad/s -- routine during post-spawn settling), turning the servo into a bang-bang
    # torque source that could not hold even the zero pose: zero-action survival was ~62 steps,
    # identical to every trained-policy plateau. Empirical sweep 2026-07-11: kd=0.05 (and 0.1)
    # stands indefinitely (64/64 envs > 8 s); kd=0.6 falls 64/64.
    # NOTE (2026-07-16, probe-validated): effort_limit/Kd = 0.18/0.05 = 3.6 rad/s is NOT a
    # joint-speed ceiling while tracking a moving target -- that formula only binds when the drive
    # must deliver the full 0.18 Nm (stall-level load). The fixed-base open-loop probe
    # (scripts/rsl_rl/pd_track_probe.py) tracked the full stage-2 walk reference at THIS damping
    # with knee peaks of 5.3-7.0 rad/s, rms err ~0.03 rad, and ZERO torque-cap saturation on all 12
    # joints (an airborne-swing load is ~0.01 Nm << 0.18, so the clamp never engages and err stays
    # ~(Kd*qdot + tau_load)/Kp ~ 0.02 rad). The "knee plant speed limit" theory of 2026-07-16 was
    # falsified by its own pre-registered control probe (a briefly-applied damping=0.017 "fix" was
    # reverted the same day); the stage-2 static-knee blocker is a learning/reward-landscape
    # problem, not this actuator model.
    damping=0.05,
)

# 6 arm joints -- locked at a fixed default pose via high stiffness rather than converted to
# `fixed` joints in the URDF, so they could be actuated later without a USD re-conversion.
PLEN_ARM_ACTUATOR_CFG = ImplicitActuatorCfg(
    joint_names_expr=[
        "torso_r_shoulder",
        "r_shoulder_rs_servo",
        "re_servo_r_elbow",
        "torso_l_shoulder",
        "l_shoulder_ls_servo",
        "le_servo_l_elbow",
    ],
    effort_limit_sim=0.18,
    velocity_limit_sim=10.5,
    stiffness=50.0,
    damping=1.0,
)

##
# Configuration - Articulation.
##

PLEN_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=PLEN_USD_PATH,
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            # was True. The URDF->USD convex-hull collision meshes overlap at deep swing angles
            # (the torso hull fills the hip cavity), so any 30-40 deg thigh swing SLAMS the torso
            # with 30-80 N of penetration-resolution force and trips the torso-contact termination
            # -- measured 2026-07-11 while playing the official (physically real!) walk motion.
            # Every gait attempt during training was being instantly killed by this artifact.
            # Real leg-crossing is discouraged by the feet/knee proximity penalties instead.
            enabled_self_collisions=False,
            solver_position_iteration_count=4,
            solver_velocity_iteration_count=0,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        # standing height measured from the FK chain (height_probe): at zero pose the lowest foot
        # link sits ~0.043 m above ground when the base is at 0.20, i.e. the robot spawned 4 cm too
        # high and free-fell before toppling. 0.16 puts the feet ~on the ground at reset (tiny
        # clearance to avoid mesh penetration).
        pos=(0.0, 0.0, 0.16),
        joint_pos={
            # zero pose for all 18 joints -- confirmed within each joint's URDF limits.
            ".*": 0.0,
        },
    ),
    actuators={
        "legs": PLEN_LEG_ACTUATOR_CFG,
        "arms": PLEN_ARM_ACTUATOR_CFG,
    },
    soft_joint_pos_limit_factor=0.95,
)
"""Configuration for the PLEN2-based gear-driven humanoid.

12 actuated leg joints (position control, MG90S placeholder gains pending Phase 5 system ID),
6 locked arm joints (high-stiffness hold at the zero pose). Three IMU mount points, matching the
Katayama et al. (2504.00614) foot-mounted-IMU configuration referenced in the research proposal,
are wired as Isaac Lab sensors in Phase 2 (not USD geometry): the torso body directly, plus the
existing ``rfs_link``/``lfs_link`` foot-sensor-plate prims (mass bumped from an 8-microgram Gazebo
placeholder to ~2g so they survive USD conversion as distinct rigid bodies -- see the URDF comment
at those links).
"""
