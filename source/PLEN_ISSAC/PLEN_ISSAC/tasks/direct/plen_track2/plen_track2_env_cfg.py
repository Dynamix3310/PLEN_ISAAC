# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Track 2 env cfg -- own copy of plen_issac's plen_issac_env_cfg.py (D1: full copy, not
subclass, so the two tracks are free to diverge; e.g. D2-D10's 18-DOF/terrain/actuator changes
land here without touching `plen_issac/plen_issac_env_cfg.py`).

`PlenTrack2TerrainEnvCfg` / `PlenTrack2DistillEnvCfg` / `PlenTrack2StudentFTEnvCfg` are registered
now (see __init__.py) so the full Track 2 gym-ID roadmap is visible, but each raises
NotImplementedError on instantiation until its phase lands.

2026-07-28, TRACK2_PLAN.md v2 Stage A2 -- THE PURGE. The reference-gait / residual / imitation
layer is GONE, not disabled: no keyframe table, no `_sample_ref`, no residual action space, no
gait clock, no RSI, no imitation reward, no reference-deviation termination, and none of the
`push_step` reward machinery. The action is now the joint target itself (`default +
action_scale * action`), and everything phase-derived went with the clock (contact_state,
swing_contact, feet_clearance's swing gate). Stage C rewrites the reward set around standing
balance and the capture point; Stage B replaces the actuator chain's contents. Dimensions after
the purge and the elbow fix: action 16, observation 72, state 132.
"""

import isaaclab.envs.mdp as mdp
from isaaclab.assets import ArticulationCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, ImuCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass

from ..plen_issac.actuators import Mg90sProxyCfg
from . import mdp as plen_mdp
from .actuators_hifi import MG90S_PARAMS, Mg90sHiFiCfg
from .assets_track2 import PLEN_CFG, PLEN_CFG_HIFI, PLEN_M_CFG_HIFI

# -- The 16-DOF action order, FROZEN for the life of Track 2 (it is the deploy contract that goes
# into the Stage E deploy contract v3). action[0:12] = legs, exactly the main line's order;
# action[12:16] = arms. Never reorder these lists.
LEG_JOINT_NAMES = [
    "rb_servo_r_hip", "r_hip_r_thigh", "r_thigh_r_knee", "r_knee_r_shin", "r_shin_r_ankle", "r_ankle_r_foot",
    "lb_servo_l_hip", "l_hip_l_thigh", "l_thigh_l_knee", "l_knee_l_shin", "l_shin_l_ankle", "l_ankle_l_foot",
]
# 2026-07-28 (Stage A3): the two ELBOWS are gone from this list. They are `type="fixed"` in
# real_urdf/plen_real.urdf now -- physically present on the robot but unwired, so they must be
# completely immobile. `find_joints` cannot return them any more, so naming one here would abort
# articulation setup rather than fail quietly.
ARM_JOINT_NAMES = [
    "torso_r_shoulder", "r_shoulder_rs_servo",
    "torso_l_shoulder", "l_shoulder_ls_servo",
]
# The controlled-joint vector: legs first, so every leg-local index (hip-yaw, knee) is also its
# index in the 16-wide vector -- `[:12]` slices legs everywhere.
CTRL_JOINT_NAMES = LEG_JOINT_NAMES + ARM_JOINT_NAMES

# URDF axis roles inside ARM_JOINT_NAMES (from real_urdf/plen_real.urdf, verified 2026-07-20):
#   torso_*_shoulder      -- shoulder PITCH, limits +-1.57 rad: the fore-aft swing joint.
#   *_shoulder_*s_servo   -- shoulder roll/abduction, one-sided limits (r: -0.15..1.57).
# Kept as a named group for the arm-swing telemetry; the synthesized arm REFERENCE that used to
# drive them died with the rest of the reference layer (Stage A2).
SHOULDER_PITCH_JOINT_NAMES = ["torso_r_shoulder", "torso_l_shoulder"]

# The two MIRROR PAIRS of arm joints, with the sign `s` for which a mirror-symmetric arm pose
# satisfies `q_right + s * q_left = 0` (both measured relative to the default pose). Derived from
# the URDF axes rather than assumed, and confirmed by the pinned kinematic mirror test in
# `scripts/track2_symmetry_probe.py` section E -- get this sign wrong and `rew_arm_symmetry`
# rewards the asymmetric pose it exists to remove.
#
#   torso_r_shoulder  origin rpy (+pi/2, -pi/2, 0) -> world axis (0, -1, 0)
#   torso_l_shoulder  origin rpy (-pi/2, -pi/2, 0) -> world axis (0, +1, 0)
# A mirror in the robot's own xz plane leaves a y-axis rotation unchanged (angular velocity is a
# pseudovector: reflection about xz maps w -> (-wx, +wy, -wz)), so a mirrored pair must produce the
# SAME world rotation -- and with opposite world axes that needs opposite joint signs.
#
#   r_shoulder_rs_servo -> world axis (-1, 0, 0)
#   l_shoulder_ls_servo -> world axis (-1, 0, 0)
# An x-axis rotation FLIPS under the same mirror, so an identical world axis on both sides again
# needs opposite joint signs. The URDF limits agree (-0.15..+1.57 against -1.57..+0.15), unlike the
# hip rolls, which are PARALLEL and whose limits are identical (see TRACK2_LOG.md 2026-08-08).
ARM_MIRROR_PAIRS = [
    ("torso_r_shoulder", "torso_l_shoulder", +1.0),
    ("r_shoulder_rs_servo", "l_shoulder_ls_servo", +1.0),
]


@configclass
class EventCfg:
    """Domain randomization -- Katayama et al. (2504.00614) Table IV. Own copy (Track 2's mdp
    module); see plen_issac_env_cfg.py for the per-term tuning history this was cloned from."""

    physics_material = EventTerm(
        func=plen_mdp.randomize_friction_restitution_and_track,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "static_friction_range": (0.4, 1.0),
            "dynamic_friction_range": (0.3, 0.9),
            "restitution_range": (0.0, 0.1),
        },
    )

    add_base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="torso"),
            "mass_distribution_params": (0.0, 0.1),
            "operation": "add",
        },
    )

    com_displacement = EventTerm(
        func=plen_mdp.randomize_com_and_track,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="torso"),
            "com_range": {"x": (-0.01, 0.01), "y": (-0.01, 0.01), "z": (-0.01, 0.01)},
        },
    )

    actuator_gains = EventTerm(
        func=mdp.randomize_actuator_gains,
        mode="reset",
        params={
            # T2-P1: randomize the ARMS' gains too -- they are actuated now (D3), and leaving them
            # out would train a policy whose arm servos are the only perfectly-known ones.
            "asset_cfg": SceneEntityCfg("robot", joint_names=CTRL_JOINT_NAMES),
            "stiffness_distribution_params": (0.9, 1.1),
            "damping_distribution_params": (0.5, 1.5),
            "operation": "scale",
        },
    )

    # D15 / plan A1 (2026-07-23): transient velocity impulse, NOT the old persistent force. The old
    # `push_robot_and_track` held its force for the whole 2-5 s interval -- a constant side-wind
    # whose optimal answer is a static lean, so raising its magnitude trained a better leaner, not a
    # stepper. `velocity_range` is the PEAK dv at full curriculum; A1's target band is 0.10-0.35 m/s
    # and 0.9 N x 0.08 s on 0.36 kg ~ dv 0.2 m/s, so the user's "0.9 N" lives here as an impulse peak.
    push_robot = EventTerm(
        func=plen_mdp.push_robot_impulse,
        mode="interval",
        interval_range_s=(2.0, 5.0),
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="torso"),
            # 2026-07-28: left at the D15-v3 value of 0.30 for Stage A, which changes no training
            # behaviour on its own. Stage D SETS this deliberately, together with the curriculum,
            # under one hard rule: the acceptance dv must never exceed the maximum TRAINED dv.
            # Violating that rule is exactly what the divisor bug did by accident (see
            # `push_curriculum_steps_per_iter` below), and it invalidated four runs.
            "velocity_range": (-0.30, 0.30),  # [m/s] peak planar dv at curriculum scale 1.0
            "yaw_rate_range": (-0.6, 0.6),  # [rad/s] peak yaw kick
        },
    )


@configclass
class PlenTrack2EnvCfg(DirectRLEnvCfg):
    # env
    # 1000 Hz physics / 100 Hz policy, matching the paper's control architecture exactly.
    decimation = 10
    episode_length_s = 20.0
    # - spaces definition (16-DOF after Stage A). Every number here is re-derived from the joint
    # lists by scripts/track2_smoke.py -- do not edit one without re-running that gate.
    #   action_space  = 12 legs + 4 arms (both elbows are fixed joints now)
    #   observation   = commands 3 + torso IMU 9 + 3*16 (pos, vel, last action) + foot IMUs 12 = 72
    #                   (the gait clock's 2 sin/cos slots died with the clock, Stage A2)
    #   state_space   = 72 + privileged 60 (28 fixed + 2*16 noiseless joint pos/vel) = 132
    action_space = 16
    observation_space = 72
    state_space = 132
    # Phase 7-style rolling proprio-history window length for the student obs key. 0 = off (PPO).
    student_history_len = 0

    # TRACK 3: drop the two 16-wide joint blocks (measured position and velocity) from the ACTOR's
    # observation, taking it 72 -> 40 and the state 132 -> 100. The critic keeps its noiseless
    # privileged copy, so this is an asymmetric actor-critic, not a blinded critic.
    #
    # WHY IT EXISTS. Those 32 slots are the potentiometers, and on the real robot the wiper tap is
    # the single largest source of trouble: it is what makes the servos slam (the operator's 10-vs-6
    # observation -- the four arms and both hip yaws have no tap and do not shake), it glitches
    # 4-7 deg faster than the joint can physically move, and one broken wiper wire disqualified
    # every standing measurement taken before 2026-08-11. A policy that never had those inputs
    # cannot be hurt by any of it, and the taps could then come off the robot entirely.
    #
    # WHAT IS AND IS NOT KNOWN. Track 1's `no_encoder_ablation.py` (2026-07-24) showed a WALKING
    # policy TRAINED WITH the pots collapses when they are swapped for its own commands at
    # inference -- ~150x more falls. That is an out-of-distribution result about one trained policy,
    # NOT evidence that the task is unsolvable without the inputs, and nobody has trained one
    # without them. Standing also leans on the IMUs far more than walking does: what remains here is
    # three IMUs (torso and both feet), projected gravity, the commands, and -- already present, for
    # free -- the policy's own last action, which IS the open-loop joint estimate.
    #
    # Default False, so every existing checkpoint keeps its meaning.
    drop_joint_obs: bool = False

    # simulation
    sim: SimulationCfg = SimulationCfg(dt=1 / 1000, render_interval=decimation)

    # robot
    robot_cfg: ArticulationCfg = PLEN_CFG.replace(prim_path="/World/envs/env_.*/Robot")

    # sensors -- three IMUs (torso + both feet)
    imu_torso: ImuCfg = ImuCfg(prim_path="/World/envs/env_.*/Robot/torso", update_period=0.0)
    imu_l_foot: ImuCfg = ImuCfg(prim_path="/World/envs/env_.*/Robot/lfs_link", update_period=0.0)
    imu_r_foot: ImuCfg = ImuCfg(prim_path="/World/envs/env_.*/Robot/rfs_link", update_period=0.0)

    # whole-body contact sensor -- feet air-time reward + torso-contact termination.
    contact_sensor: ContactSensorCfg = ContactSensorCfg(
        prim_path="/World/envs/env_.*/Robot/.*",
        history_length=3,
        update_period=0.0,
        track_air_time=True,
    )

    # scene -- flat ground (T2-P3 replaces this with a TerrainImporterCfg, D7)
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=256, env_spacing=2.5, replicate_physics=True)

    # domain randomization
    events: EventCfg = EventCfg()

    ##
    # Observation noise / sensor bias -- Katayama et al. Table II / Table IV.
    ##
    # Stage B, 2026-07-28: 4.0 -> 0.2 m/s^2. The old value was not a noise model, it was a second
    # signal: the robot's ENTIRE observed torso-accel variation while hung up is 8.84..11.98 m/s^2,
    # a span of 3.14, so +-4.0 m/s^2 of injected noise exceeded everything the sensor actually did.
    # 0.2 is ~6 % of that measured span. It is a BOUND derived from the span, not a datasheet
    # figure -- the correct measurement is 30 s of stationary IMU capture on the bench, which nobody
    # has taken; take it before trusting this number to three digits.
    noise_imu_accel = 0.2  # m/s^2
    noise_imu_gyro = 0.1  # rad/s
    # deliberately NOT reduced: the robot measures +-0.006 here and the sim injects +-0.05, i.e.
    # ~10x dirtier. That is the safe direction for a tilt signal the whole balance task rests on.
    noise_projected_gravity = 0.05

    ##
    # Stage B: the IMU sensor model -- what an MPU6050 can physically report
    ##
    # Isaac's `lin_acc_b` is a 1 ms velocity difference: it spans -80.5..125.1 m/s^2 on the torso
    # and reaches 1513 m/s^2 (217 g) on a foot axis, against a part that low-passes at 44 Hz and
    # rails at +-2 g -- and the robot's foot channels are ALREADY railed while merely hung up. The
    # filter runs at the substep rate (see `_imu_lowpass_step`), the clips at observation read.
    imu_lowpass_hz = 44.0
    """MPU6050 internal DLPF corner [Hz]. 0 disables the filter (raw 1 ms differences)."""
    imu_accel_clip = 19.613
    """Accelerometer range [m/s^2] = 2 g. 0 disables the clip."""
    imu_gyro_clip_torso = 4.363
    """Torso gyro range [rad/s] = 250 deg/s, as configured on the robot."""
    imu_gyro_clip_foot = 17.453
    """Foot gyro range [rad/s] = 1000 deg/s. Measured peak is 15.8 rad/s -- ~10 % of headroom. Do
    NOT widen this to 2000 deg/s; that is a different configuration and means recalibration."""
    noise_joint_pos = 0.05  # rad
    noise_joint_vel = 1.0  # rad/s
    bias_joint_encoder_range = (-0.01, 0.01)  # rad
    bias_imu_accel_range = (-0.1, 0.1)  # m/s^2
    bias_imu_gyro_range = (-0.005, 0.005)  # rad/s

    # system delay (Table IV: [0, 10] ms), in physics substeps (dt=1ms at 1000 Hz sim)
    system_delay_max_steps = 10

    # action processing -- target = default pose + action_scale * action (Stage A2: the residual
    # feedforward is gone, so the action IS the joint target offset, not a correction to a clock).
    action_scale = 0.25  # [rad] -- legs
    # Arms get LOWER authority than legs: they sit high on the torso, so full-authority arms are
    # the cheapest way for PPO to buy angular momentum -- i.e. to windmill. 0.15 rad keeps their
    # contribution real but small. These two build the per-joint action-scale vector in the env.
    action_scale_arms = 0.15  # [rad]
    # Command-path EMA (paper eq. 1 / proposal eq. 3), applied EVERY PHYSICS SUBSTEP (1000 Hz),
    # i.e. 10 times per 100 Hz policy step.
    #
    # RECONCILED 2026-07-28 (TRACK2_PLAN.md v2 A3) -- 0.6 WINS, the proposal's 0.8 is not adopted.
    # The proposal (§四.5b, eq. 3/4) specifies q_cmd(t) = 0.8*q_cmd(t-1) + 0.2*a(t) applied ONCE per
    # 50 Hz control step; that is a ~90 ms time constant. This code applies alpha=0.6 ten times per
    # policy step, i.e. 0.6^10 = 0.006 retention per 10 ms step -- a ~2 ms time constant, ~45x
    # faster. They are genuinely different filters, not two spellings of one.
    # 0.6 is kept because the SHIPPED ROBOT runs this exact chain: deploy/plen_champion/pi5_run.py
    # (`ema_substeps=10`, alpha from the deploy contract) and deploy/HARDWARE_UNOQ.md's MCU rule
    # "EMA 命令鏈（α=0.6，10 子步）要在 MCU 上重現". Every bench number Stage B fits against --
    # including the pos/cmd = 1.19 target -- was measured through that chain. Adopting 0.8 would
    # make the sim disagree with the machine that produced the data, and would have to be changed
    # on the robot FIRST, with the bench sweep re-collected afterwards. If the gear-protection
    # argument for a slower filter is ever revisited, that is the order of operations.
    ema_alpha = 0.6

    # Phase 5a: synthetic MG90S actuator proxy (backlash deadband + slew-rate limit). T2-P2 (D6)
    # replaces this with the full DCMotorCfg + ZOH + quantization stack.
    actuator_proxy: Mg90sProxyCfg = Mg90sProxyCfg(deadband_rad=0.0262)

    # T2-P2 (D6) master switch. OFF here: PlenTrack2EnvCfg stays exactly the T2-P1 env, so the
    # T2-P1 checkpoint remains reproducible after T2-P2 lands. PlenTrack2HiFiEnvCfg flips it on
    # together with the DCMotor asset; the env reads `hifi` for every number it needs.
    mg90s_hifi = False
    hifi: Mg90sHiFiCfg = MG90S_PARAMS

    # velocity command ranges [m/s, m/s, rad/s]
    command_lin_vel_x_range = (0.0, 0.05)
    cmd_curriculum_init = 0.75
    cmd_curriculum_up = 1.25
    cmd_curriculum_down = 0.9
    cmd_curriculum_min = 0.05
    cmd_curriculum_frozen = False
    command_lin_vel_y_range = (-0.02, 0.02)
    command_ang_vel_z_range = (-0.5, 0.5)

    # termination
    max_tilt_deg = 45.0

    ##
    # Reward weights -- Katayama et al. (2504.00614) Table III, plus stage-2 additions. See
    # plen_issac_env_cfg.py for the full per-term tuning history this was cloned from.
    ##
    rew_lin_vel_tracking = 2.0
    rew_forward_progress = 35.0
    rew_ang_vel_tracking = 1.0
    # Proposal (C802) 四.4b says -5.0. The main line halved it on 2026-07-13 because -5.0 "kept the
    # torso bolt-upright ... which also resists the slight forward lean a biped uses to accelerate
    # into a step". That is a WALKING reason and Stage D does not walk -- a standing task wants the
    # torso bolt-upright. Second Stage D A/B candidate after lin_vel_tracking_sharpness, and for
    # the same reason: measure before moving it.
    rew_base_rotation = -2.5
    # Roll-only, LOW-FREQUENCY lean penalty (2026-08-08). `rew_base_rotation` cannot fix the
    # standing lean without charging for the catch step, because it is instantaneous and a catch
    # step IS a roll -- measured: -60 straightens the robot to -0.6 deg and halves survival
    # (50.9 -> 24.8 %) while the step collapses 11.7 -> 3.8 mm. This term filters the lateral
    # gravity component with `lean_bias_tau_s` first, so a permanent lean pays in full and a 0.3 s
    # recovery roll pays ~2 % of that. 0.0 = off, which is every run before 2026-08-08.
    #
    # SCALE: a permanent 12 deg lean is sin^2(12 deg) = 0.0433, so weight -25 costs 1.08/s against
    # the alive stream's 4.0/s -- 27 %, i.e. genuinely expensive -- while the same 12 deg held for
    # 0.3 s costs about 0.6 %.
    rew_lean_bias = 0.0
    lean_bias_tau_s = 2.0
    # -- THE ARMS (2026-08-08). Operator, on the champion's GUI: 「右手還是伸出來，左手則保持原位」.
    # Measured on that checkpoint: `torso_r_shoulder` +735.9 mrad (42.2 deg) against
    # `torso_l_shoulder` -10.5 mrad, and `r_shoulder_rs_servo` sits at -124.5 mrad with p10 = median
    # = p90, i.e. PINNED at its stop rather than held. Stage A2 deleted both `rew_arm_posture` and
    # `rew_joint_positions`, so nothing in the reward set says where an arm should be: the velocity,
    # acceleration and torque penalties all charge for arm MOTION and a static asymmetric pose
    # costs exactly zero. It is not a disguised lean (the arm cluster's lateral CoM offset is
    # +1.41 mm, and `torso_*_shoulder` is the fore-aft PITCH joint), but it is a sim2real risk: an
    # arm resting on its stop is an arm that will fight that stop on the robot.
    #
    # Two candidate terms, deliberately answering DIFFERENT questions. Both default 0.0.
    #
    #   `rew_arm_default_pose`  sum((q_arm - default)^2). Simple and absolute, but it also forbids
    #                           the arms from contributing at all, and D4 warns the arms are the
    #                           cheapest source of angular momentum (which is why
    #                           `action_scale_arms` is 0.15 against the legs' 0.25).
    #   `rew_arm_symmetry`      sum over ARM_MIRROR_PAIRS of (q_r + s*q_l)^2. The arms may move,
    #                           but must move TOGETHER. Costs nothing for a mirrored arm swing.
    #
    # SCALE: on the champion the deviation sum is 0.558 rad^2 and the mismatch sum is 0.551 rad^2 --
    # near-identical, because one arm holds ~0 -- so the same weight buys the same initial pressure
    # from either term. Weight -4.0 charges 2.2/s against the alive stream's 4.0/s (55 %), i.e. the
    # same order as the lean-bias term the policy actually pays (43 %).
    #
    # WATCH SURVIVAL. `rew_base_rotation = -60` straightened the torso by DELETING the catch step;
    # a term that takes the arms away can do the same thing, so every arm run is judged on survival
    # and `lateral_step_m` as well as on the arm angles.
    rew_arm_default_pose = 0.0
    rew_arm_symmetry = 0.0
    # -- THE ARM TERM, RESHAPED (2026-08-09). `rew_arm_symmetry` above is INSTANTANEOUS, and that is
    # the same defect `rew_base_rotation` had against the standing lean: it cannot tell a permanently
    # lopsided arm from an arm swinging asymmetrically to help a catch step. D4 says the arms are the
    # policy's cheapest source of angular momentum, so charging for that motion takes away a recovery
    # tool -- and measured, that is what happened: with `rew_arm_symmetry = -4.0` the arms came right
    # (mismatch 0.551 -> 0.0275) and the STANDING LEAN came back (-2.48 -> -9.32 deg), because the
    # policy relocated the asymmetry into the torso, where it costs 2.10/s against the arms' 2.20/s.
    #
    # This term applies the fix that worked for the lean: separate the two by TIME SCALE. The mirror
    # mismatch is low-passed with `arm_symmetry_tau_s` (2 s, same as the lean) and the SQUARE of that
    # is penalised, so a permanent lopsided pose pays in full while a 0.3 s asymmetric arm swing
    # reaches ~15 % of amplitude and ~2 % of the cost -- ratio ~45x, the same as `rew_lean_bias`.
    #
    # SCALE: at the champion's permanent mismatch of 0.551 rad^2 a weight of -4.0 charges 2.2/s
    # against the alive stream's 4.0/s, i.e. exactly what the instantaneous version charged for the
    # same STATIC defect. The whole change is what it stops charging for.
    rew_arm_symmetry_bias = 0.0
    arm_symmetry_tau_s = 2.0
    rew_base_height = -0.2
    rew_lin_vel_penalty = -0.1
    rew_ang_vel_penalty = -0.2
    # Stage C: DROPPED for the standing task. A catch step takes ~0.12 s, so it scores NEGATIVE
    # against a 0.2 s threshold -- the term would charge for exactly the behaviour Stage D wants.
    # Zeroed rather than deleted, unlike Stage A's purge: those terms scored against a reference
    # and a gait clock that no longer exist, so there was nothing left to revive, whereas this one
    # is intact and Stage F brings it back ("what changes is cfg only"). The Stage C gate's
    # "purged term's episode sum is exactly 0" check presupposes the term still exists to be
    # summed. Re-derive the threshold against the Stage-B actuator before Stage F turns it back on.
    rew_feet_air_time = 0.0
    feet_air_time_threshold = 0.2
    rew_stance_feet_slip = -1.0
    rew_foot_placement = 0.0
    foot_placement_max_lead = 0.06
    rew_feet_distance = -2.0
    rew_knee_distance = -2.0
    rew_foot_knee_distance = -2.0
    rew_joint_velocities = -5.0e-4
    rew_joint_accelerations = -1.0e-8
    rew_joint_torques = -5.0e-5
    rew_action_rate = -0.004
    rew_action_smoothness = -0.004
    rew_termination = -30.0
    rew_alive = 4.0

    ##
    # Stage C -- the capture-point objective. See capture_point.py for the derivation and
    # scripts/track2_capture_point_gate.py for the properties, all checked without a simulator.
    ##
    # r_cp = rew_capture_point * dist(xi, S), dense, dt-scaled, no window and no deadzone.
    # WEIGHT ANCHORING, so this is a stated scale rather than a taste: the alive stream is +4.0/s,
    # so -40 makes the capture-point penalty
    #   * 24 % of alive at dist 0.024 m, the Stage D acceptance lateral step;
    #   * exactly equal to alive at dist 0.100 m, i.e. ~1.5x the support polygon's own half-width,
    #     past which staying upright has earned nothing.
    # Sweep it in Stage D if the policy either ignores the push or over-reacts to it -- but ALONE,
    # never in the same run as an RND-weight change.
    rew_capture_point = -40.0
    capture_point_n_dirs = 32  # support-function directions. Error bound 1-cos(pi/K) = 0.48 % here.
    capture_point_min_height = 0.02  # floor on h before sqrt(g/h). Numerical guard, not shaping.
    # What dist reads when NEITHER foot is in contact and no support polygon exists. A catch step
    # is single support, so this is a hop or a fall, not the target behaviour. 0.30 m is ~4.5x the
    # stance half-width, i.e. "no support = maximally uncontrolled"; at weight -40 it costs 12/s
    # against alive's 4/s. Explicit and separately tunable because it is a modelling choice.
    capture_point_flight_dist = 0.30
    capture_point_max_dist = 0.50  # clamp so one diverging episode cannot dominate the return

    ##
    # Command-tracking kernel sharpness. exp(-sharpness * err^2).
    ##
    # THESE TWO DIVERGE FROM THE PROPOSAL AND THE DIVERGENCE IS DELIBERATE -- but its reason is a
    # WALKING reason, and Stage D pins the commands to zero. Proposal (C802) 四.4a specifies
    # exp(-1000*(v_xy-v_cmd)^2); the main line walked it 1000 -> 250 -> 50 because at 1000 "zero
    # gradient [was] ever measured" with commands up to 0.2 m/s. At v_cmd = 0 that reason is gone:
    # exp(-1000*v^2) still halves at |v| = 2.6 cm/s, which is precisely the scale a standing task
    # cares about, whereas exp(-50*v^2) does not halve until 11.8 cm/s and so pays a drifting robot
    # nearly full marks. The counter-argument is that at 1000 the term is numerically dead during a
    # dv 0.2 recovery (exp(-40)), leaving the whole recovery gradient to rew_capture_point -- which
    # is arguably where it belongs. NOT CHANGED HERE: there is no Stage C measurement that settles
    # it, and the standing rule is to add the knob and move what ships only when a measurement says
    # to. This is the FIRST Stage D A/B, and it is now one number.
    # ang matches the proposal exactly (-50) and is untouched.
    lin_vel_tracking_sharpness = 50.0
    ang_vel_tracking_sharpness = 50.0

    ##
    # Hip-roll position-limit override (TRACK2_SIM2REAL.md 1c/1e) -- redundant with the URDF now
    ##
    # real_urdf/plen_real.urdf already carries symmetric +-0.55 rad hip-roll limits, so the
    # training default None ("leave the USD limits alone") is the correct one. Kept only because
    # the probes use it to A/B the old wall against the fix on ONE frozen checkpoint without
    # re-converting a USD. A float x rewrites both hip-roll joints to (-x, +x) after articulation
    # init. CHANGES CHECKPOINT SEMANTICS: a policy trained against a wall balances against it.
    hip_roll_limit_override: float | None = None

    # A/B ONLY -- mirror the two hip rolls' MEASURED identities into each other (gain, pure delay,
    # slew cap, servo deadband, gear lash). Exists to answer one question, asked by the operator on
    # 2026-08-07 after seeing the robot stand tilted to the right: is that lean the policy
    # compensating for the bench's right-hip-roll asymmetry (FREQ_FIT gain 24.2 vs the left's 37.5)
    # or is it something else? Swap and retrain: the lean flips => the bench is the cause and the
    # behaviour transfers; it does not flip => look at the URDF and the ROM limits, before
    # deployment, because permanently loading one leg is a hardware risk on servos P9 measured
    # 1.68-1.95x worse weight-bearing than hung.
    #
    # NOT A DEPLOYABLE CONFIG: it tells the policy the robot's two hip rolls are the mirror image
    # of what they measure. See `plen_track2_env.py`'s `_bench_names` for exactly what moves.
    swap_hip_roll_bench: bool = False

    # 2026-08-10. "" leaves both hip rolls on their own measured identity. "both_left" gives BOTH
    # the LEFT one's (the strong actuator: FREQ_FIT gain 37.5, slew 6.06 rad/s, deadband 0.0148);
    # "both_right" gives both the RIGHT one's (the weak actuator: 24.2, 4.45, 0.0185). This is the
    # symmetric third arm the swap cannot provide -- a swap moves both joints at once, so on its own
    # it cannot separate "the HANDEDNESS matters" from "any change to the pair matters".
    # NOT DEPLOYABLE either way: one of the two joints is being described as hardware it is not.
    hip_roll_bench_mode: str = ""

    ##
    # Measured range-of-motion limits (T11, 2026-07-29) -- replaces the URDF's on the 12 leg joints
    ##
    # `bench_sysid.ROM_LIMIT_RAD`, written after articulation init. True by default because the
    # URDF is TIGHTER THAN THE MACHINE on nine of the ten instrumented joints, by as much as 0.77
    # rad on one side, and a sim that cannot reach an angle the robot reaches is not a conservative
    # error -- it silently removes motions from the policy's reach and makes the bench step
    # protocol irreproducible (the gate reports those joints BLOCKED rather than passed).
    #
    # Applied BEFORE `hip_roll_limit_override`, so that A/B probe still wins where it is set.
    # CHANGES CHECKPOINT SEMANTICS the same way the hip-roll override does: a policy trained
    # against the old walls balances against them. Set None to reproduce a pre-2026-07-30 run.
    #
    #   "suggested"  `ROM_LIMIT_RAD` -- the measured travel shrunk by T11's 0.05 rad safety margin
    #                and intersected with the command path's clamps. The TRAINING default: a policy
    #                should not learn to lean on a hard stop it can only reach by straining.
    #   "reachable"  `ROM_REACH_RAD` -- the same intersection with NO margin. For the GATE, which
    #                has to reproduce the bench's own step amplitudes; 0.05 rad of margin is enough
    #                to make the 90 deg traces unrunnable on three joints and the comparison would
    #                report NOT COMPARABLE for a reason that is purely our own safety factor.
    #   None         leave the USD/URDF limits alone.
    #
    # Neither table hands the sim the RAW travel: several joints move further than the deploy path
    # can command them (`r_knee_r_shin` reaches -2.18 rad, bottoms out at -1.5708 as a command), and
    # a policy would exploit the difference on a robot that can never reproduce it.
    rom_limit_override: str | None = "suggested"

    ##
    # Push impulse: magnitude curriculum + privileged-observation window
    ##
    # The impulse peak ramps from `push_curriculum_start` to 1.0 of `velocity_range` over
    # `push_curriculum_iters` POLICY ITERATIONS. Sampling at full magnitude from iteration 0 would
    # spend half the wall clock under extreme disturbance and stop any behaviour forming at all.
    push_curriculum_start = 0.3
    push_curriculum_iters = 2000
    # 2026-07-28, Stage A3 -- THE CURRICULUM DIVISOR BUG. The env counts POLICY STEPS
    # (`common_step_counter`); one PPO iteration is `num_steps_per_env` of them. The old code
    # divided by `max_episode_length` (2000) instead: 83x too slow. At 4000 PPO iterations the
    # curriculum scale had only reached 0.317, so the peak dv actually applied was 0.111 m/s while
    # the acceptance probe pushed at 0.2-0.3 -- all four D15 catch-step runs were graded on a shove
    # 2-3x bigger than the one they were trained on. This MUST equal PPORunnerCfg.num_steps_per_env;
    # scripts/track2_smoke.py asserts exactly that, because importing the agent cfg from here would
    # be circular.
    push_curriculum_steps_per_iter = 24
    # Privileged push-observation window: for this many CONTROL STEPS after an impulse the
    # privileged `_push_force_b` slot keeps reporting the applied dv; when it expires the slot is
    # zeroed, so the critic stops seeing a disturbance that has ended.
    # UNIT FIX 2026-07-28 (Stage A3): the old comment claimed "25 steps @ 50 Hz = 0.5 s". This env
    # runs at 100 Hz (decimation 10 x sim.dt 1/1000), so 25 steps is 0.25 s and always was. 0.25 s
    # is retained for now as a defensible bracket on the measured servo response (bench dead time
    # 40.5-96.3 ms plus t90 120-197 ms), but Stage B re-derives it from the FITTED dead time + rise
    # time. The env logs the length in seconds (`Curriculum/push_window_s`) every reset, so the
    # unit can never silently drift again.
    push_recovery_window_steps = 25
    # Everything this window used to gate -- the suppressed stride-shape and effort penalties, the
    # reference-deviation reprieve, `rew_push_step`, `rew_push_step_vel`,
    # `push_step_outward_deadzone`, `push_stand_recovery_amp` -- was DELETED in Stage A2. Three
    # training runs proved that reward-shaping inside this window cannot produce a catch-step, and
    # the divisor bug above explains why the experiment was never valid in the first place. Stage C
    # replaces the whole idea with a dense capture-point objective.

    base_height_target = 0.16
    min_feet_distance = 0.02
    min_knee_distance = 0.04
    min_foot_knee_distance = 0.04
    proximity_decay_len = 0.01


@configclass
class HiFiEventCfg(EventCfg):
    """T2-P2 (D6): the T2-P1 randomization set plus the two actuator-fidelity terms.

    Both are `mode="reset"`, i.e. one draw per episode -- battery charge and gearbox friction do not
    change meaningfully within a 20 s episode, and the tips on both Isaac Lab terms warn that they
    assign through CPU tensors, which is expensive to do per step.
    """

    joint_parameters = EventTerm(
        func=mdp.randomize_joint_parameters,
        mode="reset",
        params={
            # Every controlled joint: a geared servo's stiction is not a leg-only phenomenon.
            "asset_cfg": SceneEntityCfg("robot", joint_names=CTRL_JOINT_NAMES),
            "friction_distribution_params": MG90S_PARAMS.joint_friction_range,
            # "abs" (not "scale"): the USD's joint friction is 0, so scaling would be a no-op.
            "operation": "abs",
        },
    )

    torque_derate = EventTerm(
        func=plen_mdp.randomize_torque_derate,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "derate_range": MG90S_PARAMS.torque_derate_range,
        },
    )


@configclass
class PlenTrack2HiFiEnvCfg(PlenTrack2EnvCfg):
    """The 16-DOF flat env under the high-fidelity MG90S stack (D6).

    Everything the policy sees or emits is unchanged from `PlenTrack2EnvCfg` -- action 16, obs 72,
    state 132, same rewards, same terrain. ONLY the actuator path differs:

    * `PLEN_CFG_HIFI` -- explicit `DCMotorCfg` (torque-speed line + armature) instead of the
      implicit clip-at-effort-limit model;
    * 50 Hz zero-order hold + 0.01 rad quantization on the command path (env-side, D6);
    * per-episode torque derate, joint friction, and backlash-deadband spread;
    * command delay widened 0-10 ms -> 0-30 ms.

    Identical dims are deliberate: it keeps a warm-start from the plain flat env legal, which is
    only true while obs/action widths AND their semantics match.

    Stage B replaces the CONTENTS of this actuator chain with the fitted actuator network, and
    corrects `zoh_period_steps`, `quantization_rad`, `deadband_rad` and the transport-delay model
    from the bench data. Its position in the pipeline does not move.
    """

    robot_cfg: ArticulationCfg = PLEN_CFG_HIFI.replace(prim_path="/World/envs/env_.*/Robot")
    events: HiFiEventCfg = HiFiEventCfg()
    mg90s_hifi = True
    # D6: 0-30 ms. Kept in sync with the dataclass so MG90S_PARAMS stays the single source of truth.
    system_delay_max_steps = MG90S_PARAMS.system_delay_max_steps


@configclass
class PlenTrack2StandEnvCfg(PlenTrack2HiFiEnvCfg):
    """Stage D -- standing balance with a lateral catch step. CFG ONLY, no new env code.

    Subclasses the HI-FI env because the hi-fi actuator stack is the one Stage B validated against
    the bench; training the catch step against the proxy actuator would be measuring a servo the
    robot does not have.

    **The commands are pinned to zero and the push impulse drives the whole task.** Nothing else
    changes: same 16/72/132 dims, same reward set, same actuator chain, so a Stage F warm-start
    from this checkpoint stays legal (D5) and the only difference is the command distribution --
    which is exactly what TRACK2_PLAN.md Stage F says should change.

    Pinning is done by collapsing the sampling ranges rather than by special-casing the env, so
    there is no zero-command branch to diverge from the walking path. Two reward terms self-zero as
    a consequence -- `forward_progress` (weight 35.0, the heaviest in the set) and `foot_placement`
    both multiply by `sign(cmd_x)` -- and `scripts/track2_capture_point_gate.py --isaac` asserts
    both read episode sum exactly 0 over a 200-step rollout rather than assuming it.

    **The acceptance dv must never exceed the maximum TRAINED dv.** `velocity_range` stays at
    +-0.30 m/s peak, but the curriculum ramps `push_curriculum_start` 0.3 -> 1.0 over
    `push_curriculum_iters` = 2000 iterations, so **the maximum dv actually trained is
    0.30 * (0.3 + 0.7 * min(iter/2000, 1))** -- it is 0.2475 at iteration 1500 and only reaches
    0.30 at 2000. Train past 2000 before accepting anything at dv 0.30. This is the rule the A3
    divisor bug broke by accident, and it invalidated four runs.
    """

    # Commands pinned to zero. The task is "do not move, whatever is done to you".
    command_lin_vel_x_range = (0.0, 0.0)
    command_lin_vel_y_range = (0.0, 0.0)
    command_ang_vel_z_range = (0.0, 0.0)

    # -- THE STANDING LEAN, FIXED (2026-08-08). Default for the STAND FAMILY ONLY; the base
    # `PlenTrack2EnvCfg` keeps 0.0, so `PLEN-Track2-Flat-*` and every checkpoint trained before
    # today are untouched and unchanged in meaning.
    #
    # Measured, same recipe and warm start, 2500 iterations: base roll -10.44 deg without the term
    # against **-2.48 deg** with it -- which is the ZERO-LATENCY policy's number (-2.55 deg) reached
    # while training at the real 26-42 ms transport -- and survival at the hardest push band
    # 25.3 % -> 40.5 %, plant 160 -> 150 ms. The operator confirmed it by eye:
    # 「他現在身體確實沒什麼歪」.
    #
    # THE TERM MUST BE ON FROM THE START. Applied to an already-leaning checkpoint it barely works
    # (-80 moves -12.0 -> -9.6 deg in 400 iterations); from `model_1250` the lean never develops.
    # That is why this is a DEFAULT and not something to switch on later in a run.
    rew_lean_bias = -80.0

    # -- the push range, SET FROM A MEASUREMENT (2026-08-06, scripts/track2_splay_probe.py) --
    #
    # A catch step is only worth training where it is both NECESSARY and POSSIBLE:
    #
    #   dv_stand = 0.409 m/s   below it the capture point never leaves the support polygon, so
    #                          `dist(xi, S)` is identically 0, no gradient asks for a step, and
    #                          standing firm is the CORRECT answer
    #   dv_step ~= 0.56 m/s    above it no step the action space can reach gets the foot far
    #                          enough out to help
    #
    # The first run of Stage D used +-0.30, which is **entirely inside the "unnecessary" region**.
    # That is why its policy stood on splayed feet through every push and never stepped: it was not
    # failing to learn a catch step, it was correctly declining to take one. Measured on that run:
    # support half-width 46.7 mm against a peak capture-point excursion of 28 mm.
    #
    # 0.50 sits between the two bounds. Do not raise it past ~0.56 without re-running the probe --
    # the ceiling is set by `action_scale` (0.25 rad on the legs), NOT by the URDF's +-0.55 rad hip
    # roll, because the action is `default + action_scale * action` with action in [-1, 1].
    #
    # **`action in [-1, 1]` IS FALSE (2026-08-07).** There is no `clip_actions` in `PPORunnerCfg`
    # and no clamp in `_pre_physics_step`, and the Stage D checkpoint commands its right hip roll to
    # -503 mrad off default -- |action| = 2.01 -- after which the JOINT LIMIT, not `action_scale`,
    # is what stops it (`track2_lean_probe.py`). So `dv_step ~ 0.56` is a bound on the wrong
    # quantity and is too small by an unmeasured amount. Re-derive it with a sweep that goes past
    # +-1.0 before raising this. Nothing measured so far depends on the exact value: the window
    # 0.409-0.56 is where the acceptance numbers were taken, and both ends are still inside the
    # trained distribution.
    push_velocity_range = (-0.50, 0.50)

    # Warm starts resume at the impulse the previous checkpoint had reached, not at 0.3 of the NEW
    # range -- 0.45 * 0.50 = 0.225 m/s is where `model_1250` left off.
    push_curriculum_start = 0.45

    def __post_init__(self):
        super().__post_init__()
        self.events.push_robot.params["velocity_range"] = self.push_velocity_range
    # The command curriculum scales a command that is identically zero, so it can only add
    # confusing telemetry. Frozen at 1.0 so `_cmd_scale` reads as "not in use" rather than
    # wandering on survival like it does in the walking task.
    cmd_curriculum_frozen = True
    cmd_curriculum_init = 1.0


@configclass
class PlenTrack2StandNoLatencyEnvCfg(PlenTrack2StandEnvCfg):
    """Stage D ABLATION: the standing task with the deploy TRANSPORT DELAY removed. Nothing else.

    This is the experiment that decides whether latency is the wall, and it is the one thing the
    whole 2026-08-06/07 argument rested on without ever being tested.

    The budget, from measured numbers: a catch step costs the best hip roll
    `STEP_T90_BY_AMP_MS['l_hip_l_thigh'][15]` = 91.0 ms (command instant to 90 % of travel, dead
    time already inside it) plus 34 ms of deploy transport = **125.0 ms**, against a LIPM
    divergence constant `1/omega` = **121.6 ms** at the measured CoM height of 0.145 m. That is
    3.4 ms over, and the overrun does not shrink with dv because every catch step in the trained
    range is a 5-16 deg move that lands in the same 15 deg t90 cell.

    Setting `transport_delay_range_ms = (0, 0)` drops the floor to 91.0 ms -- 30 ms UNDER budget --
    while leaving the servo's own dead time, the first-order loop, backlash, quantization, the
    zero-order hold and the drop-out process exactly as Stage B fitted them. So this asks one
    question and one only: **given time, does the policy produce the catch step?**

    * catch step appears here but not in `PLEN-Track2-Stand-v0` => latency IS the wall, and the fix
      is the UART downlink tail (already blocking Stage E), not reward tuning.
    * fails both ways => latency is exonerated; look at `action_scale`, the RND weight, or accept
      that this actuator cannot catch-step at all.

    **NOT A DEPLOYABLE CONFIG.** A policy trained here has been told the robot answers faster than
    it does, which is the exact direction that lands on the floor. It exists to answer a question.
    """

    # Fraction of the measured 26-42 ms transport baseline to keep. 0.0 is the full ablation;
    # `PlenTrack2StandHalfLatEnvCfg` keeps half. Subclass and set this to put a third point on the
    # dose-response curve rather than editing anything here.
    transport_scale: float = 0.0

    def __post_init__(self):
        super().__post_init__()
        import dataclasses

        lo, hi = MG90S_PARAMS.transport_delay_range_ms
        self.hifi = dataclasses.replace(
            self.hifi,
            transport_delay_range_ms=(lo * self.transport_scale, hi * self.transport_scale),
        )


@configclass
class PlenTrack2StandHalfLatEnvCfg(PlenTrack2StandNoLatencyEnvCfg):
    """Half the transport delay: 13-21 ms instead of 26-42. The third point on the curve.

    The full ablation answers "is latency the wall?" -- it is, decisively (2026-08-07: survival
    42.7 % vs 8.0 % at dv 0.50, capture-point excursion 15.0 mm vs 45.5 mm). It does NOT answer the
    question the UART work actually needs answered, which is **how much reduction is enough**.

    A halving is roughly what a DMA receive or a FIFO threshold on the Zephyr UART can be expected
    to buy, so this is the point that says whether that engineering effort recovers most of the
    benefit or only a sliver of it. Three points -- 0 %, 50 %, 100 % of the measured baseline --
    turn a yes/no into a target.
    """

    transport_scale: float = 0.5


@configclass
class PlenTrack2StandQuarterLatEnvCfg(PlenTrack2StandNoLatencyEnvCfg):
    """A QUARTER of the measured baseline: 6.5-10.5 ms, mid 8.5 ms. The fourth point, and the one
    that turns the dose-response into an engineering target.

    Three points exist -- 34 ms / 17 ms / 0 ms giving 8 % / 23 % / 47 % episode survival at full
    push -- and the curve is sublinear: halving recovers about a THIRD of the benefit, so the last
    milliseconds are worth more than the first. That shape says "keep going" but not "stop here".
    8.5 ms locates the bend: if it already sits near the zero-latency number then the UART target is
    ~8 ms and the remaining microseconds are not worth firmware risk; if it sits nearer the halved
    number then only a fundamentally different transport (DMA end to end) will do.

    Chosen as a quarter rather than a round 8 ms so the ratio 1 : 1/2 : 1/4 : 0 is a clean halving
    sequence -- the same reason the half point was a half.

    **NOT A DEPLOYABLE CONFIG** until the firmware actually delivers 8.5 ms. A policy told the robot
    answers in 8 ms when it answers in 34 lands on the floor.
    """

    transport_scale: float = 0.25


@configclass
class PlenTrack2StandRealLatEnvCfg(PlenTrack2StandNoLatencyEnvCfg):
    """The transport delay the robot ACTUALLY has, measured 2026-08-09. **This one IS deployable.**

    The 26-42 ms baseline every Stage D run has trained against is an OVERESTIMATE, and the way it
    was built shows why. `TRACK2_SIM2REAL` 6.6 summed:

        inference 2.2-2.9 + frame age 6-12 + MCU tick 8.3-8.6 + command period 10 + PWM <=10

    The last three are PHASING terms. A command waits for the next tick, and the next PWM frame, and
    the next host step -- each contributes on average HALF its period, not a whole one. Summing them
    at full width adds 28.5 ms where the average is 15. **Worst cases were added as if they were
    averages.** Fourteenth instance on this project of two numbers that are not the same measurement.

    Measured on the board instead, all of it host-side or from the uplink frame:

        sensor path   9.15 ms  = 3.16 (imu+pot age inside the tick before the frame is built)
                               + 0.94 (push and wire)
                               + 5.05 (half the measured 99.0 Hz uplink period)
        inference     2.5  ms  (2.2-2.9, unchanged from 6.6)
        command path 10.7  ms  = 0.55 wire + 5.1 MCU wait + 5.0 PWM latch, AFTER `servo_first`
                               (16.1 ms before it)
        ----------------------------------------------------------------------
        loop         22.4  ms  against the 34 ms the sim has been using

    `transport_scale` 0.659 = 22.4 / 34 puts the mean where the measurement is: **17.1-27.7 ms**.

    APPROXIMATION, stated rather than buried: the SHAPE is inherited by scaling the old range. Built
    from the components the spread would be slightly wider (three near-uniform phasings sum to a
    10-90 span of about 15.6-29.1 ms). The mean is what moves the dose-response, and scaling fixes
    that; the shape is second order and is not worth a second knob until something depends on it.

    WHY IT SHOULD HELP, and it costs no hardware work at all: the policy has been spending capacity
    on 12 ms of delay that is not there. Against the 2026-08-07 dose-response (dv 0.50 survival
    8.0 / 23.0 / 33.3 / 47.8 % at 34 / 17 / 8.5 / 0 ms) the measured 22.4 ms interpolates to ~18 %,
    against the 8 % the training condition implies. Nearly twice what `servo_first`'s 5.4 ms bought.

    Unlike NoLat / HalfLat / QuarterLat this is NOT an ablation -- it is the deployable condition,
    and a policy trained here is told the truth about the robot rather than something kinder.
    """

    transport_scale: float = 0.659


@configclass
class PlenTrack2StandRealLatArmLockEnvCfg(PlenTrack2StandRealLatEnvCfg):
    """The DEPLOY-EXACT condition: the measured latency AND the four arm servos held at the default
    pose, which is how the robot will actually be run.

    Why this is a real config and not an ablation. The operator's deployment plan is to hold the
    four arm servos at a fixed angle, because the champion's arm joints read p10 = median = p90 --
    a static trim, not a control surface -- and because the visible right-arm asymmetry then
    disappears with no retraining. `scripts/track2_arm_lock_probe.py` measured what that costs at
    INFERENCE time on the champion, over 4149 push events with a matched control group:

        free (control)   96.6 %      <- the policy's own arms
        default lock     96.7 %      <- the deployment plan: FREE, every dv bin within noise
        mirror lock      92.4 %      <- both arms swung forward: ~4 points WORSE, and worst at high dv

    The mirror result is the interesting one, because a URDF CoM calculation predicted the opposite
    ordering: the champion's +735.9 mrad right-shoulder swing carries the whole-body CoM +3.00 mm
    FORWARD out of a 7.9 mm rear bias, so on fore-aft support margin alone the mirrored pose should
    have been best and the default pose worst by ~6 ms of divergence time. It measured backwards.
    The margin model does not govern here -- the pushes are planar-random and the recovery is a
    LATERAL step, so fore-aft margin is not the binding constraint. Recorded because the arithmetic
    is seductive and someone will re-derive it.

    Given the lock is free at inference, training under it is the refinement, not the fix: the
    policy stops paying for a static trim it cannot use, and its observation of its own arm joints
    stops disagreeing with what the arms are doing (`_get_observations` builds `joint_pos_rel` over
    all sixteen controlled joints, arms included -- a lock that disagrees with the command feeds a
    constant ~736 mrad lie on one channel, where the trained encoder noise is a few tens).

    `arm_lock_rad` is read with `getattr` in the env, so no cfg that omits it changes meaning.
    Order matches `ARM_JOINT_NAMES`: torso_r_shoulder, r_shoulder_rs_servo, torso_l_shoulder,
    l_shoulder_ls_servo. All zeros = the nominal pose = arms straight down.
    """

    arm_lock_rad: tuple = (0.0, 0.0, 0.0, 0.0)


@configclass
class PlenTrack2StandSwapRollEnvCfg(PlenTrack2StandEnvCfg):
    """Stage D ABLATION: the two hip rolls trade measured identities. Deploy latency, otherwise
    identical to `PLEN-Track2-Stand-v0`.

    The one experiment that can settle where the standing lean comes from, and it is cheap: warm
    start from the Stand checkpoint, train briefly, measure `lean_y` with
    `scripts/track2_lean_probe.py` on both. The lean is a population median over envs, so it has a
    sign and the sign is the whole answer.

    **NOT A DEPLOYABLE CONFIG.** A policy trained here has been told the robot's right hip roll is
    the strong one. It answers a question; it does not ship.
    """

    swap_hip_roll_bench: bool = True


@configclass
class PlenTrack2StandRealLatSwapRollEnvCfg(PlenTrack2StandRealLatEnvCfg):
    """The hip-roll identity swap at the MEASURED loop latency -- i.e. the champion's own condition
    with one variable changed. Added 2026-08-10.

    **Why this exists when `PlenTrack2StandSwapRollEnvCfg` already did.** The bench asymmetry was
    ruled out for the standing lean on 2026-08-08, but that verdict was reached against the
    UNCONSTRAINED lean (-12 deg, no `rew_lean_bias`) at the OLD latency. The lean that survives
    today is a different object: with `rew_lean_bias = -80` active the roll stays at 0.00 deg
    through iteration 1300 and only forms once `Curriculum/push_scale` passes ~0.93 (measured
    2026-08-10 on the champion's own checkpoints: roll 0.00 / -0.51 / ... / -2.48 deg with the
    RIGHT hip roll marching -72 -> -124 -> -281 mrad while the left holds at +48 -> +73). Nothing
    has ever tested the bench asymmetry in that regime.

    **The prediction, so the run cannot be read after the fact.** The right hip roll is the weak
    lateral actuator on every measurement the bench took -- `FREQ_FIT` gain 24.2 against the left's
    37.5 (65 %), adopted slew 4.45 rad/s against 6.06 (73 %), a 25 % wider servo deadband and more
    gear lash -- and the policy pre-splays exactly that joint, which is what you do with an
    actuator that cannot get where it is needed in time. If that reading is right, swapping the two
    identities must move the pre-splay to the LEFT hip roll and FLIP the roll to about +2.5 deg.
    If the roll stays at -2.5 deg, the cause is not the hip rolls and the search moves to the other
    eight leg joints, whose `FREQ_FIT` entries are asymmetric too.

    **Run it the way the champion was run or it answers nothing**: warm start `model_1250`, 2500
    iterations in ONE process (the push curriculum restarts on `--resume`, and the phenomenon lives
    at the TOP of that curriculum), seed 0, 4096 envs, `rew_lean_bias = -80`.

    **NOT A DEPLOYABLE CONFIG.** A policy trained here has been told the robot's right hip roll is
    the strong one.
    """

    swap_hip_roll_bench: bool = True


@configclass
class PlenTrack2StandRealLatHipRollBothLeftEnvCfg(PlenTrack2StandRealLatEnvCfg):
    """Both hip rolls given the LEFT (strong) actuator's measured identity. Added 2026-08-10.

    The symmetric arm the swap cannot provide. A swap moves both joints at once, so
    `RealLat` vs `RealLat-SwapRoll` alone cannot separate "the handedness matters" from "any change
    to the pair matters". With `both_left` and `both_right` the four tasks form a dose-response in
    ONE quantity -- how good the pair of lateral actuators is -- and the ordering is the result:

        both_right (weak pair)  <  SwapRoll  <  RealLat (as measured)  <  both_left (strong pair)

    would say the stance is protecting against the weak RIGHT hip roll, and would hand the hardware
    side a concrete cheap action: replace or re-tune that one servo.

    **NOT DEPLOYABLE.** It describes the right hip roll as hardware the robot does not have.
    """

    hip_roll_bench_mode: str = "both_left"


@configclass
class PlenTrack2StandRealLatHipRollBothRightEnvCfg(PlenTrack2StandRealLatEnvCfg):
    """Both hip rolls given the RIGHT (weak) actuator's measured identity -- the other end of the
    dose-response described in `PlenTrack2StandRealLatHipRollBothLeftEnvCfg`. NOT DEPLOYABLE."""

    hip_roll_bench_mode: str = "both_right"


@configclass
class PlenTrack2TerrainEnvCfg(PlenTrack2EnvCfg):
    """T2-P3/P4 terrain env (slopes 5deg-15deg, rough ground, friction/material variety -- D7-D10).

    Not implemented yet: needs a `TerrainImporterCfg`/`TerrainGeneratorCfg` scaled to PLEN size, a
    hand-rolled per-env terrain-level curriculum (D8), and a critic-only height scan (D9, state ->
    152). Registered now (see __init__.py) so the gym ID exists ahead of that work.
    """

    def __post_init__(self):
        super().__post_init__()
        raise NotImplementedError(
            "PLEN-Track2-Terrain-v0 lands in T2-P3 -- see TRACK2_PLAN.md (D7-D10)."
        )


@configclass
class PlenTrack2DistillEnvCfg(PlenTrack2EnvCfg):
    """T2-P6 TCN-student distillation env (terrain-aware belief via recon, D13).

    Not implemented yet: depends on the T2-P3/P4/P5 terrain + natural-gait teacher (dims will be
    80 proprio / 144+ state by then, per D5) -- this cfg cannot simply mirror plen_issac's
    PlenIssacDistillEnvCfg the way PlenTrack2EnvCfg mirrors PlenIssacEnvCfg at T2-P0. Registered
    now (see __init__.py) so the gym ID exists ahead of that work.
    """

    def __post_init__(self):
        super().__post_init__()
        raise NotImplementedError(
            "PLEN-Track2-Distill-v0 lands in T2-P6 -- see TRACK2_PLAN.md (D13)."
        )


@configclass
class PlenTrack2StudentFTEnvCfg(PlenTrack2EnvCfg):
    """T2-P7 PPO fine-tune env (export -> hardware handoff, D13). Not implemented yet -- same
    dependency chain as PlenTrack2DistillEnvCfg above. Registered now (see __init__.py) so the
    gym ID exists ahead of that work.
    """

    def __post_init__(self):
        super().__post_init__()
        raise NotImplementedError(
            "PLEN-Track2-StudentFT-v0 lands in T2-P7 -- see TRACK2_PLAN.md (D13)."
        )


@configclass
class PlenTrack3StandNoPotEnvCfg(PlenTrack2StandRealLatEnvCfg):
    """TRACK 3: stand at the MEASURED latency with NO potentiometer feedback at all.

    Identical to `PlenTrack2StandRealLatEnvCfg` -- same rewards, same curriculum, same hi-fi
    actuator, same measured 17.1-27.7 ms transport -- except that the actor's two 16-wide joint
    blocks are gone. Observation 72 -> 40, state 132 -> 100. The critic keeps its noiseless
    privileged joint copy, so this is asymmetric actor-critic, not a blinded critic.

    WHAT THE ACTOR STILL SEES (40):

        commands            3
        torso accel         3      torso gyro 3      projected gravity 3
        last action        16      <- already the open-loop joint estimate, for free
        l_foot accel        3      l_foot gyro 3
        r_foot accel        3      r_foot gyro 3

    WHY. On the real robot the wiper tap is the dominant defect. It is what makes the servos slam
    under a constant command (the operator's 10-vs-6 control: the four arms and both hip yaws have
    no tap and do not shake); the readings glitch 4-7 deg inside 9 ms, faster than the joint can
    move; a broken wiper wire disqualified every standing measurement before 2026-08-11; and the
    disturbance scales with how long the multiplexer dwells on the wiper, which is a property of
    measuring at all. A policy that never had those 32 inputs is immune to the lot, and the taps
    could come off the robot.

    It also addresses the gap that nothing else explains. `logs/stages/2026-08-21_combined_defect_probe`
    ran all four measured defects simultaneously and the champion still survived 99.4 % at low push,
    while the real robot falls hands-off in under 5 seconds. Whatever the sim is missing, 32 of the
    policy's 72 inputs are the part of the observation this project has the least confidence in.

    THE HONEST PRIOR IS AGAINST IT. Track 1's `no_encoder_ablation.py` (2026-07-24) swapped measured
    joint state for the command chain on a trained WALKING policy and it collapsed -- it walked
    backwards and fell ~150x more. That is an out-of-distribution result about one policy, not proof
    the task is unsolvable without the inputs, and training from scratch without them has never been
    tried. Standing also leans on the IMUs much harder than walking does.

    NOT COMPARABLE TO THE CHAMPION. `model_3749` was fine-tuned from `model_1250`; this cannot be
    (the widths differ), so it trains from scratch and must be judged against a from-scratch control
    on `PLEN-Track2-Stand-RealLat-v0` with the same seed and the same iteration count. Comparing it
    to the champion measures the warm start, not the observation.
    """

    drop_joint_obs: bool = True
    observation_space = 40
    state_space = 100


@configclass
class PlenTrack3StandMassEnvCfg(PlenTrack3StandNoPotEnvCfg):
    """TRACK 3 on the MASS-CORRECTED robot (2026-09-05).

    Same task, same rewards, same observation as `PlenTrack3StandNoPotEnvCfg`. Two changes:

    1. THE ROBOT WEIGHS WHAT THE REAL ONE WEIGHS. The old URDF is 356 g against a scale reading of
       800 g: it models 10 of 18 servos and none of the electronics, wiring or fasteners. The
       corrected description adds the 8 leg servos, raises the modelled servos 13.6 -> 15 g, puts
       the rear stack (UNO Q, perfboard, DC-DC) on the battery link, PCA9685 + multiplexer + the
       74 g counterweight on the chest face, and spreads wiring/fasteners over every link. Whole
       body 356 -> 800 g; ONE LEG 39.4 -> 115.8 g, i.e. 2.94x, so for the same torque the leg
       accelerates at 34 % of what the old model gave. That is the leading candidate for why the
       real robot's swing foot never clears the ground while the simulated one's does.

    2. `com_displacement` NOW MEANS WHAT IT SAYS, AND COVERS THE PLACEMENT UNCERTAINTY.
       The event previously targeted the single `torso` body, which carries 17.5 % of the mass, so
       `com_range` was never in whole-body millimetres -- the "COM back 2 cm" sweep of 2026-09-04
       was really moving the robot's centre of mass about 4 mm. Targeting `torso` + `battery`
       raises the share to 43.1 %, with a measured gain of 0.431 mm of whole-body CoM per mm of
       range and NO cross-axis coupling (both frames are world-aligned).

       Targeting every body would give 0.493 but couples 0.192 mm of LATERAL shift into a purely
       fore-aft request, because several link frames -- the feet notably -- are rotated. Rejected
       for that reason.

       The range is set to +-8 mm of whole-body fore-aft (0.0186 x 0.431), which spans the whole
       uncertainty in where the rear electronics stack sits: the operator measured it as extending
       about 25 mm behind the battery, and across every plausible board mass that puts the CoM
       between -8.2 and -12.1 mm. Randomising over the band removes the need to weigh the boards.
       Lateral and vertical are +-5 mm of whole body.

    NOT COMPARABLE TO ANYTHING TRAINED BEFORE. Different robot. Judge it against its own
    from-scratch control at the same seed and iteration count, and re-establish the baselines --
    the 80.1 % / 62.5 % survival figures belong to the 356 g robot.
    """

    robot_cfg: ArticulationCfg = PLEN_M_CFG_HIFI.replace(prim_path="/World/envs/env_.*/Robot")

    # whole-body millimetres divided by 0.431, the measured gain for the torso+battery pair
    com_range_x: tuple[float, float] = (-0.0186, 0.0186)   # +-8 mm whole body
    com_range_yz: tuple[float, float] = (-0.0116, 0.0116)  # +-5 mm whole body

    # 3. THE MASS RANDOMISATION IS NOW SYMMETRIC. `add_base_mass` adds U(0, +100 g) to the torso
    #    in every task above. On the 356 g description that read as "we do not know what this robot
    #    weighs", which was true. It is no longer: the robot has been weighed at 800 g, so a
    #    one-sided draw is a systematic +50 g bias on top of a measured number. U(-50, +50) says
    #    the right thing instead -- the 236 g electronics figure is a subtraction, not a weighing,
    #    and +-50 g is about how wrong it could be.
    base_mass_range: tuple[float, float] = (-0.05, 0.05)

    def __post_init__(self):
        super().__post_init__()
        self.events.com_displacement.params["asset_cfg"] = SceneEntityCfg(
            "robot", body_names=["torso", "battery"]
        )
        self.events.com_displacement.params["com_range"] = {
            "x": self.com_range_x,
            "y": self.com_range_yz,
            "z": self.com_range_yz,
        }
        self.events.add_base_mass.params["mass_distribution_params"] = self.base_mass_range
