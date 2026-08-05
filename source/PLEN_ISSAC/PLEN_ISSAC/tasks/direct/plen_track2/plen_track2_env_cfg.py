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
from .assets_track2 import PLEN_CFG, PLEN_CFG_HIFI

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
    rew_base_rotation = -2.5
    rew_base_height = -0.2
    rew_lin_vel_penalty = -0.1
    rew_ang_vel_penalty = -0.2
    rew_feet_air_time = 2.0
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
    # Hip-roll position-limit override (TRACK2_SIM2REAL.md 1c/1e) -- redundant with the URDF now
    ##
    # real_urdf/plen_real.urdf already carries symmetric +-0.55 rad hip-roll limits, so the
    # training default None ("leave the USD limits alone") is the correct one. Kept only because
    # the probes use it to A/B the old wall against the fix on ONE frozen checkpoint without
    # re-converting a USD. A float x rewrites both hip-roll joints to (-x, +x) after articulation
    # init. CHANGES CHECKPOINT SEMANTICS: a policy trained against a wall balances against it.
    hip_roll_limit_override: float | None = None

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
