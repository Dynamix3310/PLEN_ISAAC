# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import isaaclab.envs.mdp as mdp
from isaaclab.assets import ArticulationCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, ImuCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass

from . import mdp as plen_mdp
from .actuators import Mg90sProxyCfg
from .assets import PLEN_CFG

# 12 leg joints -- the RL action space (target joint angle, position control).
LEG_JOINT_NAMES = [
    "rb_servo_r_hip", "r_hip_r_thigh", "r_thigh_r_knee", "r_knee_r_shin", "r_shin_r_ankle", "r_ankle_r_foot",
    "lb_servo_l_hip", "l_hip_l_thigh", "l_thigh_l_knee", "l_knee_l_shin", "l_shin_l_ankle", "l_ankle_l_foot",
]


@configclass
class EventCfg:
    """Domain randomization -- Katayama et al. (2504.00614) Table IV. NOTE: after the mass-model
    correction the robot is ~0.36 kg (not the ~1.5 kg the converted USD originally reported), so the
    absolute mass/push ranges below are scaled DOWN for the stage-1 learn-to-balance run (see the
    per-term comments) and should be ramped back toward the paper's values for stage-2 robustness.

    Mass/friction/restitution/COM/actuator-gain terms fire once at episode reset ("reset" mode,
    i.e. per-env whenever that env resets, not literally once at startup -- gives each new episode
    a freshly-sampled physical configuration, standard Legged-Gym-style practice). Push is
    "interval" mode (periodic, independent of episode boundaries).
    """

    physics_material = EventTerm(
        func=plen_mdp.randomize_friction_restitution_and_track,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            # Anti-skate (2026-07-11): floors raised from 0.1 -- attempt 4 learned to track
            # commands by shuffle-sliding, which a 0.1-friction floor makes physically cheap.
            # Real deployment surfaces (desk/carpet) are high-friction; sliding must not pay.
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
            # Stage-1: scaled down from the paper's 1.5 kg-tuned (0.0, 0.2). On the corrected 0.36 kg
            # robot, +0.2 kg on the torso is +55% of total mass placed at the top -- randomly making
            # some episodes unbalanceable. +0.05 kg (~14%) is the comparable relative perturbation.
            # Stage-2 attempts 1-3 ramped this to 0.1; rolled back to the stage-1-proven 0.05
            # (balance must consolidate first; ramp DR only after walking works).
            "mass_distribution_params": (0.0, 0.05),
            "operation": "add",
        },
    )

    com_displacement = EventTerm(
        func=plen_mdp.randomize_com_and_track,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="torso"),
            # Stage-1: scaled down from the paper's (+-0.05) like mass/push were in 18729d9 (this
            # term was missed then): +-5 cm of torso-COM shift on a 0.16 m robot makes many
            # episodes unbalanceable from spawn. Ramp back up for stage-2 robustness.
            "com_range": {"x": (-0.01, 0.01), "y": (-0.01, 0.01), "z": (-0.01, 0.01)},  # rolled back to stage-1-proven 0.01 (see mass note)
        },
    )

    actuator_gains = EventTerm(
        func=mdp.randomize_actuator_gains,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINT_NAMES),
            "stiffness_distribution_params": (0.9, 1.1),
            "damping_distribution_params": (0.5, 1.5),
            "operation": "scale",
        },
    )

    # placeholder magnitude -- Table IV doesn't give an explicit push force/torque range (only
    # implies pushing exists, via the "Base push force/torque" privileged observation rows in
    # Table I). Stage-1: halved from (-0.3, 0.3) -- on the corrected 0.36 kg robot the old range gave
    # ~4x the acceleration it did on the 1.5 kg model, knocking a not-yet-stable policy over before
    # it could learn to balance. Ramp back up for robustness once standing is learned (stage 2).
    push_robot = EventTerm(
        func=plen_mdp.push_robot_and_track,
        mode="interval",
        interval_range_s=(2.0, 5.0),
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="torso"),
            # Restored to the original magnitudes (were halved to 0.15/0.005 for stage-1) after
            # validation-4 achieved 18 s standing under the halved pushes -- first DR ramp-up step
            # toward stage 2 (user-requested 2026-07-11).
            # gait-acquisition setting (2026-07-12): 0.3 N -> 0.1 N -- a mid-swing shove is
            # disproportionately fatal and inflates the swing-risk premium; ramp back after walking.
            "force_range": (-0.1, 0.1),
            "torque_range": (-0.004, 0.004),
        },
    )


@configclass
class PlenIssacEnvCfg(DirectRLEnvCfg):
    # env
    # 1000 Hz physics / 100 Hz policy, matching the paper's control architecture exactly
    # (PD + low-pass filter at 1000 Hz, policy inference at 100 Hz).
    decimation = 10
    episode_length_s = 20.0
    # - spaces definition
    action_space = 12
    # proprioceptive-only ("policy" key): matches paper Table I's checked "Obs." column exactly --
    # cmd(3) + base IMU acc/gyro(3+3) + base proj. gravity(3) + joint pos/vel(12+12) + last action(12)
    # + feet IMU acc/gyro(3+3 x2 feet = 12) = 60.
    observation_space = 62  # +2 (2026-07-12): gait-clock sin/cos appended -- see env-code
    # comment; a phase-blind actor cannot follow any phase-locked reward/reference.
    # proprioceptive + privileged ("critic" key, asymmetric actor-critic): adds noiseless joint
    # pos/vel(12+12), base lin vel(3), noiseless proj. gravity(3), push force/torque(3+3),
    # feet contact forces(6)/flags(2)/target flags(2), added mass(1), COM disp(3), friction(1),
    # restitution(1) = +52 over the proprioceptive 60. No height-scan term (deliberately omitted --
    # see Phase 2 plan note: keeps the "cheap sensors only" cost thesis and this machine's VRAM
    # budget; foot-IMU vibration history via the Phase 7 TCN substitutes for terrain perception).
    state_space = 114  # critic = proprio (now 62) + 52 privileged

    # simulation
    sim: SimulationCfg = SimulationCfg(dt=1 / 1000, render_interval=decimation)

    # robot
    robot_cfg: ArticulationCfg = PLEN_CFG.replace(prim_path="/World/envs/env_.*/Robot")

    # sensors -- three IMUs (torso + both feet), matching the Katayama et al. (2504.00614)
    # foot-mounted-IMU configuration the research proposal explicitly references. Attached to
    # existing body prims (no new USD geometry needed -- see assets/plen.py's docstring).
    imu_torso: ImuCfg = ImuCfg(prim_path="/World/envs/env_.*/Robot/torso", update_period=0.0)
    imu_l_foot: ImuCfg = ImuCfg(prim_path="/World/envs/env_.*/Robot/lfs_link", update_period=0.0)
    imu_r_foot: ImuCfg = ImuCfg(prim_path="/World/envs/env_.*/Robot/rfs_link", update_period=0.0)

    # whole-body contact sensor -- used for feet air-time (Phase 3 reward) and torso-contact
    # termination. history_length=3 matches the ANYmal-C Direct reference task's convention.
    contact_sensor: ContactSensorCfg = ContactSensorCfg(
        prim_path="/World/envs/env_.*/Robot/.*",
        history_length=3,
        update_period=0.0,
        track_air_time=True,
    )

    # scene -- num_envs is a placeholder; Phase 2's own smoke-test sweep (per NOTES_INSTALL.md's
    # cartpole-derived ceiling of "no real ceiling found up to 4096 on CPU PhysX for a 2-body
    # system") must be re-run for this ~18-body articulation with contact sensors before treating
    # this number as final.
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=256, env_spacing=2.5, replicate_physics=True)

    # domain randomization -- see EventCfg above for the physics-simulation-side terms (mass,
    # friction, restitution, COM, actuator gains, push).
    events: EventCfg = EventCfg()

    ##
    # Observation noise / sensor bias -- Katayama et al. Table II (noise scales) and the sensor-bias
    # rows of Table IV (encoder offset, IMU accel/gyro offset). Applied only to the proprioceptive
    # ("policy") observation branch in plen_issac_env.py, never to the privileged ("critic") branch
    # -- the whole point of privileged learning is the teacher sees ground truth.
    ##
    # Table II noise scales (applied as uniform(-scale, scale) additive noise, Legged-Gym convention)
    noise_imu_accel = 4.0  # m/s^2
    noise_imu_gyro = 0.1  # rad/s
    noise_projected_gravity = 0.05
    noise_joint_pos = 0.05  # rad
    noise_joint_vel = 1.0  # rad/s
    # Table IV per-env sensor bias ranges (sampled once per episode reset, held fixed for the
    # episode -- unlike the per-step noise above, these model a fixed calibration offset).
    bias_joint_encoder_range = (-0.01, 0.01)  # rad
    bias_imu_accel_range = (-0.1, 0.1)  # m/s^2
    bias_imu_gyro_range = (-0.005, 0.005)  # rad/s

    # system delay (Table IV: [0, 10] ms) -- implemented as a per-env random delay, in units of
    # physics substeps (dt=1ms at 1000 Hz sim, so 1 substep = 1ms), applied to the target joint
    # position signal before the EMA filter (see _apply_action in plen_issac_env.py).
    system_delay_max_steps = 10

    # action processing
    action_scale = 0.25  # [rad], scales raw policy output before adding to default joint pos.
    # History: 0.5 (too violent for stage-1 exploration -- ±28°/step jitter) -> 0.15 (stage-1
    # balance, proven) -> 0.25 for stage-2 gait: 0.15 rad through the leg geometry gave only
    # ~1.5 cm strides, mechanically cramping real swings. 0.25 rad ≈ 14° of authority with
    # init_noise_std=0.5 keeps exploration jitter moderate (~7°).
    # EMA low-pass filter on the PD target, applied every physics substep (1000 Hz) per paper eq. 1:
    # q_cmd(t) = ema_alpha * q_cmd(t-1) + (1 - ema_alpha) * a(t).
    ema_alpha = 0.6  # was 0.8 (paper). At 100 Hz, 0.8 adds ~0.15 s of command lag -- more than half
    # a 0.25 s gait swing, a key reason no run produced foot lifts. 0.6 halves the lag; the real
    # control software's filter strength is a deployment choice we control, so this is not a
    # sim-fidelity loss. Revisit with Phase 5b system-ID data.

    # Phase 5a: synthetic MG90S actuator proxy (backlash deadband + slew-rate limit), applied after
    # the EMA filter -- see actuators/mg90s_proxy.py. Placeholder pending Phase 5b's real system ID.
    # deadband halved from the 3-deg default (2026-07-11): 3 deg is re-crossed on EVERY swing
    # reversal, eating ~6 deg per step cycle -- with 0.15 rad action authority that made real
    # swings un-executable. 1.5 deg is within the cheap-servo backlash spec range (1-5 deg);
    # Phase 5b's system ID will measure the true value.
    actuator_proxy: Mg90sProxyCfg = Mg90sProxyCfg(deadband_rad=0.0262)

    # velocity command ranges [m/s, m/s, rad/s] -- PLEN2 is a ~1kg mini-biped targeting ~5cm/s per
    # the research proposal's expected results, so ranges are deliberately small vs. Legged-Gym-
    # scale quadrupeds; tune once Phase 6 teacher training reveals what's actually achievable.
    # Stage-2: widened from (-0.05, 0.05) -- the stand-still-ish stage-1 range -- to an actual
    # walking task, forward-biased (research proposal targets ~5 cm/s; upper bound leaves headroom).
    command_lin_vel_x_range = (-0.1, 0.2)
    # per-env adaptive command curriculum (see _reset_idx): sampled commands are multiplied by a
    # per-env scale that starts at `init`, grows by `up` each episode the env survives to timeout,
    # shrinks by `down` each episode it falls, clamped to [min, 1.0]. Mean scale is logged as
    # Curriculum/mean_cmd_scale -- stage-2 is "done" when it approaches 1.0 with high ep_len.
    cmd_curriculum_init = 0.1
    cmd_curriculum_up = 1.25
    cmd_curriculum_down = 0.9
    cmd_curriculum_min = 0.05
    command_lin_vel_y_range = (-0.02, 0.02)
    command_ang_vel_z_range = (-0.5, 0.5)

    # termination
    max_tilt_deg = 45.0  # matches the paper's own validation success criterion (Katayama Table VI-ish)

    # gait clock (for the Phase 3 "contact state" reward's target-contact-flag signal and privileged
    # "target feet contact flags" obs term) -- a simple fixed-frequency alternating trot/walk-in-place
    # phase clock, not a learned/curriculum gait; revisit if Phase 6 shows this is too rigid a prior.
    gait_cycle_time_s = 1.58  # MUST equal the official Walk_Forward keyframe loop duration
    # (frames 2-7 sum to 1.58 s): the clock now indexes the imitation reference table as well as
    # the contact-state/air-time targets. History: 0.5 (swings shorter than the actuation lag)
    # -> 0.8 (executable) -> 1.58 (the real robot's own stride period).

    ##
    # Reward weights -- Katayama et al. (2504.00614) Table III, transcribed as given except where
    # noted. All per-step-rate terms are scaled by `step_dt` (matching the Isaac Lab Direct-workflow
    # idiom, e.g. the ANYmal-C reference task -- equivalent to Legged Gym's own convention of
    # pre-scaling reward weights by dt, which the paper explicitly says it builds on). Termination
    # is NOT dt-scaled (a one-time penalty, not a rate).
    ##
    rew_lin_vel_tracking = 1.5  # exp(-50*(v_xy-v_xy_cmd)^2). Coefficient history in
    # plen_issac_env.py at the term's computation: 1000 (paper; zero gradient ever measured) ->
    # 250 (stage-1, ±0.05 m/s commands) -> 50 (stage-2, commands up to 0.2 m/s). Retighten only
    # once tracking is precise.
    rew_ang_vel_tracking = 1.0  # exp(-50*(wz-wz_cmd)^2)
    rew_base_rotation = -5.0  # g_x,y^2 (projected gravity xy)
    rew_base_height = -0.2  # (min(hz-h_target,0))^2
    rew_lin_vel_penalty = -0.1  # v_z^2
    rew_ang_vel_penalty = -0.2  # w_x,y^2
    rew_contact_state = 2.5  # 1((Fz>0.1) == target contact flag). Paper 0.3 -> 1.0 (anti-skate)
    # -> 2.5 (fresh-run config, 2026-07-11): every resumed policy kept skating, so on the fresh
    # run the clock must shape behavior from iteration 0 -- perfect gait pays +5/s, the same as
    # the alive stream, while a planted-feet shuffle collects only half.
    rew_feet_air_time = 2.0  # (last_air_time - threshold) * first_contact, Legged Gym convention.
    # Doubled from 1.0 (anti-skate): a clock-perfect step earns (0.25-0.2)*2 = 0.1 per touchdown.
    # Threshold history: the ANYmal-derived 0.5 s was hardcoded while the gait clock's cycle is
    # 0.5 s => a PERFECT clock-following step (0.25 s swing) scored (0.25-0.5) = NEGATIVE on every
    # touchdown -- stepping was mathematically punished, and every policy across stage-2 attempts
    # 1-3 kept both feet on the ground (confirmed visually in the GUI). 0.2 s sits just under the
    # clock's swing duration so a proper step earns a positive bonus.
    feet_air_time_threshold = 0.2
    rew_feet_clearance = 0.5  # 1(zmin < z_swing < zmax) during swing phase. 0.2 -> 0.5 with the
    # fresh-run anti-skate push: pays only when a foot is actually lifted into the clearance band.
    rew_stance_feet_slip = -0.3  # foot v_xy^2 + w_z^2 while in (target) stance. 3x the paper's
    # -0.1 (anti-skate): attempt 4's shuffle only cost ~-0.39/s at -0.1 -- cheaper than stepping.
    # Corrected direction vs. the paper's literal `exp(min(d-0.05,0))` transcription -- as literally
    # written that formula is CONSTANT (-2.0) for any distance >= the 0.05m margin and *smaller* in
    # magnitude as distance shrinks toward 0, i.e. backwards from the paper's own stated purpose
    # ("penalties for self-collisions between left and right feet", Sec. III-C). Very likely a
    # sign/subtraction-order artifact from PDF table extraction. Implemented here instead as
    # `exp(min(margin - d, 0))`: ~full penalty when d < margin (too close), fading toward 0 once
    # d >= margin (safe) -- see plen_issac_env.py's reward function for the exact expression.
    rew_feet_distance = -2.0
    rew_knee_distance = -2.0
    rew_foot_knee_distance = -2.0
    rew_joint_positions = -0.1  # |qJ - qJ_default|  (L1, not squared)
    rew_joint_velocities = -5.0e-4  # qdot^2
    rew_joint_accelerations = -1.0e-8  # qddot^2. Paper: -1e-7, tuned for a 1.73 kg robot; on this
    # low-inertia 0.36 kg build it was the DOMINANT penalty (-0.034/step vs alive's +0.02/step in
    # the first stage-2 attempt) and stepping inherently needs leg accelerations -- it punished
    # gait attempts harder than standing. Cut 10x for stage-2 (2026-07-11).
    rew_joint_torques = -5.0e-5  # tau^2
    rew_action_rate = -0.01  # (a_t - a_{t-1})^2
    rew_action_smoothness = -0.01  # (a_t - 2a_{t-1} + a_{t-2})^2 -- paper's table has a typo-looking
    # "- 2a_{t-1} - a_{t-2}" (should be the standard 2nd-order-difference "+"); implemented as the
    # standard finite-difference form, per Katayama's own eq. reference to the well-known pattern.
    rew_termination = -30.0  # 1_termination -- NOT dt-scaled. History: -200 (paper) -> -50
    # (stage-1, proven) -> -100 (stage-2 attempts 1-3, failed) -> -50 -> -30 (2026-07-12): with
    # the swing-contact stick in place, attempting swings must be cheap; raise back once walking.
    # Stage-1 (learn-to-balance) additions, NOT in the paper's Table III:
    rew_alive = 4.0  # +4/s while upright. History: 5 (stage-1) -> 2 (attempts 1-3, balance broke)
    # -> 5 -> 4 (2026-07-12, with swing-contact stick): trim the standing annuity slightly so a
    # fall costs less future stream -- swing attempts get cheaper without re-breaking balance.
    rew_hip_yaw = -2.0  # sum(hip_yaw^2) -- suppresses the observed ±90° foot-splay exploit.
    # Reference-gait imitation (2026-07-11, NOT in the paper -- pure-RL provably converges to a
    # planted-feet shuffle on this plant, see NOTES_INSTALL "stage-2 findings"): exp(-coeff *
    # sum((qJ - q_ref(phase))^2)) against PLEN2's OFFICIAL Walk_Forward keyframe cycle
    # (motions/46_Walk_Forward.json), sign-calibrated to URDF conventions by static-FK scoring
    # (env._build_gait_ref_table). Reference scales linearly with |commanded v_x| up to
    # `imitation_full_speed` (zero command => reference = default standing pose).
    rew_swing_contact = -2.0  # per foot planted during its clock-swing phase, x amp gate (see
    # env code 2026-07-12): the anti-shuffle STICK -- carrots alone got farmed by foot vibration.
    rew_gait_imitation = 4.0  # 2.0 -> 4.0 with RSI (2026-07-12): full reference-tracking now pays
    # as much as staying alive, so committing to the gait beats crouch-mimicking it.
    # Reference State Initialization: fraction of episodes that spawn mid-gait in the
    # (speed-scaled) reference pose at a random phase -- see _reset_idx.
    rsi_probability = 0.5
    imitation_exp_coeff = 2.0  # was 20: exp(-20*err^2) is ~0 once the (speed-scaled) reference
    # diverges >~0.3 rad from the pose -- the gradient DIED exactly when the reference started
    # asking for walking (measured: imitate 0.23 -> 0.05 as cmd_scale grew). Same failure shape
    # as the lin_vel coeff-1000 bug. 2.0 keeps gradient alive across the full mismatch range
    # (worst-case err^2 sum ~1.5-2 -> exp(-3..-4), mid-range ~0.25 -> exp(-0.5)=0.6).
    imitation_full_speed = 0.04  # [m/s] |cmd_vx| at which the reference reaches full amplitude.
    # Was 0.1: at walk-v2's curriculum pace the reference never asked for more than ~30% gait
    # amplitude (~6 mm lifts) within a 1500-iter run -- full-amplitude walking demand sat beyond
    # the ramp horizon. 0.04 puts full gait at the proposal's ~4-5 cm/s target speed.

    # target standing height [m] for the "base height" reward -- matches the measured zero-pose
    # standing height (feet on ground), same as init_state.pos z in assets/plen.py.
    base_height_target = 0.16
    # swing-foot clearance range [m] above ground for the "feet clearance" reward -- placeholder,
    # tune once Phase 6 shows what gait height is actually achievable.
    # Lift-ramp baseline CORRECTED (2026-07-11): these are FOOT-ORIGIN heights, and the foot body
    # origin sits ~0.020 m above the sole -- the earlier 0.005 baseline meant the ramp was fully
    # saturated while standing (the "clearance" reward was free money for planted feet).
    feet_clearance_min = 0.022  # just above the measured at-rest foot-origin height (0.020)
    feet_clearance_target = 0.04  # ramp saturates at ~2 cm of TRUE lift
    feet_clearance_max = 0.03  # kept for reference/obs; the reward ramp no longer uses it
    # minimum safe separation [m] for the feet/knee/foot-knee proximity penalties.
    # Stage-2 retune from measured default-stance geometry (2026-07-11, 1-env settle probe):
    # natural foot-origin distance is 0.032 m and knee distance 0.066 m -- the old 0.05 margins
    # penalized the DEFAULT stance at ~full strength (feet) / ~20% (knees), an unavoidable bias
    # (v4/v5 logged feet_distance ~-1.8/s, the largest negative term, while standing correctly).
    min_feet_distance = 0.02
    min_knee_distance = 0.04
    min_foot_knee_distance = 0.04
    # decay length [m] for those penalties: penalty = exp(min(margin - d, 0) / decay_len). Without
    # this (implicitly 1.0 m) the exp barely decays at PLEN scale -- feet are ~8 cm apart in the
    # default stance, so all three terms sat at ~97% of full penalty in EVERY reachable pose
    # (~-0.076/step combined, an unavoidable constant that made standing net-negative vs. the
    # +0.05/step alive bonus: longer survival scored WORSE). 0.01 m confines the penalty to within
    # ~2-3 cm of an actual violation, where its gradient is meaningful.
    proximity_decay_len = 0.01
