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
            # v11 (2026-07-17) ramped this to 0.1 together with COM+push and the run regressed
            # (exploration-dead policy, see NOTES v11 section). v12: back to 0.05 -- DR ramps ONE
            # AXIS AT A TIME now, push first; mass's turn comes after push consolidates. 0.1 stays
            # the Table-IV-equivalent ceiling (~28% of the 0.36 kg robot vs the paper's ~13%).
            # v14 (2026-07-17 night): push axis held stable through v12+v13 (entropy_coef=0.002 fix
            # verified -- std stayed flat 0.28-0.30 across 1000+ iters, no v12-style overshoot) --
            # mass's turn now, 0.05 -> 0.1. COM stays at 0.01 (last axis, most spawn-lethal).
            "mass_distribution_params": (0.0, 0.1),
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
            # v11 (2026-07-17) ramped to 0.02 together with mass+push and regressed; v12 rolls back
            # to 0.01 (one-DR-axis-at-a-time, push first -- COM's turn last, it was the axis stage-1
            # found most spawn-lethal).
            # 2026-07-21: push (0.2N/0.008) and mass (0.1) both already consolidated into the FT v3
            # champion model_1800.pt (confirmed via its own run params, not a fresh test) -- COM was
            # the one remaining un-ramped axis. Tried 0.01 -> 0.02 (resumed from the champion, 2000
            # iters, same one-axis-at-a-time protocol): peaked mid-run then declined, and a fixed-cmd
            # GUI A/B of the peak checkpoint vs model_1800.pt lost ("same speed, more shake") --
            # reverted back to 0.01. model_1800.pt remains champion; push/mass/COM have all now been
            # tried at their Table-IV-equivalent ceilings for this lineage, no further ramp queued.
            "com_range": {"x": (-0.01, 0.01), "y": (-0.01, 0.01), "z": (-0.01, 0.01)},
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
            # v11 (2026-07-17): walking works (v10) -- ramp back 0.1 -> 0.2 N, torque 0.004 -> 0.008
            # (2/3 of the pre-scale-correction 0.3/0.01; go full only after v11 holds ep_len).
            # v12: push is THE one DR axis kept ramped (one-axis-at-a-time policy after v11's
            # all-three-at-once regression); mass/COM rolled back to v10 levels.
            "force_range": (-0.2, 0.2),
            "torque_range": (-0.008, 0.008),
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
    # Phase 7 distillation: length (policy steps) of the rolling proprio-history window emitted as
    # the extra "student_history" obs key (flattened H*62, newest last; zeros after reset). 0 = off
    # (no buffer, no key -- every PPO run). Distillation runs set 50 (0.5 s @ 100 Hz) via the
    # rsl_rl_distill env-cfg entry point; must equal the agent cfg's policy.history_len.
    student_history_len = 0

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
    # Lower bound of that sampling range. Training leaves it at 0; setting min == max pins every env
    # to one fixed delay, which is what the UNO Q evaluation needs: the pipelined bridge design
    # (deploy/HARDWARE_UNOQ.md section 3.3) adds a whole control cycle of latency on top of the
    # servo delay this term already models, so the question is whether the gait survives a fixed
    # 15-20 ms rather than the trained [0, 10] ms.
    system_delay_min_steps = 0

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
    command_lin_vel_x_range = (0.0, 0.05)  # (-0.1,0.2)->(0.0,0.05):
    # the reference gait only delivers ~2.7 cm/s at full amplitude (measured by the hanging probe),
    # so commanding up to 20 cm/s made tracking the reference LOSE the velocity reward -- imitation
    # and lin_vel_tracking fought each other. Narrowed to forward-only 0-5 cm/s so following the
    # (forward) reference actually satisfies the command; all forward rewards now align.
    # per-env adaptive command curriculum (see _reset_idx): sampled commands are multiplied by a
    # per-env scale that starts at `init`, grows by `up` each episode the env survives to timeout,
    # shrinks by `down` each episode it falls, clamped to [min, 1.0]. Mean scale is logged as
    # Curriculum/mean_cmd_scale -- stage-2 is "done" when it approaches 1.0 with high ep_len.
    cmd_curriculum_init = 0.75  # 0.1 -> 0.5 (2026-07-13): resume so
    # start mid-range to give the new rew_forward_progress real forward commands from iter 0 instead
    # of waiting for the curriculum to re-climb from 0.1.
    # 0.5 -> 0.75 (2026-07-17, v11): v10's equilibrium was ~0.76 -- resume AT the earned level so
    # the run spends its budget consolidating toward 1.0 under the ramped DR, not re-climbing.
    cmd_curriculum_up = 1.25
    cmd_curriculum_down = 0.9
    cmd_curriculum_min = 0.05
    # 2026-07-18 (Phase 7 v2 distill fix): PPO leaves this False (curriculum adapts as usual).
    # Distillation found its OWN, much lower equilibrium (0.34 vs the teacher's 0.89) -- the
    # student's tiny per-step action error compounds into more falls than the teacher at any given
    # speed, and the adaptive curriculum "rescues" training by shrinking commands into an easy
    # regime instead of forcing the student to practice the actual deployment-speed distribution.
    # Freezing cmd_scale at the teacher's earned level for distillation removes that escape hatch.
    cmd_curriculum_frozen = False
    command_lin_vel_y_range = (-0.02, 0.02)
    command_ang_vel_z_range = (-0.5, 0.5)
    # STAND mode deadband (2026-07-16): an env whose |cmd| is inside BOTH deadbands on all three
    # channels is treated as commanded-to-STAND: its gait phase clock FREEZES, its sin/cos clock
    # observation is zeroed (a unique stand signature -- sin^2+cos^2 is 1 whenever the clock runs,
    # 0 at stand), its target-contact flags become both-feet-stance, and it is excluded from RSI.
    # Fixes two zero-command pathologies: (a) the clock obs kept oscillating at v_cmd=0 -- a
    # periodic input correlated with nothing, a standing-jitter source, and one the policy never
    # learned to ignore because training almost never samples cmd=0 exactly; (b) contact_state /
    # feet_clearance are phase-gated but NOT command-gated, so at zero command the alternating
    # clock still paid for lifting the "swing" foot -- standing still earned only 1/2 of
    # contact_state, i.e. an active in-place-march incentive at stand. Both deadbands 0.0 =
    # machinery fully disabled (strict '<' comparison), reproducing pre-2026-07-16 behavior.
    # NOTE: changes the observation contract at near-zero commands -- checkpoints trained before
    # this flag see a shifted input distribution there; intended for from-scratch runs (Path B).
    stand_cmd_deadband_lin = 0.005  # [m/s] applied to |cmd_vx| and |cmd_vy|
    stand_cmd_deadband_ang = 0.05  # [rad/s] applied to |cmd_wz|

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
    rew_lin_vel_tracking = 2.0  # exp(-50*(v_xy-v_xy_cmd)^2). Coefficient history in
    # plen_issac_env.py at the term's computation: 1000 (paper; zero gradient ever measured) ->
    # 250 (stage-1, ±0.05 m/s commands) -> 50 (stage-2, commands up to 0.2 m/s). Retighten only
    # once tracking is precise.
    # 1.5 -> 4.0 (2026-07-12 "forward travel first") -> 2.0 (2026-07-13): the 4.0 bump did NOT
    # produce travel (v2 still marched in place, drifting slightly BACKWARD under a forward command,
    # GUI-confirmed). Root cause: this exp term SATURATES -- a standing/backward robot still collects
    # most of it at low commands -- so it can't break the in-place optimum no matter how heavy. The
    # real fix is the new LINEAR rew_forward_progress below; this exp term is dialed back to 2.0 so
    # its standing-reward stops competing, keeping only its fine speed-matching job.
    rew_forward_progress = 35.0  # LINEAR reward for real forward translation (see env.py): pays
    # min(v_fwd*sign(cmd), |cmd|) per step, negative when moving against the command. Non-saturating,
    # so faster-toward-command always pays more and the in-place/backward optimum is charged, not
    # rewarded. Set high enough to be the dominant carrot (per-step ~0.07 at full-speed forward vs
    # alive's 0.04) -- but ONLY collectable by actually moving. Tune down if it rushes and falls.
    rew_ang_vel_tracking = 1.0  # exp(-50*(wz-wz_cmd)^2)
    rew_base_rotation = -2.5  # g_x,y^2 (projected gravity xy). -5.0 -> -2.5 (2026-07-13): the -5.0
    # weight kept the torso bolt-upright (realized only -0.10 = tilt successfully suppressed), which
    # also resists the slight forward lean a biped uses to accelerate into a step. Halved to let the
    # policy commit forward without inviting faceplants (still a real anti-fall term).
    rew_base_height = -0.2  # (min(hz-h_target,0))^2
    rew_lin_vel_penalty = -0.1  # v_z^2
    rew_ang_vel_penalty = -0.2  # w_x,y^2
    rew_contact_state = 1.5  # 1((Fz>0.1) == target contact flag). Paper 0.3 -> 1.0 (anti-skate)
    # -> 2.5 (fresh-run config, 2026-07-11): every resumed policy kept skating, so on the fresh
    # run the clock must shape behavior from iteration 0 -- perfect gait pays +5/s, the same as
    # the alive stream, while a planted-feet shuffle collects only half.
    # -> 1.5 (2026-07-12 "forward travel first"): now that feet lift, this term's realized 1.02 was
    # the main reward the policy could farm by executing the clock IN PLACE. Trim it so translating
    # (lin_vel_tracking, raised to 4.0) out-pays a stationary clock. Kept clearly positive so the
    # anti-skate contact discipline still holds.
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
    rew_stance_feet_slip = -1.0  # foot v_xy^2 + w_z^2 while in (target) stance. History: -0.3 (v4,
    # too weak -- stance foot slides the stride back, marches) -> -3.0 (v5, too strong -- destabilized,
    # most envs fell) -> -1.0 (v6, 2026-07-14): moderate anti-slip to help the (now-larger) stride grip
    # without the v5 fall cascade. Quadratic in slip speed, so a truly planted foot still pays ~nothing.
    # foot_placement stride reward (v5): paid per swing-foot touchdown ~ lead over the other foot.
    # DISABLED for v6 (weight 0): at 50 it dominated and got farmed by air-stepping (reach the foot
    # ahead without moving the body). The amplified reference (ref_sagittal_gain) now enforces forward
    # foot placement geometrically, so this carrot is redundant and its failure mode is not worth the
    # risk. Re-enable at a SMALL weight (~5-8) only if forward travel still stalls. max_lead kept.
    rew_foot_placement = 0.0
    foot_placement_max_lead = 0.06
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
    rew_joint_positions = -0.04  # L1, |qJ - REF| (2026-07-15; was |qJ - qJ_default|). Penalizing
    # deviation from home directly opposed the imitation stride (also vs home), and even at -0.04 it
    # made a static squat cheaper than tracking the reference's +-60 deg knee swing -> the policy
    # "only learned the ankle" (GUI). Now referenced to the gait target (see env.py _get_rewards), so
    # following the swing is free and only motion BEYOND the reference is charged (anti-contortion).
    rew_joint_velocities = -5.0e-4  # qdot^2
    rew_joint_accelerations = -1.0e-8  # qddot^2. Paper: -1e-7, tuned for a 1.73 kg robot; on this
    # low-inertia 0.36 kg build it was the DOMINANT penalty (-0.034/step vs alive's +0.02/step in
    # the first stage-2 attempt) and stepping inherently needs leg accelerations -- it punished
    # gait attempts harder than standing. Cut 10x for stage-2 (2026-07-11).
    rew_joint_torques = -5.0e-5  # tau^2
    rew_action_rate = -0.004  # (a_t - a_{t-1})^2. -0.01 -> -0.004 (2026-07-15): the old value taxed
    # the rapid action changes a swinging knee needs, helping the policy settle on a static squat.
    rew_action_smoothness = -0.004  # -0.01 -> -0.004 (2026-07-15, same reason as action_rate).
    # (a_t - 2a_{t-1} + a_{t-2})^2 -- paper's table has a typo-looking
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
    rew_gait_imitation = 8.0  # 4.0 -> 8.0 (2026-07-13 DeepMimic v4): the reference gait is confirmed
    # FORWARD (~2.7 cm/s, hanging probe), but the policy wouldn't execute it -- it marched in place
    # (realized imitation ~0.02). Doubled so tracking the forward reference clearly dominates, paired
    # with the ref-deviation early-termination below (the real forcing lever).
    # DeepMimic reference-deviation early termination: end the episode when the leg pose diverges
    # from the (speed-scaled) reference by more than this squared-error sum. Makes the in-place march
    # (err ~1.5-2) FATAL so the policy cannot sit in that basin -- it must stay on the forward
    # reference to survive. Good tracking (err <~0.3) is safe; 1.0 is between the two.
    imitation_term_err_threshold = 3.0
    # Reference State Initialization: fraction of episodes that spawn mid-gait in the
    # (speed-scaled) reference pose at a random phase -- see _reset_idx.
    rsi_probability = 0.7  # 0.5 -> 0.7 (DeepMimic v4): more episodes start ON the forward reference
    # (now with matching joint+base velocity) so there is a strong survive-by-tracking signal to
    # offset the deviation-termination cull.
    imitation_exp_coeff = 2.0  # was 20: exp(-20*err^2) is ~0 once the (speed-scaled) reference
    # diverges >~0.3 rad from the pose -- the gradient DIED exactly when the reference started
    # asking for walking (measured: imitate 0.23 -> 0.05 as cmd_scale grew). Same failure shape
    # as the lin_vel coeff-1000 bug. 2.0 keeps gradient alive across the full mismatch range
    # (worst-case err^2 sum ~1.5-2 -> exp(-3..-4), mid-range ~0.25 -> exp(-0.5)=0.6).
    imitation_full_speed = 0.04  # [m/s] |cmd_vx| at which the reference reaches full amplitude.
    # Was 0.1: at walk-v2's curriculum pace the reference never asked for more than ~30% gait
    # amplitude (~6 mm lifts) within a 1500-iter run -- full-amplitude walking demand sat beyond
    # the ramp horizon. 0.04 puts full gait at the proposal's ~4-5 cm/s target speed.
    ref_sagittal_gain = 1.4  # (2026-07-14, "1a") amplify the reference's fore-aft (hip/knee/ankle
    # pitch) stride around its cycle-mean. FK confirmed the raw reference is a correct-but-tiny
    # (~2.8 cm) forward walk that dynamically slips to a march; amplifying enlarges the stride so
    # more forward foot placement survives slip. Verified-forward sign is preserved (scaling around
    # the mean can't flip direction). Re-run fk_foot_traj.py if changing. 1.0 = original reference.
    # 2026-07-15: swept 1.6 -> 1.5 -> 1.4 in the fk --loop GUI -- at 1.6 the legs lightly overlapped
    # (bigger sagittal excursion brings the swing leg near the stance leg); backed the stride off.
    ref_ankle_pushoff = 0.15  # (v7, 2026-07-15) late-stance ankle plantarflexion [rad], added as a
    # smooth raised-cosine bump on each ankle-pitch joint near ITS toe-off (left ~phase 0.47, right
    # ~phase 0.97). v6 proved swing amplification can't propel (it happens in the AIR); a push-off
    # fires while the foot is PLANTED, raking it further back/down -> real forward ground reaction if
    # imitated. Sign chosen by FK so the stance foot rakes MORE backward (-x) & toe drops (-z) at
    # toe-off. 0.0 = no push-off. FK-VERIFY sign after any change (sign errors have bitten us).
    ref_ankle_pushoff_width = 0.13  # half-width [gait phase] of the push-off bump window.
    ref_hip_yaw_amp = 0.15  # (v8, 2026-07-15) hip-yaw PELVIC-ROTATION amplitude [rad]. The raw
    # Walk_Forward reference has EXACTLY ZERO hip yaw (measured), so the pelvis never rotates -- user
    # saw the hips not moving. This adds an anti-phase sinusoid to the two thigh-yaw joints so each
    # hip yaws to carry its leg forward (pelvic rotation lengthens stride). Sign FK-checked. The
    # rew_hip_yaw penalty is re-referenced to this target (see env.py), so it still punishes splay
    # BEYOND the reference but no longer cancels the rotation. 0.0 = no yaw (old behaviour).

    # Path B residual action space (2026-07-16, HANDOFF §4). residual_mode=True changes the target
    # from `default + action_scale*action` to `default + amp_eff*ref(phase) + action_scale*action`:
    # zero action = track the (speed-scaled) reference exactly, so the policy only learns
    # corrections/stabilization instead of having to discover the whole ±0.9 rad knee swing through
    # Gaussian exploration. Motivation: the 2026-07-16 probe proved the PLANT tracks the full
    # reference easily (knee amp_ratio 0.95 at kd=0.05, zero torque saturation), so the v7/v9
    # static knee is a learning/landscape problem -- this removes it by construction. CHECKPOINT
    # SEMANTICS CHANGE: a policy trained in one mode is garbage in the other (its outputs mean
    # different targets) -- never --resume across a flip of this flag, and set False before
    # play.py-viewing any pre-residual checkpoint.
    residual_mode = True
    ref_amp_ramp_s = 1.0  # [s] amplitude ramp 0->amp after a NON-RSI reset: a fresh standing reset
    # would otherwise instantly command up to the full reference excursion at whatever phase the
    # clock holds -- a target step the 10-step termination grace won't survive. RSI resets skip the
    # ramp (they already start ON the reference at matching joint velocity). Stand-mode interplay
    # needs nothing extra: inside the stand deadband amp=0 and the phase clock is frozen, so the
    # feedforward vanishes and zero action = hold default, exactly right.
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


@configclass
class PlenIssacDistillEnvCfg(PlenIssacEnvCfg):
    """Phase 7 distillation env: identical physics/rewards/DR, plus the rolling proprio-history
    window the TCN student consumes (extra "student_history" obs key; teacher/critic obs
    unchanged). Registered under PLEN-Flat-Distill-v0 so PPO tasks keep zero history cost."""

    student_history_len = 50  # 0.5 s @ 100 Hz; must equal TCNStudentTeacherCfg.history_len

    # v2 distill fix (2026-07-18): pin commands at the teacher's earned equilibrium (v13 model_8400
    # settled ~0.89) and disable the adaptive curriculum entirely, instead of inheriting init=0.75
    # + letting it drift -- see cmd_curriculum_frozen's comment in the base cfg above.
    cmd_curriculum_init = 0.89
    cmd_curriculum_frozen = True


@configclass
class PlenIssacStudentFTEnvCfg(PlenIssacDistillEnvCfg):
    """Phase 8 PPO fine-tune env: identical to the distill env (history obs on, cmd_curriculum_init
    0.89 inherited). Registered under PLEN-Flat-StudentFT-v0.

    cmd_curriculum_frozen kept True (2026-07-19, post-mortem on the first 6000-iter FT run): letting
    it adapt let the task get EASIER in lockstep with the policy getting worse -- gait_imitation fell
    3.7->1.3 and contact_state 1.6->0.6 over the run while curriculum eased 0.92->0.61, masking a
    self-degrading policy behind a shrinking reward instead of exposing it (same failure shape as the
    teacher's v11 regression: "curriculum easing the task yet falls still increasing = policy
    self-degrading, not task-difficulty"). Freezing at the teacher's own equilibrium removes that
    confound so a regression shows up immediately instead of being cushioned by an easier task."""

    cmd_curriculum_frozen = True
