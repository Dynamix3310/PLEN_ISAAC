# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Track 2 env -- own copy of plen_issac's plen_issac_env.py (D1: full copy, not subclass, so the
two tracks are free to diverge). The main line is untouched by anything in this file.

2026-07-28, TRACK2_PLAN.md v2 Stage A2 -- THE PURGE. Deleted outright (not disabled): the
Walk_Forward keyframe reference table and `_sample_ref`, the residual action space, the gait phase
clock and its two observation slots, Reference State Initialization, the gait-imitation reward, the
reference-deviation termination, the reference-referenced joint-position and hip-yaw penalties, the
arm-posture reference penalty, and the whole `push_step` / recovery-forgiveness machinery. Anything
defined BY the clock went with it: `contact_state`, `swing_contact`, and the swing-gated
`feet_clearance` reward (Stage C re-targets foot lift without a phase). What remains is a plain
position-target policy: target = default pose + action_scale * action.

Consequences a reader will notice:
  * `_standing_mask` is gone; commands are simply whatever was sampled, deadband-free.
  * the anti-splay hip-yaw penalty is gone with the reference it was scored against. It removed a
    real exploit (the policy driving both hip yaws to +-90 deg to splay the feet into a line), so
    watch for that shape returning in the Stage D GUI verdict; if it does, re-add the penalty
    scored against the DEFAULT pose, not against a reference.
  * zero action now means "hold the default pose", not "track the reference exactly", so the smoke
    gate's open-loop rollout is a standing test now.
"""

from __future__ import annotations

import math
import torch
from collections.abc import Sequence

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.envs import DirectRLEnv
from isaaclab.sensors import ContactSensor, Imu
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane
from isaaclab.utils.math import sample_uniform

from ..plen_issac.actuators import apply_mg90s_proxy
from . import bench_sysid, capture_point
from .actuators_hifi import (
    apply_backlash_play,
    apply_mg90s_backlash,
    apply_mg90s_servo_loop,
    mg90s_physical_step,
    apply_zero_order_hold,
    quantize_targets,
)
from .plen_track2_env_cfg import (
    ARM_JOINT_NAMES,
    ARM_MIRROR_PAIRS,
    CTRL_JOINT_NAMES,
    LEG_JOINT_NAMES,
    SHOULDER_PITCH_JOINT_NAMES,
    PlenTrack2EnvCfg,
)


class PlenTrack2Env(DirectRLEnv):
    cfg: PlenTrack2EnvCfg

    def __init__(self, cfg: PlenTrack2EnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        # The action space is the 16 CONTROLLED joints, legs first then arms, in the frozen deploy
        # order. `find_joints` with preserve_order keeps our list order rather than the
        # articulation's internal order, so action[i] always means CTRL_JOINT_NAMES[i] on both
        # sides of the sim/deploy boundary. The two elbows are fixed joints in the URDF, so they
        # are not in this list and `find_joints` could not return them anyway.
        self._ctrl_dof_idx, _ctrl_names = self.robot.find_joints(CTRL_JOINT_NAMES, preserve_order=True)

        # T11 (2026-07-29): rewrite the position limits to the measured range of motion before
        # anything reads default_joint_pos or the limit buffers. The URDF is tighter than the
        # machine on all twelve leg joints -- the right knee by 0.67 rad and the right ankle roll by
        # 0.77 -- which both starves the policy and makes the bench's own step amplitudes
        # unreproducible in sim. Both tables are already intersected with what the DEPLOY PATH can
        # command, so neither hands the sim travel the robot could never be asked for. Anything
        # still in ROM_SIGN_UNVERIFIED is skipped whichever table is chosen. Per-joint values, so
        # match on the names find_joints RETURNS -- it does not promise the query order.
        if self.cfg.rom_limit_override is not None:
            _rom_all = {
                "suggested": bench_sysid.ROM_LIMIT_RAD,
                "reachable": bench_sysid.ROM_REACH_RAD,
            }[self.cfg.rom_limit_override]
            # never write a channel whose sign was taken by inspection, whichever table is chosen
            _rom = {k: v for k, v in _rom_all.items() if k not in bench_sysid.ROM_SIGN_UNVERIFIED}
            _rom_ids, _rom_names = self.robot.find_joints(list(_rom))
            _rom_lim = torch.tensor(
                [_rom[n] for n in _rom_names], device=self.device, dtype=torch.float32
            ).view(1, len(_rom_ids), 2).repeat(self.num_envs, 1, 1)
            self.robot.write_joint_position_limit_to_sim(_rom_lim, joint_ids=_rom_ids)
            print(f"[T2] rom_limit_override={self.cfg.rom_limit_override}: {len(_rom_ids)} "
                  f"joints -> T11 range-of-motion limits")

        # TRACK2_SIM2REAL.md 1c/1e: rewrite the hip-roll position limits before anything reads
        # default_joint_pos or the limit buffers. The USD's one-sided 0.15 rad abduction stop is a
        # modelling artifact (the real joints travel +-0.6 rad), and it is exactly the direction a
        # lateral catch-step needs. Applied here rather than in _setup_scene because the PhysX view
        # only exists after super().__init__ has run sim.reset(). Both joints get the same symmetric
        # pair, so find_joints' unordered return is harmless -- do NOT copy this pattern for
        # per-joint values without matching on the returned names.
        if self.cfg.hip_roll_limit_override is not None:
            _x = float(self.cfg.hip_roll_limit_override)
            _roll_ids, _roll_names = self.robot.find_joints(["l_hip_l_thigh", "r_hip_r_thigh"])
            _lim = torch.tensor([-_x, _x], device=self.device).view(1, 1, 2).repeat(
                self.num_envs, len(_roll_ids), 1
            )
            self.robot.write_joint_position_limit_to_sim(_lim, joint_ids=_roll_ids)
            print(f"[T2] hip_roll_limit_override: {_roll_names} -> ({-_x:+.3f}, {_x:+.3f}) rad")

        self._default_ctrl_joint_pos = self.robot.data.default_joint_pos[:, self._ctrl_dof_idx].clone()
        self._n_leg = len(LEG_JOINT_NAMES)
        self._n_arm = len(ARM_JOINT_NAMES)
        # legs occupy [0:12] of every 16-wide vector by construction of CTRL_JOINT_NAMES, so the
        # leg-only consumers just slice.
        self._leg_slice = slice(0, self._n_leg)
        self._arm_slice = slice(self._n_leg, self._n_leg + self._n_arm)
        # kept for the leg-only code paths (part of the joint-list plumbing / order contract)
        self._leg_dof_idx = self._ctrl_dof_idx[: self._n_leg]
        # per-joint action authority: legs 0.25 rad, arms 0.15 rad. Shape (1, 16) so it broadcasts
        # over the env batch.
        self._action_scale_vec = torch.cat(
            (
                torch.full((self._n_leg,), self.cfg.action_scale, device=self.device),
                torch.full((self._n_arm,), self.cfg.action_scale_arms, device=self.device),
            )
        ).unsqueeze(0)
        # Indices of the two shoulder-PITCH joints within the 16-wide controlled vector, for the
        # arm-swing amplitude telemetry (D12's naturalness gate reads it).
        self._shoulder_pitch_local = torch.tensor(
            [_ctrl_names.index(n) for n in SHOULDER_PITCH_JOINT_NAMES],
            dtype=torch.long, device=self.device,
        )
        # Mirror pairs for the arm-symmetry reward and its telemetry, resolved by NAME into the
        # 16-wide controlled vector. `_arm_mirror_sign` is the s of `q_r + s*q_l = 0` (see
        # ARM_MIRROR_PAIRS): the two shoulder axes are anti-mirrored in the URDF, so a symmetric
        # pose is an ANTISYMMETRIC command pair, exactly as with the hip rolls.
        self._arm_mirror_r = torch.tensor(
            [_ctrl_names.index(r) for r, _, _ in ARM_MIRROR_PAIRS], dtype=torch.long, device=self.device
        )
        self._arm_mirror_l = torch.tensor(
            [_ctrl_names.index(l) for _, l, _ in ARM_MIRROR_PAIRS], dtype=torch.long, device=self.device
        )
        self._arm_mirror_sign = torch.tensor(
            [s for _, _, s in ARM_MIRROR_PAIRS], dtype=torch.float, device=self.device
        )

        self._torso_body_id, _ = self.contact_sensor.find_bodies("torso")
        l_foot_id, _ = self.contact_sensor.find_bodies("l_foot")
        r_foot_id, _ = self.contact_sensor.find_bodies("r_foot")
        self._feet_body_ids = l_foot_id + r_foot_id  # [l_foot_id, r_foot_id], order matters (see _get_observations)

        # separate index space from the contact sensor -- these index into robot.data.body_* arrays
        # (articulation body order), not the contact sensor's own body order.
        l_foot_rid, _ = self.robot.find_bodies("l_foot")
        r_foot_rid, _ = self.robot.find_bodies("r_foot")
        self._feet_body_ids_robot = l_foot_rid + r_foot_rid  # [l_foot, r_foot]
        l_knee_rid, _ = self.robot.find_bodies("l_knee")
        r_knee_rid, _ = self.robot.find_bodies("r_knee")
        self._knee_body_ids_robot = l_knee_rid + r_knee_rid  # [l_knee, r_knee]
        self._torso_body_id_robot, _ = self.robot.find_bodies("torso")

        # -- Stage C capture point. Both of these are loop-invariant, so they are built once.
        self._cp_dirs = capture_point.support_directions(
            self.cfg.capture_point_n_dirs, self.device, torch.float32
        )
        # Per foot, in _feet_body_ids_robot order ([l_foot, r_foot]). The two sole boxes are NOT at
        # the same place in their own link frames -- they are mirrored in x, because the two ankle
        # joints hand their child link different frame conventions. Taking one for both puts the
        # right foot's support region 18.5 mm off. Keyed by name so the order cannot silently rot.
        # SOLE GEOMETRY, cfg-overridable since 2026-09-07. `sole_extra_back_m` lengthens the sole
        # rectangle toward the robot's REAR -- in BOTH foot link frames +y maps to world -x, which
        # was checked against the FK rather than assumed. Default 0.0 reproduces the module
        # constants exactly, so every task and checkpoint that predates the knob is untouched.
        #
        # Why the rear: the wide stance widened the LATERAL support 91.9 -> 160.8 mm and could not
        # touch the fore-aft depth, which is the 62.9 mm sole length. With the CoM 9.76 mm BEHIND
        # the sole centre the backward margin is only 21.6 mm against 41.2 forward, so backward is
        # the direction that runs out first -- 0.189 m/s absorbed without a step, against 0.702
        # sideways. Adding the length at the back attacks the worst direction for the least metal.
        _extra = float(getattr(cfg, "sole_extra_back_m", 0.0))
        self._cp_sole_centers = [
            (c[0], c[1] + 0.5 * _extra, c[2])
            for c in (capture_point.SOLE_CENTER_B[name] for name in ("l_foot", "r_foot"))
        ]
        self._cp_sole_half_extent = (
            capture_point.SOLE_HALF_EXTENT[0],
            capture_point.SOLE_HALF_EXTENT[1] + 0.5 * _extra,
        )
        # 2026-12-02 quasi-static: the real robot stands on ~3/8 of each sole, so the full-sole polygon
        # overstates support. Shrink both half-extents about the sole centre. 1.0 = unchanged.
        _shr = float(getattr(cfg, "capture_point_sole_shrink", 1.0))
        self._cp_sole_half_extent = (self._cp_sole_half_extent[0] * _shr, self._cp_sole_half_extent[1] * _shr)

        self._actions = torch.zeros(self.num_envs, self.cfg.action_space, device=self.device)
        self._previous_actions = torch.zeros(self.num_envs, self.cfg.action_space, device=self.device)
        self._previous_previous_actions = torch.zeros(self.num_envs, self.cfg.action_space, device=self.device)
        # a(t): raw-scaled policy target, set once per decimated (100 Hz) policy step. All three
        # actuator-pipeline buffers are 16-wide -- the delay/EMA/backlash stages are shape-generic,
        # so the arms ride the identical path as the legs (D3).
        self._target_joint_pos = self._default_ctrl_joint_pos.clone()
        # q_cmd(t): EMA-filtered PD target, updated every physics substep (1000 Hz) -- paper eq. 1
        self._processed_joint_pos = self._default_ctrl_joint_pos.clone()
        # MG90S proxy's own held internal reference (backlash+slew-limited version of q_cmd(t)) --
        # this is what actually reaches set_joint_position_target.
        self._servo_target = self._default_ctrl_joint_pos.clone()

        # velocity commands (vx, vy, wz)
        self._commands = torch.zeros(self.num_envs, 3, device=self.device)
        # per-env command-curriculum scale in [cmd_curriculum_min, 1.0]; see _reset_idx
        self._cmd_scale = torch.full(
            (self.num_envs,), self.cfg.cmd_curriculum_init, device=self.device
        )
        # Track 4 gait clock (cfg.gait_clock_period_s > 0); inert otherwise.
        self._gait_phase = torch.zeros(self.num_envs, device=self.device)
        self._stand_env = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        # 2026-12-01 stand-then-walk (cfg.walk_start_frac): per-env held walk command and the policy
        # steps left until it is released (-1 = none pending).
        self._walk_cmd_hold = torch.zeros(self.num_envs, 3, device=self.device)
        self._walk_start_left = torch.full((self.num_envs,), -1, dtype=torch.long, device=self.device)
        # Track 4 slow (2026-11-17, all opt-in): per-env clock period (drawn from
        # cfg.gait_clock_period_range when set), per-env servo ZERO error added to the target
        # (cfg.joint_zero_bias_deg) and a per-env torso-IMU mount misalignment applied to what the
        # policy reads (cfg.imu_mount_bias_deg). With the cfg fields absent all three are inert.
        self._gait_period_s = torch.full(
            (self.num_envs,), max(float(self.cfg.gait_clock_period_s), 1.0e-6), device=self.device
        )
        self._zero_bias = None
        self._imu_mount_R = None
        # Track 4 slow32 (opt-in, cfg.foot_imu_corrupt): per-foot fault state, see _corrupt_foot_imu
        self._fimu_scale = torch.zeros(self.num_envs, 2, device=self.device)
        self._fimu_freeze = torch.zeros(self.num_envs, 2, dtype=torch.long, device=self.device)
        self._fimu_hold = torch.zeros(self.num_envs, 2, 6, device=self.device)

        # Student proprio-history window (N, H, 62), newest frame last; zeroed on reset. Only
        # allocated when distillation asks for it (cfg.student_history_len > 0) -- PPO runs carry
        # no cost. Emitted flattened as the "student_history" obs key in _get_observations.
        if self.cfg.student_history_len > 0:
            self._student_obs_history = torch.zeros(
                self.num_envs,
                self.cfg.student_history_len,
                self.cfg.observation_space,
                device=self.device,
            )

        # 2026-11-27 actor history / oracle / critic delay info (all opt-in, see the cfg fields).
        # The window is allocated lazily at the first observation (frame width = proprio width).
        self._actor_hist = None
        self._actor_hist_len = int(getattr(self.cfg, "actor_history_len", 0))
        self._actor_oracle = bool(getattr(self.cfg, "actor_oracle", False))
        self._critic_delay_info = bool(getattr(self.cfg, "critic_delay_info", False))
        if self._actor_hist_len > 1 or self._actor_oracle or self._critic_delay_info:
            from . import symmetry as _sym

            _H = max(1, self._actor_hist_len)
            _sym.register_layout(*_sym.stacked_layout(_H, ("joint16",) * 3 + ("scalar",) if self._actor_oracle else ()))
            if self._critic_delay_info:
                _sym.register_layout(*_sym.critic_layout(("joint16", "scalar")))

        self._tilt_cos_threshold = math.cos(math.radians(self.cfg.max_tilt_deg))

        # -- Stage B: the IMU sensor model --
        # Isaac reports `lin_acc_b` as a 1 ms velocity difference, which spans -80.5..125.1 m/s^2
        # where the robot spans 8.84..11.98, and the sim's right-foot y axis reaches 1513 m/s^2
        # (217 g) on a sensor that physically saturates at 2 g. The robot's MPU6050s low-pass at
        # 44 Hz internally and then rail at their configured range, so the sim must do both or the
        # policy trains on an accelerometer that cannot exist. The filter runs at the SUBSTEP rate
        # (1 kHz, in _apply_action) because that is where the raw signal lives; the clip is applied
        # where the observation is read.
        self._imu_lp_alpha = (
            math.exp(-2.0 * math.pi * self.cfg.imu_lowpass_hz * self.physics_dt)
            if self.cfg.imu_lowpass_hz > 0.0
            else 0.0
        )
        # [torso, l_foot, r_foot] filter state, seeded from the sensors at each reset.
        self._imu_accel_lp = torch.zeros(self.num_envs, 3, 3, device=self.device)
        self._imu_lp_primed = False

        # per-env sensor bias (Table IV) -- sampled once per episode reset, held fixed for the
        # episode (unlike Table II's per-step noise, added directly in _get_observations).
        self._encoder_bias = torch.zeros(self.num_envs, len(CTRL_JOINT_NAMES), device=self.device)
        self._imu_accel_bias = torch.zeros(self.num_envs, 3, 3, device=self.device)  # [torso, l_foot, r_foot]
        self._imu_gyro_bias = torch.zeros(self.num_envs, 3, 3, device=self.device)

        # system delay (Table IV): per-env random delay in physics substeps (sim runs at 1000 Hz,
        # so 1 substep = 1 ms), applied to the target joint position signal before the EMA filter.
        self._delay_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        max_delay = self.cfg.system_delay_max_steps
        self._delay_buffer = self._default_ctrl_joint_pos.unsqueeze(1).repeat(1, max_delay + 1, 1)

        # -- Stage B: per-joint servo centres, measured. `bench_sysid.BENCH` holds each joint's own
        # dead time / loaded speed / backlash, because these are FIXED INDIVIDUAL DIFFERENCES: the
        # right hip roll is always the slowest (4.45 rad/s) and loosest (0.0547 rad) one, on every
        # sweep. Drawing them from one shared distribution, as the old model did, made that
        # unlearnable. Shape (1, J) so it broadcasts, and the per-env draw in _reset_idx spreads
        # around each joint's own centre rather than around a global mean.
        _names = list(CTRL_JOINT_NAMES)
        # `_bench_names` is the name each joint uses to LOOK ITSELF UP in the bench tables. It is
        # `_names` unless `swap_hip_roll_bench` is set, in which case the two hip rolls trade
        # measured identities -- gain, pure delay, slew cap, servo deadband and gear lash.
        #
        # 2026-08-07, the decisive test for the operator's 「站立時身體會往右邊歪」. The bench says
        # the right hip roll is the weaker lateral actuator (FREQ_FIT gain 24.2 against the left's
        # 37.5, i.e. 65 %, plus 2.5 ms more pure delay and a 25 % wider deadband), and the
        # hypothesis is that the lean is the policy correctly compensating for it. Swap the two and
        # retrain: if the lean FLIPS to the left, the bench asymmetry is the cause and the lean
        # transfers to the robot; if it does not, the asymmetry is elsewhere (URDF, ROM limits) and
        # has to be found before deployment, because P9 measured these servos 1.68-1.95x worse
        # weight-bearing than hung and a policy that permanently loads one leg is a hardware risk.
        #
        # The handoff names `FREQ_FIT` specifically. This swaps the joint's WHOLE bench identity
        # instead, because a FREQ_FIT-only swap that failed to flip the lean would not be decisive:
        # the deadband (0.0185 right against 0.0148 left) and the slew cap (7.35 against 6.06) are
        # asymmetric too, and would still be sitting there unswapped as an untested explanation.
        # One flag, one question: "is the bench-measured hip-roll asymmetry the cause?"
        #
        # NOT swapped, deliberately: anything that is not a per-joint bench measurement -- the URDF,
        # the joint limits, the ROM table, the arm chain. Those are the alternative hypothesis.
        _bench_names = list(_names)
        if getattr(self.cfg, "swap_hip_roll_bench", False):
            _i, _j = _names.index("l_hip_l_thigh"), _names.index("r_hip_r_thigh")
            _bench_names[_i], _bench_names[_j] = _names[_j], _names[_i]
            print("[T2] swap_hip_roll_bench: l_hip_l_thigh <-> r_hip_r_thigh take each other's "
                  "measured gain, dead time, slew cap, deadband and lash.")
        # 2026-08-10. `swap_hip_roll_bench` answers "does the HANDEDNESS matter"; it cannot separate
        # that from "does ANY change to the pair matter", because a swap moves both joints at once.
        # This adds the third arm: give BOTH hip rolls the SAME measured identity, so the pair is
        # symmetric and the only question left is which identity. `both_left` is the strong one
        # (FREQ_FIT gain 37.5, slew 6.06 rad/s), `both_right` the weak one (24.2, 4.45).
        #
        # Read with getattr and defaulting to "", so every cfg that predates this is unchanged --
        # and it is deliberately NOT folded into `swap_hip_roll_bench`, which stays a bool so the
        # 2026-08-07 experiment remains reproducible by its own name.
        _hr_mode = str(getattr(self.cfg, "hip_roll_bench_mode", "") or "")
        if _hr_mode in ("both_left", "both_right"):
            _i, _j = _names.index("l_hip_l_thigh"), _names.index("r_hip_r_thigh")
            _src = _names[_i] if _hr_mode == "both_left" else _names[_j]
            _bench_names[_i] = _bench_names[_j] = _src
            print(f"[T2] hip_roll_bench_mode={_hr_mode}: BOTH hip rolls take {_src}'s measured "
                  "gain, dead time, slew cap, deadband and lash.")
        elif _hr_mode:
            raise ValueError(
                f"hip_roll_bench_mode={_hr_mode!r} is not one of '', 'both_left', 'both_right'"
            )
        # `max_speed_rad_s` is applied as a HARD SLEW CAP, so it must be fitted where a cap BINDS --
        # at the largest amplitude the bench ran. `BENCH[...].loaded_speed_rad_s` is a median over
        # all four amplitudes, and the robot's traverse rate rises 3-5x across them, so that median
        # reports each joint's own trace mix rather than any cap: it pinned `l_hip_l_thigh` at 3.90
        # where the machine demonstrably does 6.06. Operator decision, 2026-08-05; the reasoning and
        # the per-amplitude evidence are in `bench_sysid.STEP_SPEED_BY_AMP_RAD_S`.
        self._bench_speed = torch.tensor(
            bench_sysid.adopted_speed_vector(_bench_names), device=self.device
        ).unsqueeze(0)
        self._bench_backlash = torch.tensor(
            bench_sysid.joint_vector(_bench_names, "backlash_rad"), device=self.device
        ).unsqueeze(0)
        self._bench_spread = torch.tensor(
            bench_sysid.spread_vector(_names), device=self.device
        ).unsqueeze(0)

        # T2-P2 (D6) + Stage B: high-fidelity MG90S command path. Allocated only when the flag is
        # on, so the plain config keeps its exact buffer set and its exact behavior.
        if self.cfg.mg90s_hifi:
            # the servo's own input register: the last command its PWM frame actually latched
            self._zoh_target = self._default_ctrl_joint_pos.clone()
            # per-env phase of that frame relative to the policy clock, in policy steps. Without
            # the offset every env in the batch would latch on the same steps, turning a
            # per-servo timing artifact into one global beat the policy could just learn around.
            self._zoh_offset = torch.randint(
                0, max(self.cfg.hifi.zoh_period_steps, 1), (self.num_envs,), device=self.device
            )
            # Stage B: per-env AND per-joint gearbox slop and loaded speed, drawn around EACH
            # JOINT'S OWN measured centre (was: one scalar deadband for every joint, scaled per
            # env). Shape (N, J).
            self._deadband_rad = self._bench_backlash.repeat(self.num_envs, 1)
            # output-side play (off by default); per env so a probe can compare settings side by side
            self._output_play = torch.full(
                (self.num_envs, 1), float(self.cfg.hifi.output_play_rad), device=self.device
            )
            self._servo_speed = self._bench_speed.repeat(self.num_envs, 1)
            # Stage B: the transport DROP-OUT process. `_dropout_left > 0` means the frames the host
            # is sending are not arriving, so the servo keeps holding its last latched command --
            # which is what the robot's 74-111 ms latency spikes actually are. Modelled here rather
            # than as a longer delay because the two are behaviourally different: a longer pipe
            # still delivers every command, a dropped frame never does.
            self._dropout_left = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

            # -- the servo's own closed loop (Stage B) --
            # Per-joint dead time is the measured command-to-motion latency MINUS the latency of the
            # BENCH RIG that measured it -- not minus the deployment transport delay, which is a
            # different path the bench never went through. Getting that wrong (it subtracted the
            # 26-42 ms transport midpoint until 2026-07-29) floored half the joints at zero servo
            # dead time once the re-measured values came in at 25-62 ms. See
            # `bench_sysid.BENCH_RIG_LATENCY_S`. The deployment transport is added SEPARATELY by the
            # delay ring buffer, which is correct: on the robot the walk downlink really does stack
            # on top of the servo's own dead time.
            #
            # **UNIFORM since 2026-07-30.** Every joint gets the MEDIAN dead time, not its own. The
            # per-joint spread (25.5-62.2 ms) does not survive re-measurement: the same two hip rolls
            # moved -51 and -59 ms between the 2026-07-26 and 2026-07-29 sweeps OF THE SAME MACHINE
            # and their ordering inverted, and the report's own variance decomposition says per-joint
            # lag identity is not separable from repeat noise. Modelling it per joint is modelling
            # that noise. Set `hifi.servo_dead_time_uniform = False` to go back to per-joint values.
            # 2026-08-06: the uniform value above is superseded by `bench_sysid.FREQ_FIT`, which
            # fits the gain and the pure delay TOGETHER to the robot's own 0.3-4.0 Hz sweep. The
            # objection that killed per-joint dead time in July was that the STEP-derived values
            # were not repeatable; these are not step-derived, they come from eight frequencies
            # fitted jointly, and they run 17.0-37.5 ms against the uniform 38.6. Set
            # `hifi.servo_dead_time_uniform = True` AND clear FREQ_FIT to go back.
            _dead_src = [
                bench_sysid.FREQ_FIT[n][1] * 1e-3 if n in bench_sysid.FREQ_FIT
                else (bench_sysid.MEDIAN_DEAD_TIME_S if self.cfg.hifi.servo_dead_time_uniform
                      else bench_sysid.BENCH[n].dead_time_s)
                for n in _bench_names
            ]
            _servo_dead = torch.tensor(
                _dead_src, device=self.device
            ).unsqueeze(0) - bench_sysid.BENCH_RIG_LATENCY_S
            _servo_dead = _servo_dead * float(getattr(self.cfg.hifi, "servo_dead_time_scale", 1.0))
            self._servo_dead_steps = torch.clamp(
                torch.round(_servo_dead / self.physics_dt).long(),
                min=int(round(self.cfg.hifi.servo_dead_time_floor_s / self.physics_dt)),
            )
            # The FEEDBACK path is staler than the command path, and by a separate amount: the
            # command dead time says when the motor started, while the feedback lag says how old the
            # potentiometer reading driving the error amplifier is, and it is what sets the
            # overshoot. **MEASURED per joint on 2026-07-29** (it was fitted until then): the P2 sine
            # sweep gives the TOTAL command-to-response lag from its phase slope with no fitting, and
            # subtracting the step's own dead time leaves the feedback share.
            # INDEPENDENT of the command dead time, in seconds. Tying it to the dead time (the
            # first attempt) forced every slow joint to overshoot hugely -- `l_shin_l_ankle` read
            # pos/cmd 2.10 against a measured 1.17 -- because a 96 ms latency joint was given 96 ms
            # of feedback staleness by construction. They are separate physical quantities and the
            # bench measured only the first.
            # NOT dead_steps + lag. The command dead time is INPUT-side -- it is how long before the
            # motor starts -- so putting it in the feedback path too gave every slow joint a floor of
            # overshoot it could never come down from (`l_shin_l_ankle` read pos/cmd 2.10 against a
            # measured 1.17 even at zero extra lag, because its 62 ms of command latency was also
            # 62 ms of feedback staleness). The feedback lag is its own quantity, fitted per joint.
            # scaled by `bench_sysid.FEEDBACK_LAG_SCALE`, which is 0.0 since 2026-08-06: the fitted
            # lag double-counted the servo loop's own first-order phase. Full reasoning, and the
            # measurements that decided it, are on that constant.
            self._servo_fb_steps = torch.round(
                torch.tensor(
                    bench_sysid.joint_vector(_bench_names, "feedback_lag_s"), device=self.device
                ).unsqueeze(0) * bench_sysid.FEEDBACK_LAG_SCALE / self.physics_dt
            ).long()
            _depth = int(max(self._servo_dead_steps.max().item(), self._servo_fb_steps.max().item()))
            # ring buffers for what the loop SEES: its own command, and the joint's own position.
            # Newest sample is written at index -1.
            self._servo_cmd_hist = self._default_ctrl_joint_pos.unsqueeze(1).repeat(1, _depth + 1, 1)
            self._servo_pos_hist = self._servo_cmd_hist.clone()
            # per-env, per-joint gather indices into those buffers
            self._servo_dead_idx = (_depth - self._servo_dead_steps).repeat(self.num_envs, 1)
            self._servo_fb_idx = (_depth - self._servo_fb_steps).repeat(self.num_envs, 1)
            # Per joint where `bench_sysid.SERVO_GAIN` overrides -- the two hip rolls, whose closed
            # loop is measurably slower than the rest (see that table's docstring). Everything else
            # takes the global value.
            # 2026-08-06: `FREQ_FIT` supplies the gain for the ten instrumented joints, fitted in
            # the SAME least squares as their dead time above -- the two are not independent, and
            # applying one without the other leaves a false delay for the gain to compensate.
            # `SERVO_GAIN` is the manual override on top; the six uninstrumented joints take the
            # global.
            self._servo_gain = torch.tensor(
                [bench_sysid.SERVO_GAIN.get(
                    n, bench_sysid.FREQ_FIT[n][0] if n in bench_sysid.FREQ_FIT
                    else float(self.cfg.hifi.servo_gain))
                 for n in _bench_names],
                device=self.device,
            ).unsqueeze(0).repeat(self.num_envs, 1)
            # The servo's OWN position deadband, PER JOINT and measured (2026-07-29, P4 staircase,
            # corrected for the half-lash bias the load-side potentiometer adds). It was one global
            # 0.017 rad datasheet assumption; the measured values run 0.0045-0.0185 with a median of
            # 0.0120. This is the term that decides whether the loop limit-cycles at rest, and the
            # robot's 30 s stationary hold says it must not (bench_sysid.REST_BAND_RAD).
            self._servo_err_deadband = torch.tensor(
                bench_sysid.joint_vector(_bench_names, "servo_deadband_rad"), device=self.device
            ).unsqueeze(0)
            self._servo_err_deadband = self._servo_err_deadband * float(getattr(self.cfg.hifi, "servo_err_deadband_scale", 1.0))
            # The loop's own reference, MOTOR side of the gear lash. It must be a separate state
            # from `_servo_target` (the OUTPUT side, after the play operator): feeding the loop its
            # own post-lash output deadlocks the chain -- the output cannot move until the reference
            # has advanced past the deadband, and the reference cannot advance because it is
            # re-derived from the stalled output every substep. The first two Stage B gate runs
            # measured exactly that: pos span 0.000 on all sixteen joints.
            self._servo_ref = self._default_ctrl_joint_pos.clone()
            # The loop's VELOCITY state, needed only by the acceleration bound (see
            # `actuators_hifi.servo_accel_rad_s2`). Held here rather than inside the loop function
            # so the loop stays a pure step and this stays a normal per-env state that `_reset_idx`
            # can zero along with `_servo_ref`.
            self._servo_rate = torch.zeros_like(self._servo_ref)
            # per-env so the gate can sweep it. DISABLED is stored as +inf rather than 0 so the
            # bound is always applied unconditionally -- an infinite step makes the clamp a no-op,
            # which keeps the substep loop branch-free and avoids a per-step device sync to ask
            # whether any env has it switched on.
            _accel = float(self.cfg.hifi.servo_accel_rad_s2)
            self._servo_accel = torch.full(
                (self.num_envs, 1), _accel if _accel > 0.0 else float("inf"), device=self.device
            )
            # "physical" servo model state (actuators_hifi.mg90s_physical_step): rotor angle and
            # speed referred to the output, and the control IC's held duty. Unused by "loop".
            self._phys = self.cfg.hifi.servo_model == "physical"
            self._m_theta = self._default_ctrl_joint_pos.clone()
            self._m_omega = torch.zeros_like(self._m_theta)
            self._m_duty = torch.zeros_like(self._m_theta)
            self._phys_substep = 0
            # per-env proportional band (hifi.phys_pband_range_rad), resampled every reset
            self._phys_pband = torch.full((self.num_envs, 1), float(self.cfg.hifi.phys_pband_rad), device=self.device)
            self._phys_kv = torch.full((self.num_envs, 1), float(self.cfg.hifi.phys_vel_feedback_s), device=self.device)
            self._phys_w0s = torch.ones((self.num_envs, 1), device=self.device)

        # privileged-obs tracking buffers written by the custom EventCfg terms in mdp/events.py
        # (see plen_track2_env_cfg.py). "reset"-mode events (com_displacement, physics_material)
        # already fired during the implicit reset inside super().__init__() above and lazily
        # created+populated these via mdp/events.py's _ensure_buffer -- so only fall back to zeros
        # here if that somehow didn't happen (must NOT unconditionally overwrite, or we'd clobber
        # real sampled values with zeros). "interval"-mode events (push_robot) do NOT fire during
        # that implicit reset, so _push_force_b/_push_torque_b genuinely need the zero fallback.
        for _name, _width in (
            ("_com_displacement", 3), ("_friction_coeff", 1), ("_restitution_coeff", 1),
            ("_push_force_b", 3), ("_push_torque_b", 3),
        ):
            if not hasattr(self, _name):
                setattr(self, _name, torch.zeros(self.num_envs, _width, device=self.device))

        # Per-env countdown of the post-impulse window. Its ONLY remaining job is the privileged
        # push observation: while > 0 the `_push_force_b` slot reports the applied dv, and when it
        # hits 0 the slot is zeroed so the critic stops seeing a disturbance that has ended. The
        # reward/termination "forgiveness" this counter used to gate was deleted in Stage A2.
        self._push_window_left = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

        # low-frequency lateral-tilt state for the lean-bias reward (see _get_rewards)
        self._grav_y_ema = torch.zeros(self.num_envs, device=self.device)
        self._grav_x_ema = torch.zeros(self.num_envs, device=self.device)  # pitch twin, rew_lean_bias_x
        # low-frequency per-PAIR arm mirror mismatch, for `rew_arm_symmetry_bias` (see _get_rewards)
        self._arm_mismatch_ema = torch.zeros(self.num_envs, len(ARM_MIRROR_PAIRS), device=self.device)
        # control steps left in which the instantaneous arm terms are waived after an impulse (`arm_push_relax_s`)
        self._arm_relax_left = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        # seconds the capture point has stayed INSIDE the support polygon, for `rew_step_chatter`
        # (see _get_rewards). Starts at 0 so the first moments of an episode are never charged.
        self._cp_calm_s = torch.zeros(self.num_envs, device=self.device)
        # low-passed dist(xi, S); the raw signal flickers with the sole-edge contact (see _get_rewards)
        self._cp_dist_ema = torch.zeros(self.num_envs, device=self.device)
        # optional low-pass on the ankle-minus-hip roll error, for `rew_ankle_hip_flat`
        self._ah_err_ema = torch.zeros(self.num_envs, 2, device=self.device)
        # roll-joint indices, right then left, matching `_feet_body_ids_robot`'s order
        self._hip_roll_ids = [self.robot.find_joints(n)[0][0] for n in ("r_hip_r_thigh", "l_hip_l_thigh")]
        self._ankle_roll_ids = [self.robot.find_joints(n)[0][0] for n in ("r_ankle_r_foot", "l_ankle_l_foot")]
        self._push_curriculum_scale = float(self.cfg.push_curriculum_start)

        self._episode_sums = {
            key: torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
            for key in [
                "alive", "forward_progress", "foot_placement",
                "lin_vel_tracking", "ang_vel_tracking", "base_rotation", "base_height", "lean_bias", "lean_bias_x",
                "step_chatter", "foot_flat", "ankle_hip_flat",
                "lin_vel_penalty", "ang_vel_penalty", "feet_air_time", "capture_point",
                "stance_feet_slip", "feet_distance", "knee_distance",
                "foot_knee_distance", "joint_velocities", "joint_accelerations",
                "joint_torques", "action_rate", "action_smoothness", "termination",
                "arm_default_pose", "arm_symmetry", "arm_symmetry_bias",
                "arm_swing_abs", "cp_dist_abs", "arm_dev_abs", "arm_asym_abs", "arm_asym_slow", "arm_asym_calm",
                # gait telemetry, NOT rewards -- "is it stepping or is it frozen?"
                "gait_contact", "gait_swing_height", "swing_scuff", "swing_sole_clear_mm",
                "n_touchdown", "single_support_s", "no_contact_s",
                "n_touchdown_calm", "calm_s", "foot_tilt_abs", "ankle_hip_err_abs",
            ]
        }

    def _setup_scene(self):
        self.robot = Articulation(self.cfg.robot_cfg)
        self.scene.articulations["robot"] = self.robot

        self.contact_sensor = ContactSensor(self.cfg.contact_sensor)
        self.scene.sensors["contact_sensor"] = self.contact_sensor

        self.imu_torso = Imu(self.cfg.imu_torso)
        self.scene.sensors["imu_torso"] = self.imu_torso
        self.imu_l_foot = Imu(self.cfg.imu_l_foot)
        self.scene.sensors["imu_l_foot"] = self.imu_l_foot
        self.imu_r_foot = Imu(self.cfg.imu_r_foot)
        self.scene.sensors["imu_r_foot"] = self.imu_r_foot

        spawn_ground_plane(prim_path="/World/ground", cfg=GroundPlaneCfg())
        self.scene.clone_environments(copy_from_source=False)
        # we need to explicitly filter collisions for CPU simulation (per NOTES_INSTALL.md: CPU/
        # non-GPU sim does not auto-enable cross-env collision filtering)
        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=[])

        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

    def _update_push_vis(self) -> None:
        """`push_debug_vis`: red arrow ending at the torso along each impulse's dv, for the GUI.

        Runs before the window is aged, so `_push_window_left == push_recovery_window_steps` marks an
        impulse applied by the event manager since the previous control step. Primitive shapes, not
        the Nucleus arrow USD, so it works offline.
        """
        if not hasattr(self, "_push_vis"):
            from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg

            red = sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 0.0))
            self._push_vis = VisualizationMarkers(VisualizationMarkersCfg(
                prim_path="/Visuals/PushArrow",
                markers={
                    "shaft": sim_utils.CuboidCfg(size=(1.0, 0.012, 0.012), visual_material=red),
                    "head": sim_utils.ConeCfg(radius=0.022, height=0.045, axis="X", visual_material=red),
                },
            ))
            self._push_vis_dv = torch.zeros(self.num_envs, 3, device=self.device)
            self._push_vis_left = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
            self._push_vis_torso = self.robot.find_bodies("torso")[0][0]

        new = self._push_window_left == int(self.cfg.push_recovery_window_steps)
        if new.any():
            self._push_vis_dv[new] = self._push_force_b[new]
            self._push_vis_left[new] = int(self.cfg.push_vis_steps)
            for i in new.nonzero().flatten().tolist()[:4]:
                dx, dy = self._push_vis_dv[i, 0].item(), self._push_vis_dv[i, 1].item()
                ang = math.degrees(math.atan2(dy, dx))
                print(f"[PUSH] env {i}: |dv| {math.hypot(dx, dy):.3f} m/s  dir {ang:+5.0f} deg "
                      f"(0 = forward +x, +90 = robot's left)  scale {self._push_curriculum_scale:.2f}")

        shown = self._push_vis_left > 0
        self._push_vis_left = torch.clamp(self._push_vis_left - 1, min=0)
        dv = self._push_vis_dv[:, :2]
        mag = torch.linalg.norm(dv, dim=1).clamp(min=1e-6)
        u = torch.zeros(self.num_envs, 3, device=self.device)
        u[:, :2] = dv / mag.unsqueeze(1)
        length = (mag * float(self.cfg.push_vis_m_per_mps)).clamp(min=0.03)
        tip = self.robot.data.body_pos_w[:, self._push_vis_torso].clone()
        tip = tip - u * 0.04  # stop just short of the torso surface
        tail = tip - u * length.unsqueeze(1)
        yaw = torch.atan2(u[:, 1], u[:, 0])
        quat = torch.stack(
            (torch.cos(yaw / 2), torch.zeros_like(yaw), torch.zeros_like(yaw), torch.sin(yaw / 2)), dim=1
        )
        hide = torch.tensor([0.0, 0.0, -10.0], device=self.device)
        shaft_pos = torch.where(shown.unsqueeze(1), (tip + tail) / 2, hide)
        head_pos = torch.where(shown.unsqueeze(1), tip, hide)
        ones = torch.ones_like(length)
        shaft_scale = torch.stack((length, ones, ones), dim=1)
        self._push_vis.visualize(
            translations=torch.cat((shaft_pos, head_pos)),
            orientations=torch.cat((quat, quat)),
            scales=torch.cat((shaft_scale, torch.ones(self.num_envs, 3, device=self.device))),
            marker_indices=torch.cat((torch.zeros_like(self._push_vis_left), torch.ones_like(self._push_vis_left))),
        )

    def _tick_push_windows(self) -> None:
        """Age the post-impulse windows, retire finished disturbances, advance the curriculum.

        Called once per control step. An env whose window just expired has its privileged push obs
        zeroed -- keeping the 3-wide slot alive but honest, which is what lets the impulse reuse the
        old persistent-force slots with no dim change.

        Also advances the impulse-magnitude curriculum from `push_curriculum_start` to 1.0 over
        `push_curriculum_iters` POLICY ITERATIONS, so early training is not spent under a shove it
        cannot yet answer.
        """
        if self.cfg.push_debug_vis:
            self._update_push_vis()
        # arm-penalty waiver: restart on a fresh impulse (same detection as `_update_push_vis`), then age
        relax_steps = int(round(float(self.cfg.arm_push_relax_s) / float(self.step_dt)))
        if relax_steps > 0:
            self._arm_relax_left = torch.clamp(self._arm_relax_left - 1, min=0)
            fresh = self._push_window_left == int(self.cfg.push_recovery_window_steps)
            self._arm_relax_left[fresh] = relax_steps
        active = self._push_window_left > 0
        self._push_window_left = torch.clamp(self._push_window_left - 1, min=0)
        just_expired = active & (self._push_window_left == 0)
        if just_expired.any():
            self._push_force_b[just_expired] = 0.0
            self._push_torque_b[just_expired] = 0.0

        # 2026-07-28, Stage A3 -- THE DIVISOR FIX. `common_step_counter` counts POLICY STEPS, and
        # one PPO iteration is `num_steps_per_env` of them (24). The old code divided by
        # `max_episode_length` (2000): 83x too slow, so 4000 iterations of training reached a
        # curriculum scale of only 0.317 (dv peak 0.111 m/s) while the acceptance probe pushed at
        # 0.2-0.3 m/s. That single line invalidated all four D15 catch-step runs, and it is also why
        # "lower the impulse" changed nothing -- it moved 0.111 to 0.095.
        # `push_curriculum_steps_per_iter` must equal PPORunnerCfg.num_steps_per_env; the smoke gate
        # asserts it, since importing the agent cfg here would be circular.
        iters = self.common_step_counter / max(1, int(self.cfg.push_curriculum_steps_per_iter))
        frac = min(1.0, iters / max(1.0, float(self.cfg.push_curriculum_iters)))
        start = float(self.cfg.push_curriculum_start)
        self._push_curriculum_scale = start + (1.0 - start) * frac

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self._tick_push_windows()
        if float(getattr(self.cfg, "walk_start_frac", 0.0)) > 0.0:
            self._walk_start_left = torch.where(self._walk_start_left > 0, self._walk_start_left - 1,
                                                self._walk_start_left)
            go = self._walk_start_left == 0
            if bool(go.any()):
                self._commands[go] = self._walk_cmd_hold[go]
                self._stand_env[go] = False
                self._walk_start_left[go] = -1
                _wspr = getattr(self.cfg, "walk_start_phase_range", None)
                if _wspr is not None and self.cfg.gait_clock_period_s > 0.0:
                    n_go = int(go.sum())
                    ph = sample_uniform(float(_wspr[0]), float(_wspr[1]), (n_go,), self.device)
                    # minus one step: the clock advances right below, so the first walking step sees ph
                    self._gait_phase[go] = torch.remainder(ph - self.step_dt / self._gait_period_s[go], 1.0)
        if self.cfg.gait_clock_period_s > 0.0:
            self._gait_phase = torch.remainder(self._gait_phase + self.step_dt / self._gait_period_s, 1.0)
        self._previous_previous_actions = self._previous_actions.clone()
        self._previous_actions = self._actions.clone()
        self._actions = actions.clone()
        # Track 4 smooth (2026-11-16, opt-in via cfg.action_clip): the first walker emitted |a| up to
        # 71 (p95 7.2) and sat on the joint limits 22 % of the time -- bang-bang that the sim servo
        # smoothed and the real MG90S did not. Clip in the env, so the stored action, the `actions`
        # observation and every action penalty all see the clipped value; the robot runner must clip
        # identically. getattr: additive, no older cfg defines it.
        _aclip = getattr(self.cfg, "action_clip", None)
        if _aclip is not None:
            self._actions = torch.clamp(self._actions, -float(_aclip), float(_aclip))

        # a(t) = default pose + per-joint action scale * action (paper eq. 1's "latest scaled
        # action"). Stage A2 deleted the residual feedforward: there is no reference table, no
        # amplitude, no phase, and no ramp -- the policy authors the whole target itself, which is
        # the entire point of the purge (a policy that only perturbs a fixed clock never has to
        # author a step, so it can never author a catch-step either).
        self._target_joint_pos = self._action_scale_vec * self._actions + self._default_ctrl_joint_pos
        # Track 4 slow (opt-in): the servo's mechanical zero is not the URDF's. The horn spline and
        # a hand-set `default_deg` leave each joint a degree or two off, fixed for the life of the
        # build; the policy has no joint feedback, so it can only learn to be indifferent to it.
        # Added to the TARGET, so the action, its observation and every action penalty are untouched.
        if self._zero_bias is not None:
            self._target_joint_pos = self._target_joint_pos + self._zero_bias

        # DEPLOY-TIME TARGET SLEW LIMIT (2026-11-16, opt-in, OFF unless cfg.target_slew_rad is set).
        # The Track 4 walker's targets jump ~0.5 rad per step and sit past the joint limits; a real
        # MG90S executes that literally. With the knob set, the target is clipped to the soft limits
        # and then moved at most `target_slew_rad` per policy step from the previous one -- what the
        # robot runner does. The ACTION (and so the policy's own `actions` observation and every
        # action penalty) is untouched; only the target changes. getattr: additive, no cfg defines it.
        _slew = getattr(self.cfg, "target_slew_rad", None)
        if _slew is not None:
            _lim = self.robot.data.soft_joint_pos_limits[:, self._ctrl_dof_idx]
            _t = torch.clamp(self._target_joint_pos, _lim[..., 0], _lim[..., 1])
            if not hasattr(self, "_slew_prev"):
                self._slew_prev = self._default_ctrl_joint_pos.clone()
            fresh = (self.episode_length_buf == 0).unsqueeze(-1)
            prev = torch.where(fresh, self._default_ctrl_joint_pos, self._slew_prev)
            _t = prev + torch.clamp(_t - prev, -float(_slew), float(_slew))
            self._slew_prev = _t.clone()
            self._target_joint_pos = _t

        # DEPLOY-TIME ARM LOCK (2026-08-09, opt-in and OFF everywhere by default). On the robot the
        # four arm servos can simply be commanded to a fixed angle and left there: the champion's
        # arm joints read p10 = median = p90, so they are a static trim, not a control surface.
        # `scripts/track2_arm_lock_probe.py` measured the cost of doing that at inference time --
        # locking at the DEFAULT pose is free (96.7 % vs the control's 96.6 % over 4149 push
        # events, every dv bin within noise), while locking both arms MIRRORED FORWARD costs
        # ~4 points and loses worst at high dv. This flag exists to TRAIN under the lock that will
        # actually be deployed, so the policy's observation of its own arms is honest.
        #
        # `getattr` rather than a cfg field read: no existing cfg defines `arm_lock_rad`, so every
        # checkpoint trained before today keeps its exact meaning (hard rule 5, additive only).
        # The TARGET is overridden, not the action, so `rew_action_rate` still acts on what the
        # policy actually emits rather than on a constant.
        _arm_lock = getattr(self.cfg, "arm_lock_rad", None)
        if _arm_lock is not None:
            if not hasattr(self, "_arm_lock_vec"):
                self._arm_lock_local = torch.tensor(
                    [CTRL_JOINT_NAMES.index(n) for n in ARM_JOINT_NAMES],
                    dtype=torch.long, device=self.device,
                )
                self._arm_lock_vec = torch.tensor(
                    list(_arm_lock), dtype=torch.float, device=self.device
                )
            self._target_joint_pos[:, self._arm_lock_local] = (
                self._default_ctrl_joint_pos[:, self._arm_lock_local] + self._arm_lock_vec
            )

        if self.cfg.mg90s_hifi:
            # D6 command-path discretization, applied to a(t) BEFORE it enters the delay/EMA chain:
            # this is what the control software actually ships to the servo, so everything
            # downstream (latency, the servo's own filtering, gear slop) must see the discretized
            # signal, not the continuous one.
            #   1. quantize -- the PCA9685 pulse grid (0.0043 rad, measured); memoryless, so order
            #      vs. the hold is free.
            #   2. drop-out -- while a burst is in flight NOTHING latches (see below).
            #   3. zero-order hold -- the servo reads its input register once per PWM frame; since
            #      the firmware went to 100 Hz on 2026-07-27 that is every policy step.
            # The EMA below still runs at 1000 Hz: it models the servo's internal loop, which keeps
            # converging toward the held command between frames.
            quantized = quantize_targets(self._target_joint_pos, self.cfg.hifi.quantization_rad)
            period = max(self.cfg.hifi.zoh_period_steps, 1)
            latch = ((self.episode_length_buf + self._zoh_offset) % period) == 0

            # Stage B -- the transport DROP-OUT process, resampled WITHIN the episode. The old model
            # drew one delay per episode and held it, so every command still arrived, just late. The
            # robot's 74-111 ms spikes are frames that never arrived at all: the last command keeps
            # being held. That is a different thing to be robust to, and it is the one most likely
            # to reproduce the operator's 「走不完整」.
            hifi = self.cfg.hifi
            self._dropout_left = torch.clamp(self._dropout_left - 1, min=0)
            lo, hi = hifi.dropout_burst_steps
            starting = (
                (torch.rand(self.num_envs, device=self.device) < hifi.dropout_burst_prob)
                & (self._dropout_left == 0)
            )
            if starting.any():
                self._dropout_left[starting] = torch.randint(
                    lo, hi, (int(starting.sum()),), device=self.device
                )
            latch = latch & (self._dropout_left == 0)

            self._zoh_target = apply_zero_order_hold(quantized, self._zoh_target, latch)
            self._target_joint_pos = self._zoh_target

    def _imu_lowpass_step(self) -> None:
        """One 44 Hz low-pass update on all three accelerometers, at the SUBSTEP rate.

        The MPU6050 filters internally at 44 Hz before the host ever sees a sample; Isaac hands us a
        raw 1 ms velocity difference. Without this the policy's accelerometer channels span two
        orders of magnitude more than the physical part can report (sim -80.5..125.1 m/s^2 against
        the robot's 8.84..11.98, and a foot axis at 217 g on a +-2 g sensor). Clipping alone would
        just square off the spikes; the filter is what removes them.
        """
        if self._imu_lp_alpha <= 0.0:
            return
        raw = torch.stack(
            (
                self.imu_torso.data.lin_acc_b,
                self.imu_l_foot.data.lin_acc_b,
                self.imu_r_foot.data.lin_acc_b,
            ),
            dim=1,
        )
        if not self._imu_lp_primed:
            # seed from the first real reading rather than from zero, so a fresh env does not
            # report a fictitious "no gravity" transient for the filter's first time constant.
            self._imu_accel_lp = raw.clone()
            self._imu_lp_primed = True
            return
        a = self._imu_lp_alpha
        self._imu_accel_lp = a * self._imu_accel_lp + (1.0 - a) * raw

    def _apply_action(self) -> None:
        # runs every physics substep (1000 Hz): EMA filter converges toward the held target a(t)
        # across the ~10 substeps of one decimated policy step, matching the paper's control loop.
        # System delay: push a(t) into a per-substep ring buffer and read back the value from
        # `_delay_steps` substeps ago -- feeds the EMA filter a stale target rather than a fresh
        # one, modeling real control-loop latency (Stage B: 26-42 ms measured, drawn per episode,
        # with the drop-out bursts handled on the latch in _pre_physics_step).
        self._imu_lowpass_step()
        self._delay_buffer = torch.cat(
            (self._delay_buffer[:, 1:, :], self._target_joint_pos.unsqueeze(1)), dim=1
        )
        max_delay = self.cfg.system_delay_max_steps
        delayed_idx = max_delay - self._delay_steps
        delayed_target = self._delay_buffer[torch.arange(self.num_envs, device=self.device), delayed_idx, :]

        alpha = self.cfg.ema_alpha
        self._processed_joint_pos = alpha * self._processed_joint_pos + (1.0 - alpha) * delayed_target

        # MG90S proxy (backlash deadband + slew-rate limit) -- models the physical servo's own
        # nonlinearity downstream of the control software's EMA filter above. Torque saturation is
        # handled separately at the PhysX solver level via effort_limit_sim (assets/plen.py), not
        # here. T2-P2 replaces this with the full DCMotorCfg fidelity stack (D6).
        if self.cfg.mg90s_hifi:
            # -- Stage B: the servo's OWN closed loop, with its own per-joint dead time --
            # Old chain: EMA -> slew-limit a reference straight at the command -> PhysX PD. A
            # reference that only ever moves TOWARD the command cannot overshoot, which is why the
            # sim measured pos/cmd 0.77 (always lagging) against the robot's 1.19 (overshooting).
            # New chain: the loop drives a rate proportional to a DEAD-TIME-DELAYED error, saturating
            # at the joint's measured loaded speed, so it keeps pushing for T_servo after the joint
            # has arrived and sails past -- overshoot as a consequence, not as an assertion.
            self._servo_cmd_hist = torch.cat(
                (self._servo_cmd_hist[:, 1:, :], self._processed_joint_pos.unsqueeze(1)), dim=1
            )
            _pos_now = self.robot.data.joint_pos[:, self._ctrl_dof_idx]
            self._servo_pos_hist = torch.cat(
                (self._servo_pos_hist[:, 1:, :], _pos_now.unsqueeze(1)), dim=1
            )
            cmd_seen = self._servo_cmd_hist.gather(1, self._servo_dead_idx.unsqueeze(1)).squeeze(1)
            if self._phys:
                self._apply_physical_servo(cmd_seen, _pos_now)
                return
            pos_seen = self._servo_pos_hist.gather(1, self._servo_fb_idx.unsqueeze(1)).squeeze(1)
            self._servo_ref = apply_mg90s_servo_loop(
                cmd_seen, pos_seen, self._servo_ref, self.physics_dt,
                self._servo_gain, self._servo_speed,
                self._servo_err_deadband,
                prev_rate=self._servo_rate,
                max_accel_rad_s2=self._servo_accel,
            )
            # gear slop as a play operator: the output trails the loop's reference by the lash and
            # stalls through a reversal. A slew limit is NOT applied again here -- the loop already
            # rate-limits, and a second limiter that only moves toward the command would undo the
            # overshoot the loop exists to produce.
            self._servo_target = apply_backlash_play(
                self._servo_ref, self._servo_target, self._deadband_rad
            )
            pd_target = self._servo_target
            if bool((self._output_play > 0.0).any()):
                # output-side play: inside +-play of the target the spring term is zero, so a load
                # moves the joint freely (see `Mg90sHiFiCfg.output_play_rad`)
                pd_target = self._servo_target + torch.maximum(
                    torch.minimum(_pos_now - self._servo_target, self._output_play), -self._output_play
                )
            self.robot.set_joint_position_target(pd_target, joint_ids=self._ctrl_dof_idx)
            return
        else:
            self._servo_target = apply_mg90s_proxy(
                self._processed_joint_pos, self._servo_target, self.physics_dt, self.cfg.actuator_proxy
            )
        self.robot.set_joint_position_target(self._servo_target, joint_ids=self._ctrl_dof_idx)

    def _apply_physical_servo(self, cmd_seen: torch.Tensor, pos_now: torch.Tensor) -> None:
        """`servo_model == "physical"`: torque from `mg90s_physical_step`, applied as joint effort.

        The robot's actuators are zero-gain IdealPD in this mode (assets_track2 `*_CFG_PHYS`), so the
        effort target IS the applied torque, clipped only at the actuator's effort limit. Battery
        sag (`torque_derate`) still reaches the motor: its stall torque is scaled by the same factor
        the DR term applied to that actuator's effort limit.
        """
        hifi = self.cfg.hifi
        if not hasattr(self, "_phys_stall"):
            self._phys_stall = torch.full_like(self._m_theta, float(hifi.saturation_effort))
            self._phys_ctrl_pos = {}
            ctrl = self._ctrl_dof_idx.tolist() if torch.is_tensor(self._ctrl_dof_idx) else list(self._ctrl_dof_idx)
            for name, act in self.robot.actuators.items():
                ji = act.joint_indices.tolist() if torch.is_tensor(act.joint_indices) else list(range(self.robot.num_joints))
                self._phys_ctrl_pos[name] = [(k, ctrl.index(j)) for k, j in enumerate(ji) if j in ctrl]
        for name, act in self.robot.actuators.items():
            nom = getattr(act, "_t2_nominal_effort_limit", None)
            if nom is None:
                continue
            ratio = act.effort_limit / nom
            for k, c in self._phys_ctrl_pos[name]:
                self._phys_stall[:, c] = float(hifi.saturation_effort) * ratio[:, k]
        # per-env speed DR rides on the bench speed draw; the unit itself is the datasheet motor
        omega0 = hifi.phys_no_load_speed_rad_s * (self._servo_speed / self._bench_speed)
        pband = hifi.phys_pband_rad if hifi.phys_pband_rad > 0.0 else omega0 / hifi.phys_bandwidth_1_s
        if getattr(hifi, "phys_pband_range_rad", None) is not None:
            pband = self._phys_pband
        if getattr(hifi, "phys_omega0_scale_range", None) is not None:
            omega0 = omega0 * self._phys_w0s
        kv = self._phys_kv if getattr(hifi, "phys_kv_range_s", None) is not None else hifi.phys_vel_feedback_s
        latch = (self._phys_substep % max(int(hifi.phys_frame_steps), 1)) == 0
        self._phys_substep += 1
        qd = self.robot.data.joint_vel[:, self._ctrl_dof_idx]
        tau, self._m_theta, self._m_omega, self._m_duty = mg90s_physical_step(
            pos_now, qd, cmd_seen, self._m_theta, self._m_omega, self._m_duty, latch,
            stall=self._phys_stall, omega0=omega0, pband=pband,
            deadband=self._servo_err_deadband, play=self._deadband_rad * hifi.phys_play_scale,
            k_gear=hifi.phys_gear_stiffness, c_gear=hifi.phys_gear_damping,
            j_motor=hifi.phys_motor_inertia, friction=hifi.phys_motor_friction,
            dt=self.physics_dt, n_sub=int(hifi.phys_inner_substeps), kv=kv,
        )
        tau = tau - hifi.phys_output_friction * torch.tanh(qd / 0.05)
        # keep `_servo_target` meaningful for anything that reads it: the motor-side position
        self._servo_target = self._m_theta
        self.robot.set_joint_effort_target(tau, joint_ids=self._ctrl_dof_idx)

    def _corrupt_foot_imu(self, la, lg, ra, rg):
        """Foot-IMU fault model for the ACTOR observation (the critic's privileged copy is clean).

        Per episode and per foot, a noise level s ~ U(0, 1) (zero for `foot_imu_clean_frac` of
        feet) scales per-step uniform noise of half-width `foot_imu_noise_acc` / `_gyro`. Per step
        and per foot, with probability `foot_imu_freeze_prob` a freeze starts that lasts
        `foot_imu_freeze_steps` steps and holds either the last value or (for
        `foot_imu_freeze_rail_frac` of freezes) a random +-rail value per axis -- both seen on the
        robot. Everything is clipped to the sensor range at the end, as the part would."""
        cfg = self.cfg
        acc_rail = float(cfg.imu_accel_clip) if cfg.imu_accel_clip > 0.0 else 19.613
        gyr_rail = float(cfg.imu_gyro_clip_foot) if cfg.imu_gyro_clip_foot > 0.0 else 17.453
        rail = torch.tensor([acc_rail] * 3 + [gyr_rail] * 3, device=self.device)
        amp = torch.tensor([float(cfg.foot_imu_noise_acc)] * 3 + [float(cfg.foot_imu_noise_gyro)] * 3,
                           device=self.device)
        x = torch.stack((torch.cat((la, lg), dim=-1), torch.cat((ra, rg), dim=-1)), dim=1)  # (N, 2, 6)
        x = x + (torch.rand_like(x) * 2.0 - 1.0) * amp * self._fimu_scale.unsqueeze(-1)
        n = self.num_envs
        start = (self._fimu_freeze == 0) & (torch.rand(n, 2, device=self.device) < float(cfg.foot_imu_freeze_prob))
        if bool(start.any()):
            lo, hi = cfg.foot_imu_freeze_steps
            dur = torch.randint(int(lo), int(hi) + 1, (n, 2), device=self.device)
            self._fimu_freeze = torch.where(start, dur, self._fimu_freeze)
            rail_val = (torch.randint(0, 2, (n, 2, 6), device=self.device).float() * 2.0 - 1.0) * rail
            use_rail = torch.rand(n, 2, 1, device=self.device) < float(cfg.foot_imu_freeze_rail_frac)
            hold_new = torch.where(use_rail, rail_val, x)
            self._fimu_hold = torch.where(start.unsqueeze(-1), hold_new, self._fimu_hold)
        frozen = self._fimu_freeze > 0
        x = torch.where(frozen.unsqueeze(-1), self._fimu_hold, x)
        self._fimu_freeze = torch.clamp(self._fimu_freeze - 1, min=0)
        x = torch.maximum(torch.minimum(x, rail), -rail)
        return x[:, 0, :3], x[:, 0, 3:], x[:, 1, :3], x[:, 1, 3:]

    def _uniform_noise(self, width: int, scale: float) -> torch.Tensor:
        """Table II convention: additive noise ~ U(-scale, scale)."""
        return (torch.rand(self.num_envs, width, device=self.device) * 2.0 - 1.0) * scale

    def _get_observations(self) -> dict:
        cfg = self.cfg
        n_ctrl = len(self._ctrl_dof_idx)
        joint_pos_rel = self.robot.data.joint_pos[:, self._ctrl_dof_idx] - self._default_ctrl_joint_pos
        joint_vel = self.robot.data.joint_vel[:, self._ctrl_dof_idx]

        # -- proprioceptive ("policy"), dim=72 (all 16 joints), matches paper Table I's
        # "Obs." column -- per-step Table II noise plus per-episode Table IV sensor bias applied
        # here only; the privileged branch below uses the noiseless/bias-free ground truth.
        noisy_joint_pos_rel = joint_pos_rel + self._encoder_bias + self._uniform_noise(n_ctrl, cfg.noise_joint_pos)
        noisy_joint_vel = joint_vel + self._uniform_noise(n_ctrl, cfg.noise_joint_vel)

        # -- Stage B: the accelerometers are the FILTERED, RANGE-LIMITED signal --
        # `_imu_accel_lp` is the 44 Hz one-pole state maintained at 1 kHz in _apply_action (the
        # MPU6050's own internal filter); the clip is the sensor's physical range, which the robot's
        # foot channels ALREADY sit railed against while merely hung up. Bias and per-step noise are
        # added after the clip because they are read-out effects, not things the part can filter.
        accel_clip = cfg.imu_accel_clip
        lp = self._imu_accel_lp
        if accel_clip > 0.0:
            lp = torch.clamp(lp, min=-accel_clip, max=accel_clip)
        torso_accel = lp[:, 0, :] + self._imu_accel_bias[:, 0, :] + self._uniform_noise(3, cfg.noise_imu_accel)
        l_foot_accel = lp[:, 1, :] + self._imu_accel_bias[:, 1, :] + self._uniform_noise(3, cfg.noise_imu_accel)
        r_foot_accel = lp[:, 2, :] + self._imu_accel_bias[:, 2, :] + self._uniform_noise(3, cfg.noise_imu_accel)

        # Gyros are NOT low-passed (the robot reads them at full rate) but they DO have a range:
        # +-250 deg/s on the torso, +-1000 deg/s on the feet. Measured peak on the feet is
        # 15.8 rad/s against the 17.45 rad/s rail -- about 10 % of headroom. Do NOT widen the feet
        # to +-2000 deg/s: that is a different sensor configuration and means recalibration.
        def _gyro(raw, bias_idx, clip):
            g = raw + self._imu_gyro_bias[:, bias_idx, :] + self._uniform_noise(3, cfg.noise_imu_gyro)
            return torch.clamp(g, min=-clip, max=clip) if clip > 0.0 else g

        torso_gyro = _gyro(self.imu_torso.data.ang_vel_b, 0, cfg.imu_gyro_clip_torso)
        l_foot_gyro = _gyro(self.imu_l_foot.data.ang_vel_b, 1, cfg.imu_gyro_clip_foot)
        r_foot_gyro = _gyro(self.imu_r_foot.data.ang_vel_b, 2, cfg.imu_gyro_clip_foot)
        # Track 4 slow32 (opt-in): the real foot IMUs are far dirtier than these. 2026-11-22 walking
        # record: both feet railed at +-19.6 m/s^2 and +-17.5 rad/s, and the left one froze (same
        # value for 100+ steps, once stuck at the accel rail). See `_corrupt_foot_imu`.
        if getattr(cfg, "foot_imu_corrupt", False):
            l_foot_accel, l_foot_gyro, r_foot_accel, r_foot_gyro = self._corrupt_foot_imu(
                l_foot_accel, l_foot_gyro, r_foot_accel, r_foot_gyro
            )

        # projected gravity keeps its +-0.06 noise DELIBERATELY: the robot measures +-0.006, so the
        # sim is ~10x dirtier, and that is the safe direction. Do not "correct" it.
        torso_gravity = self.imu_torso.data.projected_gravity_b + self._uniform_noise(3, cfg.noise_projected_gravity)
        # Track 4 slow (opt-in): the torso IMU is not mounted square to the body. The robot zeroes
        # the mount by hand (`/api/imu_mount_zero`), and "standing still" has read 7-12 deg on it;
        # the three torso triplets are rotated by one fixed per-episode pitch/roll error.
        if self._imu_mount_R is not None:
            _R = self._imu_mount_R
            torso_accel = torch.bmm(_R, torso_accel.unsqueeze(-1)).squeeze(-1)
            torso_gyro = torch.bmm(_R, torso_gyro.unsqueeze(-1)).squeeze(-1)
            torso_gravity = torch.bmm(_R, torso_gravity.unsqueeze(-1)).squeeze(-1)

        # Stage A2: the two gait-clock sin/cos slots are GONE (obs 80 -> 72). There is no clock to
        # publish, in sim or on the robot, and the deployed controller must stop sending one -- see
        # the Stage E deploy-contract v3 item in TRACK2_PLAN.md.
        # Track 3 (`drop_joint_obs`): the two joint blocks are the potentiometers, and the whole
        # point is a robot with no wiper taps at all. Omitted rather than zeroed, so the width
        # really is 40 and the network cannot spend capacity on a constant. The policy keeps its own
        # last action, which is exactly the open-loop joint estimate the firmware would have.
        joint_blocks = () if cfg.drop_joint_obs else (noisy_joint_pos_rel, noisy_joint_vel)
        proprio = torch.cat(
            (
                self._commands,
                torso_accel,
                torso_gyro,
                torso_gravity,
                *joint_blocks,
                self._actions,
                l_foot_accel,
                l_foot_gyro,
                r_foot_accel,
                r_foot_gyro,
            ),
            dim=-1,
        )
        if cfg.gait_clock_period_s > 0.0:
            ang = 2.0 * math.pi * self._gait_phase
            clk = torch.stack((torch.sin(ang), torch.cos(ang)), dim=-1)
            # Track 4 smooth (opt-in): stand envs see a ZERO clock, so "stand still" is an explicit
            # input rather than a 0-command the policy must tell apart from a tiny walk command (the
            # first walker stepped 64 % single-support at cmd 0). The mirror maps (0,0) to (0,0).
            # The runner must send (0,0) whenever the command is all zero.
            if getattr(cfg, "stand_clock_zero", False):
                clk = torch.where(self._stand_env.unsqueeze(-1), torch.zeros_like(clk), clk)
            proprio = torch.cat((proprio, clk), dim=-1)

        # -- privileged-only additions (dim=60 = 28 fixed + 2*16 noiseless joint pos/vel),
        # noiseless ground truth --
        feet_forces = self.contact_sensor.data.net_forces_w[:, self._feet_body_ids, :].reshape(self.num_envs, -1)
        contact_flags = (self.contact_sensor.data.current_contact_time[:, self._feet_body_ids] > 0.0).float()
        # Stage A2: this 2-wide slot used to hold the gait clock's TARGET contact flags. The clock
        # is gone, and a constant would have been dead weight in the critic's input, so the slot now
        # carries each foot's CURRENT AIR TIME [s] -- real privileged information for a balance task
        # (how long has this foot been unavailable as support), and it keeps the fixed privileged
        # block at 28 so the documented state width 132 still holds.
        feet_air_time_s = self.contact_sensor.data.current_air_time[:, self._feet_body_ids]

        current_mass = self.robot.root_physx_view.get_masses()[:, self._torso_body_id_robot[0]].to(self.device)
        default_mass = self.robot.data.default_mass[:, self._torso_body_id_robot[0]].to(self.device)
        added_mass = (current_mass - default_mass).unsqueeze(-1)

        privileged = torch.cat(
            (
                joint_pos_rel,  # noiseless joint positions
                joint_vel,  # noiseless joint velocities
                self.robot.data.root_lin_vel_b,
                self.robot.data.projected_gravity_b,  # noiseless base projected gravity (root, not IMU)
                self._push_force_b,
                self._push_torque_b,
                feet_forces,
                contact_flags,
                feet_air_time_s,
                added_mass,
                self._com_displacement,
                self._friction_coeff,
                self._restitution_coeff,
            ),
            dim=-1,
        )

        critic_obs = torch.cat((proprio, privileged), dim=-1)
        obs = {"policy": proprio, "critic": critic_obs}

        # 2026-11-27 actor history / oracle / critic delay info (opt-in).
        if self._actor_hist_len > 1 or self._actor_oracle or self._critic_delay_info:
            eff_cmd = self._processed_joint_pos - self._default_ctrl_joint_pos
            delay_feat = (self._delay_steps.float() * self.physics_dt * 10.0).unsqueeze(-1)
            actor = proprio
            if self._actor_hist_len > 1:
                if self._actor_hist is None:
                    self._actor_hist = torch.zeros(
                        self.num_envs, self._actor_hist_len, proprio.shape[-1], device=self.device
                    )
                    self._actor_hist_stamp = -1
                # Roll only once per simulated step: RslRlVecEnvWrapper.get_observations() calls
                # _get_observations() again without stepping, which must not push a duplicate frame
                # (the deploy window advances exactly once per control tick).
                if self._actor_hist_stamp != self.common_step_counter:
                    self._actor_hist = torch.roll(self._actor_hist, shifts=-1, dims=1)
                    self._actor_hist_stamp = self.common_step_counter
                self._actor_hist[:, -1, :] = proprio
                actor = self._actor_hist.flatten(1)
            if self._actor_oracle:
                actor = torch.cat((actor, eff_cmd, joint_pos_rel, joint_vel, delay_feat), dim=-1)
            if self._critic_delay_info:
                critic_obs = torch.cat((critic_obs, eff_cmd, delay_feat), dim=-1)
            obs = {"policy": actor, "critic": critic_obs, "proprio_now": proprio}

        # Student history (cfg.student_history_len > 0): rolling window of the SAME noisy proprio
        # frame, newest LAST, flattened. Zero rows (from _reset_idx) = "no history yet" -- the Pi
        # controller reproduces this by zero-initializing its ring buffer on boot. The gym obs
        # spaces don't declare this key; RslRlVecEnvWrapper passes any dict key through
        # (TensorDict(obs_dict)) and the env checker is disabled.
        if self.cfg.student_history_len > 0:
            self._student_obs_history = torch.roll(self._student_obs_history, shifts=-1, dims=1)
            self._student_obs_history[:, -1, :] = proprio
            obs["student_history"] = self._student_obs_history.flatten(1)

        return obs

    def _get_rewards(self) -> torch.Tensor:
        # Full composite reward -- Katayama et al. (2504.00614) Table III. See
        # plen_track2_env_cfg.py for the per-term weights and the documented correction to the
        # feet/knee/foot-knee distance terms' sign direction (a likely PDF-extraction artifact --
        # literal transcription contradicts the paper's own stated purpose).
        cfg = self.cfg
        dt = self.step_dt

        # The joint-space penalties (velocity/acceleration/torque) cover ALL 16 controlled joints --
        # an unpenalized arm is a free source of angular momentum, i.e. the windmilling failure mode
        # D4 warns about.
        joint_pos_rel = self.robot.data.joint_pos[:, self._ctrl_dof_idx] - self._default_ctrl_joint_pos
        joint_vel = self.robot.data.joint_vel[:, self._ctrl_dof_idx]
        joint_acc = self.robot.data.joint_acc[:, self._ctrl_dof_idx]
        joint_torque = self.robot.data.applied_torque[:, self._ctrl_dof_idx]

        lin_vel_b = self.robot.data.root_lin_vel_b
        ang_vel_b = self.robot.data.root_ang_vel_b
        gravity_b = self.robot.data.projected_gravity_b

        # -- velocity tracking --
        # The kernel sharpness is a cfg field, not a literal, because it DIVERGES from the
        # proposal's 1000 for a walking reason that a zero-command standing task voids. See
        # `lin_vel_tracking_sharpness` in the cfg -- the A/B is one number.
        lin_vel_err = torch.sum(torch.square(lin_vel_b[:, :2] - self._commands[:, :2]), dim=1)
        r_lin_vel_tracking = (
            torch.exp(-cfg.lin_vel_tracking_sharpness * lin_vel_err) * cfg.rew_lin_vel_tracking * dt
        )
        ang_vel_err = torch.square(ang_vel_b[:, 2] - self._commands[:, 2])
        r_ang_vel_tracking = (
            torch.exp(-cfg.ang_vel_tracking_sharpness * ang_vel_err) * cfg.rew_ang_vel_tracking * dt
        )

        # -- forward progress: a LINEAR, direction-aware reward for ACTUALLY translating in the
        # commanded direction. lin_vel_tracking's exp(-50*err^2) saturates and pays a standing --
        # or slightly-backward-drifting -- robot most of its value at low commands, so every run
        # settles into an in-place march (feet lift, body doesn't move). This term has no such
        # plateau: it pays in proportion to forward speed up to the commanded speed and CHARGES for
        # moving against the command (the observed backward drift). Zero command => sign(cmd)=0 =>
        # term is exactly 0, so standing on a zero command is never punished.
        cmd_x = self._commands[:, 0]
        progress = lin_vel_b[:, 0] * torch.sign(cmd_x)  # + toward command, - against it
        progress = torch.clamp(progress, min=-torch.abs(cmd_x), max=torch.abs(cmd_x))
        r_forward_progress = progress * cfg.rew_forward_progress * dt

        # -- posture / velocity penalties --
        r_base_rotation = torch.sum(torch.square(gravity_b[:, :2]), dim=1) * cfg.rew_base_rotation * dt

        # -- LEAN BIAS: the LOW-FREQUENCY part of the roll, penalised on its own (2026-08-08) --
        #
        # `base_rotation` above is INSTANTANEOUS, and a catch step is a deliberate roll -- so
        # raising its weight to stop the standing lean also charges for the recovery that Stage C
        # exists to produce. Measured, 400 iterations from the same checkpoint: -2.5 -> roll -12.0
        # deg / survival 50.9 %, -25 -> -9.0 deg / 50.8 %, -60 -> **-0.6 deg / 24.8 %**, with the
        # step collapsing 11.7 -> 3.8 mm and the plant sliding 185 -> 290 ms. The lean was cured by
        # giving up the catch step, which is not a cure.
        #
        # This term separates the two by TIME SCALE instead of by magnitude. `_grav_y_ema` is a
        # first-order filter on the lateral gravity component with `lean_bias_tau_s` (2 s default);
        # a permanent lean passes through it undiminished, while a 0.3 s recovery roll reaches only
        # ~15 % of its amplitude and, being squared, about 2 % of its cost. At weight -25 a 12 deg
        # STANDING lean costs 25 % of the alive stream while a 12 deg transient costs ~0.6 %.
        #
        # Deliberately roll-only: pitch is not the problem, and a forward lean is how a biped
        # accelerates into a step (the reason the main line halved `base_rotation` in the first
        # place). Weight 0.0 by default, so the term exists and is measurable without changing any
        # existing run.
        a = float(self.step_dt) / max(1e-6, float(cfg.lean_bias_tau_s))
        self._grav_y_ema = (1.0 - a) * self._grav_y_ema + a * gravity_b[:, 1]
        r_lean_bias = torch.square(self._grav_y_ema) * cfg.rew_lean_bias * dt
        # Pitch twin (2026-11-30): on the robot B held a ~7 deg backward lean and fell backward, X2 a
        # 7-11 deg forward lean and fell forward. Same 2 s filter, so a step's forward pitch is cheap.
        self._grav_x_ema = (1.0 - a) * self._grav_x_ema + a * gravity_b[:, 0]
        r_lean_bias_x = torch.square(self._grav_x_ema) * float(getattr(cfg, "rew_lean_bias_x", 0.0)) * dt
        base_height = self.robot.data.root_pos_w[:, 2]
        r_base_height = (
            torch.square(torch.clamp(base_height - cfg.base_height_target, max=0.0)) * cfg.rew_base_height * dt
        )
        r_lin_vel_penalty = torch.square(lin_vel_b[:, 2]) * cfg.rew_lin_vel_penalty * dt
        r_ang_vel_penalty = torch.sum(torch.square(ang_vel_b[:, :2]), dim=1) * cfg.rew_ang_vel_penalty * dt

        # -- contact --
        # Stage A2: `contact_state` and `swing_contact` are DELETED. Both scored the feet against
        # the gait clock's TARGET contact pattern, and there is no clock any more. `feet_clearance`
        # went the same way -- its lift ramp was gated on the clock's swing phase (Stage C
        # re-targets foot lift against something that still exists).
        actual_contact = (self.contact_sensor.data.net_forces_w[:, self._feet_body_ids, 2] > 0.1).float()

        first_contact = self.contact_sensor.compute_first_contact(dt)[:, self._feet_body_ids]
        last_air_time = self.contact_sensor.data.last_air_time[:, self._feet_body_ids]
        r_feet_air_time = (
            torch.sum((last_air_time - cfg.feet_air_time_threshold) * first_contact, dim=1)
            * cfg.rew_feet_air_time * dt
        )

        feet_pos_w = self.robot.data.body_pos_w[:, self._feet_body_ids_robot, :]  # (N, 2, 3) [l,r]

        # -- Stage C: the capture-point objective, r_cp = -k * dist(xi, S). Dense, no window, no
        # deadzone, self-zeroing at rest. Derivation and the three properties it is built to have
        # are in capture_point.py; scripts/track2_capture_point_gate.py proves them on synthetic
        # inputs with no simulator, which is the only reason this term can be trusted before it is
        # ever trained. Two things it is easy to get wrong and this does not:
        #   * the CoM is mass-weighted over `body_com_pos_w`. `body_pos_w` -- which the plan named
        #     -- is an alias for the LINK FRAME ORIGIN, and every link's own CoM is offset from it;
        #     `root_pos_w` would be worse still. At a 2.4 cm target both are first-order errors.
        #   * masses are read LIVE, so the added-mass domain randomisation moves the CoM with them.
        body_mass = self.robot.root_physx_view.get_masses().to(self.device)
        com_pos_w, com_vel_w = capture_point.com_state(
            self.robot.data.body_com_pos_w, self.robot.data.body_com_lin_vel_w, body_mass
        )
        sole_corners_w = capture_point.sole_corners_w(
            self.robot.data.body_link_pos_w[:, self._feet_body_ids_robot, :],
            self.robot.data.body_link_quat_w[:, self._feet_body_ids_robot, :],
            self._cp_sole_centers,
            self._cp_sole_half_extent,
        )
        cp_out = capture_point.capture_point_distance(
            com_pos_w, com_vel_w, sole_corners_w, actual_contact, self._cp_dirs,
            min_height=cfg.capture_point_min_height,
            flight_distance=cfg.capture_point_flight_dist,
            max_distance=cfg.capture_point_max_dist,
        )
        r_capture_point = cp_out["dist"] * cfg.rew_capture_point * dt

        feet_lin_vel = self.robot.data.body_lin_vel_w[:, self._feet_body_ids_robot, :2]  # (N, 2, 2) xy
        feet_ang_vel_z = self.robot.data.body_ang_vel_w[:, self._feet_body_ids_robot, 2]  # (N, 2)
        feet_slip = torch.sum(torch.square(feet_lin_vel), dim=-1) + torch.square(feet_ang_vel_z)  # (N, 2)
        # Gated on ACTUAL contact, not on the clock's stance flag: a foot that is really touching
        # the ground and sliding is dragging, whatever any phase would have predicted. This is
        # strictly more correct than the version it replaces, and it is the form Stage C keeps.
        r_stance_feet_slip = (
            torch.sum(feet_slip * actual_contact, dim=1) * cfg.rew_stance_feet_slip * dt
        )

        # -- foot placement: the only term that rewards STRIDE rather than body velocity. Every
        # velocity-based carrot (lin_vel_tracking, forward_progress) can be near-satisfied by an
        # in-place march with a slipping stance foot; this one cannot: it pays once per touchdown,
        # proportional to how far AHEAD of the other foot the landing foot is along the base
        # heading (and charges for landing behind it -- the in-place / backward-drift pattern).
        # Event reward, so not dt-scaled. sign(cmd)=0 => zero-command standing is untouched.
        qw, qx, qy, qz = self.robot.data.root_quat_w.unbind(-1)
        heading = torch.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        fwd_w = torch.stack((torch.cos(heading), torch.sin(heading)), dim=1)  # (N, 2) world xy
        feet_lead = torch.sum(
            (feet_pos_w[:, :, :2] - feet_pos_w[:, [1, 0], :2]) * fwd_w.unsqueeze(1), dim=-1
        )  # (N, 2) each foot's lead over the other along heading [m]
        feet_lead = torch.clamp(
            feet_lead * torch.sign(cmd_x).unsqueeze(1),
            min=-cfg.foot_placement_max_lead, max=cfg.foot_placement_max_lead,
        )
        r_foot_placement = (
            torch.sum(feet_lead * first_contact.float(), dim=1) * cfg.rew_foot_placement
        )

        # -- proximity penalties (corrected direction + PLEN-scale decay length; see cfg) --
        def proximity_violation(dist: torch.Tensor, margin: float) -> torch.Tensor:
            return torch.exp(torch.clamp(margin - dist, max=0.0) / cfg.proximity_decay_len)

        l_foot_pos, r_foot_pos = feet_pos_w[:, 0, :], feet_pos_w[:, 1, :]
        feet_dist = torch.norm(l_foot_pos - r_foot_pos, dim=-1)
        r_feet_distance = proximity_violation(feet_dist, cfg.min_feet_distance) * cfg.rew_feet_distance * dt

        knee_pos_w = self.robot.data.body_pos_w[:, self._knee_body_ids_robot, :]  # (N, 2, 3) [l,r]
        l_knee_pos, r_knee_pos = knee_pos_w[:, 0, :], knee_pos_w[:, 1, :]
        knee_dist = torch.norm(l_knee_pos - r_knee_pos, dim=-1)
        r_knee_distance = proximity_violation(knee_dist, cfg.min_knee_distance) * cfg.rew_knee_distance * dt

        lf_rk_dist = torch.norm(l_foot_pos - r_knee_pos, dim=-1)
        rf_lk_dist = torch.norm(r_foot_pos - l_knee_pos, dim=-1)
        r_foot_knee_distance = (
            proximity_violation(lf_rk_dist, cfg.min_foot_knee_distance)
            + proximity_violation(rf_lk_dist, cfg.min_foot_knee_distance)
        ) * cfg.rew_foot_knee_distance * dt

        # -- joint-space penalties --
        # Stage A2: `joint_positions` is DELETED. It charged |q - REFERENCE|, which without a
        # reference has no meaning; re-pointing it at the default pose would be a different term
        # with a different effect (it would pay for standing rigidly), so Stage C decides that
        # deliberately rather than inheriting it here by accident.
        # -- THE ARMS (2026-08-08): two candidate terms, both default 0.0, both computed here so
        # their TELEMETRY exists in every run whether or not the weight is on. `joint_pos_rel` is
        # already the deviation from the default pose, so "zero" means the nominal arm pose.
        arm_dev = joint_pos_rel[:, self._arm_slice]                        # (N, 4)
        arm_dev_sq = torch.sum(torch.square(arm_dev), dim=1)               # (N,)
        # mismatch within each mirror pair: q_r + s*q_l, zero for a mirrored arm pose at any
        # amplitude, so an arm SWING is free and only a lopsided one pays.
        arm_mismatch = (
            joint_pos_rel[:, self._arm_mirror_r]
            + self._arm_mirror_sign.unsqueeze(0) * joint_pos_rel[:, self._arm_mirror_l]
        )                                                                  # (N, 2)
        arm_mismatch_sq = torch.sum(torch.square(arm_mismatch), dim=1)     # (N,)
        # 2026-11-09: both instantaneous arm terms are WAIVED for `arm_push_relax_s` after each impulse,
        # so the arms stay free to help a catch step and only a lopsided pose in calm standing pays.
        # With `arm_push_relax_s = 0` the mask is all ones and nothing changes.
        arm_calm = (self._arm_relax_left == 0).float()
        r_arm_default_pose = arm_dev_sq * cfg.rew_arm_default_pose * dt * arm_calm
        r_arm_symmetry = arm_mismatch_sq * cfg.rew_arm_symmetry * dt * arm_calm
        # LOW-PASSED mismatch (2026-08-09), the same construction as `lean_bias` and for the same
        # reason: the instantaneous term above cannot tell a permanently lopsided arm from an arm
        # helping a catch step, and measured, taxing both relocated the asymmetry into the torso.
        # Each PAIR is filtered separately and then squared, so a mirrored swing -- mismatch ~0 at
        # every instant -- stays ~0 through the filter and is free at any amplitude.
        a_arm = float(self.step_dt) / max(1e-6, float(cfg.arm_symmetry_tau_s))
        self._arm_mismatch_ema = (1.0 - a_arm) * self._arm_mismatch_ema + a_arm * arm_mismatch
        r_arm_symmetry_bias = (
            torch.sum(torch.square(self._arm_mismatch_ema), dim=1) * cfg.rew_arm_symmetry_bias * dt
        )

        r_joint_velocities = torch.sum(torch.square(joint_vel), dim=1) * cfg.rew_joint_velocities * dt
        r_joint_accelerations = torch.sum(torch.square(joint_acc), dim=1) * cfg.rew_joint_accelerations * dt
        r_joint_torques = torch.sum(torch.square(joint_torque), dim=1) * cfg.rew_joint_torques * dt

        # -- action smoothness --
        r_action_rate = (
            torch.sum(torch.square(self._actions - self._previous_actions), dim=1) * cfg.rew_action_rate * dt
        )
        action_2nd_diff = self._actions - 2.0 * self._previous_actions + self._previous_previous_actions
        r_action_smoothness = torch.sum(torch.square(action_2nd_diff), dim=1) * cfg.rew_action_smoothness * dt

        # -- alive bonus (dense): the ONLY positive per-step signal, so "stay upright" is an active
        # objective rather than merely "avoid the fall cliff". Without it every step is net-
        # negative and the least-bad policy is to freeze.
        r_alive = (~self.reset_terminated).float() * cfg.rew_alive * dt

        # Stage A2: everything that used to sit here is DELETED, not disabled --
        #   * `hip_yaw`, scored against the reference's pelvic-rotation yaw;
        #   * the `push_ok` / `pushing` forgiveness gates, which suppressed the stride-shape and
        #     effort penalties inside the recovery window;
        #   * `push_step` and `push_step_vel`, the two reward-shaping attempts at a catch-step;
        #   * `arm_posture`, a quadratic pull toward the synthesized arm reference;
        #   * `gait_imitation` and the knee_abs_err telemetry that scored |q - ref|.
        # Three training runs (D15 v1/v2/v3) tuned the push terms and all three were GUI-failed,
        # while push survival regressed 0.828 -> 0.719 -> 0.625 across them. Stage C replaces the
        # whole idea with a dense capture-point objective; do not resurrect these.

        # telemetry only (NOT a reward term): time-integrated mean |shoulder-pitch angle|, the
        # direct read-out for D12's "visible arm counter-swing <= 0.15 rad" naturalness gate.
        self._episode_sums["arm_swing_abs"] += (
            torch.mean(torch.abs(joint_pos_rel[:, self._shoulder_pitch_local]), dim=1) * dt
        )
        # telemetry only: the UNWEIGHTED arm deviation and arm mirror-mismatch, in rad^2-seconds,
        # so any run reports how lopsided its arms are without that being entangled with whichever
        # arm weight (if any) that run had on. Reads ~0 for a symmetric pose either way; the two
        # separate only when the arms move TOGETHER (deviation grows, mismatch stays ~0).
        self._episode_sums["arm_dev_abs"] += arm_dev_sq * dt
        self._episode_sums["arm_asym_abs"] += arm_mismatch_sq * dt
        self._episode_sums["arm_asym_calm"] += arm_mismatch_sq * dt * arm_calm
        # the LOW-PASSED mismatch, telemetry only: this is the PERSISTENT part, so a run whose arms
        # swing symmetrically reads ~0 here while `arm_asym_abs` above still moves.
        self._episode_sums["arm_asym_slow"] += torch.sum(torch.square(self._arm_mismatch_ema), dim=1) * dt
        # telemetry only: the UNWEIGHTED capture-point excursion, in metre-seconds, so that Stage D
        # can read how far outside support the robot actually got without that being entangled with
        # whatever `rew_capture_point` happens to be set to in the run being read.
        self._episode_sums["cp_dist_abs"] += cp_out["dist"] * dt

        # telemetry only: IS IT STEPPING, OR IS IT FROZEN? `cp_dist_abs` cannot tell those apart --
        # a small excursion is produced both by a real catch step (support polygon moves to meet the
        # capture point) and by a rigid ankle-only stand that simply has not been pushed hard enough
        # yet. The second is the 「站立不動」 local optimum the proposal points RND at, and it is the
        # one that collapses when the push curriculum reaches full dv. Without these three there is
        # no scalar that separates them and the answer waits for the GUI.
        # NOTE `feet_air_time`'s episode sum is identically 0 now (Stage C set its weight to 0), so
        # it cannot serve as the "is a foot ever off the ground" read-out it looks like it is.
        contact_n = actual_contact.sum(dim=1)
        self._episode_sums["n_touchdown"] += first_contact.float().sum(dim=1)
        self._episode_sums["single_support_s"] += (contact_n == 1).float() * dt
        self._episode_sums["no_contact_s"] += (contact_n == 0).float() * dt

        # -- flat feet, JOINT SPACE: the ankle over-rolls its own hip by 4.5-5.8 deg --
        #
        # This is the third attempt at the mincing and the first one aimed at a quantity the policy
        # cannot game. The first two failed for measured reasons (2026-09-06):
        #   `rew_step_chatter`  its gate read the contact sensor's 28 Hz sole-edge flicker rather
        #                       than the robot's state, and charged 0.5 % of touchdowns.
        #   `rew_foot_flat`     charged `sole tilt x load share`. Because load shares sum to 1, the
        #                       cheapest answer was not to flatten both soles but to put the weight
        #                       on whichever sole happened to be flatter. Dose-ordered WORSE:
        #                       tilt 0.91 -> 2.44 mm, falls 2.1 -> 4.2 %.
        #
        # `scripts/track2_foot_flat_reach.py` then settled what is actually reachable, policy-free,
        # base pinned level, no contact, 546 (hip roll, ankle roll) combinations:
        #
        #   at the 92-99 mm stance the policy uses, BOTH soles go exactly flat (0.000 mm tilt)
        #   when each ankle roll equals its own hip roll -- about -16 deg, nowhere near a limit
        #
        # and where the policy actually sits:
        #
        #   right  hip -13.51 deg  ankle -17.98 deg   ankle - hip = -4.47 deg
        #   left   hip +14.60 deg  ankle +20.42 deg   ankle - hip = +5.82 deg
        #
        # A 41 mm sole tilted 1 deg lifts a corner 0.72 mm, so 4.5-5.8 deg IS the measured tilt.
        # The flat stance is reachable and the policy simply does not choose it, which is why a
        # reward can work here where the previous two could not.
        #
        # Charge the joint-space error directly. It has no load share to shift onto, no contact
        # state to flicker, and no way to dodge by lifting a foot -- the joints are commanded
        # whether the foot is down or not. Deviations are taken from the DEFAULT pose so the term
        # means the same thing if that pose ever changes.
        #
        # `ankle_hip_flat_tau_s` > 0 low-passes the error first, the `rew_lean_bias` construction,
        # which would charge a standing lean in full while nearly exempting a transient. Left at 0
        # (no filter) by default because the error being chased IS the standing posture; the knob is
        # there so the next attempt does not need a code change. Weight 0.0 by default.
        jp_dev = self.robot.data.joint_pos - self.robot.data.default_joint_pos
        ah_err = torch.stack(
            [jp_dev[:, self._ankle_roll_ids[k]] - jp_dev[:, self._hip_roll_ids[k]] for k in (0, 1)],
            dim=1,
        )                                                        # (N, 2) rad, 0 = that sole is flat
        if float(cfg.ankle_hip_flat_tau_s) > 0.0:
            a_ah = float(self.step_dt) / float(cfg.ankle_hip_flat_tau_s)
            self._ah_err_ema = (1.0 - a_ah) * self._ah_err_ema + a_ah * ah_err
            ah_used = self._ah_err_ema
        else:
            ah_used = ah_err
        r_ankle_hip_flat = torch.square(ah_used).sum(dim=1) * cfg.rew_ankle_hip_flat * dt
        self._episode_sums["ankle_hip_err_abs"] += ah_err.abs().sum(dim=1) * dt

        # -- flat feet: the robot stands on the INNER EDGES of its soles --
        #
        # MEASURED 2026-09-06, `scripts/track2_stance_diag.py` on the mass-corrected champion:
        #   sole corners actually within 1.5 mm of the ground, of 8:  med 3.0  (8 = both feet flat)
        #   left LATERAL tilt med -4.28 mm, right +3.27 mm across the 41 mm sole width  (~6-7 deg)
        #   support width MODEL 130.9 mm vs TRUE (touching only) 121.2 mm
        #   16.9 % of steps: the MODEL polygon says dist(xi,S) = 0 while the TRUE one says > 0
        #
        # That last line is why this matters beyond cosmetics. `rew_capture_point` is computed on
        # the whole sole rectangle, so for one step in six it tells the policy it is stable when it
        # is not. A robot rewarded for a stability it does not have learns a stance it cannot hold,
        # and then has to keep stepping to survive -- which is exactly the 「一直在不斷調平衡」 the
        # operator reported, and the 1.45 debounced touchdowns/s measured with NOBODY pushing it.
        #
        # Penalise the tilt (highest corner - lowest corner) of each sole, WEIGHTED BY ITS LOAD
        # SHARE. The weighting is the part that matters: charging only feet "in contact" would let
        # the policy dodge the whole term by lifting a foot, which would make the mincing worse.
        # With load-share weights the total charge is invariant to lifting -- picking one foot up
        # simply moves the other foot's share to 1.0.
        #
        # Linear, not squared: the quantity is ~5 mm and squaring it would need an absurd weight.
        # Weight 0.0 by default. See `rew_foot_flat`.
        corner_z = sole_corners_w[..., 2]                                   # (N, F, 4)
        foot_tilt = corner_z.amax(dim=2) - corner_z.amin(dim=2)             # (N, F), metres
        fz = self.contact_sensor.data.net_forces_w[:, self._feet_body_ids, 2].clamp(min=0.0)
        load_share = fz / fz.sum(dim=1, keepdim=True).clamp(min=1e-6)
        r_foot_flat = (foot_tilt * load_share).sum(dim=1) * cfg.rew_foot_flat * dt
        self._episode_sums["foot_tilt_abs"] += (foot_tilt * load_share).sum(dim=1) * dt

        # -- step chatter: price the steps it did NOT need, leave the catch step free --
        #
        # Operator, watching the GUI on 2026-09-06: 「站著的時候很抖，感覺是一直在不斷調平衡」and
        # 「會接但大部分都失敗」. Measured alongside it: 171 lift-offs per minute against the 356 g
        # robot's 120. The robot minces continuously instead of standing still.
        #
        # Two knobs were already tried against this on 2026-09-05 and BOTH failed, in instructive
        # ways (`logs/stages/2026-09-05_jv_dose_response/`):
        #   `rew_joint_velocities` 20x   joints slow down but touchdowns/s go UP 2.05 -> 2.24 --
        #                                penalising speed makes it trade one big motion for many
        #                                small ones, which is the direction we do not want.
        #   `rew_joint_velocities` 50x   deletes the catch step outright (99.9 % fine unpushed,
        #                                collapses the moment it is pushed). Same shape as
        #                                `rew_base_rotation` -60 back in August.
        #   `rew_action_smoothness` 5x   halves the oscillation and buys +4.9 survival points, but
        #                                the touchdown FREQUENCY does not move at all.
        #
        # Every one of those prices the MOTION. The thing that is actually unwanted is not motion,
        # it is a touchdown taken when no touchdown was called for -- and this environment already
        # computes the quantity that tells the two apart. `cp_out["dist"]` is how far the capture
        # point lies OUTSIDE the support polygon: zero while the robot can hold its stance, positive
        # exactly when stepping is the correct answer.
        #
        # So charge a touchdown only when the robot has been demonstrably balanced for a while.
        # `_cp_calm_s` counts seconds since the capture point was last outside; the charge applies
        # only above `step_chatter_calm_s`. A catch step is preceded by an excursion, so its calm
        # counter is 0 and it is FREE -- this term cannot do what the 50x velocity penalty did.
        # The lag matters: measuring at the touchdown instant would read `dist` AFTER the new foot
        # has already enlarged the polygon, i.e. it would charge precisely the steps that worked.
        #
        # Not dt-scaled: a touchdown is an event, like `termination`, not a rate.
        # Weight 0.0 by default, so the term exists and is measurable without changing any run.
        # MEASURED 2026-09-06 with `scripts/track2_chatter_probe.py`, and it broke the first cut of
        # this gate: the capture point is inside the polygon 70.9 % of the time yet is NEVER inside
        # it for 0.30 CONTINUOUS seconds (calm fraction 0.00 %). The polygon itself flickers -- the
        # feet rest on one sole edge and register ~28 raw first-contacts per second, so every edge
        # lift shrinks the support polygon, pops `dist` over the threshold, and zeroes the counter.
        # The gate was reading the contact sensor's chatter, not the robot's state, and the term
        # charged 0.5 % of touchdowns and moved nothing at either dose (-0.2, -1.0).
        #
        # Low-pass `dist` first, the same construction `rew_lean_bias` uses. tau is short (0.15 s
        # default) so a REAL excursion -- they peak at 35-46 mm against a 5 mm threshold -- still
        # crosses within about one time constant, while sole-edge flicker averages out.
        a_cp = float(self.step_dt) / max(1e-6, float(cfg.step_chatter_tau_s))
        self._cp_dist_ema = (1.0 - a_cp) * self._cp_dist_ema + a_cp * cp_out["dist"]
        cp_settled = self._cp_dist_ema <= cfg.step_chatter_cp_threshold
        self._cp_calm_s = torch.where(
            cp_settled, self._cp_calm_s + dt, torch.zeros_like(self._cp_calm_s)
        )
        calm_gate = (self._cp_calm_s > cfg.step_chatter_calm_s).float()
        chatter_n = first_contact.float().sum(dim=1) * calm_gate
        r_step_chatter = chatter_n * cfg.rew_step_chatter
        # telemetry: how many of the touchdowns were the unnecessary kind, and how long it spends
        # balanced at all. `n_touchdown_calm / n_touchdown` is the fraction this term is aimed at.
        self._episode_sums["n_touchdown_calm"] += chatter_n
        self._episode_sums["calm_s"] += calm_gate * dt

        # -- termination (not dt-scaled: one-time penalty, not a rate) --
        r_termination = self.reset_terminated.float() * cfg.rew_termination

        # -- Track 4 gait clock: contact schedule + swing-foot lift ([l, r] order everywhere) --
        if cfg.gait_clock_period_s > 0.0:
            s_ph = torch.sin(2.0 * math.pi * self._gait_phase)
            db = cfg.gait_swing_deadband
            swing = torch.stack((s_ph < -db, s_ph > db), dim=1) & ~self._stand_env.unsqueeze(1)
            in_contact = self.contact_sensor.data.net_forces_w[:, self._feet_body_ids, 2] > 0.1
            r_gait_contact = (in_contact == ~swing).float().mean(dim=1) * cfg.rew_gait_contact * dt
            if getattr(cfg, "gait_clear_from_sole", False):
                # 2026-11-25 (operator: "the swing foot never fully lifts, a corner stays on the floor").
                # Clearance from the LOWEST of the four sole corners instead of the foot link origin, so
                # a foot tilted with one corner still on the floor earns no lift. Corners in each foot's
                # link frame ([l, r]), rotated by the link attitude.
                q = self.robot.data.body_link_quat_w[:, self._feet_body_ids_robot]          # [N, 2, 4] wxyz
                p = self.robot.data.body_link_pos_w[:, self._feet_body_ids_robot]           # [N, 2, 3]
                cx = torch.tensor(cfg.sole_center_x_lr, device=self.device).view(1, 2, 1)
                hx, hy = 0.5 * cfg.sole_size_xy[0], 0.5 * cfg.sole_size_xy[1]
                sx = torch.tensor([1.0, 1.0, -1.0, -1.0], device=self.device).view(1, 1, 4)
                sy = torch.tensor([1.0, -1.0, 1.0, -1.0], device=self.device).view(1, 1, 4)
                lx = (cx + hx * sx).expand(self.num_envs, 2, 4); ly = (hy * sy).expand(self.num_envs, 2, 4)
                lz = torch.full_like(lx, cfg.sole_z)
                w, x, y, z = (q[..., i].unsqueeze(-1) for i in range(4))
                # world z of R(q) @ [lx, ly, lz]: third row of the rotation matrix
                zz = (2 * (x * z - w * y)) * lx + (2 * (y * z + w * x)) * ly + (1 - 2 * (x * x + y * y)) * lz
                foot_z = p[..., 2] + zz.min(dim=-1).values                                  # lowest corner, [N, 2]
            else:
                foot_z = self.robot.data.body_link_pos_w[:, self._feet_body_ids_robot, 2]
            clear = torch.stack((foot_z[:, 0] - foot_z[:, 1], foot_z[:, 1] - foot_z[:, 0]), dim=1)
            if getattr(cfg, "gait_swing_profile", "square") == "sine":
                # Track 4 slow: the target height rises from 0 at the edge of the swing window to
                # the peak at mid-swing. The square target paid nothing for a foot still on its way
                # up, i.e. it paid for snapping the foot off the floor the instant the window opened.
                _h = cfg.gait_swing_height_m * torch.clamp((s_ph.abs() - db) / max(1.0 - db, 1.0e-6), 0.0, 1.0)
                lift = torch.exp(-torch.square((clear - _h.unsqueeze(1)) / cfg.gait_swing_height_sigma_m))
            else:
                lift = torch.exp(-torch.square((clear - cfg.gait_swing_height_m) / cfg.gait_swing_height_sigma_m))
            r_gait_swing_height = (swing.float() * lift).sum(dim=1) * cfg.rew_gait_swing_height * dt
            # swing foot touching the floor at all (any corner, any force) -- a scuff, not a step
            r_swing_scuff = (swing & in_contact).float().sum(dim=1) * cfg.rew_swing_scuff * dt
            self._episode_sums["swing_sole_clear_mm"] += (swing.float() * clear).sum(dim=1) * 1000.0 * dt
        else:
            r_swing_scuff = torch.zeros(self.num_envs, device=self.device)
            r_gait_contact = torch.zeros(self.num_envs, device=self.device)
            r_gait_swing_height = torch.zeros(self.num_envs, device=self.device)

        rewards = {
            "alive": r_alive,
            "forward_progress": r_forward_progress,
            "lin_vel_tracking": r_lin_vel_tracking,
            "ang_vel_tracking": r_ang_vel_tracking,
            "base_rotation": r_base_rotation,
            "lean_bias": r_lean_bias,
            "lean_bias_x": r_lean_bias_x,
            "step_chatter": r_step_chatter,
            "foot_flat": r_foot_flat,
            "ankle_hip_flat": r_ankle_hip_flat,
            "base_height": r_base_height,
            "lin_vel_penalty": r_lin_vel_penalty,
            "ang_vel_penalty": r_ang_vel_penalty,
            "feet_air_time": r_feet_air_time,
            "capture_point": r_capture_point,
            "stance_feet_slip": r_stance_feet_slip,
            "foot_placement": r_foot_placement,
            "feet_distance": r_feet_distance,
            "knee_distance": r_knee_distance,
            "foot_knee_distance": r_foot_knee_distance,
            "arm_default_pose": r_arm_default_pose,
            "arm_symmetry": r_arm_symmetry,
            "arm_symmetry_bias": r_arm_symmetry_bias,
            "joint_velocities": r_joint_velocities,
            "joint_accelerations": r_joint_accelerations,
            "joint_torques": r_joint_torques,
            "action_rate": r_action_rate,
            "action_smoothness": r_action_smoothness,
            "termination": r_termination,
            "gait_contact": r_gait_contact,
            "gait_swing_height": r_gait_swing_height,
            "swing_scuff": r_swing_scuff,
        }
        reward = torch.sum(torch.stack(list(rewards.values())), dim=0)

        for key, value in rewards.items():
            self._episode_sums[key] += value
        return reward

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        time_out = self.episode_length_buf >= self.max_episode_length - 1

        tilted = self.robot.data.projected_gravity_b[:, 2] > -self._tilt_cos_threshold

        net_contact_forces = self.contact_sensor.data.net_forces_w_history
        torso_contact = torch.any(
            torch.max(torch.norm(net_contact_forces[:, :, self._torso_body_id], dim=-1), dim=1)[0] > 1.0, dim=1
        )

        # Stage A2: the DeepMimic reference-deviation termination is DELETED. It killed any episode
        # whose leg pose strayed from the reference, which is precisely how a catch-step begins --
        # the policy's only survivable answer was to stiffen on the reference and topple. Falling
        # (tilt past max_tilt_deg, or the torso touching anything) is the only way to die now.
        died = tilted | torso_contact
        return died, time_out

    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None or len(env_ids) == self.num_envs:
            env_ids = self.robot._ALL_INDICES
        self.robot.reset(env_ids)
        super()._reset_idx(env_ids)

        self._actions[env_ids] = 0.0
        self._previous_actions[env_ids] = 0.0
        self._previous_previous_actions[env_ids] = 0.0
        self._target_joint_pos[env_ids] = self._default_ctrl_joint_pos[env_ids]
        self._processed_joint_pos[env_ids] = self._default_ctrl_joint_pos[env_ids]
        self._servo_target[env_ids] = self._default_ctrl_joint_pos[env_ids]
        # A reset ends any in-flight disturbance -- clear the window and the privileged push obs
        # together, so a fresh episode never inherits a stale impulse.
        self._grav_y_ema[env_ids] = 0.0
        self._grav_x_ema[env_ids] = 0.0
        self._arm_mismatch_ema[env_ids] = 0.0
        self._arm_relax_left[env_ids] = 0
        self._cp_calm_s[env_ids] = 0.0
        self._cp_dist_ema[env_ids] = 0.0
        self._ah_err_ema[env_ids] = 0.0
        self._push_window_left[env_ids] = 0
        self._push_force_b[env_ids] = 0.0
        self._push_torque_b[env_ids] = 0.0
        if self.cfg.student_history_len > 0:
            self._student_obs_history[env_ids] = 0.0
        if self._actor_hist is not None:
            self._actor_hist[env_ids] = 0.0

        # resample per-episode sensor bias (Table IV) and system delay
        num_reset = len(env_ids)
        self._encoder_bias[env_ids] = sample_uniform(
            *self.cfg.bias_joint_encoder_range, (num_reset, self._encoder_bias.shape[-1]), self.device
        )
        self._imu_accel_bias[env_ids] = sample_uniform(
            *self.cfg.bias_imu_accel_range, (num_reset, 3, 3), self.device
        )
        self._imu_gyro_bias[env_ids] = sample_uniform(
            *self.cfg.bias_imu_gyro_range, (num_reset, 3, 3), self.device
        )
        _zb = math.radians(float(getattr(self.cfg, "joint_zero_bias_deg", 0.0) or 0.0))
        if _zb > 0.0:
            if self._zero_bias is None:
                self._zero_bias = torch.zeros_like(self._default_ctrl_joint_pos)
            self._zero_bias[env_ids] = sample_uniform(
                -_zb, _zb, (num_reset, self._zero_bias.shape[-1]), self.device
            )
        if getattr(self.cfg, "foot_imu_corrupt", False):
            _s = torch.rand(num_reset, 2, device=self.device)
            _clean = torch.rand(num_reset, 2, device=self.device) < float(self.cfg.foot_imu_clean_frac)
            self._fimu_scale[env_ids] = torch.where(_clean, torch.zeros_like(_s), _s)
            self._fimu_freeze[env_ids] = 0
        _mb = math.radians(float(getattr(self.cfg, "imu_mount_bias_deg", 0.0) or 0.0))
        if _mb > 0.0:
            if self._imu_mount_R is None:
                self._imu_mount_R = torch.eye(3, device=self.device).repeat(self.num_envs, 1, 1)
            _pr = sample_uniform(-_mb, _mb, (num_reset, 2), self.device)
            _cp, _sp = torch.cos(_pr[:, 0]), torch.sin(_pr[:, 0])
            _cr, _sr = torch.cos(_pr[:, 1]), torch.sin(_pr[:, 1])
            _o, _z = torch.ones_like(_cp), torch.zeros_like(_cp)
            _Ry = torch.stack((_cp, _z, -_sp, _z, _o, _z, _sp, _z, _cp), dim=-1).reshape(-1, 3, 3)
            _Rx = torch.stack((_o, _z, _z, _z, _cr, -_sr, _z, _sr, _cr), dim=-1).reshape(-1, 3, 3)
            self._imu_mount_R[env_ids] = torch.bmm(_Ry, _Rx)
        if self.cfg.mg90s_hifi:
            # Stage B: the BASELINE transport latency is measured, 26-42 ms end to end -- not the
            # old U(0, 30) ms, which included "no latency at all" as a third of its mass. The spikes
            # on top of it are drop-outs, handled per step in _pre_physics_step, not here.
            lo_ms, hi_ms = self.cfg.hifi.transport_delay_range_ms
            # 2026-11-26 latency curriculum (opt-in): ramp the range from `lat_curriculum_from_ms`
            # to the cfg range over `lat_curriculum_iters` policy iterations, starting at fraction
            # `lat_curriculum_start` (re-based on resume, like the push curriculum).
            if float(getattr(self.cfg, "lat_curriculum_iters", 0.0)) > 0.0:
                _it = self.common_step_counter / max(1, int(self.cfg.push_curriculum_steps_per_iter))
                _s0 = float(self.cfg.lat_curriculum_start)
                _f = min(1.0, _s0 + (1.0 - _s0) * _it / float(self.cfg.lat_curriculum_iters))
                _lo0, _hi0 = self.cfg.lat_curriculum_from_ms
                lo_ms, hi_ms = _lo0 + (lo_ms - _lo0) * _f, _hi0 + (hi_ms - _hi0) * _f
                self._lat_curriculum_frac = _f
            lo_steps = int(round(lo_ms * 1e-3 / self.physics_dt))
            hi_steps = int(round(hi_ms * 1e-3 / self.physics_dt))
            hi_steps = min(hi_steps, self.cfg.system_delay_max_steps)
            self._delay_steps[env_ids] = torch.randint(
                lo_steps, hi_steps + 1, (num_reset,), device=self.device
            )
        else:
            self._delay_steps[env_ids] = torch.randint(
                0, self.cfg.system_delay_max_steps + 1, (num_reset,), device=self.device
            )
        self._delay_buffer[env_ids] = self._default_ctrl_joint_pos[env_ids].unsqueeze(1)
        # re-seed the IMU low-pass from the next real reading rather than carrying the previous
        # episode's filter state across a teleport.
        self._imu_lp_primed = False

        if self.cfg.mg90s_hifi:
            # a fresh episode starts with a fresh PWM frame phase and a freshly drawn gearbox slop
            # (D6). The servo register itself is seeded at the END of this method, once the spawn
            # pose is settled.
            self._zoh_offset[env_ids] = torch.randint(
                0, max(self.cfg.hifi.zoh_period_steps, 1), (num_reset,), device=self.device
            )
            # Stage B: draw each joint around ITS OWN measured centre, +-BENCH_SPREAD (wider for the
            # six joints that were never instrumented). The old code drew ONE scale per env and
            # applied it to every joint, which is a different physical claim: it says the robot's
            # gearboxes are all identical to each other and merely unknown as a set. They are not --
            # backlash spans 0.026-0.069 rad joint to joint, and the same joint measures the same
            # way every sweep, so the policy should be able to learn "this joint is the loose one".
            spread = self._bench_spread
            n_j = self._deadband_rad.shape[1]
            db_scale = 1.0 + spread * sample_uniform(-1.0, 1.0, (num_reset, n_j), self.device)
            sp_scale = 1.0 + spread * sample_uniform(-1.0, 1.0, (num_reset, n_j), self.device)
            self._deadband_rad[env_ids] = self._bench_backlash * db_scale
            self._servo_speed[env_ids] = torch.clamp(self._bench_speed * sp_scale, min=0.5)
            self._dropout_left[env_ids] = 0
            # the servo loop's own view of the world restarts at the spawn pose, not at whatever
            # the previous episode left in its dead-time buffers
            self._servo_cmd_hist[env_ids] = self._default_ctrl_joint_pos[env_ids].unsqueeze(1)
            self._servo_pos_hist[env_ids] = self._default_ctrl_joint_pos[env_ids].unsqueeze(1)
            self._servo_ref[env_ids] = self._default_ctrl_joint_pos[env_ids]
            self._servo_rate[env_ids] = 0.0
            self._m_theta[env_ids] = self._default_ctrl_joint_pos[env_ids]
            self._m_omega[env_ids] = 0.0
            _pr = getattr(self.cfg.hifi, "phys_pband_range_rad", None)
            if _pr is not None:
                self._phys_pband[env_ids] = sample_uniform(float(_pr[0]), float(_pr[1]), (len(env_ids), 1), self.device)
            _kr = getattr(self.cfg.hifi, "phys_kv_range_s", None)
            if _kr is not None:
                self._phys_kv[env_ids] = sample_uniform(float(_kr[0]), float(_kr[1]), (len(env_ids), 1), self.device)
            _wr = getattr(self.cfg.hifi, "phys_omega0_scale_range", None)
            if _wr is not None:
                self._phys_w0s[env_ids] = sample_uniform(float(_wr[0]), float(_wr[1]), (len(env_ids), 1), self.device)
            self._m_duty[env_ids] = 0.0

        # per-env adaptive command curriculum (Legged-Gym style): an env that survives its full
        # episode earns a wider command range next episode; an env that falls gets it narrowed.
        # Balance is never sacrificed to walking pressure -- each env ramps at its own proven pace.
        # cmd_curriculum_frozen: skip the adapt entirely so _cmd_scale stays pinned at
        # cmd_curriculum_init for every env, every episode -- see its cfg comment.
        if self.cfg.cmd_curriculum_frozen:
            self._cmd_scale[env_ids] = self.cfg.cmd_curriculum_init
        else:
            fell = self.reset_terminated[env_ids]
            survived = self.reset_time_outs[env_ids]
            scale = self._cmd_scale[env_ids]
            scale = torch.where(fell, scale * self.cfg.cmd_curriculum_down, scale)
            scale = torch.where(survived, scale * self.cfg.cmd_curriculum_up, scale)
            self._cmd_scale[env_ids] = torch.clamp(scale, self.cfg.cmd_curriculum_min, 1.0)

        # resample velocity commands, scaled by the env's earned curriculum level
        self._commands[env_ids, 0] = self._cmd_scale[env_ids] * sample_uniform(
            *self.cfg.command_lin_vel_x_range, (num_reset,), self.device
        )
        self._commands[env_ids, 1] = self._cmd_scale[env_ids] * sample_uniform(
            *self.cfg.command_lin_vel_y_range, (num_reset,), self.device
        )
        self._commands[env_ids, 2] = self._cmd_scale[env_ids] * sample_uniform(
            *self.cfg.command_ang_vel_z_range, (num_reset,), self.device
        )
        if self.cfg.gait_clock_period_s > 0.0:
            self._gait_phase[env_ids] = torch.rand(num_reset, device=self.device)
            _prange = getattr(self.cfg, "gait_clock_period_range", None)
            if _prange is not None:
                self._gait_period_s[env_ids] = sample_uniform(
                    float(_prange[0]), float(_prange[1]), (num_reset,), self.device
                )
            stand = torch.rand(num_reset, device=self.device) < self.cfg.stand_env_frac
            self._stand_env[env_ids] = stand
            self._commands[env_ids] = torch.where(stand.unsqueeze(1), 0.0, self._commands[env_ids])
            self._walk_start_left[env_ids] = -1
            _wsf = float(getattr(self.cfg, "walk_start_frac", 0.0))
            if _wsf > 0.0:
                late = (~stand) & (torch.rand(num_reset, device=self.device) < _wsf)
                lo, hi = self.cfg.walk_start_delay_range_s
                steps = torch.clamp((sample_uniform(float(lo), float(hi), (num_reset,), self.device)
                                     / self.step_dt).long(), min=1)
                self._walk_cmd_hold[env_ids] = self._commands[env_ids]
                self._commands[env_ids] = torch.where(late.unsqueeze(1), 0.0, self._commands[env_ids])
                self._stand_env[env_ids] = stand | late
                self._walk_start_left[env_ids] = torch.where(late, steps, torch.full_like(steps, -1))

        # joint state: default pose (zero pose, all 16 controlled joints -- arms included, since
        # they are actuated by the policy rather than held stiff, D3).
        # Stage A2: Reference State Initialization is DELETED. RSI spawned a fraction of episodes
        # mid-gait ON the reference pose, with the reference's joint velocity and a matching base
        # velocity; none of that exists any more, and there is nothing to drop into. Every episode
        # now starts standing at the default pose, which is also the state the real robot boots in.
        joint_pos = self.robot.data.default_joint_pos[env_ids].clone()
        joint_vel = self.robot.data.default_joint_vel[env_ids].clone()

        # base pose: default root state + small xy/yaw jitter. Mass/friction/COM/actuator-gain
        # randomization (Table IV) is handled by the EventManager (see EventCfg) during
        # super()._reset_idx() above, not here.
        default_root_state = self.robot.data.default_root_state[env_ids]
        default_root_state[:, :3] += self.scene.env_origins[env_ids]
        default_root_state[:, 0] += sample_uniform(-0.05, 0.05, (num_reset,), self.device)
        default_root_state[:, 1] += sample_uniform(-0.05, 0.05, (num_reset,), self.device)

        if self.cfg.mg90s_hifi:
            # Seed the servo's input register with the pose the robot actually spawns in. Quantized,
            # because a register can only ever hold a value the driver can express.
            self._target_joint_pos[env_ids] = quantize_targets(
                self._target_joint_pos[env_ids], self.cfg.hifi.quantization_rad
            )
            self._zoh_target[env_ids] = self._target_joint_pos[env_ids]

        self.robot.write_root_pose_to_sim(default_root_state[:, :7], env_ids)
        self.robot.write_root_velocity_to_sim(default_root_state[:, 7:], env_ids)
        self.robot.write_joint_state_to_sim(joint_pos, joint_vel, None, env_ids)

        # log per-term episode reward sums to TensorBoard, so "every term finite and sane
        # magnitude" is directly visible per-term rather than only in the summed total.
        extras = dict()
        for key in self._episode_sums.keys():
            episodic_sum_avg = torch.mean(self._episode_sums[key][env_ids])
            extras["Episode_Reward/" + key] = episodic_sum_avg / self.max_episode_length_s
            self._episode_sums[key][env_ids] = 0.0
        extras["Curriculum/mean_cmd_scale"] = torch.mean(self._cmd_scale)
        # Stage A3: log the push curriculum alongside the command curriculum -- the divisor bug hid
        # for four training runs precisely because this number was never plotted. `push_window_s`
        # is the recovery window in SECONDS, logged so its unit can never silently drift again
        # (the old code's comment said 0.5 s for what has always been 0.25 s at 100 Hz).
        extras["Curriculum/push_scale"] = torch.tensor(
            self._push_curriculum_scale, device=self.device
        )
        extras["Curriculum/push_window_s"] = torch.tensor(
            self.cfg.push_recovery_window_steps * self.step_dt, device=self.device
        )
        if hasattr(self, "_lat_curriculum_frac"):
            extras["Curriculum/lat_frac"] = torch.tensor(self._lat_curriculum_frac, device=self.device)
        self.extras["log"] = dict()
        self.extras["log"].update(extras)
