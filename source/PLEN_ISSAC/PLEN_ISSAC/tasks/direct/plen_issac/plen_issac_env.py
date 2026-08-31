# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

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

from .actuators import apply_mg90s_proxy
from .plen_issac_env_cfg import LEG_JOINT_NAMES, PlenIssacEnvCfg


class PlenIssacEnv(DirectRLEnv):
    cfg: PlenIssacEnvCfg

    def __init__(self, cfg: PlenIssacEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        self._leg_dof_idx, _leg_names = self.robot.find_joints(LEG_JOINT_NAMES)
        self._default_leg_joint_pos = self.robot.data.default_joint_pos[:, self._leg_dof_idx].clone()
        # Local (within the 12-leg-joint vector) indices of the two hip-yaw joints. The policy was
        # observed driving these to their ±90° limits to splay the feet into a line (a degenerate
        # "widen the base" exploit) before toppling -- penalized in _get_rewards to remove it.
        self._hip_yaw_local = torch.tensor(
            [i for i, n in enumerate(_leg_names) if n in ("rb_servo_r_hip", "lb_servo_l_hip")],
            dtype=torch.long, device=self.device,
        )
        # Local indices of the two knee joints, for the knee_abs_err telemetry (2026-07-16): the
        # objective "is the knee actually tracking its reference swing" TensorBoard signal used by
        # the post-damping-fix retrain kill-gate (see HANDOFF.md Path A).
        self._knee_local = torch.tensor(
            [i for i, n in enumerate(_leg_names) if n in ("r_knee_r_shin", "l_knee_l_shin")],
            dtype=torch.long, device=self.device,
        )
        # Reference-gait imitation table (see _get_rewards): PLEN2's OFFICIAL Walk_Forward
        # keyframes (motions/46_Walk_Forward.json, loop frames 2-7 = one 1.58 s stride cycle),
        # converted to URDF joint conventions. Signs calibrated 2026-07-11 by static-FK scoring
        # (per-joint world-axis normalization -- URDF pitch axes ALTERNATE within a leg -- then
        # s_pitch=-1, s_roll=-1, right-side value mirror; winner shows clean alternating
        # 2 cm lifts + 4 cm strides in FK). cfg.gait_cycle_time_s must equal the cycle length.
        self._gait_ref_table = self._build_gait_ref_table(_leg_names)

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

        self._actions = torch.zeros(self.num_envs, self.cfg.action_space, device=self.device)
        self._previous_actions = torch.zeros(self.num_envs, self.cfg.action_space, device=self.device)
        self._previous_previous_actions = torch.zeros(self.num_envs, self.cfg.action_space, device=self.device)
        # a(t): raw-scaled policy target, set once per decimated (100 Hz) policy step
        self._target_joint_pos = self._default_leg_joint_pos.clone()
        # q_cmd(t): EMA-filtered PD target, updated every physics substep (1000 Hz) -- paper eq. 1
        self._processed_joint_pos = self._default_leg_joint_pos.clone()
        # Phase 5a: MG90S proxy's own held internal reference (backlash+slew-limited version of
        # q_cmd(t)) -- this is what actually reaches set_joint_position_target.
        self._servo_target = self._default_leg_joint_pos.clone()

        # velocity commands (vx, vy, wz)
        self._commands = torch.zeros(self.num_envs, 3, device=self.device)
        # Path B residual mode (2026-07-16): whether each env's current episode started via RSI
        # (True = spawned ON the reference, no amplitude ramp needed) -- set in _reset_idx.
        self._rsi_started = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        # effective reference amplitude actually executed this step (amp x post-reset ramp in
        # residual mode, plain amp otherwise) -- written by _pre_physics_step, consumed by
        # _get_rewards/_get_dones so imitation scoring and the deviation cull always compare
        # against the reference the feedforward is actually commanding, never a bigger one.
        self._ref_amp_eff = torch.zeros(self.num_envs, device=self.device)
        # per-env command-curriculum scale in [cmd_curriculum_min, 1.0]; see _reset_idx
        self._cmd_scale = torch.full(
            (self.num_envs,), self.cfg.cmd_curriculum_init, device=self.device
        )

        # Phase 7 student proprio-history window (N, H, 62), newest frame last; zeroed on reset.
        # Only allocated when distillation asks for it (cfg.student_history_len > 0) -- PPO runs
        # carry no cost. Emitted flattened as the "student_history" obs key in _get_observations.
        if self.cfg.student_history_len > 0:
            self._student_obs_history = torch.zeros(
                self.num_envs,
                self.cfg.student_history_len,
                self.cfg.observation_space,
                device=self.device,
            )

        # gait phase clock in [0, 1) for the Phase 3 "contact state" reward's target-contact signal
        self._gait_phase = torch.zeros(self.num_envs, device=self.device)

        self._tilt_cos_threshold = math.cos(math.radians(self.cfg.max_tilt_deg))

        # per-env sensor bias (Table IV) -- sampled once per episode reset, held fixed for the
        # episode (unlike Table II's per-step noise, added directly in _get_observations).
        self._encoder_bias = torch.zeros(self.num_envs, 12, device=self.device)
        self._imu_accel_bias = torch.zeros(self.num_envs, 3, 3, device=self.device)  # [torso, l_foot, r_foot]
        self._imu_gyro_bias = torch.zeros(self.num_envs, 3, 3, device=self.device)

        # system delay (Table IV): per-env random delay in physics substeps (sim runs at 1000 Hz,
        # so 1 substep = 1 ms), applied to the target joint position signal before the EMA filter.
        self._delay_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        max_delay = self.cfg.system_delay_max_steps
        self._delay_buffer = self._default_leg_joint_pos.unsqueeze(1).repeat(1, max_delay + 1, 1)

        # privileged-obs tracking buffers written by the custom EventCfg terms in mdp/events.py
        # (see plen_issac_env_cfg.py). "reset"-mode events (com_displacement, physics_material)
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

        self._episode_sums = {
            key: torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
            for key in [
                "alive", "hip_yaw", "gait_imitation", "swing_contact", "forward_progress",
                "foot_placement",
                "lin_vel_tracking", "ang_vel_tracking", "base_rotation", "base_height",
                "lin_vel_penalty", "ang_vel_penalty", "contact_state", "feet_air_time",
                "feet_clearance", "stance_feet_slip", "feet_distance", "knee_distance",
                "foot_knee_distance", "joint_positions", "joint_velocities", "joint_accelerations",
                "joint_torques", "action_rate", "action_smoothness", "termination",
                "knee_abs_err",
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

    def _build_gait_ref_table(self, leg_names: list[str], n_samples: int = 160) -> torch.Tensor:
        """(n_samples, 12) joint-offset table for one Walk_Forward stride cycle, URDF conventions.

        Linear interpolation between the loop keyframes (2-7), cyclic. Values are offsets from
        the default pose [rad]; sampled by gait phase in _get_rewards.
        """
        import json
        from pathlib import Path

        motion_path = Path(__file__).resolve().parents[4] / "motions" / "46_Walk_Forward.json"
        frames = json.load(open(motion_path))["frames"]
        loop = [f for f in frames if 2 <= f["@index"] <= 7]
        durations = [f["transition_time_ms"] / 1000.0 for f in loop]
        cycle = sum(durations)
        # device -> (URDF joint, net multiplier). Two-pass FK calibration (2026-07-11):
        # PITCH: s=-1 with right-side value mirror (validated by alternating 2 cm lifts /
        #   4 cm strides + knees bending into their asymmetric-limit wide side).
        # ROLL: s=+1 with NO mirror (validated by feet never crossing, min separation 0.031 m,
        #   and both feet swaying together +-4 cm = weight shift; mirrored rolls scissor the
        #   legs into each other -- the "legs cross" seen in the GUI).
        # Net per-device multiplier = s_group / world_axis_sign * (pitch-only right mirror).
        dev2j = {
            "left_thigh_yaw": ("lb_servo_l_hip", 1.0),
            "right_thigh_yaw": ("rb_servo_r_hip", 1.0),
            "left_thigh_roll": ("l_hip_l_thigh", 1.0),
            "right_thigh_roll": ("r_hip_r_thigh", 1.0),
            "left_thigh_pitch": ("l_thigh_l_knee", -1.0),
            "right_thigh_pitch": ("r_thigh_r_knee", -1.0),
            "left_knee_pitch": ("l_knee_l_shin", -1.0),
            "right_knee_pitch": ("r_knee_r_shin", -1.0),
            "left_foot_pitch": ("l_shin_l_ankle", 1.0),
            "right_foot_pitch": ("r_shin_r_ankle", 1.0),
            "left_foot_roll": ("l_ankle_l_foot", -1.0),
            "right_foot_roll": ("r_ankle_r_foot", -1.0),
        }
        # keyframe matrix (n_frames, 12) in leg-local joint order
        n_frames = len(loop)
        kf = torch.zeros(n_frames, 12)
        for fi, f in enumerate(loop):
            vals = {o["device"]: o["value"] for o in f["outputs"]}
            for dev, (jname, mult) in dev2j.items():
                kf[fi, leg_names.index(jname)] = vals[dev] * math.pi / 1800.0 * mult
        # cyclic linear interpolation: frame fi's pose is reached at cumulative time end[fi]
        ends = torch.cumsum(torch.tensor(durations), dim=0)
        table = torch.zeros(n_samples, 12)
        for s in range(n_samples):
            t = (s / n_samples) * cycle
            fi = int(torch.searchsorted(ends, torch.tensor(t), right=True).item()) % n_frames
            t0 = 0.0 if fi == 0 else ends[fi - 1].item()
            a = (t - t0) / durations[fi]
            prev = kf[fi - 1] if fi > 0 else kf[-1]
            table[s] = prev + a * (kf[fi] - prev)
        table = table.to(self.device)

        # -- forward-stride amplification (2026-07-14, "1a") --
        # FK verification (fk_foot_traj.py, fixed base) confirmed the raw reference is a GEOMETRICALLY
        # CORRECT forward walk -- stance foot rakes backward rel. body (body vaults forward), swing
        # foot plants ~2.2 cm AHEAD -- but the stride is tiny (~2.8 cm) and dynamically the body loses
        # it to stance-foot slip (marches in place / drifts, v1-v5). Amplifying the SAGITTAL (fore-aft)
        # joints around their per-cycle mean enlarges the stride WITHOUT changing its (verified-forward)
        # sign or the mean posture: bigger steps place the swing foot further ahead and sweep the stance
        # foot further back, so more of the forward placement survives partial slip. Roll/yaw channels
        # (weight shift, kept as-is) are untouched. Re-verify direction with fk_foot_traj.py after any
        # gain change; the joint-limit clamp below still applies.
        sagittal_joints = [
            "l_thigh_l_knee", "r_thigh_r_knee",   # hip pitch (dominant fore-aft)
            "l_knee_l_shin", "r_knee_r_shin",     # knee pitch
            "l_shin_l_ankle", "r_shin_r_ankle",   # ankle pitch
        ]
        sag_cols = torch.tensor([leg_names.index(j) for j in sagittal_joints],
                                dtype=torch.long, device=self.device)
        g = self.cfg.ref_sagittal_gain
        col_mean = table[:, sag_cols].mean(dim=0, keepdim=True)  # (1, n_sag) per-joint cycle mean
        table[:, sag_cols] = col_mean + g * (table[:, sag_cols] - col_mean)

        # -- late-stance ankle push-off (2026-07-15, "v7") --
        # A phase-localized plantarflexion bump on each ankle-pitch joint near ITS toe-off. Unlike the
        # sagittal amplification above (which enlarges the whole swing -- much of it airborne, hence
        # non-propulsive: v6 marched in place), this fires while the foot is in STANCE contact, raking
        # it further back/down so imitating it exerts a real backward ground push -> forward
        # propulsion. Sign is set so the stance foot rakes more backward at toe-off (FK-verified).
        pushoff = self.cfg.ref_ankle_pushoff
        if pushoff != 0.0:
            width = self.cfg.ref_ankle_pushoff_width
            phases = torch.arange(n_samples, device=self.device).float() / n_samples  # (S,)

            def _bump(center: float) -> torch.Tensor:
                d = torch.remainder(phases - center + 0.5, 1.0) - 0.5  # signed cyclic phase distance
                inside = (d.abs() < width).float()
                return inside * 0.5 * (1.0 + torch.cos(math.pi * d / width))  # raised cosine, peak 1

            l_ankle = leg_names.index("l_shin_l_ankle")
            r_ankle = leg_names.index("r_shin_r_ankle")
            # left leg stance ends ~phase 0.5, right leg stance ends ~phase 1.0 (target_contact convention).
            # MIRRORED SIGNS: the two ankle-pitch axes are mirror-opposite (same gotcha as the reference's
            # pitch mirror), so the same offset rakes one foot back and the other forward. FK (2026-07-15,
            # +0.15 A/B vs 0.0) fixed left=-, right=+ so BOTH stance feet rake further back at toe-off.
            table[:, l_ankle] = table[:, l_ankle] - pushoff * _bump(0.47)
            table[:, r_ankle] = table[:, r_ankle] + pushoff * _bump(0.97)

        # -- hip-yaw pelvic rotation (2026-07-15, "v8") --
        # The raw reference has ZERO hip yaw (measured from the keyframes), so the pelvis never
        # rotates. Add an anti-phase sinusoid to the two thigh-yaw joints: as one hip yaws forward the
        # other yaws back (pelvic rotation), which carries the swing leg further ahead -> longer stride
        # and forward drive. Anti-phase sign is FK-checked (swing foot must plant at least as far
        # forward, not veer). The rew_hip_yaw penalty is re-referenced to this target in _get_rewards.
        yaw_amp = self.cfg.ref_hip_yaw_amp
        if yaw_amp != 0.0:
            l_yaw = leg_names.index("lb_servo_l_hip")
            r_yaw = leg_names.index("rb_servo_r_hip")
            yaw_phase = torch.arange(n_samples, device=self.device).float() / n_samples
            wave = torch.sin(2.0 * math.pi * yaw_phase)  # (S,), one cycle per stride
            # IN-PHASE (2026-07-15, user call): both hips yaw the SAME direction each half-cycle (a
            # coordinated pelvic twist) rather than opposite ways. FK-checked to still plant forward.
            table[:, l_yaw] = table[:, l_yaw] + yaw_amp * wave
            table[:, r_yaw] = table[:, r_yaw] + yaw_amp * wave

        # Clamp into the URDF joint limits (with margin): the official knee keyframes peak at
        # 1.056 rad vs the URDF's 0.9 limit, and several limits are asymmetric (e.g. thigh roll
        # -1.5..+0.15) -- unclamped, those channels pin at their limits ("all angles at max",
        # observed in the GUI 2026-07-11). Flattening the brief peaks is acceptable for a
        # reference; table entries are offsets from the default pose, so shift by default first.
        limits = self.robot.data.joint_pos_limits[0, self._leg_dof_idx, :]  # (12, 2) lo/hi
        default = self._default_leg_joint_pos[0]  # (12,)
        margin = 0.02
        lo = limits[:, 0] - default + margin
        hi = limits[:, 1] - default - margin
        table = torch.clamp(table, min=lo.unsqueeze(0), max=hi.unsqueeze(0))
        return table

    def _sample_ref(self, phase: torch.Tensor) -> torch.Tensor:
        """Linearly interpolate the reference table at `phase` (N,) -> UNSCALED joint targets (N, 12).

        The single shared implementation for every reference consumer (imitation reward, deviation
        termination, RSI reset pose, residual-mode feedforward) -- previously sample-coded in three
        places that could drift apart. Callers apply their own amplitude scaling.
        """
        n_samples = self._gait_ref_table.shape[0]
        idx = phase * n_samples
        i0 = idx.long().clamp(max=n_samples - 1)
        i1 = (i0 + 1) % n_samples
        frac = (idx - i0.float()).unsqueeze(-1)
        return self._gait_ref_table[i0] * (1.0 - frac) + self._gait_ref_table[i1] * frac

    def _standing_mask(self) -> torch.Tensor:
        """(N,) bool: env is commanded to STAND -- every command channel inside its deadband.

        Stateless on purpose (recomputed from the live commands wherever needed) so it can never
        go stale across resets. With both deadbands at 0.0 the strict '<' makes this all-False,
        disabling the stand-mode machinery entirely (pre-2026-07-16 behavior). Deadbands are
        compared against the ACTUAL (curriculum-scaled) command, matching what every reward sees.
        """
        cfg = self.cfg
        return (
            (self._commands[:, 0].abs() < cfg.stand_cmd_deadband_lin)
            & (self._commands[:, 1].abs() < cfg.stand_cmd_deadband_lin)
            & (self._commands[:, 2].abs() < cfg.stand_cmd_deadband_ang)
        )

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self._previous_previous_actions = self._previous_actions.clone()
        self._previous_actions = self._actions.clone()
        self._actions = actions.clone()

        # advance the gait clock FIRST (moved ahead of the target computation for Path B,
        # 2026-07-16): the residual feedforward must sample the same phase the reward and
        # termination checks score against after this step -- using the stale phase would be a
        # one-policy-step reference lag. A no-op reordering for pure-policy mode, whose target
        # doesn't depend on phase. FROZEN for stand-commanded envs: a ticking clock at zero
        # command is pure noise input (see cfg stand_cmd_deadband_*). Commands are per-episode
        # constant (resampled only in _reset_idx), so an env is stand/walk for its whole episode
        # and the freeze never creates a mid-episode phase discontinuity; if commands ever become
        # resampled mid-episode, freezing still holds the phase CONTINUOUS at the freeze point
        # (no jump on freeze or resume by construction).
        advanced = (self._gait_phase + self.step_dt / self.cfg.gait_cycle_time_s) % 1.0
        self._gait_phase = torch.where(self._standing_mask(), self._gait_phase, advanced)

        amp = torch.clamp(self._commands[:, 0].abs() / self.cfg.imitation_full_speed, max=1.0)
        if self.cfg.residual_mode:
            # Path B (HANDOFF §4): a(t) = default + amp_eff*ref(phase) + action_scale*action.
            # Zero action = track the (speed-scaled) reference exactly; the policy learns
            # corrections/stabilization, not the swing itself. amp_eff ramps 0->amp over
            # ref_amp_ramp_s after NON-RSI resets (episode_length_buf is 0 on the first post-reset
            # step) so a standing start is never step-commanded onto a mid-swing reference; RSI
            # envs start ON the reference with matching joint velocity and skip the ramp. Inside
            # the stand deadband amp=0, so the feedforward vanishes and zero action holds default.
            ramp = torch.clamp(
                self.episode_length_buf.float() * self.step_dt / self.cfg.ref_amp_ramp_s, max=1.0
            )
            amp_eff = amp * torch.where(self._rsi_started, torch.ones_like(ramp), ramp)
            self._target_joint_pos = (
                self._default_leg_joint_pos
                + amp_eff.unsqueeze(-1) * self._sample_ref(self._gait_phase)
                + self.cfg.action_scale * self._actions
            )
        else:
            # a(t) = scaled action + default pose offset (paper eq. 1's "latest scaled action")
            amp_eff = amp
            self._target_joint_pos = self.cfg.action_scale * self._actions + self._default_leg_joint_pos
        # what imitation reward + deviation termination must score against THIS step: the
        # amplitude the feedforward is actually executing (ramped in residual mode). Scoring the
        # un-ramped full reference during the ramp window would charge the policy for a gap the
        # env itself created -- and could spuriously trip the deviation cull right at grace expiry.
        self._ref_amp_eff = amp_eff

    def _apply_action(self) -> None:
        # runs every physics substep (1000 Hz): EMA filter converges toward the held target a(t)
        # across the ~10 substeps of one decimated policy step, matching the paper's control loop.
        # System delay (Table IV, [0,10] ms): push a(t) into a per-substep ring buffer and read back
        # the value from `_delay_steps` substeps ago -- feeds the EMA filter a stale target rather
        # than a fresh one, modeling real control-loop latency.
        self._delay_buffer = torch.cat(
            (self._delay_buffer[:, 1:, :], self._target_joint_pos.unsqueeze(1)), dim=1
        )
        # Index off the BUFFER's own length, not cfg.system_delay_max_steps. The buffer is allocated
        # once in __init__ from the cfg value; anything that later changes that cfg field (the delay
        # and backlash sweeps pin it per row to keep resets from re-randomizing) would otherwise
        # shift this index without moving the data, and delayed_idx = max - delay_steps silently
        # becomes "read the oldest entry" for every env. That is not a small error: it made
        # delay_sweep.py apply the SAME latency (the allocated buffer depth) on every row, which is
        # why its 2026-07-21 table looked implausibly flat across 0-30 ms. Training was never
        # affected -- cfg is constant there -- but every runtime sweep before this fix was.
        max_delay = self._delay_buffer.shape[1] - 1
        # clamp: a delay pinned deeper than the allocated buffer would index negatively and wrap to
        # the newest sample -- i.e. report "no delay" for the largest delay asked for.
        delayed_idx = (max_delay - self._delay_steps).clamp_(min=0)
        delayed_target = self._delay_buffer[torch.arange(self.num_envs, device=self.device), delayed_idx, :]
        alpha = self.cfg.ema_alpha
        self._processed_joint_pos = alpha * self._processed_joint_pos + (1.0 - alpha) * delayed_target

        # Phase 5a: MG90S proxy (backlash deadband + slew-rate limit) -- models the physical servo's
        # own nonlinearity downstream of the control software's EMA filter above. Placeholder
        # pending Phase 5b's real actuator-network system ID; torque saturation is handled
        # separately at the PhysX solver level via effort_limit_sim (assets/plen.py), not here.
        self._servo_target = apply_mg90s_proxy(
            self._processed_joint_pos, self._servo_target, self.physics_dt, self.cfg.actuator_proxy
        )
        self.robot.set_joint_position_target(self._servo_target, joint_ids=self._leg_dof_idx)

    def _target_contact_flags(self) -> torch.Tensor:
        """Simple alternating walk-in-place gait clock: left foot stance for phase<0.5, right foot
        stance for phase>=0.5. Placeholder for Phase 3's "contact state" reward target; not a
        learned/curriculum gait.

        Stand-commanded envs (2026-07-16) get BOTH-feet-stance instead: the alternating clock is
        phase-gated but was never command-gated, so at zero command it still declared one foot
        "should be airborne" -- standing on both feet earned only 1/2 of contact_state (weight 1.5)
        and feet_clearance kept paying for lifts, an active in-place-march incentive exactly where
        the policy should stand still. Both-stance also makes stance_feet_slip cover both feet at
        stand (any foot dragging while standing is now charged, correctly).
        """
        left_stance = (self._gait_phase < 0.5).float()
        right_stance = 1.0 - left_stance
        flags = torch.stack([left_stance, right_stance], dim=-1)
        return torch.where(
            self._standing_mask().unsqueeze(-1), torch.ones_like(flags), flags
        )

    def _uniform_noise(self, width: int, scale: float) -> torch.Tensor:
        """Table II convention: additive noise ~ U(-scale, scale)."""
        return (torch.rand(self.num_envs, width, device=self.device) * 2.0 - 1.0) * scale

    def _get_observations(self) -> dict:
        cfg = self.cfg
        joint_pos_rel = self.robot.data.joint_pos[:, self._leg_dof_idx] - self._default_leg_joint_pos
        joint_vel = self.robot.data.joint_vel[:, self._leg_dof_idx]

        # -- proprioceptive ("policy"), dim=60, matches paper Table I's "Obs." column -- per-step
        # Table II noise plus per-episode Table IV sensor bias applied here only; the privileged
        # branch below uses the noiseless/bias-free ground truth.
        noisy_joint_pos_rel = joint_pos_rel + self._encoder_bias + self._uniform_noise(12, cfg.noise_joint_pos)
        noisy_joint_vel = joint_vel + self._uniform_noise(12, cfg.noise_joint_vel)

        torso_accel = (
            self.imu_torso.data.lin_acc_b + self._imu_accel_bias[:, 0, :] + self._uniform_noise(3, cfg.noise_imu_accel)
        )
        torso_gyro = (
            self.imu_torso.data.ang_vel_b + self._imu_gyro_bias[:, 0, :] + self._uniform_noise(3, cfg.noise_imu_gyro)
        )
        torso_gravity = self.imu_torso.data.projected_gravity_b + self._uniform_noise(3, cfg.noise_projected_gravity)
        l_foot_accel = (
            self.imu_l_foot.data.lin_acc_b + self._imu_accel_bias[:, 1, :] + self._uniform_noise(3, cfg.noise_imu_accel)
        )
        l_foot_gyro = (
            self.imu_l_foot.data.ang_vel_b + self._imu_gyro_bias[:, 1, :] + self._uniform_noise(3, cfg.noise_imu_gyro)
        )
        r_foot_accel = (
            self.imu_r_foot.data.lin_acc_b + self._imu_accel_bias[:, 2, :] + self._uniform_noise(3, cfg.noise_imu_accel)
        )
        r_foot_gyro = (
            self.imu_r_foot.data.ang_vel_b + self._imu_gyro_bias[:, 2, :] + self._uniform_noise(3, cfg.noise_imu_gyro)
        )

        # gait clock as sin/cos (2026-07-12): THE missing observation. Every phase-locked reward
        # (contact clock, air-time targets, imitation reference, swing-contact penalty) was
        # unlearnable noise to a phase-blind actor -- across 8 runs it converged to the optimal
        # phase-independent hedge (stand / shuffle / VIBRATE) because it literally could not know
        # when to lift which foot. Standard practice in clock-driven gait RL (Cassie et al.).
        # Trivially available on the real robot: the deployed controller owns this clock.
        gait_clock = torch.stack(
            (
                torch.sin(2.0 * math.pi * self._gait_phase),
                torch.cos(2.0 * math.pi * self._gait_phase),
            ),
            dim=-1,
        )
        # stand-commanded envs (2026-07-16): clock obs zeroed, not merely frozen. (0,0) is a
        # signature no running clock can produce (sin^2+cos^2 = 1 while ticking), so "stand" is
        # linearly separable from every gait phase instead of aliasing with whatever value the
        # frozen phase happens to hold (RSI could freeze it anywhere). The deployed Pi controller
        # must implement the same rule: cmd inside deadband -> publish (0,0), freeze its clock.
        gait_clock = gait_clock * (~self._standing_mask()).float().unsqueeze(-1)

        proprio = torch.cat(
            (
                self._commands,
                gait_clock,
                torso_accel,
                torso_gyro,
                torso_gravity,
                noisy_joint_pos_rel,
                noisy_joint_vel,
                self._actions,
                l_foot_accel,
                l_foot_gyro,
                r_foot_accel,
                r_foot_gyro,
            ),
            dim=-1,
        )

        # -- privileged-only additions (dim=52), noiseless ground truth --
        feet_forces = self.contact_sensor.data.net_forces_w[:, self._feet_body_ids, :].reshape(self.num_envs, -1)
        contact_flags = (self.contact_sensor.data.current_contact_time[:, self._feet_body_ids] > 0.0).float()
        target_contact_flags = self._target_contact_flags()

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
                target_contact_flags,
                added_mass,
                self._com_displacement,
                self._friction_coeff,
                self._restitution_coeff,
            ),
            dim=-1,
        )

        critic_obs = torch.cat((proprio, privileged), dim=-1)
        obs = {"policy": proprio, "critic": critic_obs}

        # Phase 7 student history (cfg.student_history_len > 0): rolling window of the SAME noisy
        # proprio frame, newest LAST, flattened. Zero rows (from _reset_idx) = "no history yet" --
        # the Pi controller reproduces this by zero-initializing its ring buffer on boot. The gym
        # obs spaces don't declare this key; RslRlVecEnvWrapper passes any dict key through
        # (TensorDict(obs_dict)) and the env checker is disabled -- see PHASE7_DESIGN.md.
        if self.cfg.student_history_len > 0:
            self._student_obs_history = torch.roll(self._student_obs_history, shifts=-1, dims=1)
            self._student_obs_history[:, -1, :] = proprio
            obs["student_history"] = self._student_obs_history.flatten(1)

        return obs

    def _get_rewards(self) -> torch.Tensor:
        # Full composite reward -- Katayama et al. (2504.00614) Table III. See plen_issac_env_cfg.py
        # for the per-term weights and the documented correction to the feet/knee/foot-knee distance
        # terms' sign direction (a likely PDF-extraction artifact -- literal transcription contradicts
        # the paper's own stated purpose).
        cfg = self.cfg
        dt = self.step_dt

        joint_pos_rel = self.robot.data.joint_pos[:, self._leg_dof_idx] - self._default_leg_joint_pos
        joint_vel = self.robot.data.joint_vel[:, self._leg_dof_idx]
        joint_acc = self.robot.data.joint_acc[:, self._leg_dof_idx]
        joint_torque = self.robot.data.applied_torque[:, self._leg_dof_idx]

        lin_vel_b = self.robot.data.root_lin_vel_b
        ang_vel_b = self.robot.data.root_ang_vel_b
        gravity_b = self.robot.data.projected_gravity_b

        # -- velocity tracking --
        lin_vel_err = torch.sum(torch.square(lin_vel_b[:, :2] - self._commands[:, :2]), dim=1)
        # coeff history: paper 1000 (zero gradient ever measured) -> 250 for stage-1's +-0.05 m/s
        # commands -> 50 for stage-2's (-0.1, 0.2) m/s commands: exp(-250*err^2) is ~e^-10 (dead)
        # for a standing robot given a 0.2 m/s command; 50 (sigma ~0.14 m/s) reaches the whole range.
        r_lin_vel_tracking = torch.exp(-50.0 * lin_vel_err) * cfg.rew_lin_vel_tracking * dt
        ang_vel_err = torch.square(ang_vel_b[:, 2] - self._commands[:, 2])
        r_ang_vel_tracking = torch.exp(-50.0 * ang_vel_err) * cfg.rew_ang_vel_tracking * dt

        # -- forward progress (2026-07-13): a LINEAR, direction-aware reward for ACTUALLY translating
        # in the commanded direction. lin_vel_tracking's exp(-50*err^2) saturates and pays a standing
        # -- or, as GUI-confirmed, a slightly-backward-drifting -- robot most of its value at low
        # commands, so every run settles into an in-place march (feet lift, body doesn't move). This
        # term has no such plateau: it pays in proportion to forward speed up to the commanded speed
        # and CHARGES for moving against the command (the observed backward drift). Zero command =>
        # sign(cmd)=0 => term is exactly 0, so standing on a zero command is never punished.
        cmd_x = self._commands[:, 0]
        progress = lin_vel_b[:, 0] * torch.sign(cmd_x)  # + toward command, - against it
        progress = torch.clamp(progress, min=-torch.abs(cmd_x), max=torch.abs(cmd_x))
        r_forward_progress = progress * cfg.rew_forward_progress * dt

        # -- posture / velocity penalties --
        r_base_rotation = torch.sum(torch.square(gravity_b[:, :2]), dim=1) * cfg.rew_base_rotation * dt
        base_height = self.robot.data.root_pos_w[:, 2]
        r_base_height = (
            torch.square(torch.clamp(base_height - cfg.base_height_target, max=0.0)) * cfg.rew_base_height * dt
        )
        r_lin_vel_penalty = torch.square(lin_vel_b[:, 2]) * cfg.rew_lin_vel_penalty * dt
        r_ang_vel_penalty = torch.sum(torch.square(ang_vel_b[:, :2]), dim=1) * cfg.rew_ang_vel_penalty * dt

        # -- gait / contact --
        target_contact = self._target_contact_flags()  # (N, 2) [left, right], 1.0 = should be in stance
        actual_contact = (self.contact_sensor.data.net_forces_w[:, self._feet_body_ids, 2] > 0.1).float()
        r_contact_state = (
            torch.sum((actual_contact == target_contact).float(), dim=1) * cfg.rew_contact_state * dt
        )

        # -- swing-phase contact penalty (2026-07-12): the STICK the reward set lacked. Every
        # carrot payable by a momentary lift got farmed by foot-vibration (GUI-confirmed twice);
        # a sustained swing was never worth the fall risk. Charging for a planted foot during its
        # clock-swing phase makes the shuffle strictly costly -- and vibration doesn't escape it,
        # since a vibrating foot still registers contact on most policy steps. Scaled by commanded
        # speed (amp), so zero-command standing is never punished.
        amp_gate = torch.clamp(torch.abs(self._commands[:, 0]) / cfg.imitation_full_speed, max=1.0)
        swing_contact = torch.sum(actual_contact * (1.0 - target_contact), dim=1)
        r_swing_contact = swing_contact * amp_gate * cfg.rew_swing_contact * dt

        first_contact = self.contact_sensor.compute_first_contact(dt)[:, self._feet_body_ids]
        last_air_time = self.contact_sensor.data.last_air_time[:, self._feet_body_ids]
        r_feet_air_time = (
            torch.sum((last_air_time - cfg.feet_air_time_threshold) * first_contact, dim=1)
            * cfg.rew_feet_air_time * dt
        )

        feet_pos_w = self.robot.data.body_pos_w[:, self._feet_body_ids_robot, :]  # (N, 2, 3) [l,r]
        feet_height = feet_pos_w[:, :, 2]
        is_swing = target_contact < 0.5
        # Continuous lift shaping (was a 5-30 mm band INDICATOR): the indicator -- like every other
        # stepping term -- gave zero gradient until a foot was already lifted, so PPO had no slope
        # toward stepping and every run settled into a planted-feet shuffle. A linear ramp from the
        # stance height to the clearance target pays from the first millimeter of lift.
        lift_frac = torch.clamp(
            (feet_height - cfg.feet_clearance_min)
            / (cfg.feet_clearance_target - cfg.feet_clearance_min),
            min=0.0, max=1.0,
        )
        r_feet_clearance = (
            torch.sum(lift_frac * is_swing.float(), dim=1) * cfg.rew_feet_clearance * dt
        )

        feet_lin_vel = self.robot.data.body_lin_vel_w[:, self._feet_body_ids_robot, :2]  # (N, 2, 2) xy
        feet_ang_vel_z = self.robot.data.body_ang_vel_w[:, self._feet_body_ids_robot, 2]  # (N, 2)
        feet_slip = torch.sum(torch.square(feet_lin_vel), dim=-1) + torch.square(feet_ang_vel_z)  # (N, 2)
        is_stance = target_contact >= 0.5
        r_stance_feet_slip = (
            torch.sum(feet_slip * is_stance.float(), dim=1) * cfg.rew_stance_feet_slip * dt
        )

        # -- foot placement (2026-07-13): the only term that rewards STRIDE rather than body
        # velocity. Every velocity-based carrot (lin_vel_tracking, forward_progress) can be
        # near-satisfied by an in-place march with a slipping stance foot; this one cannot: it
        # pays once per touchdown, proportional to how far AHEAD of the other foot the landing
        # foot is along the base heading (and charges for landing behind it -- the in-place /
        # backward-drift pattern). Event reward, so not dt-scaled. sign(cmd)=0 => zero-command
        # standing is untouched.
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

        # -- reference-gait sample (shared by joint_positions, the hip-yaw penalty, and imitation) --
        # scaled by _ref_amp_eff (set in _pre_physics_step this same step): in residual mode that
        # includes the post-reset ramp, so the reward scores the reference actually being executed.
        ref = self._sample_ref(self._gait_phase) * self._ref_amp_eff.unsqueeze(-1)

        # -- joint-space penalties --
        # joint_positions penalizes deviation from the REFERENCE gait (2026-07-15), NOT the default
        # pose. Penalizing |q - q_default| directly fought imitation -- the reference's large knee/hip
        # swings ARE deviations from default, so a static squat scored better than tracking the knee
        # (GUI: policy held the knee still -- "only learned the ankle"). Charging |q - ref| instead
        # makes following the swing free; only motion BEYOND the reference is penalized.
        r_joint_positions = torch.sum(torch.abs(joint_pos_rel - ref), dim=1) * cfg.rew_joint_positions * dt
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
        # objective rather than merely "avoid the -200 fall cliff". Without it every step is net-
        # negative and the least-bad policy is to freeze (observed in the 300-iter validation).
        r_alive = (~self.reset_terminated).float() * cfg.rew_alive * dt

        # -- hip-yaw penalty: squared deviation of the two hip-yaw joints from their REFERENCE yaw
        # (v8: the reference now carries a pelvic-rotation yaw; penalizing deviation from 0 would
        # cancel it). Still kills the ±90° foot-splay exploit -- it now punishes yaw BEYOND the
        # reference (and the reference itself is amp-scaled, so a zero command keeps yaw at 0).
        hip_yaw_rel = joint_pos_rel[:, self._hip_yaw_local] - ref[:, self._hip_yaw_local]
        r_hip_yaw = torch.sum(torch.square(hip_yaw_rel), dim=1) * cfg.rew_hip_yaw * dt

        # -- reference-gait imitation (2026-07-11): every pure-RL run converged to a planted-feet
        # shuffle because the states between shuffle and gait (weight shifted, one foot airborne)
        # are fall-prone -- exploration dies in that valley. Track PLEN2's OFFICIAL Walk_Forward
        # keyframe cycle (sign-calibrated; see _build_gait_ref_table), amplitude-scaled by
        # commanded speed (zero command => reference = default pose = stand). Deviation from
        # Katayama's pure-RL recipe, forced by MG90S-class actuator dynamics.
        imitation_err = torch.sum(torch.square(joint_pos_rel - ref), dim=1)  # ref sampled above
        r_gait_imitation = (
            torch.exp(-cfg.imitation_exp_coeff * imitation_err) * cfg.rew_gait_imitation * dt
        )
        # telemetry only, NOT a reward term (kept out of the rewards dict so it can't leak into the
        # summed reward): time-integrated mean |q - ref| over just the two knee joints. Logged as
        # Episode_Reward/knee_abs_err by the standard episode-sums loop; the Path A kill-gate reads
        # this curve (down = knee starting to track; flat at the v7/v9 level = still static).
        self._episode_sums["knee_abs_err"] += (
            torch.mean(torch.abs(joint_pos_rel[:, self._knee_local] - ref[:, self._knee_local]), dim=1) * dt
        )

        # -- termination (not dt-scaled: one-time penalty, not a rate) --
        r_termination = self.reset_terminated.float() * cfg.rew_termination

        rewards = {
            "alive": r_alive,
            "hip_yaw": r_hip_yaw,
            "gait_imitation": r_gait_imitation,
            "forward_progress": r_forward_progress,
            "lin_vel_tracking": r_lin_vel_tracking,
            "ang_vel_tracking": r_ang_vel_tracking,
            "base_rotation": r_base_rotation,
            "base_height": r_base_height,
            "lin_vel_penalty": r_lin_vel_penalty,
            "ang_vel_penalty": r_ang_vel_penalty,
            "contact_state": r_contact_state,
            "swing_contact": r_swing_contact,
            "feet_air_time": r_feet_air_time,
            "feet_clearance": r_feet_clearance,
            "stance_feet_slip": r_stance_feet_slip,
            "foot_placement": r_foot_placement,
            "feet_distance": r_feet_distance,
            "knee_distance": r_knee_distance,
            "foot_knee_distance": r_foot_knee_distance,
            "joint_positions": r_joint_positions,
            "joint_velocities": r_joint_velocities,
            "joint_accelerations": r_joint_accelerations,
            "joint_torques": r_joint_torques,
            "action_rate": r_action_rate,
            "action_smoothness": r_action_smoothness,
            "termination": r_termination,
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

        # DeepMimic reference-deviation termination (2026-07-13): die if the leg pose strays too far
        # from the (speed-scaled, FORWARD) reference. This makes the in-place march non-survivable
        # (its err ~1.5-2 >> threshold), so the policy must stay ON the forward gait to live -- the
        # missing lever that broke every prior in-place local optimum. Self-gating: at low commands
        # amp->0 so ref->0 and standing has ~0 error (never culled); the cull strengthens as the
        # curriculum raises the commanded speed. A short grace period spares freshly-reset envs.
        ref = self._sample_ref(self._gait_phase) * self._ref_amp_eff.unsqueeze(-1)
        joint_pos_rel = self.robot.data.joint_pos[:, self._leg_dof_idx] - self._default_leg_joint_pos
        imitation_err = torch.sum(torch.square(joint_pos_rel - ref), dim=1)
        ref_deviation = (imitation_err > self.cfg.imitation_term_err_threshold) & (
            self.episode_length_buf > 10
        )

        died = tilted | torso_contact | ref_deviation
        return died, time_out

    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None or len(env_ids) == self.num_envs:
            env_ids = self.robot._ALL_INDICES
        self.robot.reset(env_ids)
        super()._reset_idx(env_ids)

        self._actions[env_ids] = 0.0
        self._previous_actions[env_ids] = 0.0
        self._previous_previous_actions[env_ids] = 0.0
        self._target_joint_pos[env_ids] = self._default_leg_joint_pos[env_ids]
        self._processed_joint_pos[env_ids] = self._default_leg_joint_pos[env_ids]
        self._servo_target[env_ids] = self._default_leg_joint_pos[env_ids]
        self._gait_phase[env_ids] = 0.0
        self._rsi_started[env_ids] = False  # default: fresh standing reset -> residual amp ramps in
        if self.cfg.student_history_len > 0:
            self._student_obs_history[env_ids] = 0.0

        # resample per-episode sensor bias (Table IV) and system delay
        num_reset = len(env_ids)
        self._encoder_bias[env_ids] = sample_uniform(
            *self.cfg.bias_joint_encoder_range, (num_reset, 12), self.device
        )
        self._imu_accel_bias[env_ids] = sample_uniform(
            *self.cfg.bias_imu_accel_range, (num_reset, 3, 3), self.device
        )
        self._imu_gyro_bias[env_ids] = sample_uniform(
            *self.cfg.bias_imu_gyro_range, (num_reset, 3, 3), self.device
        )
        self._delay_steps[env_ids] = torch.randint(
            self.cfg.system_delay_min_steps, self.cfg.system_delay_max_steps + 1,
            (num_reset,), device=self.device
        )
        self._delay_buffer[env_ids] = self._default_leg_joint_pos[env_ids].unsqueeze(1)

        # per-env adaptive command curriculum (Legged-Gym style): an env that survives its full
        # episode earns a wider command range next episode; an env that falls gets it narrowed.
        # Balance is never sacrificed to walking pressure -- each env ramps at its own proven pace.
        # (Both un-curriculum'd stage-2 attempts collapsed into a walk-and-fall equilibrium:
        # ep_len ~200-300, ~97% of episodes terminating, because full-speed commands from step 0
        # made falling the only way to chase tracking reward.)
        # cmd_curriculum_frozen (Phase 7 v2 distill fix): skip the adapt entirely so _cmd_scale
        # stays pinned at cmd_curriculum_init for every env, every episode -- see its cfg comment.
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

        # joint state: default pose (zero pose, all 18 joints -- arms included, held by their
        # own high-stiffness actuator group)
        joint_pos = self.robot.data.default_joint_pos[env_ids].clone()
        joint_vel = self.robot.data.default_joint_vel[env_ids].clone()

        # Reference State Initialization (DeepMimic RSI, 2026-07-12): start a fraction of episodes
        # MID-GAIT in the (speed-scaled) reference pose at a random phase. Without this the policy
        # crouch-mimics the reference but never lifts a foot -- swing states are fall-risky and
        # exploration refuses to enter them (walk v2/v3: imitate ~0.5-0.9, air_time never positive).
        # RSI makes the policy EXPERIENCE swing states from step 0, so it learns they are
        # recoverable and the value function propagates through the whole gait cycle.
        rsi_mask = torch.rand(num_reset, device=self.device) < self.cfg.rsi_probability
        # stand-commanded envs never RSI (2026-07-16): with amp ~ 0 there is no gait to drop into
        # (the RSI pose is ~default anyway) and their phase clock is frozen -- they should start,
        # and stay, standing. Commands for env_ids were just resampled above, so the mask is fresh.
        rsi_mask &= ~self._standing_mask()[env_ids]
        if rsi_mask.any():
            rsi_env_ids = env_ids[rsi_mask] if torch.is_tensor(env_ids) else torch.tensor(
                env_ids, device=self.device
            )[rsi_mask]
            phase = torch.rand(len(rsi_env_ids), device=self.device)
            self._gait_phase[rsi_env_ids] = phase
            self._rsi_started[rsi_env_ids] = True  # residual mode: no amplitude ramp -- already ON the reference
            n_s = self._gait_ref_table.shape[0]
            tbl_idx = (phase * n_s).long().clamp(max=n_s - 1)
            amp = torch.clamp(
                torch.abs(self._commands[rsi_env_ids, 0]) / self.cfg.imitation_full_speed, max=1.0
            )
            rows = rsi_mask.nonzero(as_tuple=True)[0]
            cols = torch.as_tensor(self._leg_dof_idx, device=self.device)
            rsi_leg_pos = (
                joint_pos[rows[:, None], cols[None, :]]
                + self._sample_ref(phase) * amp.unsqueeze(-1)
            )
            joint_pos[rows[:, None], cols[None, :]] = rsi_leg_pos
            # DeepMimic velocity RSI (2026-07-13): also start with the reference's JOINT VELOCITY
            # (d ref / d t = d ref / d phase * 1/cycle_time), so a mid-gait start CONTINUES the gait
            # instead of stalling at a swing pose and collapsing. Without this the leg is placed
            # mid-swing but motionless and immediately falls out of the reference.
            i1 = (tbl_idx + 1) % n_s
            dref_dphase = (self._gait_ref_table[i1] - self._gait_ref_table[tbl_idx]) * n_s
            rsi_leg_vel = dref_dphase * amp.unsqueeze(-1) / self.cfg.gait_cycle_time_s
            joint_vel[rows[:, None], cols[None, :]] = rsi_leg_vel
            # align the whole actuator pipeline with the RSI pose, else the PD yanks the leg
            # back toward default on the first substeps and knocks the robot over
            self._target_joint_pos[rsi_env_ids] = rsi_leg_pos
            self._processed_joint_pos[rsi_env_ids] = rsi_leg_pos
            self._servo_target[rsi_env_ids] = rsi_leg_pos
            self._delay_buffer[rsi_env_ids] = rsi_leg_pos.unsqueeze(1)

        # base pose: default root state + small xy/yaw jitter. Mass/friction/COM/actuator-gain
        # randomization (Table IV) is handled by the EventManager (see EventCfg) during
        # super()._reset_idx() above, not here.
        default_root_state = self.robot.data.default_root_state[env_ids]
        default_root_state[:, :3] += self.scene.env_origins[env_ids]
        default_root_state[:, 0] += sample_uniform(-0.05, 0.05, (num_reset,), self.device)
        default_root_state[:, 1] += sample_uniform(-0.05, 0.05, (num_reset,), self.device)
        # DeepMimic velocity RSI: give mid-gait starters forward base momentum ~ their command
        # (world x ~ body forward at spawn), so they continue the forward gait instead of stalling.
        if rsi_mask.any():
            default_root_state[rows, 7] = self._commands[rsi_env_ids, 0]

        self.robot.write_root_pose_to_sim(default_root_state[:, :7], env_ids)
        self.robot.write_root_velocity_to_sim(default_root_state[:, 7:], env_ids)
        self.robot.write_joint_state_to_sim(joint_pos, joint_vel, None, env_ids)

        # log per-term episode reward sums to TensorBoard (matches the ANYmal-C Direct reference
        # task's pattern), so Phase 3's "every term finite and sane magnitude" check is directly
        # visible per-term rather than only in the summed total.
        extras = dict()
        for key in self._episode_sums.keys():
            episodic_sum_avg = torch.mean(self._episode_sums[key][env_ids])
            extras["Episode_Reward/" + key] = episodic_sum_avg / self.max_episode_length_s
            self._episode_sums[key][env_ids] = 0.0
        extras["Curriculum/mean_cmd_scale"] = torch.mean(self._cmd_scale)
        self.extras["log"] = dict()
        self.extras["log"].update(extras)
