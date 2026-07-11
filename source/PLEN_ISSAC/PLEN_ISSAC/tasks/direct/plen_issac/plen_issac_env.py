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
        # local (within the 12-leg-joint vector) indices for the reference-gait imitation term
        # (see _get_rewards): the scripted weight-shift+swing pattern that survived ~3 open-loop
        # gait cycles in the 2026-07-11 feasibility probe, phase-locked to the gait clock.
        def _local(name: str) -> int:
            return _leg_names.index(name)
        self._ref_joints = {
            n: _local(n) for n in (
                "r_hip_r_thigh", "l_hip_l_thigh",    # hip roll (world +x at zero pose)
                "r_ankle_r_foot", "l_ankle_l_foot",  # ankle roll (world -x at zero pose)
                "r_thigh_r_knee", "l_thigh_l_knee",  # proximal knee pitch
                "r_knee_r_shin", "l_knee_l_shin",    # distal knee pitch
                "r_shin_r_ankle", "l_shin_l_ankle",  # ankle pitch
            )
        }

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
        # per-env command-curriculum scale in [cmd_curriculum_min, 1.0]; see _reset_idx
        self._cmd_scale = torch.full(
            (self.num_envs,), self.cfg.cmd_curriculum_init, device=self.device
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
                "alive", "hip_yaw", "gait_imitation",
                "lin_vel_tracking", "ang_vel_tracking", "base_rotation", "base_height",
                "lin_vel_penalty", "ang_vel_penalty", "contact_state", "feet_air_time",
                "feet_clearance", "stance_feet_slip", "feet_distance", "knee_distance",
                "foot_knee_distance", "joint_positions", "joint_velocities", "joint_accelerations",
                "joint_torques", "action_rate", "action_smoothness", "termination",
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

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self._previous_previous_actions = self._previous_actions.clone()
        self._previous_actions = self._actions.clone()
        self._actions = actions.clone()
        # a(t) = scaled action + default pose offset (paper eq. 1's "latest scaled action")
        self._target_joint_pos = self.cfg.action_scale * self._actions + self._default_leg_joint_pos

        # advance the gait clock once per policy step
        self._gait_phase = (self._gait_phase + self.step_dt / self.cfg.gait_cycle_time_s) % 1.0

    def _apply_action(self) -> None:
        # runs every physics substep (1000 Hz): EMA filter converges toward the held target a(t)
        # across the ~10 substeps of one decimated policy step, matching the paper's control loop.
        # System delay (Table IV, [0,10] ms): push a(t) into a per-substep ring buffer and read back
        # the value from `_delay_steps` substeps ago -- feeds the EMA filter a stale target rather
        # than a fresh one, modeling real control-loop latency.
        self._delay_buffer = torch.cat(
            (self._delay_buffer[:, 1:, :], self._target_joint_pos.unsqueeze(1)), dim=1
        )
        max_delay = self.cfg.system_delay_max_steps
        delayed_idx = max_delay - self._delay_steps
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
        learned/curriculum gait."""
        left_stance = (self._gait_phase < 0.5).float()
        right_stance = 1.0 - left_stance
        return torch.stack([left_stance, right_stance], dim=-1)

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

        proprio = torch.cat(
            (
                self._commands,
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
        return {"policy": proprio, "critic": critic_obs}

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
        r_joint_positions = torch.sum(torch.abs(joint_pos_rel), dim=1) * cfg.rew_joint_positions * dt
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

        # -- hip-yaw penalty: squared deviation of the two hip-yaw joints from their default (0),
        # to kill the ±90° foot-splay exploit. Gentle near 0, strong at the ±1.57 limits.
        hip_yaw_rel = joint_pos_rel[:, self._hip_yaw_local]
        r_hip_yaw = torch.sum(torch.square(hip_yaw_rel), dim=1) * cfg.rew_hip_yaw * dt

        # -- reference-gait imitation (2026-07-11): every pure-RL run converged to a planted-feet
        # shuffle because the states between shuffle and gait (weight shifted, one foot airborne)
        # are fall-prone -- exploration dies in that valley. The scripted probe proved a
        # weight-shift gait IS executable (~3 open-loop cycles), so track its joint pattern,
        # amplitude-scaled by commanded speed (zero command => reference = default pose = stand).
        # Deviation from Katayama's pure-RL recipe, forced by MG90S-class actuator dynamics.
        ph = 2.0 * math.pi * self._gait_phase  # right foot swings for phase in [0, 0.5)
        sway = torch.sin(ph)
        amp = torch.clamp(torch.abs(self._commands[:, 0]) / cfg.imitation_full_speed, max=1.0)
        r_lift = torch.clamp(sway, min=0.0) * cfg.imitation_lift_amp
        l_lift = torch.clamp(-sway, min=0.0) * cfg.imitation_lift_amp
        r_fwd = cfg.imitation_swing_amp * torch.sin(ph - math.pi / 2) * torch.where(r_lift > 0, 1.0, 0.3)
        l_fwd = cfg.imitation_swing_amp * torch.sin(ph + math.pi / 2) * torch.where(l_lift > 0, 1.0, 0.3)
        ref = torch.zeros_like(joint_pos_rel)
        RJ = self._ref_joints
        ref[:, RJ["r_hip_r_thigh"]] = cfg.imitation_roll_amp * sway
        ref[:, RJ["l_hip_l_thigh"]] = cfg.imitation_roll_amp * sway
        ref[:, RJ["r_ankle_r_foot"]] = cfg.imitation_roll_amp * sway  # "+hip" variant B of the probe
        ref[:, RJ["l_ankle_l_foot"]] = cfg.imitation_roll_amp * sway
        ref[:, RJ["r_thigh_r_knee"]] = r_fwd + r_lift
        ref[:, RJ["r_knee_r_shin"]] = -2.0 * r_lift
        ref[:, RJ["r_shin_r_ankle"]] = r_lift - r_fwd
        ref[:, RJ["l_thigh_l_knee"]] = l_fwd + l_lift
        ref[:, RJ["l_knee_l_shin"]] = -2.0 * l_lift
        ref[:, RJ["l_shin_l_ankle"]] = l_lift - l_fwd
        ref = ref * amp.unsqueeze(-1)
        imitation_err = torch.sum(torch.square(joint_pos_rel - ref), dim=1)
        r_gait_imitation = (
            torch.exp(-cfg.imitation_exp_coeff * imitation_err) * cfg.rew_gait_imitation * dt
        )

        # -- termination (not dt-scaled: one-time penalty, not a rate) --
        r_termination = self.reset_terminated.float() * cfg.rew_termination

        rewards = {
            "alive": r_alive,
            "hip_yaw": r_hip_yaw,
            "gait_imitation": r_gait_imitation,
            "lin_vel_tracking": r_lin_vel_tracking,
            "ang_vel_tracking": r_ang_vel_tracking,
            "base_rotation": r_base_rotation,
            "base_height": r_base_height,
            "lin_vel_penalty": r_lin_vel_penalty,
            "ang_vel_penalty": r_ang_vel_penalty,
            "contact_state": r_contact_state,
            "feet_air_time": r_feet_air_time,
            "feet_clearance": r_feet_clearance,
            "stance_feet_slip": r_stance_feet_slip,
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
        self._target_joint_pos[env_ids] = self._default_leg_joint_pos[env_ids]
        self._processed_joint_pos[env_ids] = self._default_leg_joint_pos[env_ids]
        self._servo_target[env_ids] = self._default_leg_joint_pos[env_ids]
        self._gait_phase[env_ids] = 0.0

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
            0, self.cfg.system_delay_max_steps + 1, (num_reset,), device=self.device
        )
        self._delay_buffer[env_ids] = self._default_leg_joint_pos[env_ids].unsqueeze(1)

        # per-env adaptive command curriculum (Legged-Gym style): an env that survives its full
        # episode earns a wider command range next episode; an env that falls gets it narrowed.
        # Balance is never sacrificed to walking pressure -- each env ramps at its own proven pace.
        # (Both un-curriculum'd stage-2 attempts collapsed into a walk-and-fall equilibrium:
        # ep_len ~200-300, ~97% of episodes terminating, because full-speed commands from step 0
        # made falling the only way to chase tracking reward.)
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
        joint_pos = self.robot.data.default_joint_pos[env_ids]
        joint_vel = self.robot.data.default_joint_vel[env_ids]

        # base pose: default root state + small xy/yaw jitter. Mass/friction/COM/actuator-gain
        # randomization (Table IV) is handled by the EventManager (see EventCfg) during
        # super()._reset_idx() above, not here.
        default_root_state = self.robot.data.default_root_state[env_ids]
        default_root_state[:, :3] += self.scene.env_origins[env_ids]
        default_root_state[:, 0] += sample_uniform(-0.05, 0.05, (num_reset,), self.device)
        default_root_state[:, 1] += sample_uniform(-0.05, 0.05, (num_reset,), self.device)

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
