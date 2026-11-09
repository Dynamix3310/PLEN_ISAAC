# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Custom domain-randomization events for PLEN -- Track 2's own copy (D1: full copy, not import,
so the two tracks are free to diverge; e.g. D10's widened material ranges land here without
touching `plen_issac/mdp/events.py`).

These duplicate the *effect* of a few of Isaac Lab's stock ``isaaclab.envs.mdp.events`` functions
(``randomize_rigid_body_com``, ``randomize_rigid_body_material``, ``apply_external_force_torque``)
but additionally record the sampled per-env value onto the environment instance, because the
paper's privileged observation set (Table I: "COM displacement", "Friction coefficient",
"Restitution coefficient", "Base push force", "Base push torque") requires the *teacher* to see
the ground-truth randomized values -- and Isaac Lab's stock events don't expose a clean read-back
path for these particular quantities (mass is the exception; that one *is* read back directly from
``root_physx_view.get_masses()`` in ``plen_track2_env.py``, no custom event needed).

Kp/Kd factor and system-delay randomization (Table IV) are NOT here: Kp/Kd uses the stock
``randomize_actuator_gains`` directly (no privileged-obs slot needs it -- not in Table I), and
system delay / encoder / IMU offsets are applied as observation-time effects inside
``plen_track2_env.py`` itself, not as physics-simulation events.
"""

from __future__ import annotations

import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import sample_uniform


def _ensure_buffer(env, name: str, width: int) -> None:
    """Lazily create a per-env tracking buffer on first use. Needed because the EventManager may
    fire "reset"-mode events during `super().__init__()`, before PlenTrack2Env's own `__init__`
    body (which runs after the super() call) has had a chance to declare these buffers itself."""
    if not hasattr(env, name):
        setattr(env, name, torch.zeros(env.num_envs, width, device=env.device))


def randomize_com_and_track(
    env,
    env_ids: torch.Tensor | None,
    com_range: dict[str, tuple[float, float]],
    asset_cfg: SceneEntityCfg,
):
    """Same effect as ``isaaclab.envs.mdp.events.randomize_rigid_body_com``, plus tracking into
    ``env._com_displacement`` for the privileged "COM displacement" observation."""
    _ensure_buffer(env, "_com_displacement", 3)
    asset = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device="cpu")
    else:
        env_ids = env_ids.cpu()

    body_ids = asset_cfg.body_ids
    if isinstance(body_ids, slice):
        body_ids = torch.arange(asset.num_bodies, dtype=torch.int, device="cpu")
    else:
        body_ids = torch.tensor(body_ids, dtype=torch.int, device="cpu")

    range_list = [com_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z"]]
    ranges = torch.tensor(range_list, device="cpu")
    rand_samples = sample_uniform(ranges[:, 0], ranges[:, 1], (len(env_ids), 3), device="cpu")

    coms = asset.root_physx_view.get_coms().clone()
    coms[env_ids[:, None], body_ids, :3] += rand_samples.unsqueeze(1)
    asset.root_physx_view.set_coms(coms, env_ids)

    env._com_displacement[env_ids.to(env.device)] = rand_samples.to(env.device)


def randomize_com_absolute_and_track(
    env,
    env_ids: torch.Tensor | None,
    com_range: dict[str, tuple[float, float]],
    asset_cfg: SceneEntityCfg,
):
    """`randomize_com_and_track` with the accumulation bug taken out.

    MEASURED 2026-09-06, `scripts/track2_com_drift_probe.py`: the original -- and the stock
    `isaaclab.envs.mdp.events.randomize_rigid_body_com` it copies -- reads the CURRENT centre of
    mass and ADDS the new sample to it::

        coms = asset.root_physx_view.get_coms().clone()
        coms[env_ids[:, None], body_ids, :3] += rand_samples

    Nothing in IsaacLab ever writes the CoM back to its default (`set_coms` appears in exactly one
    place, that event), so at ``mode="reset"`` every reset stacks another sample on the last and the
    CoM performs an unbounded RANDOM WALK.  Pinned at +10 mm the probe measured +60 mm after six
    resets, exactly linear.  The stock docstring does warn -- "recommended to use this function only
    during the initialization of the environment" -- and its sibling `randomize_rigid_body_mass` is
    written correctly, restoring ``asset.data.default_mass`` before applying its operation.  The CoM
    one simply has no such step.

    Why it matters more than it looks: an environment that falls resets, and a reset moves its CoM
    again, so a policy that falls often gets a progressively more lopsided robot.  That is a
    positive feedback loop, and it makes the spread scale with how badly the policy is doing rather
    than with anything the task intended.

    This version caches the default CoM on its first call -- which is the initial reset, before
    anything has touched it -- and thereafter writes ``default + sample`` instead of
    ``current + sample``.  Same distribution, same tracking buffer, no memory between resets.
    """
    _ensure_buffer(env, "_com_displacement", 3)
    asset = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device="cpu")
    else:
        env_ids = env_ids.cpu()

    body_ids = asset_cfg.body_ids
    if isinstance(body_ids, slice):
        body_ids = torch.arange(asset.num_bodies, dtype=torch.int, device="cpu")
    else:
        body_ids = torch.tensor(body_ids, dtype=torch.int, device="cpu")

    range_list = [com_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z"]]
    ranges = torch.tensor(range_list, device="cpu")
    rand_samples = sample_uniform(ranges[:, 0], ranges[:, 1], (len(env_ids), 3), device="cpu")

    coms = asset.root_physx_view.get_coms().clone()
    # First call is the initial reset, so what we read here is still the description's own CoM.
    if not hasattr(env, "_default_coms"):
        env._default_coms = coms.clone()
    coms[env_ids[:, None], body_ids, :3] = (
        env._default_coms[env_ids[:, None], body_ids, :3] + rand_samples.unsqueeze(1)
    )
    asset.root_physx_view.set_coms(coms, env_ids)

    env._com_displacement[env_ids.to(env.device)] = rand_samples.to(env.device)


def randomize_friction_restitution_and_track(
    env,
    env_ids: torch.Tensor | None,
    static_friction_range: tuple[float, float],
    dynamic_friction_range: tuple[float, float],
    restitution_range: tuple[float, float],
    asset_cfg: SceneEntityCfg,
):
    """Simplified single-value-per-env friction/restitution randomization (no per-shape bucketing,
    unlike the stock ``randomize_rigid_body_material`` -- appropriate for a robot this small/simple),
    tracked into ``env._friction_coeff`` / ``env._restitution_coeff`` for the privileged observation.
    """
    _ensure_buffer(env, "_friction_coeff", 1)
    _ensure_buffer(env, "_restitution_coeff", 1)
    asset = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device="cpu")
    else:
        env_ids = env_ids.cpu()

    static_friction = sample_uniform(*static_friction_range, (len(env_ids),), device="cpu")
    dynamic_friction = sample_uniform(*dynamic_friction_range, (len(env_ids),), device="cpu")
    restitution = sample_uniform(*restitution_range, (len(env_ids),), device="cpu")

    materials = asset.root_physx_view.get_material_properties()
    materials[env_ids, :, 0] = static_friction.unsqueeze(-1)
    materials[env_ids, :, 1] = dynamic_friction.unsqueeze(-1)
    materials[env_ids, :, 2] = restitution.unsqueeze(-1)
    asset.root_physx_view.set_material_properties(materials, env_ids)

    dev = env.device
    env._friction_coeff[env_ids.to(dev)] = static_friction.to(dev).unsqueeze(-1)
    env._restitution_coeff[env_ids.to(dev)] = restitution.to(dev).unsqueeze(-1)


def push_robot_and_track(
    env,
    env_ids: torch.Tensor | None,
    force_range: tuple[float, float],
    torque_range: tuple[float, float],
    asset_cfg: SceneEntityCfg,
):
    """Apply a persistent external force/torque (in the torso's local frame) to `asset_cfg`'s body,
    resampled at each call (intended for `mode="interval"` events -- gives an occasional push that
    holds until the next resample, rather than a one-step impulse). Tracked into
    ``env._push_force_b`` / ``env._push_torque_b`` for the privileged "Base push force/torque" obs.
    """
    _ensure_buffer(env, "_push_force_b", 3)
    _ensure_buffer(env, "_push_torque_b", 3)
    asset = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device=asset.device)

    body_ids = asset_cfg.body_ids if isinstance(asset_cfg.body_ids, list) else [asset_cfg.body_ids]
    num_bodies = len(body_ids)

    forces = sample_uniform(*force_range, (len(env_ids), num_bodies, 3), device=asset.device)
    torques = sample_uniform(*torque_range, (len(env_ids), num_bodies, 3), device=asset.device)
    asset.set_external_force_and_torque(forces, torques, body_ids=body_ids, env_ids=env_ids)

    env._push_force_b[env_ids] = forces[:, 0, :]
    env._push_torque_b[env_ids] = torques[:, 0, :]


def push_robot_impulse(
    env,
    env_ids: torch.Tensor | None,
    velocity_range: tuple[float, float],
    yaw_rate_range: tuple[float, float],
    asset_cfg: SceneEntityCfg,
    axis_scale: tuple[float, float] = (1.0, 1.0),
):
    """D15 / plan amendment A1: a TRANSIENT shove, implemented as an instantaneous velocity impulse.

    Replaces ``push_robot_and_track``'s persistent force. That force held for the whole 2-5 s
    interval, which is not a push but a constant side-wind -- and the optimal response to a constant
    force is a static lean, never a catch-step, so raising its magnitude only trains a better leaner.
    Here the base linear velocity is stepped by dv once and the disturbance is over, so recovering
    requires an actual step.

    Magnitude is expressed directly as dv [m/s] rather than newtons: on this 0.36 kg robot a
    realistic shove of 0.9 N x 0.08 s is dv ~ 0.2 m/s (A1's impulse budget), whereas 0.9 N *held*
    would be 0.25 g -- a permanent 14 deg side-slope. Curriculum-scaled by
    ``env._push_curriculum_scale`` so early training is not spent under extreme disturbance.

    Reuses the SAME 3-wide privileged slots (``env._push_force_b``) to report dv, keeping the
    privileged block at 28-fixed and the state space at 144 -- no dim change, no forced retrain. The
    env decays that slot to zero when the recovery window expires (see ``_tick_push_windows``), so
    the teacher never reads a disturbance that is no longer acting.
    """
    _ensure_buffer(env, "_push_force_b", 3)
    _ensure_buffer(env, "_push_torque_b", 3)
    asset = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device=asset.device)
    env_ids = env_ids.to(asset.device)

    scale = float(getattr(env, "_push_curriculum_scale", 1.0))
    n = len(env_ids)
    # planar shove only: a vertical impulse is not a shove, it is a hop
    dv = torch.zeros(n, 3, device=asset.device)
    dv[:, :2] = sample_uniform(*velocity_range, (n, 2), device=asset.device) * scale
    # PER-AXIS WEIGHTING (2026-09-07). x is fore-aft, y is lateral, both in the WORLD frame -- for a
    # standing robot spawned yaw-aligned they are the body axes too, which is the assumption the
    # whole push analysis already makes.
    #
    # Why it exists: the wide default stance (`PlenTrack3StandWideEnvCfg`) widened the LATERAL
    # support polygon 91.9 -> 160.8 mm and left the fore-aft depth exactly as it was -- that is set
    # by the 62.9 mm sole length, which no stance change touches. Measured on the wide checkpoint,
    # the velocity it can absorb WITHOUT stepping is 0.702 m/s sideways against 0.360 forward and
    # 0.189 backward (the CoM sits 9.76 mm behind the sole centre). So under the stock isotropic
    # push, most events no longer require a catch step at all, and the operator watched the catch
    # step look absent at the trained ceiling on 2026-09-07.
    #
    # Scaling the axes changes WHICH disturbances the policy meets, not what it is paid for. This
    # project has tried three reward terms against a behaviour and lost all three; the one change
    # that worked moved the operating point instead. This is the same kind of lever.
    #
    # (1.0, 1.0) is the stock behaviour, so every existing task and checkpoint is untouched.
    if axis_scale != (1.0, 1.0):
        dv[:, 0] *= float(axis_scale[0])
        dv[:, 1] *= float(axis_scale[1])
    dyaw = sample_uniform(*yaw_rate_range, (n,), device=asset.device) * scale

    root_vel = asset.data.root_vel_w[env_ids].clone()  # (n, 6) lin + ang, world frame
    root_vel[:, :3] += dv
    root_vel[:, 5] += dyaw
    asset.write_root_velocity_to_sim(root_vel, env_ids=env_ids)

    # privileged obs: report the impulse just applied; env zeroes it when the window expires
    env._push_force_b[env_ids] = dv
    env._push_torque_b[env_ids] = 0.0
    if hasattr(env, "_push_window_left"):
        env._push_window_left[env_ids] = env.cfg.push_recovery_window_steps


def randomize_torque_derate(
    env,
    env_ids: torch.Tensor | None,
    derate_range: tuple[float, float],
    asset_cfg: SceneEntityCfg,
):
    """T2-P2 (D6): per-episode battery-sag derate of the actuators' continuous torque cap.

    A 4.8 V NiMH/LiPo pack under load droops, and an MG90S's usable torque droops with it. Isaac
    Lab's stock ``randomize_actuator_gains`` covers stiffness/damping only, so this term scales
    each actuator's ``effort_limit`` tensor (the DC-motor model's *continuous* torque, tau_con)
    by a per-env factor drawn from ``derate_range``.

    The factor multiplies the CONFIGURED limit each time, never the previously derated one -- the
    nominal value is snapshotted on first call, so repeated resets cannot compound the derate down
    to zero.

    For ``DCMotor`` actuators the cached corner velocity ``_vel_at_effort_lim`` (where the
    torque-speed line crosses tau_con) is recomputed from the new cap; leaving it stale would apply
    the derated clamp on the wrong side of the curve. Actuators without that attribute (implicit
    ones, i.e. a T2-P1 config) just get the cap scaled, which is still the correct sag semantics.

    Not tracked into the privileged observation: T2-P2 deliberately preserves T2-P1's dims
    (action 18 / obs 80 / state 144) so it can warm-start from the T2-P1 checkpoint (D5's one
    sanctioned exception). Adding a privileged slot here would forfeit that.
    """
    asset = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device=asset.device)

    for actuator in asset.actuators.values():
        if getattr(actuator, "effort_limit", None) is None:
            continue
        if not hasattr(actuator, "_t2_nominal_effort_limit"):
            actuator._t2_nominal_effort_limit = actuator.effort_limit.clone()
        scale = sample_uniform(*derate_range, (len(env_ids), 1), device=actuator.effort_limit.device)
        actuator.effort_limit[env_ids] = actuator._t2_nominal_effort_limit[env_ids] * scale
        if hasattr(actuator, "_vel_at_effort_lim") and hasattr(actuator, "_saturation_effort"):
            actuator._vel_at_effort_lim = actuator.velocity_limit * (
                1.0 + actuator.effort_limit / actuator._saturation_effort
            )
