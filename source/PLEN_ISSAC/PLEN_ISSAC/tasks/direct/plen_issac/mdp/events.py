# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Custom domain-randomization events for PLEN.

These duplicate the *effect* of a few of Isaac Lab's stock ``isaaclab.envs.mdp.events`` functions
(``randomize_rigid_body_com``, ``randomize_rigid_body_material``, ``apply_external_force_torque``)
but additionally record the sampled per-env value onto the environment instance, because the
paper's privileged observation set (Table I: "COM displacement", "Friction coefficient",
"Restitution coefficient", "Base push force", "Base push torque") requires the *teacher* to see
the ground-truth randomized values -- and Isaac Lab's stock events don't expose a clean read-back
path for these particular quantities (mass is the exception; that one *is* read back directly from
``root_physx_view.get_masses()`` in ``plen_issac_env.py``, no custom event needed).

Kp/Kd factor and system-delay randomization (Table IV) are NOT here: Kp/Kd uses the stock
``randomize_actuator_gains`` directly (no privileged-obs slot needs it -- not in Table I), and
system delay / encoder / IMU offsets are applied as observation-time effects inside
``plen_issac_env.py`` itself, not as physics-simulation events.
"""

from __future__ import annotations

import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import sample_uniform


def _ensure_buffer(env, name: str, width: int) -> None:
    """Lazily create a per-env tracking buffer on first use. Needed because the EventManager may
    fire "reset"-mode events during `super().__init__()`, before PlenIssacEnv's own `__init__` body
    (which runs after the super() call) has had a chance to declare these buffers itself."""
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
