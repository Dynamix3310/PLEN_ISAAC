# Copyright (c) 2026, PLEN_ISAAC project.
# SPDX-License-Identifier: BSD-3-Clause

"""Instantaneous capture point and its distance to the support polygon. Stage C's core objective.

PURE TORCH, NO ISAAC IMPORTS. That is deliberate: `scripts/track2_capture_point_gate.py` exercises
every property of this file on synthetic inputs with no simulator, no GPU and no checkpoint, so the
anti-farming argument is checked by construction rather than inferred from a training curve.

Definitions (TRACK2_PLAN.md Stage C):

    h     = CoM height above the support plane          recomputed each step, NOT a constant
    omega = sqrt(g / h)
    xi    = CoM_xy + v_CoM_xy / omega                   instantaneous capture point
    S     = convex hull of the feet CURRENTLY IN CONTACT
    r_cp  = -k * dist(xi, S)                            dense, no window, no deadzone

Three properties, each aimed at a specific past failure of this project:

* **No deadzone.** v1 died because a 0.035 m deadzone sat above the 0.012 m step the policy
  actually achieved, so the median env saw no gradient at all.
* **Cannot be farmed by fast foot motion.** v2 died paying for outward foot VELOCITY: the term
  fired at 0.045 while net displacement stayed 0.003 m. Here an airborne foot is masked out of `S`
  entirely, so moving it changes `dist` by exactly zero. This is true by construction of
  :func:`support_distance`, not by tuning, and the gate asserts it to machine precision.
* **Self-zeroes at rest.** Standing with the CoM over the feet gives dist = 0, so the term is not a
  permanent negative offset that the policy has to earn back.

## Two corrections to what TRACK2_PLAN.md Stage C specifies

1. **`body_com_pos_w`, not `body_pos_w`.** The plan says "mass-weighted `body_pos_w`", and rightly
   insists the base is a first-order error at a 2.4 cm target -- but in this IsaacLab,
   `ArticulationData.body_pos_w` is an alias for `body_link_pos_w`, the link FRAME ORIGIN, and each
   link's own centre of mass is offset from it (`plen_real.urdf` gives `l_foot` an inertial origin
   9.25 mm forward and 9 mm up of its link frame, and every link has such an offset). Mass-weighting
   link origins is not the centre of mass. `body_com_pos_w` is, so this module takes that.
   Same for velocity: `body_lin_vel_w` is already an alias for `body_com_lin_vel_w`, so the
   mass-weighted sum of it is the true CoM velocity (total linear momentum / total mass).
2. **The support polygon has AREA.** Using the two foot origins as points makes `S` a zero-width
   segment and throws away the foot's own 41 x 63 mm sole, i.e. +-31 mm of lateral support. At the
   same 2.4 cm target that is the same order of error the plan rejects `root_pos_w` for. Each
   contacting foot therefore contributes its sole rectangle's four corners.

## How the distance is computed, and why this form

`dist(p, conv(P))` for the convex hull of a point set, via the support function:

    dist = max(0, max_k [ p . n_k  -  max_{i active} (P_i . n_k) ])        n_k = K unit directions

Three things this buys:

* **Exactly zero inside the hull**, with no separate inside/outside test -- every direction's gap
  is <= 0 when `p` is inside.
* **Provably monotone in an injected velocity.** `xi` is affine in the injected velocity, so each
  bracketed term is affine in it, and a max of affine functions is CONVEX. A convex function of the
  injected speed is non-decreasing once past its minimum, so the direction discretisation cannot
  introduce the non-monotonicity that the gate checks for. It is a property of the form, not of K.
* **Cheap and fully vectorised.** K=32 over 4096 envs and 8 corners is ~1e6 fused multiply-adds per
  step.

The discretisation makes this a LOWER bound on the true distance, tight to a factor `cos(pi/K)`:
0.5 % at K=32, 1.9 % at K=16. It under-penalises very slightly and never over-penalises.

## Known approximations, stated with their direction

* A contacting foot contributes its whole sole rectangle even if it is tilted up on one edge, so
  `S` is the rectangle's shadow rather than the true contact patch. This OVERSTATES support and
  therefore UNDERSTATES `dist` during toe-off or heel strike. It is exact whenever the foot is flat,
  which is the posture the term is trying to produce.
* `h` uses the mean sole plane of the contacting feet, so on a slope or a step it is the mean
  support height rather than a fitted plane. Stage D is flat ground.
"""

from __future__ import annotations

import math

import torch

# Sole rectangle in the foot LINK frame, transcribed from `real_urdf/plen_real.urdf`'s l_foot /
# r_foot collision boxes. The z is the box's BOTTOM face (-0.017 - 0.004/2), i.e. the plane that
# actually touches the ground, not the box centre. `scripts/track2_capture_point_gate.py`
# re-derives all of it from the URDF and fails if it drifts -- the same bargain `bench_sysid` has
# with the bench report.
#
# THE TWO FEET ARE NOT THE SAME IN THEIR OWN FRAMES, and assuming they were is a 18.5 mm error on
# the right foot. `l_foot`'s box sits at x = +0.00925 and `r_foot`'s at x = -0.00925, because the
# two ankle joints hand their child link completely different frames (`r_ankle_r_foot` has
# rpy = (-pi/2, -pi/2, 0), `l_ankle_l_foot` has rpy = (pi, 0, -pi/2)). The physical part is the
# same mirrored print; only the export's frame convention differs. Since the corners are placed in
# the link frame and then rotated by that link's own world quaternion, carrying the two centres
# separately is all it takes to get both feet right.
SOLE_CENTER_B: dict[str, tuple[float, float, float]] = {
    "l_foot": (0.00925, 0.0, -0.019),
    "r_foot": (-0.00925, 0.0, -0.019),
}
SOLE_HALF_EXTENT: tuple[float, float] = (0.0205, 0.0314335)


def quat_rotate(quat_wxyz: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
    """Rotate ``vec`` by the (w, x, y, z) quaternion ``quat_wxyz``. Broadcasting on leading dims.

    Written out here rather than imported from ``isaaclab.utils.math`` so that this module -- and
    therefore the whole capture-point gate -- stays importable without the simulator.
    """
    w = quat_wxyz[..., 0:1]
    q = quat_wxyz[..., 1:4]
    t = 2.0 * torch.cross(q, vec, dim=-1)
    return vec + w * t + torch.cross(q, t, dim=-1)


def support_directions(n_dirs: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """``(n_dirs, 2)`` unit directions, evenly spaced. Precompute once; it is loop-invariant."""
    theta = torch.arange(n_dirs, device=device, dtype=dtype) * (2.0 * math.pi / n_dirs)
    return torch.stack((torch.cos(theta), torch.sin(theta)), dim=-1)


def sole_corners_w(
    foot_pos_w: torch.Tensor,
    foot_quat_w: torch.Tensor,
    sole_center_b: tuple[float, float, float],
    sole_half_extent: tuple[float, float],
) -> torch.Tensor:
    """World-frame corners of each foot's sole rectangle.

    Args:
        foot_pos_w: ``(N, F, 3)`` foot LINK frame origins (``body_link_pos_w``, not the body CoM --
            the sole box is specified in the link frame, so it must be placed from the link frame).
        foot_quat_w: ``(N, F, 4)`` link orientations, (w, x, y, z).
        sole_center_b: sole rectangle centre PER FOOT, in that foot's own link frame, in the same
            order as ``foot_pos_w``'s F axis. The two feet do not share a centre -- see
            :data:`SOLE_CENTER_B`.
        sole_half_extent: ``(hx, hy)`` half extents of the sole rectangle in the foot link frame.

    Returns:
        ``(N, F, 4, 3)`` world positions of the four sole corners.
    """
    device, dtype = foot_pos_w.device, foot_pos_w.dtype
    n_env, n_feet = foot_pos_w.shape[0], foot_pos_w.shape[1]
    if isinstance(sole_center_b, dict):
        # `SOLE_CENTER_B` is keyed by body name so the mapping cannot rot; the ORDER, though, has
        # to come from the caller's own foot index list. Passing the dict silently iterates its
        # keys, so refuse it by name rather than failing later inside torch.tensor.
        raise TypeError(
            "sole_center_b must be an ORDERED sequence matching this call's foot axis, not the "
            "SOLE_CENTER_B dict -- e.g. [SOLE_CENTER_B[n] for n in ('l_foot', 'r_foot')]"
        )
    if len(sole_center_b) != n_feet:
        raise ValueError(f"sole_center_b has {len(sole_center_b)} entries for {n_feet} feet")
    hx, hy = sole_half_extent
    signs = torch.tensor(
        [[-1.0, -1.0], [-1.0, 1.0], [1.0, 1.0], [1.0, -1.0]], device=device, dtype=dtype
    )  # (4, 2)
    centers = torch.tensor(list(sole_center_b), device=device, dtype=dtype)  # (F, 3)
    offsets = torch.zeros(n_feet, 4, 3, device=device, dtype=dtype)
    offsets[:, :, 0] = centers[:, 0:1] + signs[:, 0].unsqueeze(0) * hx
    offsets[:, :, 1] = centers[:, 1:2] + signs[:, 1].unsqueeze(0) * hy
    offsets[:, :, 2] = centers[:, 2:3]

    off = offsets.unsqueeze(0).expand(n_env, n_feet, 4, 3)
    quat = foot_quat_w.unsqueeze(2).expand(n_env, n_feet, 4, 4)
    return foot_pos_w.unsqueeze(2) + quat_rotate(quat, off)


def support_distance(
    point_xy: torch.Tensor,
    corners_xy: torch.Tensor,
    active: torch.Tensor,
    dirs: torch.Tensor,
) -> torch.Tensor:
    """Distance from ``point_xy`` to the convex hull of the ACTIVE corners. Zero inside the hull.

    Args:
        point_xy: ``(N, 2)``.
        corners_xy: ``(N, F, C, 2)`` candidate support corners.
        active: ``(N, F)`` in {0, 1} -- a foot in contact contributes its corners, an airborne foot
            contributes nothing whatsoever. This mask IS the anti-farming property.
        dirs: ``(K, 2)`` unit directions from :func:`support_directions`.

    Returns:
        ``(N,)`` distance. ``+inf`` where no foot is active (no support polygon exists); the caller
        decides what a flight phase is worth rather than having a number chosen here.
    """
    proj = torch.einsum("nfcj,kj->nfck", corners_xy, dirs)  # (N, F, C, K)
    mask = active.bool().unsqueeze(-1).unsqueeze(-1)  # (N, F, 1, 1)
    proj = torch.where(mask, proj, torch.full_like(proj, -float("inf")))
    support = torch.amax(proj, dim=(1, 2))  # (N, K) hull's support function

    gap = point_xy @ dirs.t() - support  # (N, K); -inf support => +inf gap => no polygon
    return torch.clamp(torch.amax(gap, dim=-1), min=0.0)


def com_state(
    body_com_pos_w: torch.Tensor,
    body_com_lin_vel_w: torch.Tensor,
    body_mass: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Whole-body centre of mass position and velocity, mass-weighted over every body.

    Args:
        body_com_pos_w: ``(N, B, 3)`` -- ``ArticulationData.body_com_pos_w``. NOT ``body_pos_w``,
            which is the link frame origin (see this module's docstring).
        body_com_lin_vel_w: ``(N, B, 3)`` -- ``body_com_lin_vel_w``.
        body_mass: ``(N, B)`` per-body mass, live (so domain-randomised added mass is included).

    Returns:
        ``((N, 3) position, (N, 3) velocity)``.
    """
    w = body_mass.unsqueeze(-1)  # (N, B, 1)
    total = body_mass.sum(dim=1, keepdim=True).clamp(min=1e-9)  # (N, 1)
    com_pos = (body_com_pos_w * w).sum(dim=1) / total
    com_vel = (body_com_lin_vel_w * w).sum(dim=1) / total
    return com_pos, com_vel


def capture_point_distance(
    com_pos_w: torch.Tensor,
    com_vel_w: torch.Tensor,
    corners_w: torch.Tensor,
    active: torch.Tensor,
    dirs: torch.Tensor,
    *,
    gravity: float = 9.81,
    min_height: float = 0.02,
    flight_distance: float = 0.30,
    max_distance: float = 0.50,
) -> dict[str, torch.Tensor]:
    """The Stage C objective. Returns ``dist``, and the intermediates the gate and telemetry need.

    Args:
        com_pos_w: ``(N, 3)`` whole-body CoM position.
        com_vel_w: ``(N, 3)`` whole-body CoM velocity.
        corners_w: ``(N, F, 4, 3)`` world sole corners from :func:`sole_corners_w`.
        active: ``(N, F)`` in {0, 1}, feet currently in contact.
        dirs: ``(K, 2)`` from :func:`support_directions`.
        gravity: magnitude, m/s^2.
        min_height: floor on ``h`` before ``sqrt(g/h)``. Numerical guard only -- a CoM at or below
            the support plane has already lost, and the termination handles that.
        flight_distance: what ``dist`` reads when NO foot is in contact and no support polygon
            exists. Explicit and configurable because it is a modelling choice, not a measurement.
        max_distance: clamp. A guard against a diverging episode dominating the return, set well
            beyond anything reachable, not a shaping parameter.

    Returns:
        dict with ``dist`` ``(N,)``, ``xi`` ``(N, 2)``, ``omega`` ``(N,)``, ``h`` ``(N,)``,
        ``in_contact`` ``(N,)`` bool.
    """
    sole_z = corners_w[..., 2].mean(dim=-1)  # (N, F) each foot's sole plane
    any_contact = active.sum(dim=1) > 0  # (N,)

    # Support plane: mean sole height of the CONTACTING feet; if none, the lower foot -- h then only
    # feeds omega on a step where dist is overridden by `flight_distance` anyway.
    act = active.to(sole_z.dtype)
    contact_plane = (sole_z * act).sum(dim=1) / act.sum(dim=1).clamp(min=1e-9)
    plane = torch.where(any_contact, contact_plane, sole_z.min(dim=1).values)

    h = torch.clamp(com_pos_w[:, 2] - plane, min=min_height)
    omega = torch.sqrt(torch.as_tensor(gravity, device=h.device, dtype=h.dtype) / h)

    xi = com_pos_w[:, :2] + com_vel_w[:, :2] / omega.unsqueeze(-1)

    dist = support_distance(xi, corners_w[..., :2], active, dirs)
    dist = torch.where(any_contact, dist, torch.full_like(dist, flight_distance))
    dist = torch.clamp(dist, max=max_distance)

    return {"dist": dist, "xi": xi, "omega": omega, "h": h, "in_contact": any_contact}
