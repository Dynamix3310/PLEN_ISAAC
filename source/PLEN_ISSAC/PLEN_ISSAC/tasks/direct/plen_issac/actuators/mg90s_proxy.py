# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Phase 5a: synthetic/analytic MG90S actuator proxy.

A placeholder for the real system-identified actuator network (Phase 5b, hardware-gated -- needs
the physical robot + a ground-truth angle measurement method, per the research proposal's step 1).
Captures the two *qualitative* MG90S nonlinearities not already modeled at the PhysX solver level:

* **Gear backlash deadband**: cheap plastic-gear servos have a "dead zone" of a few degrees where a
  small commanded movement doesn't translate into any actual output shaft movement, because gear
  slop has to be taken up first. Modeled here as: the first ``deadband_rad`` of any commanded
  movement (measured from the current held reference, not from zero) is absorbed and produces no
  change; only movement beyond that threshold reaches the joint.
* **Speed / slew-rate limit**: the MG90S datasheet's ~600 deg/s no-load speed bounds how fast the
  servo's internal reference can actually move, independent of how large a jump the policy commands.
  Modeled as a straightforward rate limit on the change in target per physics substep.

**Not** modeled here (already handled elsewhere, don't duplicate):

* Torque saturation -- enforced at the PhysX solver level via ``effort_limit_sim`` on
  ``PLEN_LEG_ACTUATOR_CFG`` (see ``assets/plen.py``), not needed again here.
* Control-loop low-pass filtering -- that's the paper's own EMA filter (eq. 1), representing
  something the *control software* deliberately does; this proxy models what happens *after* that,
  at the *physical actuator*, so it sits downstream of the EMA in ``plen_issac_env.py``'s
  ``_apply_action`` (raw target -> EMA filter -> this proxy -> ``set_joint_position_target``).

Interface is deliberately narrow (ideal target position in, effective target position out) so that
swapping in Phase 5b's real actuator network later only requires replacing the function body, not
any call site in ``plen_issac_env.py``.

Note on steady-state behavior (verified via a standalone unit test, no Isaac Sim needed): driven
open-loop by a *constant* target, this settles to ``target - deadband_rad``, not exactly ``target``
-- a real "play" backlash operator genuinely cannot close that last bit of gap without some other
forcing. This is correct, expected behavior for an idealized backlash element, not a bug (a real
geared servo does have a final-positioning uncertainty band bounded by its backlash). In the actual
RL loop this isn't a real limitation: the policy is closed-loop (sees fresh `joint_pos` every step
and can keep re-commanding), so it's free to learn to compensate the same way the paper's own
literature review describes real backlash-compensating policies behaving (e.g. commanding earlier/
further to counteract the gear-slop delay) -- see the research proposal's "從域隨機化到特權學習的典範轉移"
section.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class Mg90sProxyCfg:
    """Placeholder constants pending Phase 5b's real system ID.

    ``deadband_rad``: ~2-5 deg is a typical cheap-plastic-gear backlash figure; 3 deg used here.
    ``max_speed_rad_s``: MG90S datasheet no-load speed, ~0.1s/60deg = 600 deg/s = ~10.47 rad/s.
    """

    deadband_rad: float = 0.0524  # ~3 deg
    max_speed_rad_s: float = 10.47


def apply_mg90s_proxy(
    raw_target: torch.Tensor,
    prev_target: torch.Tensor,
    dt: float,
    cfg: Mg90sProxyCfg,
) -> torch.Tensor:
    """Apply backlash deadband + slew-rate limit to a target-position signal.

    Args:
        raw_target: the commanded target position this step, shape (N, num_joints).
        prev_target: the proxy's own held output from the previous call (its "internal reference"),
            same shape. Callers must feed back the returned value as `prev_target` next call.
        dt: physics substep duration [s].
        cfg: proxy constants.

    Returns:
        The effective target position after backlash + slew limiting, shape (N, num_joints).
    """
    delta = raw_target - prev_target
    deadband_applied = torch.sign(delta) * torch.clamp(delta.abs() - cfg.deadband_rad, min=0.0)

    max_step = cfg.max_speed_rad_s * dt
    slew_limited = torch.clamp(deadband_applied, min=-max_step, max=max_step)

    return prev_target + slew_limited
