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
    """Constants for the MG90S proxy. Phase 5b's bench system ID has now happened (2026-07-26).

    ``deadband_rad``: ~2-5 deg is a typical cheap-plastic-gear backlash figure; 3 deg used here.
    ``max_speed_rad_s``: MG90S datasheet no-load speed, ~0.1s/60deg = 600 deg/s = ~10.47 rad/s.

    BENCH MEASUREMENT (T9 system identification, potentiometers on ten leg servos, exported in
    ~/plen_pot_calibration.json):

        backlash      0.026-0.069 rad, median 0.038   -- 1.5x the 0.0262 the env config passes in
        loaded speed  4.4-9.1 rad/s, median 6.0        -- the datasheet's 10.47 is a NO-LOAD figure;
                                                          under the robot's own weight the servos
                                                          run at roughly 60 % of it
        latency       40-96 ms, median 65              -- command to first motion, i.e. the servo's
                                                          own dead time, NOT transport delay

    (Final numbers, 2026-07-26. Earlier runs reported speeds scattered from 0.7 to 12 rad/s on the
    same joints; that was an estimator fault, not the servos: the slope was fitted across every
    sample inside the 10-90 % band, and arrival ringing re-enters that band and stretches the time
    span. Measuring the first 10 % and 90 % crossings instead brought the spread to under 2x. One
    trace had reported a slope below its own mean speed, which is impossible for a monotone rise
    and is what gave the bug away.)

    The values here are NOT changed to the measured ones, deliberately. `scripts/rsl_rl/
    backlash_sweep.py` swept the champion from 0.0262 to 0.073 rad (2.8x the assumption) and found
    speed flat inside a +-10% noise band with fall rate <=0.2% -- the policy simply does not care
    about this parameter at these magnitudes. Changing the constant would invalidate the champion's
    training distribution for no measured benefit. Track 2's MG90S-fidelity line is where the
    measured numbers belong, and it should start from them rather than from these.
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
