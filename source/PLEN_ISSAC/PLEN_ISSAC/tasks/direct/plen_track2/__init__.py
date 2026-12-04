# Copyright (c) 2026, PLEN_ISAAC project.
# SPDX-License-Identifier: BSD-3-Clause

"""Track 2 -- parallel research branch (18-DOF + terrain + MG90S fidelity + natural gait).

See TRACK2_PLAN.md (repo root of the `worktree-track2` branch) for the full design. This package
is additive-only sibling of `plen_issac` -- self-registers via `tasks/__init__.py`'s
`import_packages` auto-discovery, no edits to any existing file.

T2-P0 (this file's current state): PLEN-Track2-Flat-v0 is an exact behavioral clone of
PLEN-Flat-Direct-v0 (still 12-DOF), proving the isolation seam. The other three task IDs are
registered now (so tooling that enumerates the gym registry sees the full Track 2 roadmap) but
their env cfgs raise NotImplementedError until the phase that builds them lands.
"""

import gymnasium as gym

from . import agents

##
# Register Gym environments.
##

gym.register(
    id="PLEN-Track2-Flat-v0",
    entry_point=f"{__name__}.plen_track2_env:PlenTrack2Env",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.plen_track2_env_cfg:PlenTrack2EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)

# T2-P2: same 18-DOF flat task under the high-fidelity MG90S stack (D6) -- DCMotor torque-speed
# curve, 50 Hz zero-order hold, command quantization, battery sag, joint friction, wider delay.
# Deliberately a SEPARATE id rather than a flag flip on PLEN-Track2-Flat-v0, so the T2-P1 result
# stays reproducible after this lands (deviation from TRACK2_PLAN.md's 4-id list -- see
# TRACK2_LOG.md). Dims are identical to T2-P1, which is what makes D5's warm-start legal.
gym.register(
    id="PLEN-Track2-Flat-HiFi-v0",
    entry_point=f"{__name__}.plen_track2_env:PlenTrack2Env",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.plen_track2_env_cfg:PlenTrack2HiFiEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)

# Stage D: standing balance with a lateral catch step. Commands pinned to zero, the push impulse
# drives the task, hi-fi actuator stack (the one Stage B validated). Same dims as the flat envs,
# so a Stage F warm-start off this checkpoint stays legal.
gym.register(
    id="PLEN-Track2-Stand-v0",
    entry_point=f"{__name__}.plen_track2_env:PlenTrack2Env",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.plen_track2_env_cfg:PlenTrack2StandEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)

# Stage D ABLATION: the standing task with the deploy transport delay zeroed and NOTHING else
# changed. Decides whether the 125.0 ms actuation floor against a 121.6 ms divergence constant is
# what stops the catch step. Not a deployable config -- see the cfg's docstring.
gym.register(
    id="PLEN-Track2-Stand-NoLat-v0",
    entry_point=f"{__name__}.plen_track2_env:PlenTrack2Env",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.plen_track2_env_cfg:PlenTrack2StandNoLatencyEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)

# Third point on the transport-delay dose-response curve: HALF the measured baseline (13-21 ms),
# roughly what a DMA receive or a UART FIFO threshold can be expected to buy. Turns the latency
# verdict from a yes/no into an engineering target.
gym.register(
    id="PLEN-Track2-Stand-HalfLat-v0",
    entry_point=f"{__name__}.plen_track2_env:PlenTrack2Env",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.plen_track2_env_cfg:PlenTrack2StandHalfLatEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)

# Fourth point on the transport-delay curve: a QUARTER of the baseline (6.5-10.5 ms). The three
# existing points are sublinear, so this is the one that says whether ~8 ms is already most of the
# way to the zero-latency behaviour -- i.e. it sets the UART work's target in absolute milliseconds.
gym.register(
    id="PLEN-Track2-Stand-QuarterLat-v0",
    entry_point=f"{__name__}.plen_track2_env:PlenTrack2Env",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.plen_track2_env_cfg:PlenTrack2StandQuarterLatEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)

# THE MEASURED transport delay, 17.1-27.7 ms (mean 22.4), and unlike the three above this one is
# DEPLOYABLE. The 26-42 ms every Stage D run trained against was built by summing the tick, the
# command period and the PWM frame at FULL width, but each is a phasing term worth half its period
# on average -- 28.5 ms added where the average is 15. Measured 2026-08-09: sensor path 9.15 +
# inference 2.5 + command path 10.7 (after `servo_first`) = 22.4 ms. The policy has been paying for
# 12 ms of delay the robot does not have, and this costs no hardware work to fix.
gym.register(
    id="PLEN-Track2-Stand-RealLat-v0",
    entry_point=f"{__name__}.plen_track2_env:PlenTrack2Env",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.plen_track2_env_cfg:PlenTrack2StandRealLatEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)

# THE DEPLOY-EXACT condition: measured latency AND the four arm servos held at the default pose,
# which is how the robot will actually be run. Locking the arms at default was MEASURED to be free
# at inference on the champion (96.7 % vs the control's 96.6 % over 4149 push events); this task
# trains under the same lock so the policy's observation of its own arms is honest and it stops
# paying for a static trim it cannot use. See the cfg docstring -- including why the CoM arithmetic
# predicted the opposite ordering and measured backwards.
gym.register(
    id="PLEN-Track2-Stand-RealLat-ArmLock-v0",
    entry_point=f"{__name__}.plen_track2_env:PlenTrack2Env",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.plen_track2_env_cfg:PlenTrack2StandRealLatArmLockEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)

# Stage D ABLATION: the two hip rolls trade their MEASURED identities (gain, pure delay, slew cap,
# deadband, lash). Deploy latency, everything else identical to Stand-v0. The decisive test for the
# operator's 「站立時身體會往右邊歪」: retrain briefly and see whether the lean flips to the left.
# Not a deployable config -- see the cfg's docstring.
gym.register(
    id="PLEN-Track2-Stand-SwapRoll-v0",
    entry_point=f"{__name__}.plen_track2_env:PlenTrack2Env",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.plen_track2_env_cfg:PlenTrack2StandSwapRollEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)

# The same identity swap at the MEASURED loop latency, i.e. the CHAMPION's own condition with one
# variable changed (2026-08-10). The 2026-08-08 swap verdict was reached against the unconstrained
# -12 deg lean at the old latency; the -2.5 deg residual that survives `rew_lean_bias = -80` only
# forms once the push curriculum tops out, and has never been tested against the bench asymmetry.
# Prediction on record in the cfg docstring: the roll must FLIP to about +2.5 deg. Not deployable.
gym.register(
    id="PLEN-Track2-Stand-RealLat-SwapRoll-v0",
    entry_point=f"{__name__}.plen_track2_env:PlenTrack2Env",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.plen_track2_env_cfg:PlenTrack2StandRealLatSwapRollEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)

# The two SYMMETRIC arms of the same experiment (2026-08-10): both hip rolls given one measured
# identity, the strong (left) one or the weak (right) one. With RealLat and RealLat-SwapRoll these
# four form a dose-response in a single quantity -- how good the pair of lateral actuators is.
# Neither is deployable: each describes one hip roll as hardware the robot does not have.
for _hr_id, _hr_cls in (
    ("PLEN-Track2-Stand-RealLat-HipRollBothLeft-v0", "PlenTrack2StandRealLatHipRollBothLeftEnvCfg"),
    ("PLEN-Track2-Stand-RealLat-HipRollBothRight-v0", "PlenTrack2StandRealLatHipRollBothRightEnvCfg"),
):
    gym.register(
        id=_hr_id,
        entry_point=f"{__name__}.plen_track2_env:PlenTrack2Env",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.plen_track2_env_cfg:{_hr_cls}",
            "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        },
    )

# T2-P3: slopes 5deg-15deg + rough ground + friction/material variety. env cfg is a stub
# (NotImplementedError) until then -- see plen_track2_env_cfg.py.
gym.register(
    id="PLEN-Track2-Terrain-v0",
    entry_point=f"{__name__}.plen_track2_env:PlenTrack2Env",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.plen_track2_env_cfg:PlenTrack2TerrainEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)

# T2-P6: TCN student distillation, terrain-aware belief via recon. env cfg is a stub
# (NotImplementedError) until then -- see plen_track2_env_cfg.py.
gym.register(
    id="PLEN-Track2-Distill-v0",
    entry_point=f"{__name__}.plen_track2_env:PlenTrack2Env",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.plen_track2_env_cfg:PlenTrack2DistillEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)

# T2-P7: PPO fine-tune of the distilled TCN student -> export -> hardware handoff. env cfg is a
# stub (NotImplementedError) until then -- see plen_track2_env_cfg.py.
gym.register(
    id="PLEN-Track2-StudentFT-v0",
    entry_point=f"{__name__}.plen_track2_env:PlenTrack2Env",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.plen_track2_env_cfg:PlenTrack2StudentFTEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)


# TRACK 3 (2026-09-02): the deployable RealLat condition with NO potentiometer feedback in the
# actor's observation -- 72 -> 40. The wiper tap is the real robot's dominant defect (it is what
# makes the servos slam under a constant command; the four arms and both hip yaws have no tap and do
# not shake), so a policy that never had those 32 inputs could run on a robot with no taps at all.
#
# Judge it against a FROM-SCRATCH run on PLEN-Track2-Stand-RealLat-v0 at the same seed and iteration
# count, never against `model_3749` -- the champion was warm-started from model_1250 and this cannot
# be, so that comparison would measure the warm start instead of the observation.
gym.register(
    id="PLEN-Track3-Stand-NoPot-v0",
    entry_point=f"{__name__}.plen_track2_env:PlenTrack2Env",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.plen_track2_env_cfg:PlenTrack3StandNoPotEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)


# MASS-CORRECTED ROBOT (2026-09-05). The URDF every task above uses weighs 356 g; the real robot
# weighs 800 g on a scale, because the description models 10 of 18 servos and none of the
# electronics, wiring or fasteners. This task is the same Track 3 problem on a robot that weighs
# what the hardware weighs, with `com_displacement` widened to cover where the rear electronics
# stack sits. See `BOM.md` for the parts list and the derivation.
#
# NOT COMPARABLE TO ANY EARLIER CHECKPOINT -- it is a different robot, 2.25x heavier overall and
# 2.94x heavier per leg. Every baseline has to be re-established on it.
gym.register(
    id="PLEN-Track3-Stand-Mass-v0",
    entry_point=f"{__name__}.plen_track2_env:PlenTrack2Env",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.plen_track2_env_cfg:PlenTrack3StandMassEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)


# MASS-CORRECTED ROBOT, WITH THE CoM RANDOMISATION BUG FIXED (2026-09-06).
#
# `randomize_com_and_track` -- and the stock IsaacLab function it copies -- adds its sample to the
# CURRENT centre of mass, and nothing ever restores the default, so at `mode="reset"` the CoM
# random-walks for the whole run instead of being drawn fresh per episode. Measured with
# `scripts/track2_com_drift_probe.py`: pinned at +10 mm it read +60 mm after six resets.
#
# This task is `PLEN-Track3-Stand-Mass-v0` with that one defect fixed and NOTHING else changed, so
# the pair is a one-variable test of whether the mass-corrected robot's collapse was the mass or
# the bug. The other tasks deliberately keep the old behaviour so archived numbers stay
# reproducible.
gym.register(
    id="PLEN-Track3-Stand-MassFix-v0",
    entry_point=f"{__name__}.plen_track2_env:PlenTrack2Env",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.plen_track2_env_cfg:PlenTrack3StandMassFixEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)


# MASS-CORRECTED ROBOT, BUG FIXED, FORE-AFT CoM BAND WIDENED 3x (2026-09-06).
# `PLEN-Track3-Stand-MassFix-v0` with `com_range_x` +-0.0186 -> +-0.0558 (whole-body +-8 -> +-24 mm)
# and nothing else changed. See the cfg docstring for the two reasons.
gym.register(
    id="PLEN-Track3-Stand-MassWide-v0",
    entry_point=f"{__name__}.plen_track2_env:PlenTrack2Env",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.plen_track2_env_cfg:PlenTrack3StandMassWideEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)


# WIDE DEFAULT STANCE (2026-09-07). `PLEN-Track3-Stand-MassFix-v0` with the default pose splayed
# 21 deg at both hip rolls and both ankle rolls, and the spawn height lowered to match. Nothing
# else changes.
#
# The reward route to the mincing is exhausted: three terms, three failures, the last one by
# flattening the soles perfectly and making the stepping 56 % worse. What has never been tried is
# giving the robot a support polygon big enough to stand still inside -- the capture point is
# inside the current one only 2-18 % of the time with nobody pushing. Kinematics says the wider
# stance is free: both soles stay perfectly flat out to a 139 mm sole-centre separation and the
# ankles never approach a limit (`scripts/track2_foot_flat_reach.py`, 2026-09-07).
#
# RUN IT WITH `env.rew_ankle_hip_flat=-40.0` -- that is the champion recipe, and the cfg default is
# still 0.0 so that no archived checkpoint changes meaning. Omitting it trains something else.
gym.register(
    id="PLEN-Track3-Stand-Wide-v0",
    entry_point=f"{__name__}.plen_track2_env:PlenTrack2Env",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.plen_track2_env_cfg:PlenTrack3StandWideEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)


# WIDE STANCE + FORE-AFT-WEIGHTED PUSH (2026-09-07). The wide stance made sideways shoves
# survivable without a step (0.702 m/s absorbed against 0.360 forward and 0.189 backward), so under
# the stock isotropic impulse the catch step stopped being exercised -- the operator saw it look
# absent at the trained ceiling while the POOLED survival number rose. `push_axis_scale` weights
# the impulse (1.4, 0.6) so the pressure lands where the polygon has no room.
gym.register(
    id="PLEN-Track3-Stand-WideFA-v0",
    entry_point=f"{__name__}.plen_track2_env:PlenTrack2Env",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.plen_track2_env_cfg:PlenTrack3StandWideFAEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)


# THE SAME, ON 20 MM LONGER SOLES (all of the extra length at the BACK). Fore-aft depth is the one
# axis a stance change cannot buy; backward margin 21.6 -> 41.6 mm, absorbable backward velocity
# 0.189 -> 0.363 m/s. Needs `usd_real/plen_m_longsole/plen_m_longsole.usd`, converted from
# `real_urdf/plen_real_m_longsole.urdf` -- the USD carries the physics, `sole_extra_back_m` tells
# the capture-point reward the same thing, and BOTH must be set or the run means nothing.
gym.register(
    id="PLEN-Track3-Stand-WideLong-v0",
    entry_point=f"{__name__}.plen_track2_env:PlenTrack2Env",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.plen_track2_env_cfg:PlenTrack3StandWideLongEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)


gym.register(
    id="PLEN-Track3-Stand-WideFALong-v0",
    entry_point=f"{__name__}.plen_track2_env:PlenTrack2Env",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.plen_track2_env_cfg:PlenTrack3StandWideFALongEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)


# 19 DEG INSTEAD OF 21 (2026-09-07 evening). The operator watched `wide21` -- which won every
# scalar -- and refused it: 「站姿還是太開，可能要改 +-19 度再訓一趟」 (still too splayed; try +-19).
# 19 deg gives 107.87 mm of sole-centre separation against 113.63, keeps both soles exactly flat,
# keeps 79 % of the CoM drop, and hands 8.14 deg of hip-roll headroom back to the catch step instead
# of 6.14. Geometry verified without the simulator by `scripts/track2_wide_stance_fk.py`, which
# reproduces all 16 published wide-stance values first.
#
# RUN IT WITH `env.rew_ankle_hip_flat=-40.0`, and compare against
# `2026-09-07_14-40-30_wide21/model_2499` at the same seed and iteration count.
gym.register(
    id="PLEN-Track3-Stand-Wide19-v0",
    entry_point=f"{__name__}.plen_track2_env:PlenTrack2Env",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.plen_track2_env_cfg:PlenTrack3StandWide19EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)


# 19 deg ON THE LONGER SOLE. Only worth running if the long sole survives its own comparison
# against `PLEN-Track3-Stand-Wide-v0`; otherwise `PLEN-Track3-Stand-Wide19-v0` is the run to do.
gym.register(
    id="PLEN-Track3-Stand-Wide19Long-v0",
    entry_point=f"{__name__}.plen_track2_env:PlenTrack2Env",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.plen_track2_env_cfg:PlenTrack3StandWide19LongEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)

gym.register(
    id="PLEN-Track3-Stand-MassFix-Phys-v0",
    entry_point=f"{__name__}.plen_track2_env:PlenTrack2Env",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.plen_track2_env_cfg:PlenTrack3StandMassFixPhysEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)

gym.register(
    id="PLEN-Track3-Stand-Wide19-Phys-v0",
    entry_point=f"{__name__}.plen_track2_env:PlenTrack2Env",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.plen_track2_env_cfg:PlenTrack3StandWide19PhysEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)

# Track 3 stages 2 and 3 (the main line's three-stage pipeline on the Track 3 observation).
gym.register(
    id="PLEN-Track3-Stand-Wide19-Phys-Distill-v0",
    entry_point=f"{__name__}.plen_track2_env:PlenTrack2Env",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.plen_track2_env_cfg:PlenTrack3StandWide19PhysDistillEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_tcn_cfg:Track3DistillRunnerCfg",
    },
)

gym.register(
    id="PLEN-Track3-Stand-Wide19-Phys-StudentFT-v0",
    entry_point=f"{__name__}.plen_track2_env:PlenTrack2Env",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.plen_track2_env_cfg:PlenTrack3StandWide19PhysStudentFTEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_tcn_cfg:Track3StudentFTRunnerCfg",
    },
)

gym.register(
    id="PLEN-Track3-Stand-Wide19-Phys-StudentFT-Arm-v0",
    entry_point=f"{__name__}.plen_track2_env:PlenTrack2Env",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.plen_track2_env_cfg:PlenTrack3StandWide19PhysStudentFTArmEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_tcn_cfg:Track3StudentFTRunnerCfg",
    },
)

# -- Track 3 with arms locked + symmetric augmentation, all three stages (2026-11-09) --
gym.register(
    id="PLEN-Track3-Stand-Wide19-Phys-Sym-v0",
    entry_point=f"{__name__}.plen_track2_env:PlenTrack2Env",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.plen_track2_env_cfg:PlenTrack3StandWide19PhysSymEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPOSymRunnerCfg",
    },
)
gym.register(
    id="PLEN-Track3-Stand-Wide19-Phys-Sym-Distill-v0",
    entry_point=f"{__name__}.plen_track2_env:PlenTrack2Env",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.plen_track2_env_cfg:PlenTrack3StandWide19PhysSymDistillEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_tcn_cfg:Track3DistillRunnerCfg",
    },
)
gym.register(
    id="PLEN-Track3-Stand-Wide19-Phys-Sym-StudentFT-v0",
    entry_point=f"{__name__}.plen_track2_env:PlenTrack2Env",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.plen_track2_env_cfg:PlenTrack3StandWide19PhysSymStudentFTEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_tcn_cfg:Track3StudentFTSymRunnerCfg",
    },
)

# -- Track 4: walking, gait clock, 16 DOF, all three stages (2026-11-12) --
for _suffix, _cfg, _agent in (
    ("", "PlenTrack4WalkEnvCfg", "rsl_rl_t4_cfg:T4TeacherRunnerCfg"),
    ("-Distill", "PlenTrack4WalkDistillEnvCfg", "rsl_rl_t4_cfg:T4DistillRunnerCfg"),
    ("-StudentFT", "PlenTrack4WalkStudentFTEnvCfg", "rsl_rl_t4_cfg:T4StudentFTRunnerCfg"),
    # Track 4 smooth (2026-11-16): clipped actions, 25x action_rate, zero clock when standing
    ("-Smooth", "PlenTrack4WalkSmoothEnvCfg", "rsl_rl_t4_cfg:T4TeacherRunnerCfg"),
    ("-Smooth-Distill", "PlenTrack4WalkSmoothDistillEnvCfg", "rsl_rl_t4_cfg:T4DistillRunnerCfg"),
    ("-Smooth-StudentFT", "PlenTrack4WalkSmoothStudentFTEnvCfg", "rsl_rl_t4_cfg:T4StudentFTRunnerCfg"),
    # Track 4 slow (2026-11-17): 1.6-2.4 s clock, 33 % double support, narrower COM band, zero/IMU DR
    ("-Slow", "PlenTrack4WalkSlowEnvCfg", "rsl_rl_t4_cfg:T4TeacherRunnerCfg"),
    ("-Slow-Distill", "PlenTrack4WalkSlowDistillEnvCfg", "rsl_rl_t4_cfg:T4DistillRunnerCfg"),
    ("-Slow-StudentFT", "PlenTrack4WalkSlowStudentFTEnvCfg", "rsl_rl_t4_cfg:T4StudentFTRunnerCfg"),
    # Track 4 slow32 (2026-11-22): the slow walker with period and commands scaled by 1.6
    ("-Slow32", "PlenTrack4WalkSlow32EnvCfg", "rsl_rl_t4_cfg:T4TeacherRunnerCfg"),
    ("-Slow32-Distill", "PlenTrack4WalkSlow32DistillEnvCfg", "rsl_rl_t4_cfg:T4DistillRunnerCfg"),
    ("-Slow32-StudentFT", "PlenTrack4WalkSlow32StudentFTEnvCfg", "rsl_rl_t4_cfg:T4StudentFTRunnerCfg"),
    # Track 4 slow32 weak (2026-11-22): servo stall 0.12 Nm, band 8 deg, matched to the robot under load
    ("-Slow32Weak", "PlenTrack4WalkSlow32WeakEnvCfg", "rsl_rl_t4_cfg:T4TeacherRunnerCfg"),
    ("-Slow32Weak-Distill", "PlenTrack4WalkSlow32WeakDistillEnvCfg", "rsl_rl_t4_cfg:T4DistillRunnerCfg"),
    ("-Slow32Weak-StudentFT", "PlenTrack4WalkSlow32WeakStudentFTEnvCfg", "rsl_rl_t4_cfg:T4StudentFTRunnerCfg"),
    # Track 4 slow32 weak + LCP (2026-11-23): PPO with a Lipschitz gradient penalty (agents/ppo_lcp.py)
    ("-Slow32Weak-LCP", "PlenTrack4WalkSlow32WeakEnvCfg", "rsl_rl_t4_cfg:T4TeacherLcpRunnerCfg"),
    # Track 4 slow32 weak + LCP + longer transport delay 40-90 ms (2026-11-23): the robot falls on walking
    ("-Slow32Weak-Lat", "PlenTrack4WalkSlow32WeakLatEnvCfg", "rsl_rl_t4_cfg:T4TeacherRunnerCfg"),
    ("-Slow32Weak-LCP-Lat", "PlenTrack4WalkSlow32WeakLatEnvCfg", "rsl_rl_t4_cfg:T4TeacherLcpRunnerCfg"),
    # Track 4 longer legs (2026-11-24): thigh+shin +10 / +20 mm in total
    ("-Slow32Weak-Lat-Leg10", "PlenTrack4WalkSlow32WeakLatLeg10EnvCfg", "rsl_rl_t4_cfg:T4TeacherRunnerCfg"),
    ("-Slow32Weak-Lat-Leg20", "PlenTrack4WalkSlow32WeakLatLeg20EnvCfg", "rsl_rl_t4_cfg:T4TeacherRunnerCfg"),
    ("-Slow32Weak-LCP-Lat-Leg10", "PlenTrack4WalkSlow32WeakLatLeg10EnvCfg", "rsl_rl_t4_cfg:T4TeacherLcpRunnerCfg"),
    ("-Slow32Weak-LCP-Lat-Leg20", "PlenTrack4WalkSlow32WeakLatLeg20EnvCfg", "rsl_rl_t4_cfg:T4TeacherLcpRunnerCfg"),
    # Track 4 no arms / no head (2026-11-25)
    ("-Slow32Weak-Lat-NoArm", "PlenTrack4WalkSlow32WeakLatNoArmEnvCfg", "rsl_rl_t4_cfg:T4TeacherRunnerCfg"),
    ("-Slow32Weak-LCP-Lat-NoArm-Lift", "PlenTrack4WalkSlow32WeakLatNoArmLiftEnvCfg", "rsl_rl_t4_cfg:T4TeacherLcpRunnerCfg"),
    ("-Slow32Weak-LCP-Lat-NoArm", "PlenTrack4WalkSlow32WeakLatNoArmEnvCfg", "rsl_rl_t4_cfg:T4TeacherLcpRunnerCfg"),
    ("-Slow32Weak-LCP-Lat-NoArm-Clear", "PlenTrack4WalkSlow32WeakLatNoArmClearEnvCfg", "rsl_rl_t4_cfg:T4TeacherLcpRunnerCfg"),
    ("-Slow32-NoArm", "PlenTrack4WalkSlow32NoArmEnvCfg", "rsl_rl_t4_cfg:T4TeacherRunnerCfg"),
    ("-Slow32Weak-NoArm", "PlenTrack4WalkSlow32WeakNoArmEnvCfg", "rsl_rl_t4_cfg:T4TeacherRunnerCfg"),
    ("-Slow32Weak-LCP-Lat-NoArm-Fwd", "PlenTrack4WalkSlow32WeakLatNoArmFwdEnvCfg", "rsl_rl_t4_cfg:T4TeacherLcpRunnerCfg"),
    ("-Slow32Weak-LCP-LatRamp-NoArm", "PlenTrack4WalkSlow32WeakLatRampNoArmEnvCfg", "rsl_rl_t4_cfg:T4TeacherLcpRunnerCfg"),
    ("-Slow32Weak-LCP-Hist-NoArm", "PlenTrack4WalkSlow32WeakLatHistNoArmEnvCfg", "rsl_rl_t4_cfg:T4HistLcpRunnerCfg"),
    ("-Slow32Weak-LCP-HistOracle-NoArm", "PlenTrack4WalkSlow32WeakLatHistOracleNoArmEnvCfg", "rsl_rl_t4_cfg:T4HistLcpRunnerCfg"),
    ("-RealServo-LCP-Hist-NoArm", "PlenTrack4WalkRealServoHistNoArmEnvCfg", "rsl_rl_t4_cfg:T4HistLcpRunnerCfg"),
    ("-RealServoSmooth-LCP-Hist-NoArm", "PlenTrack4WalkRealServoSmoothHistNoArmEnvCfg", "rsl_rl_t4_cfg:T4HistLcpRunnerCfg"),
    ("-RealServoWide-LCP-Hist-NoArm", "PlenTrack4WalkRealServoWideHistNoArmEnvCfg", "rsl_rl_t4_cfg:T4HistLcpRunnerCfg"),
    ("-RealServoFeetOff-LCP-Hist-NoArm", "PlenTrack4WalkRealServoFeetOffHistNoArmEnvCfg", "rsl_rl_t4_cfg:T4HistLcpRunnerCfg"),
    ("-RealServoArms-LCP-Hist", "PlenTrack4WalkRealServoArmsHistEnvCfg", "rsl_rl_t4_cfg:T4HistLcpRunnerCfg"),
    ("-RealServoStiff-LCP-Hist-NoArm", "PlenTrack4WalkRealServoStiffHistNoArmEnvCfg", "rsl_rl_t4_cfg:T4HistLcpRunnerCfg"),
    ("-RealFit-LCP-Hist-NoArm", "PlenTrack4WalkRealFitHistNoArmEnvCfg", "rsl_rl_t4_cfg:T4HistLcpRunnerCfg"),
    ("-Upright-LCP-Hist-NoArm", "PlenTrack4WalkUprightHistNoArmEnvCfg", "rsl_rl_t4_cfg:T4HistLcpRunnerCfg"),
    ("-UprightStart-LCP-Hist-NoArm", "PlenTrack4WalkUprightStartHistNoArmEnvCfg", "rsl_rl_t4_cfg:T4HistLcpRunnerCfg"),
    ("-SmoothStart-LCP-Hist-NoArm", "PlenTrack4WalkSmoothStartHistNoArmEnvCfg", "rsl_rl_t4_cfg:T4HistLcpRunnerCfg"),
    ("-SlowServo-LCP-Hist-NoArm", "PlenTrack4WalkSlowServoHistNoArmEnvCfg", "rsl_rl_t4_cfg:T4HistLcpRunnerCfg"),
    ("-SlowServoWide-LCP-Hist-NoArm", "PlenTrack4WalkSlowServoWideHistNoArmEnvCfg", "rsl_rl_t4_cfg:T4HistLcpRunnerCfg"),
    ("-SlowServoWideStart-LCP-Hist-NoArm", "PlenTrack4WalkSlowServoWideStartHistNoArmEnvCfg", "rsl_rl_t4_cfg:T4HistLcpRunnerCfg"),
    ("-NoCwGeneral-LCP-Hist-NoArm", "PlenTrack4WalkNoCwGeneralHistNoArmEnvCfg", "rsl_rl_t4_cfg:T4HistLcpRunnerCfg"),
    ("-UprightGeneral-LCP-Hist-NoArm", "PlenTrack4WalkUprightGeneralHistNoArmEnvCfg", "rsl_rl_t4_cfg:T4HistLcpRunnerCfg"),
    ("-QuasiStatic-LCP-Hist-NoArm", "PlenTrack4WalkQuasiStaticHistNoArmEnvCfg", "rsl_rl_t4_cfg:T4HistLcpRunnerCfg"),
    ("-QuasiStaticSlower-LCP-Hist-NoArm", "PlenTrack4WalkQuasiStaticSlowerHistNoArmEnvCfg", "rsl_rl_t4_cfg:T4HistLcpRunnerCfg"),
    ("-QuasiStaticSlowerSlowServo-LCP-Hist-NoArm", "PlenTrack4WalkQuasiStaticSlowerSlowServoHistNoArmEnvCfg", "rsl_rl_t4_cfg:T4HistLcpRunnerCfg"),
    ("-QuasiStaticSlowerSlowServoWeak-LCP-Hist-NoArm", "PlenTrack4WalkQuasiStaticSlowerSlowServoWeakHistNoArmEnvCfg", "rsl_rl_t4_cfg:T4HistLcpRunnerCfg"),
    ("-QuasiStaticSlowestSlowServo-LCP-Hist-NoArm", "PlenTrack4WalkQuasiStaticSlowestSlowServoHistNoArmEnvCfg", "rsl_rl_t4_cfg:T4HistLcpRunnerCfg"),
    ("-QuasiStaticSlowServo-LCP-Hist-NoArm", "PlenTrack4WalkQuasiStaticSlowServoHistNoArmEnvCfg", "rsl_rl_t4_cfg:T4HistLcpRunnerCfg"),
    ("-QuasiStaticSlowerSlowServoWide-LCP-Hist-NoArm", "PlenTrack4WalkQuasiStaticSlowerSlowServoWideHistNoArmEnvCfg", "rsl_rl_t4_cfg:T4HistLcpRunnerCfg"),
    ("-QuasiStaticSteady-LCP-Hist-NoArm", "PlenTrack4WalkQuasiStaticSteadyHistNoArmEnvCfg", "rsl_rl_t4_cfg:T4HistLcpRunnerCfg"),
    ("-RealServoStandPush-LCP-Hist-NoArm", "PlenTrack4WalkRealServoStandPushHistNoArmEnvCfg", "rsl_rl_t4_cfg:T4HistLcpRunnerCfg"),
    ("-RealServo-LCP-Nar-NoArm", "PlenTrack4WalkRealServoNarNoArmEnvCfg", "rsl_rl_t4_cfg:T4TeacherLcpRunnerCfg"),
):
    gym.register(
        id=f"PLEN-Track4-Walk{_suffix}-v0",
        entry_point=f"{__name__}.plen_track2_env:PlenTrack2Env",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.plen_track2_env_cfg:{_cfg}",
            "rsl_rl_cfg_entry_point": f"{agents.__name__}.{_agent}",
        },
    )
