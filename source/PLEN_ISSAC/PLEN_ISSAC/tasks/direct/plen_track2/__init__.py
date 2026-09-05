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
