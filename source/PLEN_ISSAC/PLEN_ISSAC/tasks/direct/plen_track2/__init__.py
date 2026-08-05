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
