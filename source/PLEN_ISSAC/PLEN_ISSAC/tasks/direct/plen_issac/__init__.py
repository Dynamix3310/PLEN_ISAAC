# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import gymnasium as gym

from . import agents

##
# Register Gym environments.
##


gym.register(
    id="PLEN-Flat-Direct-v0",
    entry_point=f"{__name__}.plen_issac_env:PlenIssacEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.plen_issac_env_cfg:PlenIssacEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)

# Phase 7: same env with the student-history obs window on, paired with the distillation agent
# cfg (TCN student + frozen PPO-actor teacher). Separate id so PPO runs keep zero history cost.
gym.register(
    id="PLEN-Flat-Distill-v0",
    entry_point=f"{__name__}.plen_issac_env:PlenIssacEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.plen_issac_env_cfg:PlenIssacDistillEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_distill_cfg:DistillRunnerCfg",
    },
)

# Phase 8: PPO fine-tune of the distilled TCN student. Same history-window env as Distill but with
# the command curriculum ADAPTIVE again; paired with the asymmetric actor-critic agent cfg (TCN
# actor + teacher-warm-started privileged critic) on the STOCK OnPolicyRunner/PPO. Separate id so
# the distillation and fine-tune stages never share a checkpoint root.
gym.register(
    id="PLEN-Flat-StudentFT-v0",
    entry_point=f"{__name__}.plen_issac_env:PlenIssacEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.plen_issac_env_cfg:PlenIssacStudentFTEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_student_ft_cfg:StudentFTRunnerCfg",
    },
)