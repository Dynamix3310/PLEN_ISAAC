# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Track 2 teacher PPO cfg -- own copy of plen_issac's rsl_rl_ppo_cfg.py (D1: full copy, not
subclass, so the two tracks are free to diverge). At T2-P0 this is byte-identical to the main
line's cfg; keeps the STOCK experiment name `plen_teacher` (isolation contract #4) -- isolation
from main-line logs comes from the worktree's CWD-relative log path, not the name.

RND + PPO teacher training config (privileged-observation teacher). See plen_issac's
rsl_rl_ppo_cfg.py for the full design rationale (asymmetric actor-critic, RND at the algorithm
level, RND driven by the proprioceptive obs).
"""

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import (
    RslRlOnPolicyRunnerCfg,
    RslRlPpoActorCriticCfg,
    RslRlPpoAlgorithmCfg,
    RslRlRndCfg,
)


@configclass
class PPORunnerCfg(RslRlOnPolicyRunnerCfg):
    # -- runner
    num_steps_per_env = 24  # rollout horizon per env per iteration (legged-locomotion standard)
    max_iterations = 1500  # teacher-training default; override per-run with --max_iterations
    save_interval = 50
    experiment_name = "plen_teacher"  # -> logs/rsl_rl/plen_teacher/<timestamp>/ (CWD-relative:
    # launched from the track2 worktree, lands under <track2-worktree>/logs/, never collides with
    # the main line's plen_teacher logs -- isolation contract #4).

    # env obs-dict -> algorithm obs-set mapping. "rnd_state" is set explicitly to the proprioceptive
    # "policy" group (the paper's intent) -- rsl_rl would otherwise default it implicitly but warns
    # that the implicit fallback will be removed in a future version.
    obs_groups = {"policy": ["policy"], "critic": ["critic"], "rnd_state": ["policy"]}

    # -- asymmetric actor-critic: actor = proprio, critic = privileged (dims TBD per Track 2 phase)
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.5,
        actor_obs_normalization=True,
        critic_obs_normalization=True,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )

    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        # 2026-07-22: 0.002 -> 0.0007. At 0.002 the v2 run's Policy/mean_noise_std GREW monotonically
        # (0.266 @500 -> 0.450 @4500) instead of decaying, and Loss/entropy rose after iter 2500 --
        # the entropy bonus was out-earning the reward, so the policy never sharpened and every
        # downstream signal (survival, foot clearance, speed tracking) decayed with it. The 12-DOF
        # baseline (logs/stages/stage2_walking_v2) used entropy_coef 0.001 on 12 actions and its
        # noise_std decayed 0.151 -> 0.0996 as it should. A diagonal-Gaussian entropy sums over
        # dimensions, so 0.002 on 18 actions is ~3x the baseline's total entropy pressure
        # (2x coefficient * 1.5x dims). 0.0007 ~= 0.001 * 12/18 matches the baseline's proven
        # PER-DIMENSION pressure. See TRACK2_LOG.md 2026-07-22.
        # 2026-07-28 (Stage A3): 0.0007 -> 0.00075 = 0.001 * 12/16, the same per-dimension pressure
        # re-derived for the 16-DOF action space (both elbows are fixed joints now). Arithmetic
        # only. This parameter is SOLVED and was never the limiter -- do not re-tune it.
        entropy_coef=0.00075,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        # RND intrinsic-reward module. num_states/obs_groups auto-resolved by resolve_rnd_config;
        # weight is per-second (internally *= step_dt).
        rnd_cfg=RslRlRndCfg(
            weight=0.3,
            state_normalization=True,
            reward_normalization=True,
            learning_rate=1.0e-3,
            num_outputs=64,
            predictor_hidden_dims=[256, 128],
            target_hidden_dims=[256, 128],
        ),
    )


# -- Symmetric data augmentation (2026-11-09) -------------------------------------------------------
# Katayama et al. Sec. III-C: every PPO batch is trained together with its left/right mirror image.
# The maps were measured, not assumed -- see ../symmetry.py. Valid only for the 40/100-wide
# no-pot observation (Track 3).
from isaaclab_rl.rsl_rl import RslRlSymmetryCfg  # noqa: E402

from ..symmetry import mirror_augmentation  # noqa: E402


@configclass
class PPOSymRunnerCfg(PPORunnerCfg):
    # Augmentation alone did NOT work from a lopsided warm start (2026-11-09): the mirrored samples
    # reuse the ORIGINAL sample's old log-prob, so for an asymmetric policy their PPO ratio sits far
    # from 1, gets clipped, and contributes no gradient. The logged mirror loss climbed 1.95 -> 4.38
    # in 300 iterations. The explicit mirror loss pulls the mean action symmetric directly.
    def __post_init__(self):
        self.algorithm.symmetry_cfg = RslRlSymmetryCfg(
            use_data_augmentation=True, use_mirror_loss=True, mirror_loss_coeff=0.5,
            data_augmentation_func=mirror_augmentation,
        )
