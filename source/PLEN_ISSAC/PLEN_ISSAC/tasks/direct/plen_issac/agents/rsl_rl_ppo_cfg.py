# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Phase 6 -- RND + PPO teacher training config (privileged-observation teacher, stage 1).

Replaces the original cartpole-scale placeholders. Key design points, all verified against the
*installed* rsl_rl 3.1.2 / isaaclab_rl source (not assumed -- see NOTES_INSTALL.md Phase 6):

- **Asymmetric actor-critic.** The env returns obs ``{"policy": 60-dim proprioceptive,
  "critic": 112-dim proprioceptive+privileged}``. ``obs_groups`` maps the actor to the 60-dim
  proprio group and the critic to the 112-dim privileged group.
- **RND attaches at the ALGORITHM level** (``RslRlPpoAlgorithmCfg.rnd_cfg``), confirmed by reading
  ``rsl_rl/algorithms/ppo.py`` (``PPO.__init__(rnd_cfg=...)``) -- NOT ``policy.rnd_cfg``.
- **RND drives novelty from the PROPRIOCEPTIVE obs, not the privileged critic obs** (paper Sec. III):
  the ``"rnd_state"`` role is intentionally left out of ``obs_groups`` so ``resolve_obs_groups``
  defaults it to the ``"policy"`` group. ``resolve_rnd_config`` then auto-fills ``num_states`` (=60)
  from that group and multiplies ``weight`` by ``env.step_dt`` (=0.01s here) internally -- so
  ``weight`` below is a *per-second* scale, consistent with the env's dt-scaled reward terms.

RND exists to escape the "stand still" local optimum flagged in PLAN.md Phase 6 / Phase 3. ``weight``
is the primary knob to tune empirically: if r_lin/r_ang stay near floor and the robot just balances,
raise it; if training is unstable/never converges to a gait, lower it.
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
    experiment_name = "plen_teacher"  # -> logs/rsl_rl/plen_teacher/<timestamp>/

    # env obs-dict -> algorithm obs-set mapping. "rnd_state" is set explicitly to the proprioceptive
    # "policy" group (the paper's intent) -- rsl_rl would otherwise default it implicitly but warns
    # that the implicit fallback will be removed in a future version.
    obs_groups = {"policy": ["policy"], "critic": ["critic"], "rnd_state": ["policy"]}

    # -- asymmetric actor-critic: actor = 60-dim proprio, critic = 112-dim privileged
    policy = RslRlPpoActorCriticCfg(
        # 0.5 (was 1.0): with action_scale now 0.15 rad, std=1.0 in action units would still jerk
        # every joint ~±8.6° per step; 0.5 keeps early exploration within ~±4° of the standing pose
        # so "hold still and survive" trajectories actually occur in the rollout distribution.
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
        entropy_coef=0.005,  # standard exploration bonus. Run-1's noise_std blow-up (1.0->2.22,
        # never converged) was diagnosed live as "over-exploration" and countered by zeroing this --
        # but the real root cause was the BROKEN mass model (phantom 1kg base_footprint + 40g leg
        # placeholders made a 1.5kg top-heavy robot the 0.18Nm servos could never balance, so reward
        # was always deep-negative and PPO had no gradient toward standing). With mass corrected to
        # 0.36kg, restore normal exploration so the policy can actually discover a balancing action.
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        # RND intrinsic-reward module. num_states/obs_groups auto-resolved by resolve_rnd_config;
        # weight is per-second (internally *= step_dt). Normalizing both the RND state and reward
        # keeps `weight` interpretable across the env's changing obs/reward scales.
        rnd_cfg=RslRlRndCfg(
            # STAGE 1 (was 2.0): kept OFF for the learn-to-balance stage. RND rewards NOVEL states, and
            # early on novelty = new ways to FALL -- it fights the "don't fall" signal before the robot
            # can stand. The paper's RND is for escaping the *stand-still* optimum, which only exists
            # once the robot can already balance. Reintroduce it (with a decay schedule) in stage 2,
            # after the 300-iter validation confirms survival time is climbing under the corrected mass.
            # Stage-2 history (2026-07-11): 0.0 for stage-1 -> 2.0 (paper) for the first stage-2
            # attempts -> 0.3 after measuring that at 2.0 the intrinsic reward (~0.06/step) was
            # ~3x the alive signal and balance never re-consolidated ("standing still" is the
            # least novel state there is -- RND actively fought it). With the per-env command
            # curriculum providing the walking pressure, RND only needs to break gait-level ties.
            weight=0.3,
            state_normalization=True,
            reward_normalization=True,
            learning_rate=1.0e-3,
            num_outputs=64,
            predictor_hidden_dims=[256, 128],
            target_hidden_dims=[256, 128],
        ),
    )
