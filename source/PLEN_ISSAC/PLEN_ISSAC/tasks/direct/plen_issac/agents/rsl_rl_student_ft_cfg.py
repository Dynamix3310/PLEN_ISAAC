# Copyright (c) 2026, PLEN_ISAAC project.
# SPDX-License-Identifier: BSD-3-Clause

"""Phase 8 -- PPO fine-tune config for the distilled TCN student (asymmetric actor-critic).

Design + installed-rsl_rl recon findings: PHASE8_DESIGN.md. Actor = the causal-TCN belief-encoder
student over the flattened 50-step proprio-history window; critic = the stock privileged MLP,
warm-started from the teacher (see scripts/rsl_rl/make_student_ft_init.py). Runs under the STOCK
``OnPolicyRunner`` + ``PPO`` -- the only custom piece is the ``TCNActorCritic`` policy, injected into
``rsl_rl.modules`` at import time (below) so the runner's ``eval(class_name)`` can resolve the dotted
``"rsl_rl.modules.TCNActorCritic"`` name.

Launch (LATER, needs user sign-off + free GPU; the FT-init checkpoint is built first by
make_student_ft_init.py, which merges the teacher critic into a distill checkpoint):

    python scripts/rsl_rl/make_student_ft_init.py \\
        --student logs/rsl_rl/plen_student/<run>/model_XXXX.pt
    python -u scripts/rsl_rl/train.py --task PLEN-Flat-StudentFT-v0 --headless --device cuda \\
        --num_envs 1024 --max_iterations 1500 --seed 0 \\
        --resume --load_run 00_init --checkpoint model_0.pt
"""

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import (
    RslRlOnPolicyRunnerCfg,
    RslRlPpoActorCriticCfg,
    RslRlPpoAlgorithmCfg,
)

from .tcn_student_teacher import register_with_rsl_rl

# make "rsl_rl.modules.TCNActorCritic" resolvable in OnPolicyRunner's eval() BEFORE any runner
# construction (hydra imports this module via the rsl_rl_cfg_entry_point before the runner is built)
register_with_rsl_rl()


@configclass
class TCNActorCriticCfg(RslRlPpoActorCriticCfg):
    """Actor = TCN student over the 50-step history; critic = stock privileged MLP.

    The TCN kwargs below MUST stay identical to ``TCNStudentTeacherCfg`` (rsl_rl_distill_cfg.py) or
    the ``student.* -> actor.*`` remap in ``TCNActorCritic.load_state_dict`` loads mismatched shapes
    (smoke-test check 3 catches this)."""

    class_name = "rsl_rl.modules.TCNActorCritic"  # dotted -- bare name won't eval()

    # 0.1 (distill) is too cold and 0.28-0.31 (teacher) is the healthy band; 0.2 restores useful PPO
    # exploration without re-inflating (make_student_ft_init.py overwrites the checkpoint std to this)
    init_noise_std = 0.2
    actor_obs_normalization = True  # 3100-dim; stats arrive via student_obs_normalizer -> actor remap
    critic_obs_normalization = True  # stats arrive from the teacher's critic_obs_normalizer
    actor_hidden_dims = [64]  # throwaway MLP built by ActorCritic.__init__, replaced by TCNStudentNet
    critic_hidden_dims = [512, 256, 128]  # MUST match the teacher critic for the warm-start to slot in
    activation = "elu"

    # -- TCN student (consumed by TCNActorCritic.__init__); mirror TCNStudentTeacherCfg exactly --
    history_len = 50  # MUST equal env cfg student_history_len
    recon_dim = 52  # privileged tail width = critic(114) - proprio(62); decoder unused under PPO
    head_hidden_dims = (256, 128)
    recon_hidden_dims = (128,)
    tcn_channels = (64, 64, 64, 64)
    tcn_kernel_size = 5
    tcn_dilations = (1, 2, 4, 8)


@configclass
class StudentFTPPOCfg(RslRlPpoAlgorithmCfg):
    """Stock PPO, tuned for a warm-started fine-tune (anti-forgetting)."""

    # class_name stays "PPO" (stock); no rnd_cfg -> RND stays OFF for the fine-tune
    value_loss_coef = 1.0
    use_clipped_value_loss = True
    clip_param = 0.2
    # entropy_coef history (2026-07-19): 0.002 (teacher's from-scratch value, copied unexamined) let
    # the FT v1 run (6000 iters) regress the whole way -- gait_imitation 3.7->1.3, contact_state
    # 1.6->0.6, reward 150->26, GUI "slower and shakier than teacher". Cutting to 0.0005 (v2, 9000
    # iters) overcorrected: std collapsed monotonically the entire run (0.15->0.13->0.10->0.07, well
    # below the teacher's healthy 0.28-0.31 band), gait_imitation and contact_state both fell further
    # (to ~0.4-0.6 / ~0.2), reward went NEGATIVE, and the GUI verdict was flat-out worse -- "feet
    # didn't lift, walk very slowly" (dead-exploration collapse, same mechanism as teacher v11's
    # pinned-std regression, just from starving entropy instead of over-supplying it). Splitting the
    # difference for the next attempt (v3, NOT YET LAUNCHED -- see HANDOFF.md).
    entropy_coef = 0.001
    num_learning_epochs = 5
    num_mini_batches = 4
    learning_rate = 3.0e-4  # gentler than the teacher's 1e-3 -- fine-tune, not from-scratch
    schedule = "adaptive"
    # 0.01 (the teacher's value) allowed large enough per-update policy shifts to walk an
    # already-good actor away from its initialization with no anchor pulling it back; halved for a
    # tighter trust region during fine-tune.
    desired_kl = 0.005
    gamma = 0.99
    lam = 0.95
    max_grad_norm = 1.0


@configclass
class StudentFTRunnerCfg(RslRlOnPolicyRunnerCfg):
    # class_name stays "OnPolicyRunner" (stock)
    num_steps_per_env = 24
    max_iterations = 1500  # override per-run with --max_iterations
    save_interval = 50
    experiment_name = "plen_student_ft"  # -> logs/rsl_rl/plen_student_ft/<timestamp>/

    # actor consumes ONLY the flattened history window; critic = the 114-dim privileged group the
    # teacher critic was trained on. (No "teacher"/"rnd_state" groups -- pure asymmetric PPO.)
    obs_groups = {"policy": ["student_history"], "critic": ["critic"]}

    policy = TCNActorCriticCfg()
    algorithm = StudentFTPPOCfg()
