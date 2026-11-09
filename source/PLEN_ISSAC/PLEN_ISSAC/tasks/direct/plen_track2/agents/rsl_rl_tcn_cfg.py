# Copyright (c) 2026, PLEN_ISAAC project.
# SPDX-License-Identifier: BSD-3-Clause

"""Track 3 stages 2 and 3 -- the main line's three-stage pipeline on the Track 3 observation.

Stage 1 is the ordinary PPO teacher (``rsl_rl_ppo_cfg.PPORunnerCfg``: MLP actor on the 40-dim
``policy`` group, MLP critic on the 100-dim ``critic`` group, RND). This file holds the other two,
identical in structure to the main line's Phase 7 / Phase 8 (``plen_issac/agents/
rsl_rl_distill_cfg.py`` and ``rsl_rl_student_ft_cfg.py``); only the widths differ:

    stage 2  DAgger distillation: causal-TCN student over 50 frames x 40 dims (0.5 s at 100 Hz),
             teacher = the frozen stage-1 actor, plus reconstruction of the 60-dim privileged tail
             ``critic[40:100]`` from the TCN belief.
    stage 3  asymmetric PPO fine-tune: actor = the distilled TCN student, critic = the stage-1
             critic (warm start via ``scripts/rsl_rl/make_student_ft_init.py --critic_obs 100``).

The TCN classes are the main line's, imported rather than copied: they are width-agnostic (frame
width = student obs / history_len), and a second copy would be one more place for the
``student.* -> actor.*`` key contract to drift.
"""

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import (
    RslRlDistillationAlgorithmCfg,
    RslRlDistillationRunnerCfg,
    RslRlDistillationStudentTeacherCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoActorCriticCfg,
    RslRlPpoAlgorithmCfg,
)

from PLEN_ISSAC.tasks.direct.plen_issac.agents.tcn_student_teacher import register_with_rsl_rl

register_with_rsl_rl()

# Track 3 widths: proprio 40 (no joint blocks), critic 100 = proprio 40 + privileged 60.
PROPRIO_DIM = 40
CRITIC_DIM = 100
HISTORY_LEN = 50  # MUST equal the env cfg's student_history_len

_TCN = dict(
    history_len=HISTORY_LEN,
    recon_dim=CRITIC_DIM - PROPRIO_DIM,
    head_hidden_dims=(256, 128),
    recon_hidden_dims=(128,),
    tcn_channels=(64, 64, 64, 64),
    tcn_kernel_size=5,
    tcn_dilations=(1, 2, 4, 8),  # receptive field 61 >= 50
)


@configclass
class Track3StudentTeacherCfg(RslRlDistillationStudentTeacherCfg):
    class_name = "rsl_rl.modules.StudentTeacherTCN"

    init_noise_std = 0.1
    student_obs_normalization = True  # 2000-dim window
    # teacher MUST mirror the stage-1 PPO actor exactly (actor.* -> teacher.* rename)
    teacher_obs_normalization = True
    teacher_hidden_dims = [512, 256, 128]
    activation = "elu"
    student_hidden_dims = [64]  # throwaway MLP, replaced by the TCN

    history_len = _TCN["history_len"]
    recon_dim = _TCN["recon_dim"]
    head_hidden_dims = _TCN["head_hidden_dims"]
    recon_hidden_dims = _TCN["recon_hidden_dims"]
    tcn_channels = _TCN["tcn_channels"]
    tcn_kernel_size = _TCN["tcn_kernel_size"]
    tcn_dilations = _TCN["tcn_dilations"]


@configclass
class Track3DistillationAlgorithmCfg(RslRlDistillationAlgorithmCfg):
    class_name = "rsl_rl.algorithms.PlenDistillation"

    num_learning_epochs = 1
    learning_rate = 1.0e-3
    gradient_length = 2  # main line uses 15; the physical-servo sim leaves ~3 GB of 8 GB, each step of TCN graph ~1 GB (2026-11-07)
    max_grad_norm = 1.0
    loss_type = "mse"

    recon_coef = 0.5
    recon_target_group = "critic"
    recon_target_slice = (PROPRIO_DIM, CRITIC_DIM)


@configclass
class Track3DistillRunnerCfg(RslRlDistillationRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 2000
    save_interval = 50
    experiment_name = "plen_t3_student"

    obs_groups = {"policy": ["student_history"], "teacher": ["policy"]}

    policy = Track3StudentTeacherCfg()
    algorithm = Track3DistillationAlgorithmCfg()


@configclass
class Track3TCNActorCriticCfg(RslRlPpoActorCriticCfg):
    """Mirror ``Track3StudentTeacherCfg``'s TCN kwargs exactly, or the remap loads wrong shapes."""

    class_name = "rsl_rl.modules.TCNActorCritic"

    init_noise_std = 0.2
    actor_obs_normalization = True
    critic_obs_normalization = True
    actor_hidden_dims = [64]  # throwaway MLP, replaced by the TCN
    critic_hidden_dims = [512, 256, 128]  # MUST match the stage-1 critic
    activation = "elu"

    history_len = _TCN["history_len"]
    recon_dim = _TCN["recon_dim"]
    head_hidden_dims = _TCN["head_hidden_dims"]
    recon_hidden_dims = _TCN["recon_hidden_dims"]
    tcn_channels = _TCN["tcn_channels"]
    tcn_kernel_size = _TCN["tcn_kernel_size"]
    tcn_dilations = _TCN["tcn_dilations"]


@configclass
class Track3StudentFTPPOCfg(RslRlPpoAlgorithmCfg):
    value_loss_coef = 1.0
    use_clipped_value_loss = True
    clip_param = 0.2
    entropy_coef = 0.00075  # stage-1 value for 16 actions; solved, do not re-tune
    num_learning_epochs = 5
    num_mini_batches = 16  # was 4: 24576-sample minibatch x 50-step TCN history OOMed on the 8 GB GPU at the first update (2026-11-08)
    learning_rate = 3.0e-4  # fine-tune, not from scratch
    schedule = "adaptive"
    desired_kl = 0.01
    gamma = 0.99
    lam = 0.95
    max_grad_norm = 1.0


@configclass
class Track3StudentFTRunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 1500
    save_interval = 50
    experiment_name = "plen_t3_student_ft"

    obs_groups = {"policy": ["student_history"], "critic": ["critic"]}

    policy = Track3TCNActorCriticCfg()
    algorithm = Track3StudentFTPPOCfg()


# -- Stage 3 with symmetric data augmentation (2026-11-09) ------------------------------------------
from isaaclab_rl.rsl_rl import RslRlSymmetryCfg  # noqa: E402

from ..symmetry import mirror_augmentation  # noqa: E402


import torch  # noqa: E402

from PLEN_ISSAC.tasks.direct.plen_issac.agents.tcn_student_teacher import TCNActorCritic  # noqa: E402


class TCNActorCriticSym(TCNActorCritic):
    """`act_inference` without a graph. Stock PPO calls it inside `update()` only to LOG the mirror
    loss (`use_mirror_loss=False`), on the already doubled batch, and keeps that graph alive until
    backward: on the 8 GB GPU that second TCN graph is what OOMed (2026-11-09). Rollouts already run
    it under inference_mode, so nothing else changes."""

    def act_inference(self, obs):
        with torch.no_grad():
            return super().act_inference(obs)


import rsl_rl.modules  # noqa: E402

rsl_rl.modules.TCNActorCriticSym = TCNActorCriticSym


@configclass
class Track3TCNActorCriticSymCfg(Track3TCNActorCriticCfg):
    class_name = "rsl_rl.modules.TCNActorCriticSym"


@configclass
class Track3StudentFTSymPPOCfg(Track3StudentFTPPOCfg):
    # the mirror doubles every minibatch inside the update, so twice as many minibatches keeps the
    # augmented minibatch (6144 samples x 50-frame history) the size that fit at 16 without it
    num_mini_batches = 32
    symmetry_cfg = RslRlSymmetryCfg(
        use_data_augmentation=True, use_mirror_loss=False, data_augmentation_func=mirror_augmentation
    )


@configclass
class Track3StudentFTSymRunnerCfg(Track3StudentFTRunnerCfg):
    policy = Track3TCNActorCriticSymCfg()
    algorithm = Track3StudentFTSymPPOCfg()
