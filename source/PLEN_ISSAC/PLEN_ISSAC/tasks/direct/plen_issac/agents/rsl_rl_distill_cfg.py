# Copyright (c) 2026, PLEN_ISAAC project.
# SPDX-License-Identifier: BSD-3-Clause

"""Phase 7 -- teacher-student distillation config (causal-TCN belief-encoder student).

Design + installed-rsl_rl recon findings: PHASE7_DESIGN.md. The custom classes are injected into
``rsl_rl``'s namespaces at import time (below) so the runner's ``eval(class_name)`` can resolve
the dotted names -- importing this module is what makes the class_name strings valid, and hydra
imports it (via the ``rsl_rl_distill_cfg_entry_point``) before the runner is constructed.

Launch (teacher checkpoint via --load_run/--checkpoint; env must run with
``student_history_len=50`` -- see the entry-point env override in ``__init__.py``):

    python -u scripts/rsl_rl/train.py --task PLEN-Flat-Direct-v0 --headless --device cuda \\
        --num_envs 2048 --max_iterations 2000 --agent rsl_rl_distill_cfg_entry_point \\
        --load_run <teacher_run> --checkpoint <model_XXXX.pt>
"""

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import (
    RslRlDistillationAlgorithmCfg,
    RslRlDistillationRunnerCfg,
    RslRlDistillationStudentTeacherCfg,
)

from .tcn_student_teacher import register_with_rsl_rl

# make "rsl_rl.modules.StudentTeacherTCN" / "rsl_rl.algorithms.PlenDistillation" resolvable in
# DistillationRunner's eval() BEFORE any runner construction
register_with_rsl_rl()


@configclass
class TCNStudentTeacherCfg(RslRlDistillationStudentTeacherCfg):
    """Student = causal TCN over the 50-step proprio history; teacher = the frozen PPO actor."""

    class_name = "rsl_rl.modules.StudentTeacherTCN"

    init_noise_std = 0.1  # small DAgger exploration around the student mean during rollouts
    student_obs_normalization = True  # 3100-dim EmpiricalNormalization over the flat window
    # teacher side MUST mirror the PPO actor exactly -- weights arrive via the actor.* -> teacher.*
    # rename in StudentTeacher.load_state_dict, and the PPO run used obs normalization:
    teacher_obs_normalization = True
    teacher_hidden_dims = [512, 256, 128]
    activation = "elu"
    # parent builds an MLP student before StudentTeacherTCN replaces it -- keep that throwaway tiny
    student_hidden_dims = [64]

    # -- TCN student (consumed by StudentTeacherTCN.__init__) --
    history_len = 50  # MUST equal env cfg student_history_len
    recon_dim = 52  # privileged tail width = critic(114) - proprio(62)
    head_hidden_dims = (256, 128)
    recon_hidden_dims = (128,)
    tcn_channels = (64, 64, 64, 64)
    tcn_kernel_size = 5
    tcn_dilations = (1, 2, 4, 8)  # receptive field 1+4*(1+2+4+8)=61 >= 50


@configclass
class PlenDistillationAlgorithmCfg(RslRlDistillationAlgorithmCfg):
    """Stock DAgger-BC + privileged-reconstruction auxiliary loss."""

    class_name = "rsl_rl.algorithms.PlenDistillation"

    num_learning_epochs = 1  # DAgger: fresh on-policy data every iteration, single pass
    learning_rate = 1.0e-3
    gradient_length = 15  # backward every 15 replayed steps (stock default; student is stateless)
    max_grad_norm = 1.0
    loss_type = "mse"

    # -- reconstruction head (consumed by PlenDistillation.__init__) --
    recon_coef = 0.5
    recon_target_group = "critic"
    recon_target_slice = (62, 114)  # privileged block: critic obs minus the leading proprio copy


@configclass
class DistillRunnerCfg(RslRlDistillationRunnerCfg):
    # class_name stays "DistillationRunner" (stock runner; our classes get in via eval-able names)
    num_steps_per_env = 24
    max_iterations = 2000  # override per-run with --max_iterations
    save_interval = 50
    experiment_name = "plen_student"  # -> logs/rsl_rl/plen_student/<timestamp>/

    # student consumes ONLY the flattened history window; teacher = the 62-dim proprio group the
    # PPO actor was trained on. ("critic" stays in storage untouched -- the recon loss reads it.)
    obs_groups = {"policy": ["student_history"], "teacher": ["policy"]}

    policy = TCNStudentTeacherCfg()
    algorithm = PlenDistillationAlgorithmCfg()
