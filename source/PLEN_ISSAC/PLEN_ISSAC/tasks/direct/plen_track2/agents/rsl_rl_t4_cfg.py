# Copyright (c) 2026, PLEN_ISAAC project.
# SPDX-License-Identifier: BSD-3-Clause

"""Track 4 (walking) agent cfgs: the Track 3 three-stage pipeline at the clocked widths 42 / 102.

    stage 1  PPO teacher, MLP, mirror augmentation + mirror loss 0.5 (as Track 3's PPOSymRunnerCfg)
    stage 2  DAgger distillation into the causal TCN (50 x 42), reconstruct critic[42:102]
    stage 3  asymmetric PPO fine-tune of the TCN -- WITH the mirror loss this time. Track 3's stage 3
             ran augmentation only (the loss OOMed) and set D lost its symmetry (mirror loss
             0.1 -> 60). The loss needs a graph through act_inference, so the no-grad
             TCNActorCriticSym is NOT used; more minibatches pay for the memory instead.
"""

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlSymmetryCfg

from ..symmetry import mirror_augmentation
from .rsl_rl_ppo_cfg import PPOSymRunnerCfg
from .rsl_rl_tcn_cfg import Track3DistillRunnerCfg, Track3StudentFTRunnerCfg

PROPRIO_DIM = 42
CRITIC_DIM = 102


@configclass
class T4TeacherRunnerCfg(PPOSymRunnerCfg):
    experiment_name = "plen_t4_teacher"
    max_iterations = 5000


# LCP (2026-11-23): PPO + Lipschitz gradient penalty, see agents/ppo_lcp.py. Same PPO otherwise.
from isaaclab_rl.rsl_rl import RslRlPpoAlgorithmCfg  # noqa: E402

from .ppo_lcp import register_ppo_lcp  # noqa: E402

register_ppo_lcp()


@configclass
class RslRlPpoLcpAlgorithmCfg(RslRlPpoAlgorithmCfg):
    lcp_coef: float = 0.002
    lcp_mode: str = "logprob"
    actor_freeze_updates: int = 0
    lcp_max_samples: int = 0
    lr_init: float = 0.0


@configclass
class T4TeacherLcpRunnerCfg(T4TeacherRunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        d = {k: getattr(self.algorithm, k) for k in self.algorithm.to_dict().keys()}
        d["class_name"] = "rsl_rl.algorithms.PPOLcp"
        self.algorithm = RslRlPpoLcpAlgorithmCfg(**d)


@configclass
class T4HistLcpRunnerCfg(T4TeacherLcpRunnerCfg):
    """2026-11-27: actor eats the 24-frame history (or history + oracle extras), critic the 102 +
    delay info. RND keeps its 42-wide state through the env's "proprio_now" key, so the warm-start
    checkpoint's RND loads unchanged. The first 50 updates train the critic only (surgery warm-up)."""

    obs_groups = {"policy": ["policy"], "critic": ["critic"], "rnd_state": ["proprio_now"]}

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.actor_freeze_updates = 50
        self.algorithm.lcp_max_samples = 8192   # full 49k-row minibatch OOMs in the double backward
        self.algorithm.lr_init = 3.84e-4        # nar_7849's lr at the warm start; held through the freeze


@configclass
class T4DistillRunnerCfg(Track3DistillRunnerCfg):
    experiment_name = "plen_t4_student"

    def __post_init__(self):
        if hasattr(super(), "__post_init__"):
            super().__post_init__()
        self.algorithm.recon_target_slice = (PROPRIO_DIM, CRITIC_DIM)
        assert self.policy.recon_dim == CRITIC_DIM - PROPRIO_DIM


@configclass
class T4StudentFTRunnerCfg(Track3StudentFTRunnerCfg):
    experiment_name = "plen_t4_student_ft"

    def __post_init__(self):
        if hasattr(super(), "__post_init__"):
            super().__post_init__()
        self.algorithm.num_mini_batches = 64
        self.algorithm.symmetry_cfg = RslRlSymmetryCfg(
            use_data_augmentation=True, use_mirror_loss=True, mirror_loss_coeff=0.5,
            data_augmentation_func=mirror_augmentation,
        )
