# Copyright (c) 2026, PLEN_ISAAC project.
# SPDX-License-Identifier: BSD-3-Clause

"""Phase 8 CPU smoke test -- pure torch/tensordict/rsl_rl, NO Isaac (runnable while the GPU trains).
Exercises the PPO fine-tune stack (TCNActorCritic + the make_student_ft_init.py merge) except the
env:

1. Construction: actor is a TCNStudentNet, critic is the 114-dim privileged MLP, actor normalizer
   sized to the flat history.
2. PPO policy contract: act / get_actions_log_prob / evaluate / act_inference (== action_mean,
   deterministic) / update_normalization / reset.
3. Distill-checkpoint load: real StudentTeacherTCN.state_dict() -> load_state_dict returns False
   (not a resume), actor weights == student weights, actor normalizer stats carried, teacher keys
   dropped, and the missing-critic path leaves the critic at its random init (loud warning).
4. Merged FT-init load: merge_ft_init(student, teacher) -> load_state_dict returns False, critic
   warm-started from the teacher, std reset to 0.2, actor still the student.
5. Self round-trip: load_state_dict(policy.state_dict()) returns True (a genuine FT resume).
6. One real PPO.update() on storage-backed synthetic rollout -> finite value/surrogate/entropy.

Run:  python scripts/rsl_rl/test_tcn_actor_critic.py
"""

import sys
from pathlib import Path

import torch
from tensordict import TensorDict

# import the modules directly to keep this test Isaac-free: the agents package __init__ pulls in
# isaaclab (hydra cfg machinery), which needs the sim app.
sys.path.insert(0, "source/PLEN_ISSAC")
import importlib.util

_here = Path(__file__).resolve().parent
_mod_path = (
    _here.parents[1]
    / "source/PLEN_ISSAC/PLEN_ISSAC/tasks/direct/plen_issac/agents/tcn_student_teacher.py"
)
_spec = importlib.util.spec_from_file_location("tcn_student_teacher", _mod_path)
tcn_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tcn_mod)

TCNActorCritic = tcn_mod.TCNActorCritic
TCNStudentNet = tcn_mod.TCNStudentNet
StudentTeacherTCN = tcn_mod.StudentTeacherTCN

# make_student_ft_init.py lives next to this test and imports only torch/argparse/os (no Isaac)
sys.path.insert(0, str(_here))
from make_student_ft_init import merge_ft_init  # noqa: E402

from rsl_rl.algorithms import PPO  # noqa: E402
from rsl_rl.modules import ActorCritic  # noqa: E402

# -- fixtures matching the real task dims --
N_ENVS, H, F, N_ACT, N_CRITIC = 8, 50, 62, 12, 114
FT_OBS_GROUPS = {"policy": ["student_history"], "critic": ["critic"]}
DISTILL_OBS_GROUPS = {"policy": ["student_history"], "teacher": ["policy"]}


def make_obs(n: int = N_ENVS, seed: int = 0) -> TensorDict:
    g = torch.Generator().manual_seed(seed)
    hist = torch.randn(n, H * F, generator=g)
    policy = hist.view(n, H, F)[:, -1, :].clone()
    critic = torch.cat((policy, torch.randn(n, N_CRITIC - F, generator=g)), dim=-1)
    return TensorDict({"student_history": hist, "policy": policy, "critic": critic}, batch_size=[n])


def make_policy() -> TCNActorCritic:
    return TCNActorCritic(
        make_obs(),
        FT_OBS_GROUPS,
        N_ACT,
        history_len=H,
        recon_dim=N_CRITIC - F,
        head_hidden_dims=(256, 128),
        recon_hidden_dims=(128,),
        tcn_channels=(64, 64, 64, 64),
        tcn_kernel_size=5,
        tcn_dilations=(1, 2, 4, 8),
        init_noise_std=0.2,
        actor_obs_normalization=True,
        critic_obs_normalization=True,
        actor_hidden_dims=[64],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )


def make_distill_student(seed: int = 0) -> StudentTeacherTCN:
    torch.manual_seed(seed)
    return StudentTeacherTCN(
        make_obs(),
        DISTILL_OBS_GROUPS,
        N_ACT,
        history_len=H,
        recon_dim=N_CRITIC - F,
        init_noise_std=0.1,
        student_obs_normalization=True,
        teacher_obs_normalization=True,
        teacher_hidden_dims=[512, 256, 128],
        student_hidden_dims=[64],
        activation="elu",
    )


def check(name: str, cond: bool) -> None:
    print(f"  {'PASS' if cond else 'FAIL'}  {name}")
    if not cond:
        raise SystemExit(f"smoke test failed at: {name}")


def main() -> None:
    torch.manual_seed(0)
    obs = make_obs()

    print("[1] TCNActorCritic construction + shapes")
    policy = make_policy()
    policy.eval()
    check("actor is a TCNStudentNet", isinstance(policy.actor, TCNStudentNet))
    check("critic first layer in_features == 114", policy.critic[0].in_features == N_CRITIC)
    check("actor_obs_normalizer sized to flat history", policy.actor_obs_normalizer._mean.shape[-1] == H * F)

    print("[2] PPO policy contract")
    with torch.no_grad():
        a_sample = policy.act(obs)
        lp = policy.get_actions_log_prob(a_sample)
        val = policy.evaluate(obs)
        a_inf = policy.act_inference(obs)
        a_inf2 = policy.act_inference(obs)
        mean = policy.action_mean
        policy.update_normalization(obs)  # runs without error (module in eval -> no-op update ok)
        policy.reset(torch.ones(N_ENVS))
    check("act (sampled) shape", a_sample.shape == (N_ENVS, N_ACT))
    check("get_actions_log_prob shape", lp.shape == (N_ENVS,))
    check("evaluate (value) shape", val.shape == (N_ENVS, 1))
    check("act_inference shape", a_inf.shape == (N_ENVS, N_ACT))
    check("act_inference deterministic", torch.equal(a_inf, a_inf2))
    check("act_inference == action_mean", torch.allclose(a_inf, mean, atol=1e-6))
    check("all finite", all(t.isfinite().all() for t in (a_sample, lp, val, a_inf)))

    print("[3] distill-checkpoint load (student.* -> actor.*, missing-critic path)")
    st = make_distill_student(seed=1)
    with torch.no_grad():  # give the normalizer real (non-default) stats to carry across the load
        st.student_obs_normalizer._mean.normal_()
        st.student_obs_normalizer._std.uniform_(0.5, 1.5)
    distill_sd = st.state_dict()
    p3 = make_policy()
    critic_before = [p.clone() for p in p3.critic.parameters()]
    ret3 = p3.load_state_dict(distill_sd)
    sd_student, sd_actor = st.student.state_dict(), p3.actor.state_dict()
    check("distill load returns False (not a resume)", ret3 is False)
    check("actor keys == student keys", set(sd_student) == set(sd_actor))
    check("actor weights == student weights", all(torch.equal(sd_student[k], sd_actor[k]) for k in sd_student))
    check("actor normalizer stats carried", torch.equal(p3.actor_obs_normalizer._mean, st.student_obs_normalizer._mean))
    check("no teacher attribute on the actor-critic", not hasattr(p3, "teacher"))
    check(
        "missing-critic path leaves critic at random init",
        all(torch.equal(a, b) for a, b in zip(critic_before, p3.critic.parameters())),
    )

    print("[4] merged FT-init load (teacher-critic warm-start)")
    st2 = make_distill_student(seed=2)
    student_sd = st2.state_dict()
    teacher_ac = ActorCritic(
        obs,
        {"policy": ["policy"], "critic": ["critic"]},
        N_ACT,
        actor_obs_normalization=True,
        critic_obs_normalization=True,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
        init_noise_std=0.5,
    )
    with torch.no_grad():
        for _ in range(3):
            teacher_ac.update_normalization(make_obs(seed=50))  # burn critic-normalizer stats
    teacher_sd = teacher_ac.state_dict()
    merged = merge_ft_init(student_sd, teacher_sd, std_init=0.2)
    p4 = make_policy()
    ret4 = p4.load_state_dict(merged)
    tc_critic, p4_critic = teacher_ac.critic.state_dict(), p4.critic.state_dict()
    tc_norm = teacher_ac.critic_obs_normalizer.state_dict()
    p4_norm = p4.critic_obs_normalizer.state_dict()
    check("merged FT-init load returns False", ret4 is False)
    check("critic warm-started from teacher", all(torch.equal(tc_critic[k], p4_critic[k]) for k in tc_critic))
    check("critic normalizer warm-started from teacher", all(torch.equal(tc_norm[k], p4_norm[k]) for k in tc_norm))
    check("std reset to 0.2", torch.allclose(p4.std, torch.full_like(p4.std, 0.2)))
    check(
        "actor still warm-started from student",
        all(torch.equal(st2.student.state_dict()[k], p4.actor.state_dict()[k]) for k in st2.student.state_dict()),
    )

    print("[5] self state_dict round-trip (genuine FT resume)")
    p5 = make_policy()
    p5.train()
    p5.update_normalization(make_obs(seed=5))
    ret5 = p5.load_state_dict(p5.state_dict())
    check("self round-trip returns True (resume)", ret5 is True)

    print("[6] one real PPO.update() on synthetic storage")
    p6 = make_policy()
    alg = PPO(
        p6,
        num_learning_epochs=2,
        num_mini_batches=2,
        clip_param=0.2,
        gamma=0.99,
        lam=0.95,
        value_loss_coef=1.0,
        entropy_coef=0.002,
        learning_rate=3.0e-4,
        max_grad_norm=1.0,
        use_clipped_value_loss=True,
        schedule="adaptive",
        desired_kl=0.01,
        device="cpu",
    )
    n_envs, n_steps = 4, 24
    alg.init_storage("rl", n_envs, n_steps, make_obs(n_envs, seed=200), [N_ACT])
    p6.train()
    for i in range(n_steps):
        step_obs = make_obs(n_envs, seed=200 + i)
        with torch.inference_mode():
            alg.act(step_obs)
        alg.process_env_step(
            step_obs,
            torch.randn(n_envs) * 0.1,
            (torch.rand(n_envs) < 0.05).long(),
            {},
        )
    alg.compute_returns(make_obs(n_envs, seed=999))
    losses = alg.update()
    print(f"    losses: {losses}")
    for key in ("value_function", "surrogate", "entropy"):
        check(f"PPO {key} loss finite", torch.isfinite(torch.tensor(losses[key])).item())

    print("ALL SMOKE TESTS PASSED")


if __name__ == "__main__":
    main()
