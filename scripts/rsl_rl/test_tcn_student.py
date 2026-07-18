# Copyright (c) 2026, PLEN_ISAAC project.
# SPDX-License-Identifier: BSD-3-Clause

"""Phase 7 CPU smoke test -- pure torch/tensordict/rsl_rl, NO Isaac (runnable while the GPU
trains). Exercises the full custom distillation stack except the env:

1. StudentTeacherTCN: shapes, window sensitivity, determinism.
2. Teacher loading via the real PPO-checkpoint rename path (built from a real rsl_rl ActorCritic
   with the teacher's exact dims) -- outputs must MATCH the source actor bit-for-bit.
3. PlenDistillation: one storage-backed update() -> finite behavior+reconstruction losses, grads
   reach encoder/head/recon, teacher untouched.

Run:  python scripts/rsl_rl/test_tcn_student.py
"""

import sys

import torch
from tensordict import TensorDict

# import the module directly to keep this test Isaac-free: the agents package __init__ pulls in
# isaaclab (hydra cfg machinery), which needs the sim app. Same trick hydra itself doesn't need.
sys.path.insert(0, "source/PLEN_ISSAC")
import importlib.util
from pathlib import Path

_mod_path = (
    Path(__file__).resolve().parents[2]
    / "source/PLEN_ISSAC/PLEN_ISSAC/tasks/direct/plen_issac/agents/tcn_student_teacher.py"
)
_spec = importlib.util.spec_from_file_location("tcn_student_teacher", _mod_path)
tcn_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tcn_mod)

StudentTeacherTCN = tcn_mod.StudentTeacherTCN
PlenDistillation = tcn_mod.PlenDistillation

from rsl_rl.modules import ActorCritic  # noqa: E402

# -- fixtures matching the real task dims --
N_ENVS, H, F, N_ACT, N_CRITIC = 8, 50, 62, 12, 114
OBS_GROUPS = {"policy": ["student_history"], "teacher": ["policy"]}


def make_obs(n: int = N_ENVS, seed: int = 0) -> TensorDict:
    g = torch.Generator().manual_seed(seed)
    hist = torch.randn(n, H * F, generator=g)
    # keep the "current frame" consistent between history tail and the teacher's policy group
    policy = hist.view(n, H, F)[:, -1, :].clone()
    critic = torch.cat((policy, torch.randn(n, N_CRITIC - F, generator=g)), dim=-1)
    return TensorDict(
        {"student_history": hist, "policy": policy, "critic": critic}, batch_size=[n]
    )


def check(name: str, cond: bool) -> None:
    print(f"  {'PASS' if cond else 'FAIL'}  {name}")
    if not cond:
        raise SystemExit(f"smoke test failed at: {name}")


def main() -> None:
    torch.manual_seed(0)
    obs = make_obs()

    print("[1] StudentTeacherTCN construction + shapes")
    st = StudentTeacherTCN(
        obs,
        OBS_GROUPS,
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
    with torch.no_grad():
        a_inf = st.act_inference(obs)
        a_sample = st.act(obs)
        recon = st.reconstruct_last()
        teach = st.evaluate(obs)
    check("act_inference shape", a_inf.shape == (N_ENVS, N_ACT))
    check("act (sampled) shape", a_sample.shape == (N_ENVS, N_ACT))
    check("reconstruct_last shape", recon.shape == (N_ENVS, N_CRITIC - F))
    check("teacher evaluate shape", teach.shape == (N_ENVS, N_ACT))
    check("all finite", all(t.isfinite().all() for t in (a_inf, a_sample, recon, teach)))

    print("[2] window sensitivity + determinism")
    with torch.no_grad():
        base = st.act_inference(obs)
        again = st.act_inference(obs)
        obs_old = make_obs()
        obs_old["student_history"] = obs_old["student_history"].clone()
        obs_old["student_history"][:, :F] += 1.0  # perturb the OLDEST frame only
        perturbed = st.act_inference(obs_old)
    check("deterministic inference", torch.equal(base, again))
    check("oldest frame reaches the output (receptive field covers window)",
          not torch.allclose(base, perturbed))

    print("[3] teacher loading through the PPO-checkpoint rename path")
    ac = ActorCritic(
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
    # burn some normalizer stats so the load has to carry real state, not init zeros
    with torch.no_grad():
        for _ in range(5):
            ac.update_normalization(make_obs(seed=7))
    resumed = st.load_state_dict(ac.state_dict())
    check("PPO branch returns 'not a resume'", resumed is False)
    check("loaded_teacher flag set", st.loaded_teacher)
    with torch.no_grad():
        check("teacher == source actor on same obs",
              torch.allclose(st.evaluate(obs), ac.act_inference(obs), atol=1e-6))

    print("[4] PlenDistillation storage-backed update")
    alg = PlenDistillation(
        st,
        recon_coef=0.5,
        recon_target_group="critic",
        recon_target_slice=(F, N_CRITIC),
        num_learning_epochs=1,
        gradient_length=4,
        learning_rate=1e-3,
        max_grad_norm=1.0,
        loss_type="mse",
        device="cpu",
    )
    steps = 8
    alg.init_storage("distillation", N_ENVS, steps, obs, [N_ACT])
    st.train()
    for i in range(steps):
        step_obs = make_obs(seed=100 + i)
        with torch.inference_mode():
            alg.act(step_obs)
        alg.process_env_step(
            step_obs,
            torch.zeros(N_ENVS),
            (torch.rand(N_ENVS) < 0.1).long(),
            {},
        )
    teacher_before = [p.clone() for p in st.teacher.parameters()]
    losses = alg.update()
    print(f"    losses: {losses}")
    check("behavior loss finite", torch.isfinite(torch.tensor(losses["behavior"])).item())
    check("reconstruction loss finite",
          torch.isfinite(torch.tensor(losses["reconstruction"])).item())
    check("teacher untouched by update",
          all(torch.equal(a, b) for a, b in zip(teacher_before, st.teacher.parameters())))
    grad_mods = {
        "encoder": st.student.encoder,
        "head": st.student.head,
        "recon": st.student.recon,
    }
    # update() already stepped+zeroed; re-check gradient flow explicitly on a fresh forward
    st.zero_grad()
    out = st.act_inference(make_obs(seed=999))
    loss = out.square().mean() + st.reconstruct_last().square().mean()
    loss.backward()
    for name, mod in grad_mods.items():
        got = any(p.grad is not None and p.grad.abs().sum() > 0 for p in mod.parameters())
        check(f"gradients reach student.{name}", got)

    print("ALL SMOKE TESTS PASSED")


if __name__ == "__main__":
    main()
