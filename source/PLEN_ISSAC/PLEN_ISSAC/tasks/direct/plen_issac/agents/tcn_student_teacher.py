# Copyright (c) 2026, PLEN_ISAAC project.
# SPDX-License-Identifier: BSD-3-Clause

"""Phase 7: causal-TCN belief-encoder student for teacher-student distillation.

Recon findings + design rationale: see PHASE7_DESIGN.md (worktree root). Key contract points with
the INSTALLED rsl_rl (read, not guessed):

- ``DistillationRunner._construct_algorithm`` resolves ``class_name`` with ``eval`` in its own
  module globals, which include ``import rsl_rl`` — so after :func:`register_with_rsl_rl` injects
  these classes, the dotted names ``"rsl_rl.modules.StudentTeacherTCN"`` and
  ``"rsl_rl.algorithms.PlenDistillation"`` are resolvable without forking the library.
- ``Distillation.update()`` replays the rollout in time order; the whole 50-step window lives
  inside each stored ``student_history`` observation, so this student is stateless and immune to
  ``gradient_length`` chunking.
- Grad clipping targets ``policy.student.parameters()`` — encoder, head AND recon decoder all
  live under ``self.student``.
- Teacher weights arrive via the PPO-checkpoint rename path in ``StudentTeacher.load_state_dict``
  (``actor.*`` -> ``teacher.*``): teacher dims/activation must match the PPO actor exactly and
  ``teacher_obs_normalization=True`` is mandatory.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from tensordict import TensorDict
from typing import Any

from rsl_rl.algorithms import Distillation
from rsl_rl.modules import ActorCritic, StudentTeacher


class CausalTCNEncoder(nn.Module):
    """Causal dilated-conv belief encoder over a fixed proprio history window.

    Input: flattened history ``(B, history_len * frame_dim)``, newest frame LAST.
    Output: belief embedding ``(B, embed_dim)`` = last timestep of the final conv layer, so it
    depends on the full window but only through causal (left-padded) convolutions.
    """

    def __init__(
        self,
        frame_dim: int,
        history_len: int,
        channels: tuple[int, ...] = (64, 64, 64, 64),
        kernel_size: int = 5,
        dilations: tuple[int, ...] = (1, 2, 4, 8),
    ) -> None:
        super().__init__()
        assert len(channels) == len(dilations)
        self.frame_dim = frame_dim
        self.history_len = history_len
        self.embed_dim = channels[-1]
        # receptive field must cover the window, else old frames are silently dead weight
        receptive = 1 + (kernel_size - 1) * sum(dilations)
        assert receptive >= history_len, f"TCN receptive field {receptive} < history {history_len}"

        layers: list[nn.Module] = []
        in_ch = frame_dim
        for ch, dil in zip(channels, dilations):
            # left-pad only => strictly causal; Conv1d with padding=0 after manual pad
            layers.append(nn.ConstantPad1d(((kernel_size - 1) * dil, 0), 0.0))
            layers.append(nn.Conv1d(in_ch, ch, kernel_size, dilation=dil))
            layers.append(nn.ELU())
            in_ch = ch
        self.net = nn.Sequential(*layers)

    def forward(self, flat_history: torch.Tensor) -> torch.Tensor:
        b = flat_history.shape[0]
        # (B, H*F) -> (B, H, F) -> (B, F, H): conv over time, newest at the right edge
        x = flat_history.view(b, self.history_len, self.frame_dim).transpose(1, 2)
        return self.net(x)[:, :, -1]


class TCNStudentNet(nn.Module):
    """Belief encoder + action head + privileged-reconstruction decoder.

    ``forward`` returns actions only (the interface ``StudentTeacher`` calls); the belief of the
    latest forward pass is cached for :meth:`reconstruct_last`, which ``PlenDistillation`` calls
    immediately after ``act_inference`` on the same batch (same autograd graph).
    """

    def __init__(
        self,
        frame_dim: int,
        history_len: int,
        num_actions: int,
        recon_dim: int,
        head_hidden_dims: tuple[int, ...] = (256, 128),
        recon_hidden_dims: tuple[int, ...] = (128,),
        tcn_channels: tuple[int, ...] = (64, 64, 64, 64),
        tcn_kernel_size: int = 5,
        tcn_dilations: tuple[int, ...] = (1, 2, 4, 8),
    ) -> None:
        super().__init__()
        self.frame_dim = frame_dim
        self.history_len = history_len
        self.encoder = CausalTCNEncoder(
            frame_dim, history_len, tcn_channels, tcn_kernel_size, tcn_dilations
        )

        def mlp(in_dim: int, hidden: tuple[int, ...], out_dim: int) -> nn.Sequential:
            dims, layers = (in_dim, *hidden), []
            for a, b in zip(dims[:-1], dims[1:]):
                layers += [nn.Linear(a, b), nn.ELU()]
            layers.append(nn.Linear(dims[-1], out_dim))
            return nn.Sequential(*layers)

        self.head = mlp(frame_dim + self.encoder.embed_dim, head_hidden_dims, num_actions)
        self.recon = mlp(self.encoder.embed_dim, recon_hidden_dims, recon_dim)
        # Deliberately NOT Optional[torch.Tensor]/`X | None` -- this file's `from __future__ import
        # annotations` stringifies the annotation, and TorchScript's frontend (used by
        # `export_policy_as_jit`) fails to parse either spelling from the string, silently inferring
        # NoneType-only and crashing torch.jit.script() with "Expected NoneType but got Tensor" on
        # forward()'s assignment. Always-a-real-Tensor sidesteps the union entirely; the dummy initial
        # value is only ever read if reconstruct_last() is (incorrectly) called before any forward().
        self._last_belief = torch.zeros(1)

    def forward(self, flat_history: torch.Tensor) -> torch.Tensor:
        belief = self.encoder(flat_history)
        self._last_belief = belief
        # newest frame doubles as the "current obs" input to the head
        current = flat_history.view(-1, self.history_len, self.frame_dim)[:, -1, :]
        return self.head(torch.cat((current, belief), dim=-1))

    @torch.jit.unused
    def reconstruct_last(self) -> torch.Tensor:
        """Training-only (called by ``PlenDistillation.update()``); excluded from export scripting."""
        return self.recon(self._last_belief)


class StudentTeacherTCN(StudentTeacher):
    """``StudentTeacher`` with the MLP student swapped for :class:`TCNStudentNet`.

    Everything else (normalizers, distribution, teacher, PPO-checkpoint teacher loading) is
    inherited unchanged — the student obs group is the flattened ``student_history`` window, so
    the parent's 1D-obs plumbing applies as-is.
    """

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        num_actions: int,
        history_len: int = 50,
        recon_dim: int = 52,
        head_hidden_dims: tuple[int, ...] = (256, 128),
        recon_hidden_dims: tuple[int, ...] = (128,),
        tcn_channels: tuple[int, ...] = (64, 64, 64, 64),
        tcn_kernel_size: int = 5,
        tcn_dilations: tuple[int, ...] = (1, 2, 4, 8),
        **kwargs: dict[str, Any],
    ) -> None:
        super().__init__(obs, obs_groups, num_actions, **kwargs)
        num_student_obs = sum(obs[g].shape[-1] for g in obs_groups["policy"])
        assert num_student_obs % history_len == 0, (
            f"student obs {num_student_obs} not divisible by history_len {history_len} — "
            "obs_groups['policy'] must be exactly the flattened history group"
        )
        # replace the parent's MLP student; single attribute keeps the grad-clip contract
        self.student = TCNStudentNet(
            frame_dim=num_student_obs // history_len,
            history_len=history_len,
            num_actions=num_actions,
            recon_dim=recon_dim,
            head_hidden_dims=head_hidden_dims,
            recon_hidden_dims=recon_hidden_dims,
            tcn_channels=tcn_channels,
            tcn_kernel_size=tcn_kernel_size,
            tcn_dilations=tcn_dilations,
        )
        print(f"Student TCN: {self.student}")

    def reconstruct_last(self) -> torch.Tensor:
        return self.student.reconstruct_last()


class PlenDistillation(Distillation):
    """Stock DAgger-BC distillation + privileged-reconstruction auxiliary loss.

    ``update()`` mirrors the parent's loop (time-ordered replay, backward every
    ``gradient_length`` steps) with one extra term:
    ``recon_coef * MSE(decoder(belief), critic_obs[recon_slice])``.
    """

    policy: StudentTeacherTCN

    def __init__(
        self,
        policy: StudentTeacherTCN,
        recon_coef: float = 0.5,
        recon_target_group: str = "critic",
        recon_target_slice: tuple[int, int] = (62, 114),
        **kwargs: Any,
    ) -> None:
        super().__init__(policy, **kwargs)
        self.recon_coef = recon_coef
        self.recon_target_group = recon_target_group
        self.recon_target_slice = tuple(recon_target_slice)

    def update(self) -> dict[str, float]:
        self.num_updates += 1
        mean_behavior_loss = 0.0
        mean_recon_loss = 0.0
        loss = 0
        cnt = 0
        lo, hi = self.recon_target_slice

        for _ in range(self.num_learning_epochs):
            self.policy.reset(hidden_states=self.last_hidden_states)
            self.policy.detach_hidden_states()
            for obs, _, privileged_actions, dones in self.storage.generator():
                actions = self.policy.act_inference(obs)
                behavior_loss = self.loss_fn(actions, privileged_actions)

                # privileged reconstruction from the SAME forward pass's belief
                recon_target = obs[self.recon_target_group][:, lo:hi]
                recon_loss = nn.functional.mse_loss(self.policy.reconstruct_last(), recon_target)

                loss = loss + behavior_loss + self.recon_coef * recon_loss
                mean_behavior_loss += behavior_loss.item()
                mean_recon_loss += recon_loss.item()
                cnt += 1

                if cnt % self.gradient_length == 0:
                    self.optimizer.zero_grad()
                    loss.backward()
                    if self.is_multi_gpu:
                        self.reduce_parameters()
                    if self.max_grad_norm:
                        nn.utils.clip_grad_norm_(self.policy.student.parameters(), self.max_grad_norm)
                    self.optimizer.step()
                    self.policy.detach_hidden_states()
                    loss = 0

                self.policy.reset(dones.view(-1))
                self.policy.detach_hidden_states(dones.view(-1))

        mean_behavior_loss /= cnt
        mean_recon_loss /= cnt
        self.storage.clear()
        self.last_hidden_states = self.policy.get_hidden_states()
        self.policy.detach_hidden_states()

        return {"behavior": mean_behavior_loss, "reconstruction": mean_recon_loss}


class TCNActorCritic(ActorCritic):
    """Phase 8: PPO fine-tune policy — actor = :class:`TCNStudentNet` over the flat proprio-history
    window, critic = the stock privileged MLP (asymmetric actor-critic, runs under stock ``PPO`` +
    ``OnPolicyRunner``).

    The parent :class:`ActorCritic` builds a *throwaway* MLP actor (from ``actor_hidden_dims`` — kept
    tiny in the cfg), the real privileged critic, both obs normalizers, the action ``std`` Parameter
    and all obs plumbing; ``__init__`` then swaps in the TCN actor. Everything PPO calls
    (``act``/``act_inference``/``evaluate``/``get_actions_log_prob``/``update_normalization``/
    ``reset``) is inherited unchanged: ``get_actor_obs`` concatenates ``obs_groups["policy"]`` into
    the ``(N, history_len*frame_dim)`` flat window that ``TCNStudentNet.forward`` expects, and
    ``get_critic_obs`` feeds the 114-dim privileged group to the stock critic.

    :meth:`load_state_dict` ingests the Phase-7 distill checkpoint (or the teacher-critic-merged
    FT-init checkpoint from ``make_student_ft_init.py``) by renaming ``student.* -> actor.*``, the
    same trick :class:`StudentTeacher` uses for ``actor.* -> teacher.*``. It returns ``False`` so
    ``OnPolicyRunner`` treats the load as the START of fine-tune (fresh optimizer, iteration 0), not
    a resume.
    """

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        num_actions: int,
        history_len: int = 50,
        recon_dim: int = 52,
        head_hidden_dims: tuple[int, ...] = (256, 128),
        recon_hidden_dims: tuple[int, ...] = (128,),
        tcn_channels: tuple[int, ...] = (64, 64, 64, 64),
        tcn_kernel_size: int = 5,
        tcn_dilations: tuple[int, ...] = (1, 2, 4, 8),
        **kwargs: Any,
    ) -> None:
        # the TCN kwargs above are bound as named params, so `kwargs` carries only the stock
        # ActorCritic args (normalization flags, hidden dims, activation, init_noise_std, ...)
        super().__init__(obs, obs_groups, num_actions, **kwargs)
        num_actor_obs = sum(obs[g].shape[-1] for g in obs_groups["policy"])
        assert num_actor_obs % history_len == 0, (
            f"actor obs {num_actor_obs} not divisible by history_len {history_len} — "
            "obs_groups['policy'] must be exactly the flattened history group"
        )
        # replace the parent's throwaway MLP actor with the TCN belief-encoder student. Keeping the
        # single `actor` attribute preserves the inherited act/evaluate/normalization plumbing and
        # keeps the checkpoint keys aligned with the student.* -> actor.* remap below.
        self.actor = TCNStudentNet(
            frame_dim=num_actor_obs // history_len,
            history_len=history_len,
            num_actions=num_actions,
            recon_dim=recon_dim,
            head_hidden_dims=head_hidden_dims,
            recon_hidden_dims=recon_hidden_dims,
            tcn_channels=tcn_channels,
            tcn_kernel_size=tcn_kernel_size,
            tcn_dilations=tcn_dilations,
        )
        print(f"Actor TCN: {self.actor}")

    def load_state_dict(self, state_dict: dict, strict: bool = True) -> bool:
        """Load a checkpoint, remapping the distilled-student keys onto this actor-critic.

        Two checkpoint formats carry a ``student.*`` actor:

        * the Phase-7 distill checkpoint (``student.*``, ``student_obs_normalizer.*``, ``teacher.*``,
          ``teacher_obs_normalizer.*``, ``std``) — has NO critic, so the critic stays randomly
          initialized (loud warning; the #1 forgetting risk);
        * the FT-init checkpoint from ``make_student_ft_init.py`` — the above minus the teacher,
          plus the teacher's ``critic.*`` / ``critic_obs_normalizer.*`` (warm-started critic).

        Both are remapped ``student.* -> actor.*`` and ``student_obs_normalizer.* ->
        actor_obs_normalizer.*``; teacher keys are dropped. Returns ``False`` so ``OnPolicyRunner``
        starts a fresh optimizer at iteration 0 — this is the START of PPO fine-tune.

        A plain ``actor.*`` checkpoint (an interrupted FT run's own save) falls through to the stock
        loader and returns ``True`` — a genuine resume with optimizer + iteration restored.
        """
        if any(k.startswith("student.") for k in state_dict):
            remapped: dict[str, torch.Tensor] = {}
            has_critic = False
            for k, v in state_dict.items():
                if k.startswith("student."):
                    remapped["actor." + k[len("student.") :]] = v
                elif k.startswith("student_obs_normalizer."):
                    remapped["actor_obs_normalizer." + k[len("student_obs_normalizer.") :]] = v
                elif k.startswith("teacher.") or k.startswith("teacher_obs_normalizer."):
                    continue  # teacher lives only in the distill policy; PPO has no use for it
                elif k.startswith("critic.") or k.startswith("critic_obs_normalizer.") or k == "std":
                    remapped[k] = v
                    if k.startswith("critic."):
                        has_critic = True
                # any other unexpected key is intentionally dropped
            if has_critic:
                nn.Module.load_state_dict(self, remapped, strict=True)
            else:
                print(
                    "[TCNActorCritic] WARNING: checkpoint has no critic.* weights — the critic stays "
                    "RANDOMLY INITIALIZED (no warm-start). Expect a large early value loss and high "
                    "catastrophic-forgetting risk; prefer an FT-init checkpoint built by "
                    "scripts/rsl_rl/make_student_ft_init.py."
                )
                nn.Module.load_state_dict(self, remapped, strict=False)
            return False  # not a resume: fresh optimizer, iteration 0
        return super().load_state_dict(state_dict, strict)


def register_with_rsl_rl() -> None:
    """Expose the custom classes where the runners' ``eval(class_name)`` can see them.

    Both ``DistillationRunner`` and ``OnPolicyRunner`` evaluate class names in their own module
    globals, which contain ``rsl_rl`` (and its ``modules``/``algorithms`` submodules via the runner
    from-imports) — injecting attributes there makes ``"rsl_rl.modules.StudentTeacherTCN"``,
    ``"rsl_rl.modules.TCNActorCritic"`` and ``"rsl_rl.algorithms.PlenDistillation"`` valid
    class_name strings. Idempotent.
    """
    import rsl_rl.algorithms
    import rsl_rl.modules

    rsl_rl.modules.StudentTeacherTCN = StudentTeacherTCN
    rsl_rl.modules.TCNActorCritic = TCNActorCritic
    rsl_rl.algorithms.PlenDistillation = PlenDistillation
