# Copyright (c) 2026, PLEN_ISAAC project.
# SPDX-License-Identifier: BSD-3-Clause

"""PPO + Lipschitz-constrained policy (LCP) gradient penalty (Track 4, 2026-11-23).

WHY. The weak-servo fine-tune (Slow32Weak, model_11100) shook hard on the robot while model_6800 did
not. In sim its per-step target change grew 0.99 -> 1.52 deg/step and direction flips 31 -> 39 /s per
joint; a board-side slew limit cured nothing (2 deg/step: falls 1.4 -> 5.9 /env-min). The policy
itself has to be smooth.

WHAT. Chen et al., "Learning Smooth Humanoid Locomotion through Lipschitz-Constrained Policies"
(arXiv 2410.11825, eq. 7):   max J(pi) - lambda_gp * E_{s,a~D} || grad_s log pi(a|s) ||^2
with lambda_gp = 0.002 in the paper (their ablation: 0.001 / 0.002 / 0.005 / 0.01 -> action jitter
3.69 / 3.21 / 2.10 / 0.17, task return 26.3 / 26.0 / 23.9 / 16.1; 0 -> jitter 42.2, return 28.9).
The gradient is taken w.r.t. the NORMALISED actor input (what the network sees), for the sampled
actions of the minibatch (mirror-augmented samples included).

HOW (no copy of PPO.update). PPO.update calls, per minibatch and in this order,
  policy.act(obs_batch) -> policy.get_actions_log_prob(actions_batch) -> ... ->
  optimizer.zero_grad() -> loss.backward() -> clip_grad_norm_ -> optimizer.step().
The first two are wrapped to remember the batch; zero_grad is wrapped to, right after zeroing,
backprop the penalty, so loss.backward() ADDS the PPO gradient on top: the step uses the gradient
of (PPO loss + penalty), clipped together, exactly as if the penalty were in `loss`.
"""

from __future__ import annotations

import torch
from rsl_rl.algorithms import PPO


class PPOLcp(PPO):
    def __init__(self, policy, *args, lcp_coef: float = 0.002, lcp_mode: str = "logprob",
                 actor_freeze_updates: int = 0, lcp_max_samples: int = 0, lr_init: float = 0.0, **kwargs):
        super().__init__(policy, *args, **kwargs)
        self.lcp_coef = float(lcp_coef)
        # 2026-11-27: the 24-frame history actor (1008-wide input) OOMed the 8 GB GPU in the double
        # backward on the full 49k-row mirrored minibatch. >0 = estimate the penalty on a random row
        # subset of this size (the penalty is a mean over rows, so the estimate stays unbiased; PPO
        # itself still uses the whole minibatch).
        self.lcp_max_samples = int(lcp_max_samples)
        # 2026-11-27 warm-start surgery: for the first N update() calls only the critic learns
        # (actor + std gradients dropped before the optimizer step), so the value function adapts
        # to its new inputs before the policy moves -- OpenAI Five's "learning rate 0 restart".
        self.actor_freeze_updates = int(actor_freeze_updates)
        self._n_updates = 0
        # 2026-11-27: the adaptive-KL schedule must not run while the actor is frozen. With KL ~ 0 (or a
        # float-noise >0) it pumps lr to the 1e-2 cap, and the first unfrozen update then wrecks the
        # policy (oracle arm: ep len 620 -> 40 in 4 iterations). lr_init > 0 also overrides the lr
        # that load() leaves behind, so both A/B arms start from the same lr as their parent run.
        self.lr_init = float(lr_init)
        # "logprob": the paper's || grad_s log pi(a|s) ||^2. Its expectation is ||J_mu||_F^2 / sigma^2,
        #   so the policy can buy it down by INFLATING the action std -- the first night run did exactly
        #   that (std 0.45 -> 0.71 in 135 iterations, 2026-11-23).
        # "mean": || J_mu ||_F^2 of the MEAN action w.r.t. the normalised input, Hutchinson estimate
        #   E_v || J^T v ||^2 with v ~ N(0, I) -- no std in it, so no loophole. Deployment uses the mean.
        self.lcp_mode = str(lcp_mode)
        self._lcp_in_update = False
        self._lcp_obs = None
        self._lcp_act = None
        self._lcp_sum, self._lcp_gsum, self._lcp_n = 0.0, 0.0, 0

        pol = self.policy
        orig_act, orig_lp = pol.act, pol.get_actions_log_prob

        def act(obs, **kw):
            if self._lcp_in_update:
                self._lcp_obs = obs
            return orig_act(obs, **kw)

        def get_actions_log_prob(actions):
            if self._lcp_in_update:
                self._lcp_act = actions
            return orig_lp(actions)

        pol.act = act
        pol.get_actions_log_prob = get_actions_log_prob
        self._wrap_optimizer()

    def _wrap_optimizer(self):
        opt = self.optimizer
        if getattr(opt, "_lcp_wrapped", False):
            return
        orig_zero = opt.zero_grad

        def zero_grad(*a, **kw):
            orig_zero(*a, **kw)
            if self._lcp_in_update and self.lcp_coef > 0.0 and self._lcp_obs is not None and self._lcp_act is not None:
                self._lcp_backward()

        opt.zero_grad = zero_grad
        orig_step = opt.step

        def step(*a, **kw):
            if self._lcp_in_update and self._n_updates < self.actor_freeze_updates:
                pol = self.policy
                frozen = list(pol.actor.parameters())
                for name in ("std", "log_std"):
                    if hasattr(pol, name):
                        frozen.append(getattr(pol, name))
                for p in frozen:
                    p.grad = None
            return orig_step(*a, **kw)

        opt.step = step
        opt._lcp_wrapped = True

    def _lcp_backward(self):
        pol = self.policy
        with torch.no_grad():
            obs, sel = self._lcp_obs, None
            n = obs.batch_size[0]
            if 0 < self.lcp_max_samples < n:   # pick rows BEFORE concat/normalise: no full-batch copy
                sel = torch.randperm(n, device=self._lcp_act.device)[: self.lcp_max_samples]
                obs = obs[sel]
            x0 = pol.actor_obs_normalizer(pol.get_actor_obs(obs))
        x = x0.detach().requires_grad_(True)
        mean = pol.actor(x)
        if self.lcp_mode == "mean":
            v = torch.randn_like(mean)
            (g,) = torch.autograd.grad((mean * v).sum(), x, create_graph=True)
        else:
            if pol.noise_std_type == "scalar":
                std = pol.std.expand_as(mean)
            else:
                std = torch.exp(pol.log_std).expand_as(mean)
            act = self._lcp_act.detach() if sel is None else self._lcp_act.detach()[sel]
            logp = torch.distributions.Normal(mean, std).log_prob(act).sum(dim=-1)
            (g,) = torch.autograd.grad(logp.sum(), x, create_graph=True)
        g2 = g.pow(2).sum(dim=-1).mean()
        (self.lcp_coef * g2).backward()
        self._lcp_sum += float(self.lcp_coef * g2.detach())
        self._lcp_gsum += float(g2.detach())
        self._lcp_n += 1
        self._lcp_obs = self._lcp_act = None

    def _set_lr(self, lr):
        self.learning_rate = float(lr)
        for g in self.optimizer.param_groups:
            g["lr"] = self.learning_rate

    def update(self):
        self._wrap_optimizer()   # load() may have replaced nothing, but stay safe
        self._lcp_in_update = True
        self._lcp_sum, self._lcp_gsum, self._lcp_n = 0.0, 0.0, 0
        if self._n_updates == 0 and self.lr_init > 0.0:
            self._set_lr(self.lr_init)
        frozen = self._n_updates < self.actor_freeze_updates
        lr_hold = self.learning_rate
        try:
            out = super().update()
        finally:
            self._lcp_in_update = False
            self._n_updates += 1
            if frozen:
                self._set_lr(lr_hold)
        n = max(1, self._lcp_n)
        out["lcp_penalty"] = self._lcp_sum / n
        out["lcp_grad_sq"] = self._lcp_gsum / n
        return out


def register_ppo_lcp() -> None:
    import rsl_rl.algorithms

    rsl_rl.algorithms.PPOLcp = PPOLcp
