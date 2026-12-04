# Copyright (c) 2026, PLEN_ISAAC project.
# SPDX-License-Identifier: BSD-3-Clause

"""Phase 8 -- build the PPO fine-tune INIT checkpoint by merging a distilled student with the
teacher's critic (warm-start). Pure torch, CPU-only, NO Isaac imports -- safe to run while the GPU
trains, and unit-testable (``merge_ft_init`` is a pure function, exercised by
``scripts/rsl_rl/test_tcn_actor_critic.py``).

Why a pre-merge script instead of train.py changes: a randomly initialized critic is the #1
catastrophic-forgetting risk of the fine-tune. The teacher critic's input (114-dim privileged
``critic`` obs) and architecture ([512,256,128] elu) are IDENTICAL to the critic ``TCNActorCritic``
builds, so its weights + normalizer stats slot in directly. Writing them into a distill-format
checkpoint at ``logs/rsl_rl/plen_student_ft/00_init/model_0.pt`` lets the launch be plain stock
``--resume --load_run 00_init --checkpoint model_0.pt`` with ZERO train.py changes:
``TCNActorCritic.load_state_dict`` remaps ``student.* -> actor.*`` and returns ``False``, so
``OnPolicyRunner`` starts a fresh optimizer at iteration 0.

Usage:
    python scripts/rsl_rl/make_student_ft_init.py \\
        --student logs/rsl_rl/plen_student/<run>/model_XXXX.pt \\
        [--teacher logs/rsl_rl/plen_teacher/2026-07-17_21-28-46/model_8400.pt] \\
        [--std 0.2] [--out logs/rsl_rl/plen_student_ft/00_init/model_0.pt]
"""

from __future__ import annotations

import argparse
import os

import torch

# the privileged critic obs width (62 proprio + 52 privileged); the teacher critic and the
# TCNActorCritic critic are both MLP(114 -> 1). Mismatch here means the merge is loading the wrong
# teacher and the fine-tune critic would be silently wrong.
EXPECTED_CRITIC_OBS = 114

DEFAULT_TEACHER = "logs/rsl_rl/plen_teacher/2026-07-17_21-28-46/model_8400.pt"
DEFAULT_OUT = "logs/rsl_rl/plen_student_ft/00_init/model_0.pt"


def merge_ft_init(
    student_sd: dict[str, torch.Tensor],
    teacher_sd: dict[str, torch.Tensor],
    std_init: float = 0.2,
    expected_critic_obs: int = EXPECTED_CRITIC_OBS,
) -> dict[str, torch.Tensor]:
    """Merge a distill student state-dict with a teacher's critic into an FT-init state-dict.

    Kept from ``student_sd``: ``student.*`` (the TCN actor) and ``student_obs_normalizer.*`` verbatim.
    Copied from ``teacher_sd``: ``critic.*`` and ``critic_obs_normalizer.*`` (warm-start). The
    teacher and student branches (``teacher.*`` / ``teacher_obs_normalizer.*``) are dropped, and
    ``std`` is reset to ``std_init``. The result is consumed by ``TCNActorCritic.load_state_dict``,
    which renames ``student.* -> actor.*`` at load time.

    Raises on any structural surprise (missing student actor, missing teacher critic, critic
    width != EXPECTED_CRITIC_OBS) rather than producing a silently-wrong checkpoint.
    """
    merged: dict[str, torch.Tensor] = {}

    # 1) student actor + its obs normalizer, verbatim (drop the distill teacher branch)
    n_student = 0
    for k, v in student_sd.items():
        if k.startswith("student.") or k.startswith("student_obs_normalizer."):
            merged[k] = v.clone()
            n_student += 1
    if not any(k.startswith("student.") for k in merged):
        raise KeyError("student checkpoint has no 'student.*' actor keys -- not a distill checkpoint?")

    # 2) teacher critic + critic normalizer (warm-start)
    n_critic = 0
    for k, v in teacher_sd.items():
        if k.startswith("critic.") or k.startswith("critic_obs_normalizer."):
            merged[k] = v.clone()
            n_critic += 1
    if "critic.0.weight" not in teacher_sd:
        raise KeyError("teacher checkpoint has no 'critic.0.weight' -- not a PPO teacher checkpoint?")

    # 3) action std -> the warmer fine-tune band
    if "std" not in student_sd:
        raise KeyError("student checkpoint has no 'std' key")
    merged["std"] = torch.full_like(student_sd["std"], float(std_init))

    # -- validation: critic input width must match the privileged obs the actor-critic will build --
    critic_in = int(teacher_sd["critic.0.weight"].shape[1])
    if critic_in != expected_critic_obs:
        raise ValueError(
            f"teacher critic input {critic_in} != expected {expected_critic_obs} -- wrong teacher?"
        )
    norm_key = "critic_obs_normalizer._mean"
    if norm_key in teacher_sd:
        norm_size = int(teacher_sd[norm_key].shape[-1])
        if norm_size != expected_critic_obs:
            raise ValueError(
                f"teacher critic_obs_normalizer size {norm_size} != expected {expected_critic_obs}"
            )
    else:
        print("[make_student_ft_init] WARNING: teacher has no critic_obs_normalizer -- critic obs "
              "normalization stats will start from identity.")

    print(
        "[make_student_ft_init] merged FT-init:\n"
        f"    student keys kept : {n_student}\n"
        f"    critic keys copied: {n_critic}  (critic input dim {critic_in})\n"
        f"    std               : {float(std_init)} (shape {tuple(merged['std'].shape)})\n"
        f"    total keys        : {len(merged)}"
    )
    return merged


def _load_model_state_dict(path: str) -> dict[str, torch.Tensor]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        return ckpt["model_state_dict"]
    return ckpt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--student", required=True,
        help="distill checkpoint (e.g. logs/rsl_rl/plen_student/<run>/model_XXXX.pt) -- pick v1 or "
             "v2 after the GUI verdict",
    )
    parser.add_argument("--teacher", default=DEFAULT_TEACHER, help=f"PPO teacher checkpoint (default: {DEFAULT_TEACHER})")
    parser.add_argument("--std", type=float, default=0.2, help="action std for the fine-tune init (default: 0.2)")
    parser.add_argument(
        "--critic_obs", type=int, default=EXPECTED_CRITIC_OBS,
        help=f"teacher critic input width (default: {EXPECTED_CRITIC_OBS}; Track 3 is 100)",
    )
    parser.add_argument("--out", default=DEFAULT_OUT, help=f"output FT-init checkpoint (default: {DEFAULT_OUT})")
    args = parser.parse_args()

    student_sd = _load_model_state_dict(args.student)
    teacher_sd = _load_model_state_dict(args.teacher)
    merged = merge_ft_init(student_sd, teacher_sd, std_init=args.std, expected_critic_obs=args.critic_obs)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    # "infos" is REQUIRED: OnPolicyRunner.load() unconditionally returns loaded_dict["infos"]. No
    # optimizer_state_dict -- load returns False (not a resume) so it is never read; "iter" likewise.
    torch.save({"model_state_dict": merged, "iter": 0, "infos": None}, args.out)
    print(f"[make_student_ft_init] wrote {args.out}")
    print(f"  student: {args.student}")
    print(f"  teacher: {args.teacher}")


if __name__ == "__main__":
    main()
