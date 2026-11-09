"""Left/right mirror maps for symmetric data augmentation (Track 3 wide19, 2026-11-09).

Katayama et al. (2504.00614) Sec. III-C train every stage on the batch PLUS its mirror image; they
report that without it the policy turns lopsided, which is what the operator saw on every Track 3
fine-tune (arms at different heights, torso leaning sideways). Track 3 never had it.

EVERY SIGN BELOW WAS MEASURED, not read off the URDF -- `scripts/t3_mirror_derive.py`, log in
`logs/t3_chain/mirror_derive.log`:

  * All eight (right, left) joint pairs mirror with s = -1: left = -right, in coordinates relative
    to the default pose. The default pose itself satisfies d_l = -d_r on every pair (hip roll and
    ankle roll +-0.3316 rad), so the map is linear on the relative coordinates the policy uses.
  * Root, torso body and torso IMU frames: reflection = diag(+1, -1, +1) (x forward, y lateral).
  * Foot IMUs: left frame -> right frame = diag(-1, +1, +1). The two foot links use mirrored x
    conventions, so a foot reading is NOT just a y-flip.
  * Gyros are pseudovectors: they take the reflection with an extra minus sign.

Only valid for the 40-wide no-pot proprio frame (`drop_joint_obs=True`) and the 100-wide critic.
Any other width raises rather than mirroring the wrong slots.
"""

from __future__ import annotations

import torch

# 16-wide controlled-joint vector: legs r0..5, l6..11, arms r_pitch 12, r_roll 13, l_pitch 14, l_roll 15
_JOINT_PERM = [6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 14, 15, 12, 13]
_JOINT_SIGN = [-1.0] * 16

_POLAR = [1.0, -1.0, 1.0]      # body/world frame reflection
_PSEUDO = [-1.0, 1.0, -1.0]    # same frames, angular quantities
_FOOT_POLAR = [-1.0, 1.0, 1.0]  # left foot IMU frame <-> right foot IMU frame
_FOOT_PSEUDO = [1.0, -1.0, -1.0]


def _build_proprio() -> tuple[list[int], list[float]]:
    perm, sign = [], []

    def block(src_start, signs, perm_local=None):
        n = len(signs)
        idx = perm_local if perm_local is not None else list(range(n))
        perm.extend(src_start + i for i in idx)
        sign.extend(signs)

    block(0, [1.0, -1.0, -1.0])        # commands vx, vy, wz
    block(3, _POLAR)                   # torso accel
    block(6, _PSEUDO)                  # torso gyro
    block(9, _POLAR)                   # torso projected gravity
    block(12, _JOINT_SIGN, _JOINT_PERM)  # last actions (16)
    block(34, _FOOT_POLAR)             # new l_foot accel   <- r_foot accel (34:37)
    block(37, _FOOT_PSEUDO)            # new l_foot gyro    <- r_foot gyro  (37:40)
    block(28, _FOOT_POLAR)             # new r_foot accel   <- l_foot accel (28:31)
    block(31, _FOOT_PSEUDO)            # new r_foot gyro    <- l_foot gyro  (31:34)
    assert len(perm) == 40
    return perm, sign


def _build_critic() -> tuple[list[int], list[float]]:
    perm, sign = _build_proprio()
    o = 40

    def block(src_start, signs, perm_local=None):
        idx = perm_local if perm_local is not None else list(range(len(signs)))
        perm.extend(src_start + i for i in idx)
        sign.extend(signs)

    block(o + 0, _JOINT_SIGN, _JOINT_PERM)   # noiseless joint pos rel (16)
    block(o + 16, _JOINT_SIGN, _JOINT_PERM)  # noiseless joint vel (16)
    block(o + 32, _POLAR)                    # root lin vel (base frame)
    block(o + 35, _POLAR)                    # root projected gravity
    block(o + 38, _POLAR)                    # push dv, world frame
    block(o + 41, _PSEUDO)                   # push torque / yaw
    block(o + 47, _POLAR)                    # new l_foot force <- r_foot force (world)
    block(o + 44, _POLAR)                    # new r_foot force <- l_foot force
    block(o + 50, [1.0, 1.0], [1, 0])        # contact flags, swapped
    block(o + 52, [1.0, 1.0], [1, 0])        # air time, swapped
    block(o + 54, [1.0])                     # added mass
    block(o + 55, _POLAR)                    # COM displacement (torso body frame)
    block(o + 58, [1.0, 1.0])                # friction, restitution
    assert len(perm) == 100 and sorted(perm) == list(range(100)), "critic mirror is not a permutation"
    return perm, sign


_P_PERM, _P_SIGN = _build_proprio()
_C_PERM, _C_SIGN = _build_critic()
assert sorted(_P_PERM) == list(range(40)), "proprio mirror is not a permutation"

_cache: dict = {}


def _tensors(device):
    key = str(device)
    if key not in _cache:
        t = lambda x, dt: torch.tensor(x, device=device, dtype=dt)  # noqa: E731
        _cache[key] = (
            t(_P_PERM, torch.long), t(_P_SIGN, torch.float),
            t(_C_PERM, torch.long), t(_C_SIGN, torch.float),
            t(_JOINT_PERM, torch.long), t(_JOINT_SIGN, torch.float),
        )
    return _cache[key]


def mirror_obs(x: torch.Tensor) -> torch.Tensor:
    pp, ps, cp, cs, _, _ = _tensors(x.device)
    w = x.shape[-1]
    if w == 40:
        return x[..., pp] * ps
    if w == 100:
        return x[..., cp] * cs
    if w % 40 == 0:  # flattened student history, newest frame last
        h = x.reshape(*x.shape[:-1], w // 40, 40)
        return (h[..., pp] * ps).reshape(x.shape)
    raise ValueError(f"symmetry: no mirror map for an observation of width {w}")


def mirror_actions(a: torch.Tensor) -> torch.Tensor:
    _, _, _, _, jp, js = _tensors(a.device)
    return a[..., jp] * js


def mirror_augmentation(env=None, obs=None, actions=None):
    """rsl_rl `data_augmentation_func`: returns [original; mirrored] stacked on the batch dim."""
    obs_aug = None
    if obs is not None:
        m = obs.clone()
        for k in obs.keys():
            m[k] = mirror_obs(obs[k])
        obs_aug = torch.cat([obs, m], dim=0)
    act_aug = None
    if actions is not None:
        act_aug = torch.cat([actions, mirror_actions(actions)], dim=0)
    return obs_aug, act_aug
