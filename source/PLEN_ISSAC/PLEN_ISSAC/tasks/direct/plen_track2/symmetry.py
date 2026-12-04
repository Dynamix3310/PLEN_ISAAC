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


def _build_proprio(clock: bool = False) -> tuple[list[int], list[float]]:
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
    if clock:
        # Track 4 gait clock (sin, cos of 2*pi*phase) at 40:42. Mirroring swaps the legs, which on a
        # left/right-alternating schedule IS a half-period shift: both slots change sign.
        block(40, [-1.0, -1.0])
    assert len(perm) == (42 if clock else 40)
    return perm, sign


def _build_critic(clock: bool = False) -> tuple[list[int], list[float]]:
    perm, sign = _build_proprio(clock)
    o = 42 if clock else 40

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
    n = o + 60
    assert len(perm) == n and sorted(perm) == list(range(n)), "critic mirror is not a permutation"
    return perm, sign


_P_PERM, _P_SIGN = _build_proprio()
_C_PERM, _C_SIGN = _build_critic()
_PK_PERM, _PK_SIGN = _build_proprio(clock=True)
_CK_PERM, _CK_SIGN = _build_critic(clock=True)
assert sorted(_P_PERM) == list(range(40)), "proprio mirror is not a permutation"
assert sorted(_PK_PERM) == list(range(42)), "clocked proprio mirror is not a permutation"

_cache: dict = {}


def _tensors(device):
    key = str(device)
    if key not in _cache:
        t = lambda x, dt: torch.tensor(x, device=device, dtype=dt)  # noqa: E731
        _cache[key] = (
            t(_P_PERM, torch.long), t(_P_SIGN, torch.float),
            t(_C_PERM, torch.long), t(_C_SIGN, torch.float),
            t(_JOINT_PERM, torch.long), t(_JOINT_SIGN, torch.float),
            t(_PK_PERM, torch.long), t(_PK_SIGN, torch.float),
            t(_CK_PERM, torch.long), t(_CK_SIGN, torch.float),
        )
    return _cache[key]


# Width of one proprio frame in the flattened student history. Set by the task's agent cfg module
# (Track 4 sets 42) so a history width that is a multiple of BOTH 40 and 42 is never guessed.
HISTORY_FRAME_WIDTH = 40


# 2026-11-27: explicitly registered layouts (actor history + oracle extras, critic + delay info),
# keyed by width. The env registers what it emits at construction; registered widths win.
_REGISTRY: dict = {}
_REG_T: dict = {}


def _extras(o: int, extras) -> tuple[list[int], list[float]]:
    perm, sign = [], []
    for kind in extras:
        if kind == "joint16":
            perm.extend(o + i for i in _JOINT_PERM); sign.extend(_JOINT_SIGN); o += 16
        elif kind == "scalar":
            perm.append(o); sign.append(1.0); o += 1
        else:
            raise ValueError(f"symmetry: unknown extra block {kind!r}")
    return perm, sign


def stacked_layout(H: int, extras=()) -> tuple[list[int], list[float]]:
    """H clocked 42-wide proprio frames (frame-major, newest last), then the extra blocks."""
    perm, sign = [], []
    for h in range(H):
        perm.extend(h * 42 + i for i in _PK_PERM); sign.extend(_PK_SIGN)
    p2, s2 = _extras(42 * H, extras)
    return perm + p2, sign + s2


def critic_layout(extras=()) -> tuple[list[int], list[float]]:
    """The 102-wide clocked critic, then the extra blocks."""
    p2, s2 = _extras(102, extras)
    return list(_CK_PERM) + p2, list(_CK_SIGN) + s2


def register_layout(perm: list[int], sign: list[float]) -> None:
    n = len(perm)
    assert len(sign) == n and sorted(perm) == list(range(n)), f"symmetry: layout of width {n} is not a permutation"
    _REGISTRY[n] = (list(perm), list(sign))
    _REG_T.clear()


def mirror_obs(x: torch.Tensor) -> torch.Tensor:
    pp, ps, cp, cs, _, _, pkp, pks, ckp, cks = _tensors(x.device)
    w = x.shape[-1]
    if w in _REGISTRY:
        key = (w, str(x.device))
        if key not in _REG_T:
            pr, sr = _REGISTRY[w]
            _REG_T[key] = (torch.tensor(pr, device=x.device, dtype=torch.long),
                           torch.tensor(sr, device=x.device, dtype=torch.float))
        rp, rs = _REG_T[key]
        return x[..., rp] * rs
    if w == 40:
        return x[..., pp] * ps
    if w == 100:
        return x[..., cp] * cs
    if w == 42:
        return x[..., pkp] * pks
    if w == 102:
        return x[..., ckp] * cks
    f = 42 if (w % 42 == 0 and w % 40 != 0) else 40 if (w % 40 == 0 and w % 42 != 0) else HISTORY_FRAME_WIDTH
    if w % f == 0:  # flattened student history, newest frame last
        fp, fs = (pkp, pks) if f == 42 else (pp, ps)
        h = x.reshape(*x.shape[:-1], w // f, f)
        return (h[..., fp] * fs).reshape(x.shape)
    raise ValueError(f"symmetry: no mirror map for an observation of width {w}")


def mirror_actions(a: torch.Tensor) -> torch.Tensor:
    _, _, _, _, jp, js, *_ = _tensors(a.device)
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
