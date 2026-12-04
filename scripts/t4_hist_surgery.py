#!/usr/bin/env python3
"""Function-preserving warm start: single-frame teacher -> 24-frame history actor (2026-11-27).

  python scripts/t4_hist_surgery.py --src nar/model_7849.pt --dst out/model_7849.pt --H 24 [--oracle]

Actor   first layer [512, 42] -> [512, 42*H (+49 oracle)]: the old weights go on the NEWEST frame
        (columns (H-1)*42 .. H*42, the deploy window's last row), every other column is 0, so the
        new network computes exactly the old function. Normaliser mean/var/std are tiled per frame
        (a history frame has the same marginal distribution as the newest one); the oracle extras
        borrow the critic's noiseless joint pos/vel statistics, delay gets mean 0.65 / std 0.15.
        `count` is kept, so no statistic jumps in the first iterations.
Critic  first layer [512, 102] -> [512, 119]: old columns first, the 17 new ones (effective command,
        delay) zero; their normaliser stats as above.
Action std, all deeper layers, RND (it keeps a 42-wide state via "proprio_now") are unchanged.
Optimizer: Adam state dropped (shapes changed), param_groups kept -> fresh moments.
"""
import argparse
from pathlib import Path

import torch

p = argparse.ArgumentParser()
p.add_argument("--src", required=True); p.add_argument("--dst", required=True)
p.add_argument("--H", type=int, default=24); p.add_argument("--frame", type=int, default=42)
p.add_argument("--oracle", action="store_true")
a = p.parse_args()

d = torch.load(a.src, map_location="cpu", weights_only=False)
sd = d["model_state_dict"]
F, H = a.frame, a.H
W0 = sd["actor.0.weight"]
assert W0.shape[1] == F, f"source actor input is {W0.shape[1]}, expected {F}"
C0 = sd["critic.0.weight"]
assert C0.shape[1] == 102, f"source critic input is {C0.shape[1]}, expected 102"

# critic normaliser slices of the noiseless joint pos (42:58) and vel (58:74)
cm, cv, cs = (sd[f"critic_obs_normalizer.{k}"] for k in ("_mean", "_var", "_std"))
jp = slice(42, 58); jv = slice(58, 74)
D_MEAN, D_STD = 0.65, 0.15


def extra_stats(kinds):
    m, v, s = [], [], []
    for k in kinds:
        if k == "jpos":
            m.append(cm[:, jp]); v.append(cv[:, jp]); s.append(cs[:, jp])
        elif k == "jvel":
            m.append(cm[:, jv]); v.append(cv[:, jv]); s.append(cs[:, jv])
        elif k == "delay":
            m.append(torch.full((1, 1), D_MEAN)); v.append(torch.full((1, 1), D_STD ** 2)); s.append(torch.full((1, 1), D_STD))
    return torch.cat(m, 1), torch.cat(v, 1), torch.cat(s, 1)


# ---- actor ----
a_extra = ["jpos", "jpos", "jvel", "delay"] if a.oracle else []   # eff_cmd, joint pos, joint vel, delay
n_ae = 49 if a.oracle else 0
W = torch.zeros(W0.shape[0], F * H + n_ae, dtype=W0.dtype)
W[:, (H - 1) * F:H * F] = W0
sd["actor.0.weight"] = W
for k in ("_mean", "_var", "_std"):
    old = sd[f"actor_obs_normalizer.{k}"]
    new = old.repeat(1, H)
    if a_extra:
        ex = extra_stats(a_extra)[("_mean", "_var", "_std").index(k)]
        new = torch.cat((new, ex), 1)
    sd[f"actor_obs_normalizer.{k}"] = new

# ---- critic ----
C = torch.zeros(C0.shape[0], 102 + 17, dtype=C0.dtype)
C[:, :102] = C0
sd["critic.0.weight"] = C
cex = extra_stats(["jpos", "delay"])     # effective command ~ joint pos stats, delay
for i, k in enumerate(("_mean", "_var", "_std")):
    sd[f"critic_obs_normalizer.{k}"] = torch.cat((sd[f"critic_obs_normalizer.{k}"], cex[i]), 1)

# ---- optimizer: fresh moments, same param groups ----
og = d["optimizer_state_dict"]
d["optimizer_state_dict"] = {"state": {}, "param_groups": og["param_groups"]}
d["surgery"] = dict(src=str(a.src), H=H, frame=F, oracle=bool(a.oracle))

Path(a.dst).parent.mkdir(parents=True, exist_ok=True)
torch.save(d, a.dst)
print(f"[SURGERY] {a.src} -> {a.dst}: actor in {F} -> {W.shape[1]}, critic in 102 -> {C.shape[1]}, iter {d['iter']}")
