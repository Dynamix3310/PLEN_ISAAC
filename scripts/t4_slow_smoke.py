#!/usr/bin/env python3
"""Track 4 slow smoke (2026-11-17): per-env clock period, 33 % double support, sine swing target,
servo zero error on the target, torso IMU mount error on the observation, narrowed COM band."""
import argparse
import math
import os

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
app = AppLauncher(args_cli).app

import importlib  # noqa: E402

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import PLEN_ISSAC.tasks  # noqa: F401,E402

task = os.environ.get("SMOKE_TASK", "PLEN-Track4-Walk-Slow-Distill-v0")  # any Slow-family Distill task
mod, cls = gym.spec(task).kwargs["env_cfg_entry_point"].split(":")
cfg = getattr(importlib.import_module(mod), cls)()
N = 256
cfg.scene.num_envs = N
cfg.sim.device = args_cli.device
env = gym.make(task, cfg=cfg).unwrapped
obs, _ = env.reset()
ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"[SLOW] {'PASS' if cond else 'FAIL'}  {name}  {detail}", flush=True)


check("shapes", tuple(obs["policy"].shape) == (N, 42) and tuple(obs["critic"].shape) == (N, 102)
      and tuple(obs["student_history"].shape) == (N, 2100), str({k: tuple(v.shape) for k, v in obs.items()}))
per = env._gait_period_s
P_LO, P_HI = cfg.gait_clock_period_range
check("period in band and varied", float(per.min()) >= P_LO - 1e-6 and float(per.max()) <= P_HI + 1e-6 and float(per.std()) > 0.1,
      f"min {float(per.min()):.2f} max {float(per.max()):.2f} mean {float(per.mean()):.2f}")
zb = env._zero_bias
check("zero bias drawn", zb is not None and float(zb.abs().max()) <= math.radians(2.0) + 1e-6 and float(zb.abs().mean()) > 0.005,
      f"max {math.degrees(float(zb.abs().max())):.2f} deg mean|.| {math.degrees(float(zb.abs().mean())):.2f} deg")
R = env._imu_mount_R
eye = torch.eye(3, device=env.device).expand(N, 3, 3)
ang = torch.acos(torch.clamp((R.diagonal(dim1=1, dim2=2).sum(-1) - 1.0) / 2.0, -1.0, 1.0))
check("imu mount R orthonormal, small", float((torch.bmm(R, R.transpose(1, 2)) - eye).abs().max()) < 1e-5
      and float(ang.max()) < math.radians(4.3) and float(ang.mean()) > math.radians(0.5),
      f"max {math.degrees(float(ang.max())):.2f} deg mean {math.degrees(float(ang.mean())):.2f} deg")
cr = cfg.events.com_displacement.params["com_range"]["x"]
check("COM band", abs(cr[0] + 0.0232) < 1e-6 and abs(cr[1] - 0.0325) < 1e-6, f"{cr} -> {cr[0] * 431:.1f}..{cr[1] * 431:+.1f} mm whole body")
VX_LO, VX_HI = cfg.command_lin_vel_x_range
check("commands within the slow band", float(env._commands[:, 0].max()) <= VX_HI + 1e-6 and float(env._commands[:, 0].min()) >= VX_LO - 1e-6,
      f"vx {float(env._commands[:, 0].min()):+.3f}..{float(env._commands[:, 0].max()):+.3f}")

ph0 = env._gait_phase.clone()
a0 = torch.zeros(N, cfg.action_space, device=env.device)
obs, rew, term, trunc, _ = env.step(a0)
dphi = torch.remainder(env._gait_phase - ph0, 1.0)
alive = ~(term | trunc)
check("phase step = dt / own period", float((dphi - env.step_dt / per)[alive].abs().max()) < 1e-5,
      f"step {float(dphi.min()):.5f}..{float(dphi.max()):.5f} (1.0 s clock would be 0.01000)")
tgt = env._target_joint_pos
err = (tgt - (env._default_ctrl_joint_pos + zb))[alive].abs().max()
_e = (tgt - (env._default_ctrl_joint_pos + zb)).abs().max(dim=1).values
_w = (_e > 0.0043 / 2 + 1e-4) & alive
if bool(_w.any()):
    _i = _w.nonzero().flatten()[:4].tolist()
    print(f"[DIAG] zero-bias miss envs {_i} of {int(_w.sum())}: err {_e[_i].tolist()} |zb|max {zb[_i].abs().max(dim=1).values.tolist()} "
          f"ep_len {env.episode_length_buf[_i].tolist()} stand {env._stand_env[_i].tolist()}", flush=True)
check("zero bias reaches the target", float(err) <= 0.0043 / 2 + 1e-4, f"max |target - (default + bias)| {float(err):.4f} rad (grid 0.0043)")
st = env._stand_env
clk = obs["policy"][:, 40:42]
check("stand envs read a zero clock", bool((clk[st] == 0).all()) and bool((clk[~st].norm(dim=-1) > 0.99).all()), f"{int(st.sum())} stand envs of {N}")

gerr, swing_frac, both, n = 0.0, torch.zeros(2, device=env.device), 0.0, 0
FIMU = bool(getattr(cfg, "foot_imu_corrupt", False))
fz, railhit = 0.0, 0.0
if FIMU:
    sc = env._fimu_scale
    check("foot IMU noise level drawn", float(sc.min()) >= 0.0 and float(sc.max()) <= 1.0 and 0.12 < float((sc == 0).float().mean()) < 0.40,
          f"clean {float((sc == 0).float().mean()):.2f} mean {float(sc.mean()):.2f}")
sums = {}
fz_starts, fz_slots = 0.0, 0.0
for t in range(400):
    a = 0.3 * torch.randn(N, cfg.action_space, device=env.device)
    if FIMU:
        fz_prev = env._fimu_freeze.clone()
    obs, rew, term, trunc, _ = env.step(a)
    _fin = torch.isfinite(rew)
    if not bool(_fin.all()):
        _bad = (~_fin).nonzero().flatten()[:4].tolist()
        _jp = env.robot.data.joint_pos[_bad]
        _rp = env.robot.data.root_pos_w[_bad]
        print(f"[DIAG] step {t}: {int((~_fin).sum())} non-finite rewards, envs {_bad}, rew {rew[_bad].tolist()}, "
              f"joint_pos finite {bool(torch.isfinite(_jp).all())}, root {_rp.tolist()}, "
              f"obs finite {bool(torch.isfinite(obs['policy'][_bad]).all())}, ep_len {env.episode_length_buf[_bad].tolist()}", flush=True)
    ok &= bool(_fin.all())
    g_true = env.imu_torso.data.projected_gravity_b
    g_exp = torch.bmm(env._imu_mount_R, g_true.unsqueeze(-1)).squeeze(-1)
    gerr += float((obs["policy"][:, 9:12] - g_exp).abs().mean())
    s_ph = torch.sin(2.0 * math.pi * env._gait_phase)
    sw = torch.stack((s_ph < -cfg.gait_swing_deadband, s_ph > cfg.gait_swing_deadband), dim=1)
    swing_frac += sw.float().mean(dim=0)
    both += float((~sw.any(dim=1)).float().mean())
    n += 1
    for k, v in env._episode_sums.items():
        sums[k] = float(v.mean())
    if FIMU:
        fz += float((env._fimu_freeze > 0).float().mean())
        # a freeze START: idle before this step, frozen after it. Independent of episode length,
        # unlike the frozen FRACTION, which every reset clears -- a weak-servo task whose random-
        # action episodes are 7x shorter read 0.073 there with an unchanged fault model (2026-11-22).
        fz_starts += float(((fz_prev == 0) & (env._fimu_freeze > 0)).float().sum())
        fz_slots += float((fz_prev == 0).float().sum())
        railhit += float((obs["policy"][:, 31:34].abs() >= 17.4).float().mean())
check("torso gravity obs = R * true (+ noise)", gerr / n < 0.035, f"mean |err| {gerr / n:.4f} (noise half-width 0.05 -> ~0.025)")
check("swing 1/3 per foot, double support 1/3", abs(float(swing_frac[0]) / n - 1 / 3) < 0.03 and abs(float(swing_frac[1]) / n - 1 / 3) < 0.03
      and abs(both / n - 1 / 3) < 0.03, f"L {float(swing_frac[0]) / n:.3f} R {float(swing_frac[1]) / n:.3f} both-down {both / n:.3f}")
check("action clip", float(env._actions.abs().max()) <= cfg.action_clip + 1e-6, f"max |a| {float(env._actions.abs().max()):.2f}")
check("rewards finite, gait terms live", ok and sums.get("gait_contact", 0.0) > 0.0 and sums.get("gait_swing_height", 0.0) > 0.0,
      f"gait_contact {sums.get('gait_contact'):.3f} swing_height {sums.get('gait_swing_height'):.3f} alive {sums.get('alive'):.3f}")
if FIMU:
    rate = fz_starts / max(1.0, fz_slots)
    check("foot IMU freeze start rate ~ cfg.foot_imu_freeze_prob",
          0.5 * cfg.foot_imu_freeze_prob < rate < 2.0 * cfg.foot_imu_freeze_prob,
          f"starts per idle foot-step {rate:.4f} (cfg {cfg.foot_imu_freeze_prob}); frozen fraction {fz / n:.3f} (info)")
    check("foot gyro reaches the rail sometimes", railhit / n > 0.005, f"railed fraction {railhit / n:.4f}")
print("[SLOW SMOKE]", "PASS" if ok else "FAIL", flush=True)
env.close()
app.close()
