#!/usr/bin/env python3
"""Track 4 (2026-11-16): does the walker survive a per-step TARGET slew limit?

On hardware the stage-2 student thrashed: in sim its leg targets jump ~0.5 rad per 10 ms and sit at
the joint limit 22 % of the time (Track 3 C: 0.11 rad, 5 %), which the sim servo model smooths and a
real MG90S does not. This applies the limit the robot runner would apply -- clip the target to the
soft limits, then move it at most `L` rad per policy step from the previous SENT target -- and feeds
the resulting action back to the env (so the policy's `actions` observation is the limited one,
exactly as the runner will store it). Deterministic policy, full push, trained command ranges.

  python -u scripts/t4_slew_eval.py --headless --checkpoint <ckpt> --limits inf,0.2,0.1,0.05
"""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--task", default="PLEN-Track4-Walk-StudentFT-v0")
parser.add_argument("--num_envs", type=int, default=512)
parser.add_argument("--steps", type=int, default=2000)
parser.add_argument("--limits", default="inf,0.2,0.1,0.05")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
app = AppLauncher(args_cli).app

import importlib  # noqa: E402

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import PLEN_ISSAC.tasks  # noqa: F401,E402

torch.backends.cudnn.allow_tf32 = False


def main():
    mod, cls = gym.spec(args_cli.task).kwargs["env_cfg_entry_point"].split(":")
    cfg = getattr(importlib.import_module(mod), cls)()
    cfg.scene.num_envs = args_cli.num_envs
    cfg.sim.device = args_cli.device
    cfg.push_curriculum_start = 1.0
    agent_cfg = load_cfg_from_registry(args_cli.task, "rsl_rl_cfg_entry_point")
    env = RslRlVecEnvWrapper(gym.make(args_cli.task, cfg=cfg), clip_actions=getattr(agent_cfg, "clip_actions", None))
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=args_cli.device)
    runner.load(args_cli.checkpoint)
    policy = runner.get_inference_policy(device=env.unwrapped.device)
    u = env.unwrapped
    default = u._default_ctrl_joint_pos
    scale = u._action_scale_vec
    lim = u.robot.data.soft_joint_pos_limits[:, u._ctrl_dof_idx]
    lo, hi = lim[..., 0], lim[..., 1]
    feet = u._feet_body_ids

    for Ls in args_cli.limits.split(","):
        L = float(Ls)
        u.cfg.target_slew_rad = None if L == float("inf") else L
        with torch.inference_mode():
            env.reset()
            obs = env.get_observations()
        prev_t = None
        falls = 0
        vx_err, vx_cmd_sum, vx_sum, ss, both_air = 0.0, 0.0, 0.0, 0.0, 0.0
        jump, atlim = 0.0, 0.0
        cnt = 0
        ss_st, jt_st, vb_st, cnt_st, prev_tgt_st = 0.0, 0.0, 0.0, 0, None
        for t in range(args_cli.steps):
            with torch.inference_mode():
                a = policy(obs)
                obs, _, dones, extras = env.step(a)      # raw action: the slew lives in the env
                tgt = u._target_joint_pos if not u.cfg.mg90s_hifi else u._zoh_target
                tgt = torch.clamp(tgt, lo, hi)
                if prev_t is not None:
                    jump += (tgt - prev_t)[:, :12].abs().mean().item()
                atlim += ((tgt[:, :12] <= lo[:, :12] + 1e-4) | (tgt[:, :12] >= hi[:, :12] - 1e-4)).float().mean().item()
                prev_t = tgt.clone()
                falls += int(u.reset_terminated.sum())
                if t >= 100:
                    walk = ~u._stand_env
                    vb = u.robot.data.root_lin_vel_b[:, 0]
                    c = u._commands[:, 0]
                    vx_err += (vb - c)[walk].abs().mean().item()
                    vx_cmd_sum += c[walk].mean().item()
                    vx_sum += vb[walk].mean().item()
                    inc = (u.contact_sensor.data.current_contact_time[:, feet] > 0.0).float().sum(1)
                    ss += (inc == 1).float().mean().item()
                    st = u._stand_env
                    if st.any():
                        ss_st += (inc[st] == 1).float().mean().item()
                        jt_st += (tgt - prev_tgt_st)[st][:, :12].abs().mean().item() if prev_tgt_st is not None else 0.0
                        vb_st += u.robot.data.root_lin_vel_b[st, :2].norm(dim=-1).mean().item()
                        cnt_st += 1
                    prev_tgt_st = tgt.clone()
                    both_air += (inc == 0).float().mean().item()
                    cnt += 1
        T = args_cli.steps
        env_min = args_cli.num_envs * T * u.step_dt / 60.0
        print(f"[SLEW] L={Ls:>5s} rad/step  falls/env-min {falls / env_min:6.3f}   "
              f"vx mean {vx_sum / cnt:+.4f} vs cmd {vx_cmd_sum / cnt:+.4f}  |err| {vx_err / cnt:.4f}   "
              f"single-support {100 * ss / cnt:4.1f}%  both-air {100 * both_air / cnt:4.1f}%   "
              f"|dtarget| {jump / T:.3f} rad  at-limit {100 * atlim / T:4.1f}%", flush=True)
        if cnt_st:
            print(f"[STAND] cmd=0 envs: single-support {100 * ss_st / cnt_st:4.1f}%  |dtarget| {jt_st / cnt_st:.3f} rad/step  "
                  f"|v_xy| {vb_st / cnt_st:.4f} m/s", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    app.close()
