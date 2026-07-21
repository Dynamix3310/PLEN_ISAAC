"""Closed-loop command-tracking sweep (2026-07-21): for a list of command fractions in [0,1], pin
the commanded forward velocity at frac * command_lin_vel_x_range[1] (y/ang vel forced to 0), run
the actual policy in closed loop for a warmup + measurement window, and report the REAL achieved
base forward velocity (robot.data.root_lin_vel_b[:,0]) versus the commanded value. This is a
closed-loop measurement of the real policy (not an open-loop kinematic probe), but same caution as
[[open-loop-probe-falling-artifact]] applies: steps where an env falls/resets this tick are excluded
from the velocity average (the post-reset state isn't representative of tracking), and a per-level
fall-step fraction is reported so a saturating/falling command level is visible, not silently averaged
away.
"""

import argparse
import sys

from isaaclab.app import AppLauncher

import cli_args  # isort: skip

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="PLEN-Flat-StudentFT-v0")
parser.add_argument("--agent", type=str, default="rsl_rl_cfg_entry_point")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--fractions", type=str, default="0.0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0")
parser.add_argument("--policy_onnx", type=str, default=None, help="drive with this exported ONNX actor instead of the torch checkpoint")
parser.add_argument("--warmup_steps", type=int, default=150, help="steps to let velocity settle after a command change")
parser.add_argument("--measure_steps", type=int, default=200, help="steps averaged into the reported speed (~2s @ 100Hz)")
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch
import gymnasium as gym

from isaaclab.envs import DirectRLEnvCfg
from isaaclab.utils.assets import retrieve_file_path
from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg, RslRlVecEnvWrapper
from isaaclab_tasks.utils.hydra import hydra_task_config
from rsl_rl.runners import OnPolicyRunner
import PLEN_ISSAC.tasks  # noqa: F401


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: DirectRLEnvCfg, agent_cfg: RslRlBaseRunnerCfg):
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    cmd_max = env_cfg.command_lin_vel_x_range[1]
    # pure forward-speed sweep: no lateral/yaw command, curriculum pinned wide open so the fixed
    # (target, target) range below is sampled exactly, not scaled down.
    env_cfg.command_lin_vel_y_range = (0.0, 0.0)
    env_cfg.command_ang_vel_z_range = (0.0, 0.0)
    env_cfg.cmd_curriculum_frozen = True
    env_cfg.cmd_curriculum_init = 1.0

    fractions = [float(f) for f in args_cli.fractions.split(",")]

    env = gym.make(args_cli.task, cfg=env_cfg)
    u = env.unwrapped
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    resume_path = retrieve_file_path(args_cli.checkpoint)
    print(f"[cmdspeed] loading checkpoint: {resume_path}", flush=True)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(resume_path)
    policy = runner.get_inference_policy(device=env.unwrapped.device)
    try:
        policy_nn = runner.alg.policy
    except AttributeError:
        policy_nn = runner.alg.actor_critic

    if args_cli.policy_onnx is not None:
        # closed-loop evaluation of a DEPLOYMENT artifact (any quantize_policy.py variant): the
        # checkpoint above still builds the env/runner, but every action now comes out of the
        # exported graph, one fixed-batch-1 call per env, exactly as the on-robot loop runs it.
        import numpy as np
        import onnxruntime as ort

        sess = ort.InferenceSession(args_cli.policy_onnx, providers=["CPUExecutionProvider"])
        onnx_in = sess.get_inputs()[0]
        onnx_dtype = np.float16 if onnx_in.type == "tensor(float16)" else np.float32
        print(f"[cmdspeed] driving with ONNX actor: {args_cli.policy_onnx} ({onnx_in.type})", flush=True)

        def policy(obs):  # noqa: F811 -- deliberate swap of the torch policy for the exported one
            x = (obs["student_history"] if hasattr(obs, "keys") else obs).detach().cpu().numpy().astype(onnx_dtype)
            acts = np.concatenate([sess.run(None, {onnx_in.name: x[i : i + 1]})[0] for i in range(len(x))])
            return torch.as_tensor(acts, dtype=torch.float32, device=env.unwrapped.device)

    obs, _ = env.reset()
    print(f"[cmdspeed] cmd_max = {cmd_max:.4f} m/s (command_lin_vel_x_range upper bound)", flush=True)
    print(f"[cmdspeed] {args_cli.num_envs} envs, warmup={args_cli.warmup_steps} measure={args_cli.measure_steps} steps\n", flush=True)
    print(f"{'frac':>6}{'cmd_m/s':>10}{'actual_m/s':>12}{'ratio':>8}{'fall_step_%':>13}", flush=True)

    results = []
    with torch.inference_mode():
        for frac in fractions:
            target = frac * cmd_max
            # fix the range so any mid-window reset (a fall) resamples the SAME target, not a
            # random one -- keeps every step in this block testing the same command level.
            u.cfg.command_lin_vel_x_range = (target, target)
            u._commands[:, 0] = target
            u._commands[:, 1] = 0.0
            u._commands[:, 2] = 0.0

            for _ in range(args_cli.warmup_steps):
                actions = policy(obs)
                obs, _, dones, _ = env.step(actions)
                policy_nn.reset(dones)

            vel_sum = 0.0
            vel_count = 0
            fall_steps = 0
            total_steps = 0
            for _ in range(args_cli.measure_steps):
                actions = policy(obs)
                obs, _, dones, _ = env.step(actions)
                policy_nn.reset(dones)
                vel_x = u.robot.data.root_lin_vel_b[:, 0]
                alive = ~dones.bool()
                vel_sum += vel_x[alive].sum().item()
                vel_count += alive.sum().item()
                fall_steps += dones.bool().sum().item()
                total_steps += dones.numel()

            actual = vel_sum / max(vel_count, 1)
            ratio = actual / target if target > 1e-6 else float("nan")
            fall_pct = 100.0 * fall_steps / total_steps
            results.append((frac, target, actual, ratio, fall_pct))
            ratio_str = f"{ratio:>8.2f}" if ratio == ratio else f"{'--':>8}"
            print(f"{frac:>6.2f}{target:>10.4f}{actual:>12.4f}{ratio_str}{fall_pct:>12.1f}%", flush=True)

    print("\n[cmdspeed] done. ratio = actual/commanded (1.0 = perfect tracking); fall_step_% = share of", flush=True)
    print("[cmdspeed] (env, step) pairs in the measurement window where that env fell/reset.", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
