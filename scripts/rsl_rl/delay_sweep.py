"""Fixed-latency sweep (2026-07-21): does the champion gait survive the extra control-loop delay
that the Arduino UNO Q's pipelined bridge introduces?

Background. The sim already models control latency: `system_delay_max_steps = 10` gives every env a
delay drawn from [0, 10] ms, applied to the target joint position before the EMA filter, so the
champion was trained under 0-10 ms. The UNO Q design in deploy/HARDWARE_UNOQ.md section 3.3 replaces
a blocking round trip with one-way pushes in both directions, which costs a whole control cycle:
about 10 ms ON TOP of whatever the servo chain already costs. Total latency therefore lands at
15-20 ms -- outside the trained distribution.

This pins every env to one fixed delay (min == max, and the live buffer is overwritten so the
change takes effect immediately rather than at the next reset) and reports how the gait holds up.

    ./isaaclab.sh -p scripts/rsl_rl/delay_sweep.py --task PLEN-Flat-StudentFT-v0 \
        --checkpoint /abs/path/logs/stages/phase8_student_ft_v3/model_1800.pt \
        --num_envs 128 --headless

Read the output as: `actual_m/s` should stay near the 0 ms baseline and `fall_step_%` should not
climb. A collapse between 10 and 20 ms means the pipelined bridge needs either a delay-aware
retrain (raise system_delay_max_steps and fine-tune) or the blocking round trip instead.
"""

import argparse
import sys

from isaaclab.app import AppLauncher

import cli_args  # isort: skip

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="PLEN-Flat-StudentFT-v0")
parser.add_argument("--agent", type=str, default="rsl_rl_cfg_entry_point")
parser.add_argument("--num_envs", type=int, default=128)
parser.add_argument("--delays_ms", type=str, default="0,5,10,15,20,30",
                    help="fixed delays to test, in ms (1 ms = 1 physics substep at 1000 Hz)")
parser.add_argument("--cmd_frac", type=float, default=0.89,
                    help="commanded forward speed as a fraction of command_lin_vel_x_range[1]; "
                         "0.89 is the champion's frozen curriculum level")
parser.add_argument("--policy_onnx", type=str, default=None,
                    help="drive with this exported ONNX actor instead of the torch checkpoint")
parser.add_argument("--warmup_steps", type=int, default=200,
                    help="steps to let the gait settle after a delay change")
parser.add_argument("--measure_steps", type=int, default=400, help="steps averaged (~4 s @ 100 Hz)")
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

    delays = [int(d) for d in args_cli.delays_ms.split(",")]
    # the ring buffer is allocated once from system_delay_max_steps, so it must be big enough for
    # the largest delay under test before the env is built
    env_cfg.system_delay_max_steps = max(max(delays), env_cfg.system_delay_max_steps)

    # straight-line command, curriculum pinned so the fixed range below is what actually gets used
    cmd_max = env_cfg.command_lin_vel_x_range[1]
    target = args_cli.cmd_frac * cmd_max
    env_cfg.command_lin_vel_x_range = (target, target)
    env_cfg.command_lin_vel_y_range = (0.0, 0.0)
    env_cfg.command_ang_vel_z_range = (0.0, 0.0)
    env_cfg.cmd_curriculum_frozen = True
    env_cfg.cmd_curriculum_init = 1.0

    env = gym.make(args_cli.task, cfg=env_cfg)
    u = env.unwrapped
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    resume_path = retrieve_file_path(args_cli.checkpoint)
    print(f"[delay] loading checkpoint: {resume_path}", flush=True)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(resume_path)
    policy = runner.get_inference_policy(device=u.device)
    try:
        policy_nn = runner.alg.policy
    except AttributeError:
        policy_nn = runner.alg.actor_critic

    if args_cli.policy_onnx is not None:
        import numpy as np
        import onnxruntime as ort

        sess = ort.InferenceSession(args_cli.policy_onnx, providers=["CPUExecutionProvider"])
        onnx_in = sess.get_inputs()[0]
        onnx_dtype = np.float16 if onnx_in.type == "tensor(float16)" else np.float32
        print(f"[delay] driving with ONNX actor: {args_cli.policy_onnx} ({onnx_in.type})", flush=True)

        def policy(obs):  # noqa: F811 -- deliberate swap of the torch policy for the exported one
            x = (obs["student_history"] if hasattr(obs, "keys") else obs).detach().cpu().numpy().astype(onnx_dtype)
            acts = np.concatenate([sess.run(None, {onnx_in.name: x[i : i + 1]})[0] for i in range(len(x))])
            return torch.as_tensor(acts, dtype=torch.float32, device=u.device)

    obs, _ = env.reset()
    print(f"[delay] cmd = {target:.4f} m/s ({args_cli.cmd_frac:.2f} x {cmd_max:.4f}), "
          f"{args_cli.num_envs} envs, warmup={args_cli.warmup_steps} measure={args_cli.measure_steps}",
          flush=True)
    print(f"[delay] trained distribution was [0, 10] ms -- anything above that is extrapolation\n",
          flush=True)
    print(f"{'delay_ms':>9}{'actual_m/s':>12}{'vs 0ms':>9}{'fall_step_%':>13}", flush=True)

    baseline = None
    results = []
    with torch.inference_mode():
        for d in delays:
            # pin the sampling range so envs that reset mid-window come back with the same delay,
            # and overwrite the live per-env buffer so the change applies to already-running envs
            u.cfg.system_delay_min_steps = d
            u.cfg.system_delay_max_steps = d
            u._delay_steps[:] = d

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
            fall_pct = 100.0 * fall_steps / total_steps
            if baseline is None:
                baseline = actual
            rel = actual / baseline if abs(baseline) > 1e-6 else float("nan")
            results.append((d, actual, rel, fall_pct))
            rel_str = f"{rel:>9.2f}" if rel == rel else f"{'--':>9}"
            print(f"{d:>9d}{actual:>12.4f}{rel_str}{fall_pct:>12.1f}%", flush=True)

    print("\n[delay] fall_step_% = share of (env, step) pairs in the window where that env fell/reset.", flush=True)
    print("[delay] The UNO Q pipelined design adds ~10 ms on top of the servo delay: compare the", flush=True)
    print("[delay] 15-20 ms rows against 0-10 ms. Steady velocity and flat falls = design confirmed.", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
