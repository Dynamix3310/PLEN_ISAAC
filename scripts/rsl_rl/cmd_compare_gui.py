"""GUI side-by-side command comparison (2026-07-21): splits envs into groups, each group pinned to
a fixed forward-command fraction (e.g. 0, 0.5, 1.0 of command_lin_vel_x_range), and plays the policy
continuously so the user can visually judge whether/how much gait speed changes with command. Unlike
cmd_speed_probe.py (headless, measures the number), this is GUI-only, no measurement, no exit --
kill with `pkill -9 -f cmd_compare_gui.py` when done, same as play.py.
"""

import argparse
import sys

from isaaclab.app import AppLauncher

import cli_args  # isort: skip

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="PLEN-Flat-StudentFT-v0")
parser.add_argument("--agent", type=str, default="rsl_rl_cfg_entry_point")
parser.add_argument("--fractions", type=str, default="0.0,0.5,1.0",
                     help="comma list of command fractions, one group per value")
parser.add_argument("--envs_per_group", type=int, default=3)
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
    fractions = [float(f) for f in args_cli.fractions.split(",")]
    n_groups = len(fractions)
    n_per = args_cli.envs_per_group
    env_cfg.scene.num_envs = n_groups * n_per
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    cmd_max = env_cfg.command_lin_vel_x_range[1]
    env_cfg.command_lin_vel_y_range = (0.0, 0.0)
    env_cfg.command_ang_vel_z_range = (0.0, 0.0)
    env_cfg.cmd_curriculum_frozen = True
    env_cfg.cmd_curriculum_init = 1.0

    # per-env target table, group i = envs [i*n_per, (i+1)*n_per)
    targets = torch.zeros(env_cfg.scene.num_envs)
    for i, frac in enumerate(fractions):
        targets[i * n_per:(i + 1) * n_per] = frac * cmd_max
    print(f"[cmdcompare] cmd_max={cmd_max:.4f} m/s", flush=True)
    for i, frac in enumerate(fractions):
        print(f"[cmdcompare] envs {i*n_per}-{(i+1)*n_per-1}: frac={frac} -> {frac*cmd_max:.4f} m/s", flush=True)

    env = gym.make(args_cli.task, cfg=env_cfg)
    u = env.unwrapped
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    resume_path = retrieve_file_path(args_cli.checkpoint)
    print(f"[cmdcompare] loading checkpoint: {resume_path}", flush=True)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(resume_path)
    policy = runner.get_inference_policy(device=env.unwrapped.device)
    try:
        policy_nn = runner.alg.policy
    except AttributeError:
        policy_nn = runner.alg.actor_critic

    targets = targets.to(u.device)
    obs, _ = env.reset()
    u._commands[:, 0] = targets
    u._commands[:, 1] = 0.0
    u._commands[:, 2] = 0.0

    print("[cmdcompare] playing -- kill with: pkill -9 -f cmd_compare_gui.py", flush=True)
    with torch.inference_mode():
        while simulation_app.is_running():
            actions = policy(obs)
            obs, _, dones, _ = env.step(actions)
            policy_nn.reset(dones)
            # re-pin per-group commands every step (a fall/reset would otherwise resample within
            # the now-degenerate-but-per-env-identical range -- harmless, but be explicit/robust).
            u._commands[:, 0] = targets
            u._commands[:, 1] = 0.0
            u._commands[:, 2] = 0.0


if __name__ == "__main__":
    main()
    simulation_app.close()
