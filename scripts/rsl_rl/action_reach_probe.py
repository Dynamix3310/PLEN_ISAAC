"""Follow-up to the 2026-07-16 Probe B finding: fixed-base open-loop PD tracking showed the PLANT
can already track the full-amplitude knee reference at the OLD damping (kd=0.05) -- torque never
saturates, amp_ratio~0.95 at every kd tested. That falsified the plant-speed-limit theory (see
HANDOFF.md's pre-registered stop condition). This script investigates the alternative HANDOFF
flagged as a "secondary, weaker barrier": the policy's action space is `target = action_scale *
action + default_pose` with `action_scale=0.25`, so reaching the reference's full excursion needs
a specific |action| magnitude -- is that within reach of what the policy actually explores/outputs,
or is it a real reachability barrier?

Two numbers per leg joint, computed directly (no approximation):
  - `required` = the |action| needed to hit the reference's peak, from the actual gait ref table.
  - `std`      = the checkpoint's saved per-action-dim Gaussian exploration std (`ActorCritic.std`).
  - `req/std`  = how many exploration sigmas away the required action is (rule of thumb: >3 is a
                 real reachability barrier under vanilla Gaussian PPO exploration; <2 is easily
                 reachable).
Plus the checkpoint's ACTUAL behavior over a short deterministic rollout (mean/peak/std of the
policy's real output per joint) -- shows whether the policy already attempts large actions (a
value/reward problem, not exploration) or stays small (an exploration/reachability problem).

Uses a forward command override (same TEMP-VIEW pattern as GUI viewing) so the reference actually
calls for a full gait, matching the conditions under which the GUI verdict was made.
"""

import argparse
import sys

from isaaclab.app import AppLauncher

import cli_args  # isort: skip

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="PLEN-Flat-Direct-v0")
parser.add_argument("--agent", type=str, default="rsl_rl_cfg_entry_point")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--steps", type=int, default=300, help="rollout length for action stats (300 ~= 3s at 100Hz)")
parser.add_argument("--kd", type=float, default=0.05,
                     help="nominal leg damping to reproduce for this checkpoint (default 0.05 -- "
                          "ALL checkpoints before the 2026-07-16 plant fix, incl. v4/v7/v9, were "
                          "trained under this. Testing a pre-fix checkpoint through the new kd=0.017 "
                          "plant is invalid -- see HANDOFF.md risk #5 -- and produces garbage "
                          "(runaway network outputs from an out-of-distribution, much-less-damped "
                          "plant), not a real read of the policy's exploration/commitment.")
parser.add_argument("--damping_dr_low", type=float, default=0.5)
parser.add_argument("--damping_dr_high", type=float, default=1.5)
parser.add_argument("--no_cmd_override", action="store_true",
                     help="debug: skip the forward-command TEMP-VIEW override, use cfg training defaults")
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

# same name->label map as pd_track_probe.py -- Articulation.find_joints() defaults to
# preserve_order=False, so column order is articulation order, not LEG_JOINT_NAMES literal order.
_RAW_LEG_JOINT_NAMES = [
    "rb_servo_r_hip", "r_hip_r_thigh", "r_thigh_r_knee", "r_knee_r_shin", "r_shin_r_ankle", "r_ankle_r_foot",
    "lb_servo_l_hip", "l_hip_l_thigh", "l_thigh_l_knee", "l_knee_l_shin", "l_shin_l_ankle", "l_ankle_l_foot",
]
_SEMANTIC_LABELS = [
    "r_hip_yaw", "r_hip_roll", "r_hip_pitch", "r_knee", "r_ankle_pitch", "r_ankle_roll",
    "l_hip_yaw", "l_hip_roll", "l_hip_pitch", "l_knee", "l_ankle_pitch", "l_ankle_roll",
]
NAME_TO_LABEL = dict(zip(_RAW_LEG_JOINT_NAMES, _SEMANTIC_LABELS))


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: DirectRLEnvCfg, agent_cfg: RslRlBaseRunnerCfg):
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
    # TEMP-VIEW pattern (HANDOFF.md): force a clear forward command so the reference calls for a
    # full gait, matching the conditions of the GUI verdict.
    if not args_cli.no_cmd_override:
        env_cfg.command_lin_vel_x_range = (0.04, 0.05)
        env_cfg.command_lin_vel_y_range = (0.0, 0.0)
        env_cfg.command_ang_vel_z_range = (0.0, 0.0)
        env_cfg.cmd_curriculum_init = 1.0
    # Reproduce the PLANT the checkpoint was actually trained under -- this session's plant fix
    # (assets/plen.py damping 0.05->0.017, DR range ->(0.7,1.3)) makes every pre-fix checkpoint
    # (v4/v7/v9) invalid to evaluate as-is (HANDOFF.md risk #5): a policy that learned its control
    # gains assuming heavy damping, fed through a suddenly much-less-damped plant, is genuinely
    # out-of-distribution and can produce runaway/meaningless outputs -- that's a plant-mismatch
    # artifact, not a measurement of exploration/commitment.
    env_cfg.robot_cfg.actuators["legs"].damping = args_cli.kd
    env_cfg.events.actuator_gains.params["damping_distribution_params"] = (
        args_cli.damping_dr_low, args_cli.damping_dr_high
    )
    # every checkpoint this probe examines predates Path B -- their actions are full targets, not
    # residuals; running them through residual_mode=True would add the env's feedforward on top.
    env_cfg.residual_mode = False

    env = gym.make(args_cli.task, cfg=env_cfg)
    u = env.unwrapped
    leg_names = [u.robot.joint_names[i] for i in u._leg_dof_idx]
    joint_labels = [NAME_TO_LABEL[n] for n in leg_names]
    knee_idx = [i for i, lbl in enumerate(joint_labels) if lbl.endswith("_knee")]

    # required |action| to hit the reference's peak excursion, per joint -- exact, from the real
    # table (not HANDOFF's ~3.5 rough estimate).
    ref_max_abs = u._gait_ref_table.abs().max(dim=0).values
    required_action = (ref_max_abs / u.cfg.action_scale).cpu()

    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    resume_path = retrieve_file_path(args_cli.checkpoint)
    print(f"[reach] loading checkpoint: {resume_path}", flush=True)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(resume_path)
    policy = runner.get_inference_policy(device=env.unwrapped.device)
    try:
        policy_nn = runner.alg.policy
    except AttributeError:
        policy_nn = runner.alg.actor_critic
    policy_std = policy_nn.std.detach().cpu() if hasattr(policy_nn, "std") else None

    obs, _ = env.reset()
    log_actions = []
    with torch.inference_mode():
        for _ in range(args_cli.steps):
            actions = policy(obs)
            log_actions.append(actions.detach().cpu())
            obs, _, dones, _ = env.step(actions)
            policy_nn.reset(dones)
    A = torch.stack(log_actions)  # (steps, num_envs, 12)
    # KNOWN ISSUE (2026-07-16, unresolved): mean_act/peak|act|/act_std below grow step-over-step in
    # a way that looks like runaway positive feedback (magnitude ~9 by step 0, ~40 by step 2 on
    # hip_roll/knee columns) even with env.reset() called, the pre-fix plant reproduced, and no
    # command override -- none of those explain it, and it doesn't match play.py's GUI behavior on
    # the same checkpoints. Root cause NOT FOUND. Treat mean_act/peak|act|/act_std as UNRELIABLE.
    # `required` and `expl_std` (and their ratio) do NOT depend on this rollout and are solid.

    print(f"[reach] joint column order: {joint_labels}", flush=True)
    print(f"[reach] {args_cli.steps} steps x {args_cli.num_envs} envs, forward cmd (0.04,0.05)\n", flush=True)
    print(f"{'joint':<14}{'required':>10}{'expl_std':>10}{'req/std':>9}"
          f"{'mean_act*':>10}{'peak|act|*':>11}{'act_std*':>9}  (* rollout stats, UNRELIABLE, see note above)",
          flush=True)
    for j, name in enumerate(joint_labels):
        req = required_action[j].item()
        std = policy_std[j].item() if policy_std is not None else float("nan")
        ratio = req / std if std else float("nan")
        mean_act = A[:, :, j].mean().item()
        peak_act = A[:, :, j].abs().max().item()
        act_std = A[:, :, j].std().item()
        flag = " <-- KNEE" if j in knee_idx else ""
        print(f"{name:<14}{req:>10.3f}{std:>10.3f}{ratio:>9.2f}"
              f"{mean_act:>10.3f}{peak_act:>11.3f}{act_std:>9.3f}{flag}", flush=True)

    print("\n[reach] Reading guide:", flush=True)
    print("[reach]   req/std > ~3: the required action is many exploration-sigmas from the mean --", flush=True)
    print("[reach]     consistent with a real reachability barrier (rarely/never sampled).", flush=True)
    print("[reach]   req/std < ~2 but peak|act| << required: exploration COULD reach it but the", flush=True)
    print("[reach]     policy's mean never committed there -- points at value/reward, not exploration.", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
