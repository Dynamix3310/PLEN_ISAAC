# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to play a checkpoint if an RL agent from RSL-RL."""

"""Launch Isaac Sim Simulator first."""

import argparse
import sys

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument(
    "--agent", type=str, default="rsl_rl_cfg_entry_point", help="Name of the RL agent configuration entry point."
)
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument(
    "--use_pretrained_checkpoint",
    action="store_true",
    help="Use the pre-trained checkpoint from Nucleus.",
)
parser.add_argument("--real-time", action="store_true", default=False, help="Run in real-time, if possible.")
parser.add_argument(
    "--dump_ref",
    action="store_true",
    default=False,
    help="Write the residual-mode deployment bundle (gait reference table + control constants) as "
    "deploy_ref.npz next to the exported policy.onnx, then exit without entering the play loop.",
)
parser.add_argument(
    "--dump_obs",
    type=int,
    default=0,
    help="Capture this many policy-input observation vectors from the play loop (env 0) and write "
    "them to obs_sample.npy next to the exported policy.onnx, then exit. These are the exact "
    "inputs policy.onnx takes, used by quantize_policy.py for parity checks and INT8 calibration.",
)
parser.add_argument(
    "--policy_onnx",
    type=str,
    default=None,
    help="Drive the sim with this exported ONNX actor (any quantize_policy.py variant) instead of "
    "the PyTorch checkpoint. The checkpoint is still loaded (it builds the env/runner), but every "
    "action comes from onnxruntime -- this is what validates a DEPLOYMENT artifact, not just a "
    "training one. Runs one env at a time through the graph, so keep --num_envs small.",
)
# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli, hydra_args = parser.parse_known_args()
# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import numpy as np
import os
import time
import torch

from rsl_rl.runners import DistillationRunner, OnPolicyRunner

from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.assets import retrieve_file_path
from isaaclab.utils.dict import print_dict

from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg, RslRlVecEnvWrapper, export_policy_as_jit, export_policy_as_onnx
from isaaclab_rl.utils.pretrained_checkpoint import get_published_pretrained_checkpoint

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

import PLEN_ISSAC.tasks  # noqa: F401


def _export_tcn_policy_as_onnx(net, normalizer, path, filename="policy.onnx", verbose=False):
    """ONNX export for a TCN policy net -- the distillation student (`policy.student`) OR the PPO
    fine-tune actor (`policy.actor`); both are the same `TCNStudentNet`.

    Stock `export_policy_as_onnx` (isaaclab_rl/rsl_rl/exporter.py) builds its dummy trace input via
    `self.actor[0].in_features`, assuming the actor is a plain `nn.Sequential` MLP -- our
    `TCNStudentNet` (encoder/head/recon submodules) isn't indexable that way and raises
    `TypeError: 'TCNStudentNet' object is not subscriptable`. That exporter lives outside this repo
    (IsaacLab_ref, not ours to patch), so build the dummy input from the net's own
    `history_len`/`frame_dim` instead -- otherwise identical to the stock non-recurrent ONNX path.
    """
    import copy

    os.makedirs(path, exist_ok=True)
    student = copy.deepcopy(net).cpu().eval()
    norm = copy.deepcopy(normalizer).cpu().eval() if normalizer is not None else torch.nn.Identity()

    class _Wrapper(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.actor = student
            self.normalizer = norm

        def forward(self, x):
            return self.actor(self.normalizer(x))

    wrapper = _Wrapper()
    obs = torch.zeros(1, student.history_len * student.frame_dim)
    torch.onnx.export(
        wrapper,
        obs,
        os.path.join(path, filename),
        export_params=True,
        opset_version=18,
        verbose=verbose,
        input_names=["obs"],
        output_names=["actions"],
        dynamic_axes={},
    )


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlBaseRunnerCfg):
    """Play with RSL-RL agent."""
    # grab task name for checkpoint path
    task_name = args_cli.task.split(":")[-1]
    train_task_name = task_name.replace("-Play", "")

    # override configurations with non-hydra CLI arguments
    agent_cfg: RslRlBaseRunnerCfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs

    # set the environment seed
    # note: certain randomizations occur in the environment initialization so we set the seed here
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    # specify directory for logging experiments
    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Loading experiment from directory: {log_root_path}")
    if args_cli.use_pretrained_checkpoint:
        resume_path = get_published_pretrained_checkpoint("rsl_rl", train_task_name)
        if not resume_path:
            print("[INFO] Unfortunately a pre-trained checkpoint is currently unavailable for this task.")
            return
    elif args_cli.checkpoint:
        resume_path = retrieve_file_path(args_cli.checkpoint)
    else:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

    log_dir = os.path.dirname(resume_path)

    # set the log directory for the environment (works for all environment types)
    env_cfg.log_dir = log_dir

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "play"),
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # wrap around environment for rsl-rl
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    print(f"[INFO]: Loading model checkpoint from: {resume_path}")
    # load previously trained model
    if agent_cfg.class_name == "OnPolicyRunner":
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    elif agent_cfg.class_name == "DistillationRunner":
        runner = DistillationRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    else:
        raise ValueError(f"Unsupported runner class: {agent_cfg.class_name}")
    runner.load(resume_path)

    # obtain the trained policy for inference
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    # extract the neural network module
    # we do this in a try-except to maintain backwards compatibility.
    try:
        # version 2.3 onwards
        policy_nn = runner.alg.policy
    except AttributeError:
        # version 2.2 and below
        policy_nn = runner.alg.actor_critic

    # extract the normalizer
    if hasattr(policy_nn, "actor_obs_normalizer"):
        normalizer = policy_nn.actor_obs_normalizer
    elif hasattr(policy_nn, "student_obs_normalizer"):
        normalizer = policy_nn.student_obs_normalizer
    else:
        normalizer = None

    # locate the TCN policy net if present: the distillation student lives under `.student`, the PPO
    # fine-tune actor under `.actor` (both are TCNStudentNet). A plain PPO teacher's Sequential actor
    # has no `history_len`, so it falls back to the stock ONNX exporter.
    tcn_net = getattr(policy_nn, "student", None)
    if tcn_net is None:
        tcn_net = getattr(policy_nn, "actor", None)
    if tcn_net is None or not hasattr(tcn_net, "history_len"):
        tcn_net = None

    # export policy to onnx/jit
    export_model_dir = os.path.join(os.path.dirname(resume_path), "exported")
    export_policy_as_jit(policy_nn, normalizer=normalizer, path=export_model_dir, filename="policy.pt")
    if tcn_net is not None:
        _export_tcn_policy_as_onnx(tcn_net, normalizer, export_model_dir, filename="policy.onnx")
    else:
        export_policy_as_onnx(policy_nn, normalizer=normalizer, path=export_model_dir, filename="policy.onnx")

    # deployment bundle (HANDOFF §4): everything the on-robot (Raspberry Pi) control loop needs to
    # reconstruct `target = default + amp_eff*ref(phase) + action_scale*action` from the raw policy
    # output, written NEXT TO the exported policy.onnx so the two artifacts can't drift apart.
    if args_cli.dump_ref:
        plen_env = env.unwrapped
        if not hasattr(plen_env, "_gait_ref_table"):
            raise RuntimeError("--dump_ref: this task's env has no _gait_ref_table (not the PLEN env).")
        from PLEN_ISSAC.tasks.direct.plen_issac.plen_issac_env_cfg import LEG_JOINT_NAMES

        _, leg_names = plen_env.robot.find_joints(LEG_JOINT_NAMES)
        plen_cfg = plen_env.cfg
        dump_path = os.path.join(export_model_dir, "deploy_ref.npz")
        ref_bundle = dict(
            # (n_samples, 12) UNSCALED joint-angle offsets from the default pose over one stride
            # cycle. Consumers index by phase in [0,1): idx = phase*n_samples, linear interpolation
            # with wraparound, then scale by amp_eff (see target_rule). Column order = leg_joint_names.
            ref_table=plen_env._gait_ref_table.cpu().numpy(),
            leg_joint_names=np.array(leg_names),
            default_leg_joint_pos=plen_env._default_leg_joint_pos[0].cpu().numpy(),
            policy_dt_s=float(plen_env.step_dt),
            gait_cycle_time_s=float(plen_cfg.gait_cycle_time_s),
            action_scale=float(plen_cfg.action_scale),
            imitation_full_speed=float(plen_cfg.imitation_full_speed),
            ref_amp_ramp_s=float(plen_cfg.ref_amp_ramp_s),
            residual_mode=bool(plen_cfg.residual_mode),
            ema_alpha=float(plen_cfg.ema_alpha),
            stand_cmd_deadband_lin=float(plen_cfg.stand_cmd_deadband_lin),
            stand_cmd_deadband_ang=float(plen_cfg.stand_cmd_deadband_ang),
            target_rule=(
                "target(12) = default_leg_joint_pos + amp_eff * interp(ref_table, phase)"
                " + action_scale * action; amp = clamp(|cmd_vx| / imitation_full_speed, 0, 1);"
                " amp_eff = amp * clamp(t_since_start / ref_amp_ramp_s, 0, 1) (amplitude ramp from"
                " a standing start; also re-run it on every stand->walk transition); STAND (see"
                " clock_rule) => amp = 0, so zero action holds the default pose."
            ),
            clock_rule=(
                "phase += policy_dt_s / gait_cycle_time_s per policy step, wrapped to [0,1);"
                " clock observation = (sin(2*pi*phase), cos(2*pi*phase));"
                " STAND when |cmd_vx| < stand_cmd_deadband_lin AND |cmd_vy| < stand_cmd_deadband_lin"
                " AND |cmd_wz| < stand_cmd_deadband_ang: freeze phase and publish (0,0) as the clock"
                " observation (sin^2+cos^2=0 is the unique stand signature the policy was trained on)."
            ),
            ema_rule=(
                "q_cmd(t) = ema_alpha * q_cmd(t-1) + (1 - ema_alpha) * target, run at 1 kHz"
                " (10 substeps per 100 Hz policy step), matching the trained servo command chain."
            ),
        )
        # For a TCN policy (distillation student / PPO fine-tune actor) the ONNX input is the
        # flattened proprio-history window: the on-robot loop keeps a `history_len`-frame ring buffer
        # of the 62-dim proprio frame (same order as the "policy" obs group), newest frame LAST,
        # zero-filled on boot, flattened to history_len*frame_dim and fed to policy.onnx each step.
        if tcn_net is not None:
            ref_bundle["student_history_len"] = int(tcn_net.history_len)
            ref_bundle["frame_dim"] = int(tcn_net.frame_dim)
            ref_bundle["history_rule"] = (
                "policy.onnx input = flatten(history[history_len, frame_dim]) with newest frame LAST;"
                " frame = the 62-dim proprio 'policy' obs; ring buffer zero-filled on boot."
            )
            # The frame's field order is THE thing the on-robot code is most likely to get wrong
            # (it is only implicit in `_get_observations`'s torch.cat), so record it explicitly:
            # (name, width) pairs in order, summing to frame_dim.
            ref_bundle["frame_layout"] = np.array(
                [
                    ("commands_vx_vy_wz", 3),
                    ("gait_clock_sin_cos", 2),
                    ("torso_imu_lin_acc_b", 3),
                    ("torso_imu_ang_vel_b", 3),
                    ("torso_imu_projected_gravity_b", 3),
                    ("joint_pos_rel_to_default", 12),
                    ("joint_vel", 12),
                    ("previous_action", 12),
                    ("l_foot_imu_lin_acc_b", 3),
                    ("l_foot_imu_ang_vel_b", 3),
                    ("r_foot_imu_lin_acc_b", 3),
                    ("r_foot_imu_ang_vel_b", 3),
                ],
                dtype=object,
            )
            ref_bundle["frame_units"] = (
                "commands m/s and rad/s; joint angles rad RELATIVE to default_leg_joint_pos, in"
                " leg_joint_names order; joint velocities rad/s; IMU accelerations m/s^2 and"
                " angular rates rad/s in each sensor's own body frame; projected gravity = unit"
                " gravity vector expressed in the torso frame; previous_action = the raw 12-dim"
                " network output from the PREVIOUS policy step (zeros on boot), NOT the joint target."
            )
        np.savez(dump_path, **ref_bundle)
        print(f"[INFO] Wrote deployment bundle: {dump_path}")
        env.close()
        return

    dt = env.unwrapped.step_dt

    # the observation container is a dict-like of groups; the TCN actor (and therefore policy.onnx)
    # eats the flattened `student_history` window, not the 62-dim frame. The normalizer lives inside
    # the exported graph, so this tensor IS policy.onnx's `obs` input, with no layout assumptions.
    def _policy_input(o):
        if hasattr(o, "keys"):
            return o["student_history"] if "student_history" in o else o["policy"]
        return o

    onnx_sess = None
    if args_cli.policy_onnx is not None:
        import onnxruntime as ort

        onnx_sess = ort.InferenceSession(args_cli.policy_onnx, providers=["CPUExecutionProvider"])
        onnx_in = onnx_sess.get_inputs()[0]
        onnx_dtype = np.float16 if onnx_in.type == "tensor(float16)" else np.float32
        print(f"[INFO] Driving the sim with ONNX actor: {args_cli.policy_onnx} ({onnx_in.type})")

    # reset environment
    obs = env.get_observations()
    timestep = 0
    obs_capture = [] if args_cli.dump_obs > 0 else None
    # simulate environment
    while simulation_app.is_running():
        start_time = time.time()
        # run everything in inference mode
        with torch.inference_mode():
            # agent stepping
            if obs_capture is not None:
                obs_capture.append(_policy_input(obs)[0].detach().cpu().numpy().copy())
                if len(obs_capture) >= args_cli.dump_obs:
                    out = os.path.join(export_model_dir, "obs_sample.npy")
                    np.save(out, np.stack(obs_capture))
                    print(f"[INFO] Wrote {len(obs_capture)} observation samples: {out}")
                    break
            if onnx_sess is not None:
                # one graph call per env: the exported actor has a fixed batch dim of 1, exactly as
                # the on-robot loop will run it.
                x = _policy_input(obs).detach().cpu().numpy().astype(onnx_dtype)
                acts = np.concatenate([onnx_sess.run(None, {onnx_in.name: x[i : i + 1]})[0] for i in range(len(x))])
                actions = torch.as_tensor(acts, dtype=torch.float32, device=env.unwrapped.device)
            else:
                actions = policy(obs)
            # env stepping
            obs, _, dones, _ = env.step(actions)
            # reset recurrent states for episodes that have terminated
            policy_nn.reset(dones)
        if args_cli.video:
            timestep += 1
            # Exit the play loop after recording one video
            if timestep == args_cli.video_length:
                break

        # time delay for real-time evaluation
        sleep_time = dt - (time.time() - start_time)
        if args_cli.real_time and sleep_time > 0:
            time.sleep(sleep_time)

    # close the simulator
    env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
