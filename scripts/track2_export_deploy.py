#!/usr/bin/env python3
"""Freeze the DEPLOYMENT CONTRACT for a Track 2 standing checkpoint, and prove the ONNX matches.

WHY THIS EXISTS. `scripts/rsl_rl/play.py` already writes `exported/policy.onnx`, and it also writes
a `deploy_ref.npz` -- but that bundle is TRACK 1's: it describes a gait clock, a reference table, an
amplitude ramp and a 50-frame history window, none of which exist in Track 2. Stage A2 deleted the
whole reference layer, so a Track 2 policy authors its joint target outright:

    target(16) = default_ctrl_joint_pos + action_scale_vec * action

and the observation is a SINGLE 72-wide frame with no clock and no history. Handing the robot
Track 1's bundle would silently feed a 3100-wide history buffer to a 72-wide policy. This script
writes the Track 2 contract instead, next to the ONNX it describes so the two cannot drift apart.

WHAT IT GUARANTEES. Every constant here is read out of the LIVE env that the checkpoint's own task
builds -- not retyped from the cfg source, and not from `params/env.yaml`, because the default pose
lives in the USD rather than in any yaml. The ONNX is then re-run on observations captured from that
same env and compared against the PyTorch policy, so "the exported graph is the policy" is a
measured claim rather than an assumption.

Usage:

  python -u scripts/track2_export_deploy.py \
      --task PLEN-Track2-Stand-RealLat-v0 \
      --checkpoint $PWD/logs/rsl_rl/plen_teacher/2026-08-10_01-40-18/model_3749.pt

Outputs, all under `<checkpoint dir>/exported/`:

  deploy_ref_track2.npz     the machine-readable contract (numpy arrays + scalars + rule strings)
  deploy_contract.json      the same thing, readable, for the person wiring up the robot
  obs_sample.npy            (N, 72) real observations, for on-robot parity and for quantization
"""

"""Launch Isaac Sim Simulator first."""

import argparse
import json
import re
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--checkpoint", type=str, required=True, help="path to a model_*.pt")
parser.add_argument("--task", type=str, default="PLEN-Track2-Stand-RealLat-v0")
parser.add_argument("--num_envs", type=int, default=8)
parser.add_argument("--steps", type=int, default=256, help="policy steps of observations to capture")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--push_scale", type=float, default=None,
                    help="pin the push curriculum here instead of inferring it from the iteration "
                         "number (stages 2/3 train with push_curriculum_start=1.0 from iteration 0)")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import importlib  # noqa: E402

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

# cuDNN runs conv1d in TF32 by default (10-bit mantissa). The TCN student is convolutional, so the
# PyTorch reference actions came out ~5e-3 off the fp32 ONNX graph on CPU (2026-11-16, Track 4) --
# a reference-precision error, not an export error. Full fp32 for the reference.
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import PLEN_ISSAC.tasks  # noqa: F401,E402
from PLEN_ISSAC.tasks.direct.plen_track2 import bench_sysid  # noqa: E402
from PLEN_ISSAC.tasks.direct.plen_track2.agents.rsl_rl_ppo_cfg import PPORunnerCfg  # noqa: E402
from PLEN_ISSAC.tasks.direct.plen_track2.plen_track2_env_cfg import (  # noqa: E402
    ARM_JOINT_NAMES,
    CTRL_JOINT_NAMES,
    LEG_JOINT_NAMES,
)

# Same pinning trick as `track2_play_stand.py`: an effectively infinite ramp freezes the push
# curriculum where we put it, so the captured observations come from the distribution the
# checkpoint was actually trained at rather than from `push_curriculum_start`.
_PIN_ITERS = 1.0e12

# The 72-wide proprioceptive frame, in the order `_get_observations` concatenates it. The robot's
# control loop must build this vector in EXACTLY this order; there is no header and no name in the
# tensor, so a transposed pair here is silent on the bench and only shows up as a robot that falls.
_OBS_HEAD = [
    ("commands", 3, "(vx, vy, wz) body-frame velocity command. The Stand task pins all three to 0.0"),
    ("torso_accel", 3, "torso IMU linear acceleration, body frame, m/s^2, sensor-filtered and range-clipped"),
    ("torso_gyro", 3, "torso IMU angular velocity, body frame, rad/s, range-clipped"),
    ("torso_gravity", 3, "gravity direction projected into the torso frame, unit-ish vector"),
]
_OBS_JOINTS = [
    ("joint_pos_rel", 16, "joint angle MINUS default pose, rad, order = ctrl_joint_names"),
    ("joint_vel", 16, "joint angular velocity, rad/s, order = ctrl_joint_names"),
]
_OBS_TAIL = [
    ("actions", 16, "the RAW policy output of the previous step (before action_scale), order = ctrl_joint_names"),
    ("l_foot_accel", 3, "left-foot IMU linear acceleration, body frame, m/s^2"),
    ("l_foot_gyro", 3, "left-foot IMU angular velocity, body frame, rad/s"),
    ("r_foot_accel", 3, "right-foot IMU linear acceleration, body frame, m/s^2"),
    ("r_foot_gyro", 3, "right-foot IMU angular velocity, body frame, rad/s"),
]


def obs_layout(cfg) -> list[tuple[str, int, str]]:
    """The block list the bundle ships, which is what `pi5_run.py` assembles the frame FROM.

    TRACK 3 (`drop_joint_obs`) omits the two joint blocks entirely -- 72 -> 40. It is not a mask or
    a zero-fill: those inputs do not exist for that policy, and a zero-filled slot would let the
    robot ship a frame the network never saw in training. The `assert` below is the check that
    matters: a layout that does not sum to the task's declared width refuses to ship rather than
    writing a contract the robot will misread.
    """
    mid = [] if getattr(cfg, "drop_joint_obs", False) else _OBS_JOINTS
    clock = []
    if float(getattr(cfg, "gait_clock_period_s", 0.0) or 0.0) > 0.0:
        # Track 4 (2026-11-16): two extra inputs at the END of the frame, sin/cos(2*pi*phase).
        # The env advances phase by policy_dt / gait_clock_period_s BEFORE building the frame.
        clock = [("gait_clock", 2, "(sin, cos) of 2*pi*phase; phase += policy_dt/gait_clock_period_s "
                  "each step BEFORE the frame is built, wraps at 1.0; boot phase 0")]
    return _OBS_HEAD + mid + _OBS_TAIL + clock


def trained_ceiling(ckpt: Path, cfg) -> tuple[float, int | None]:
    """The largest curriculum scale this checkpoint ever saw, from its own iteration number."""
    m = re.search(r"model_(\d+)\.pt$", ckpt.name)
    if not m:
        return 1.0, None
    it = int(m.group(1))
    start = float(cfg.push_curriculum_start)
    frac = min(1.0, it / max(1.0, float(cfg.push_curriculum_iters)))
    return start + (1.0 - start) * frac, it


def main() -> int:
    ckpt = Path(args_cli.checkpoint).resolve()
    if not ckpt.is_file():
        print(f"[EXPORT] no such checkpoint: {ckpt}")
        return 1
    outdir = ckpt.parent / "exported"
    outdir.mkdir(parents=True, exist_ok=True)

    _mod, _cls = gym.spec(args_cli.task).kwargs["env_cfg_entry_point"].split(":")
    cfg = getattr(importlib.import_module(_mod), _cls)()
    ceiling, it = trained_ceiling(ckpt, cfg)
    if args_cli.push_scale is not None:
        ceiling = float(args_cli.push_scale)
    cfg.scene.num_envs = args_cli.num_envs
    cfg.sim.device = args_cli.device
    cfg.seed = args_cli.seed
    cfg.push_curriculum_start = ceiling
    cfg.push_curriculum_iters = _PIN_ITERS

    print(f"[EXPORT] task            {args_cli.task}  ({type(cfg).__name__})")
    print(f"[EXPORT] checkpoint      {ckpt.name}" + (f"  (iteration {it})" if it is not None else ""))
    print(f"[EXPORT] transport delay {tuple(cfg.hifi.transport_delay_range_ms)} ms")
    print(f"[EXPORT] push pinned at  {ceiling:.4f} (this checkpoint's trained ceiling)")

    # The task's OWN runner cfg: a TCN student (Track 3 stage 3) needs TCNActorCritic and the
    # student_history obs group, which the plain PPORunnerCfg would silently replace with an MLP.
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

    agent_cfg = load_cfg_from_registry(args_cli.task, "rsl_rl_cfg_entry_point")
    hist_len = int(getattr(cfg, "student_history_len", 0) or 0)
    # 2026-11-27: a Track 4 PPO actor with its OWN history window (cfg.actor_history_len, e.g. the
    # 24-frame H24 teacher). The "policy" group is then already flatten(window[H, frame]) -- frame-
    # major, newest last, zeros after reset, the same convention as the student window -- and
    # cfg.observation_space is H * frame. An oracle actor cannot ship (it eats sim-only state).
    actor_hist = int(getattr(cfg, "actor_history_len", 0) or 0)
    if getattr(cfg, "actor_oracle", False):
        raise SystemExit("[EXPORT] this task's actor eats ORACLE (sim-only) inputs -- not deployable")
    if actor_hist > 1:
        assert hist_len == 0, "both a student window and an actor window: ambiguous"
        hist_len = actor_hist
    frame_dim = int(cfg.observation_space) // (actor_hist if actor_hist > 1 else 1)
    env = gym.make(args_cli.task, cfg=cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=getattr(agent_cfg, "clip_actions", None))
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=args_cli.device)
    runner.load(str(ckpt))
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    u = env.unwrapped

    # -- constants, all read out of the live env ---------------------------------------------
    ctrl_names = list(CTRL_JOINT_NAMES)
    default_pos = u._default_ctrl_joint_pos[0].detach().cpu().numpy().astype(np.float64)
    action_scale_vec = u._action_scale_vec
    if action_scale_vec.ndim > 1:
        action_scale_vec = action_scale_vec[0]
    action_scale_vec = action_scale_vec.detach().cpu().numpy().astype(np.float64)
    soft_limits = u.robot.data.soft_joint_pos_limits[0, u._ctrl_dof_idx].detach().cpu().numpy().astype(np.float64)
    arm_idx = np.array([ctrl_names.index(n) for n in ARM_JOINT_NAMES], dtype=np.int64)
    arm_lock = getattr(cfg, "arm_lock_rad", None)
    layout = obs_layout(cfg)
    obs_names = [n for n, _, _ in layout]
    obs_dims = np.array([d for _, d, _ in layout], dtype=np.int64)
    assert int(obs_dims.sum()) == frame_dim, (
        f"obs_layout() sums to {int(obs_dims.sum())} but the task's frame is {frame_dim}. "
        "The layout in this script is stale -- fix it before shipping the contract."
    )
    assert len(ctrl_names) == int(cfg.action_space) == len(default_pos)

    # -- capture real observations, and the policy's answer to each ---------------------------
    obs = env.get_observations()
    # This wrapper's `get_observations()` has returned three different things across versions (a
    # tensor, a (tensor, extras) pair, and a dict of obs groups). Normalise once, loudly, rather
    # than discovering it as a zero-dimensional array 256 steps later.
    def _as_policy_obs(o):
        if isinstance(o, tuple):
            o = o[0]
        # In this version it is a TensorDict, whose own `.shape` is the BATCH shape (8,) -- it is
        # not a plain dict and it is not a tensor, so both of the obvious checks miss it and the
        # 72-wide frame only appears under the "policy" key.
        if not isinstance(o, torch.Tensor):
            o = o["policy"]
        if actor_hist > 1:          # the frame is the newest slot of the actor's own window
            o = o[:, -frame_dim:]
        return o

    # What the NETWORK eats: the flattened history window for a TCN student, else the frame.
    def _as_net_input(o):
        if isinstance(o, tuple):
            o = o[0]
        if not isinstance(o, torch.Tensor):
            o = o["student_history"] if hist_len > 0 else o["policy"]
        return o

    # The POLICY is fed the container the runner expects (it indexes it by obs group); only the
    # recording pulls the 72-wide frame out of it. Feeding the bare tensor back in fails inside
    # rsl_rl with `obs[obs_group]`.
    print(f"[EXPORT] observation container {type(obs).__name__}, policy frame "
          f"{tuple(_as_policy_obs(obs).shape)}")
    obs_buf, act_buf, frame_buf = [], [], []
    for _ in range(args_cli.steps):
        with torch.inference_mode():
            act = policy(obs)
            obs_buf.append(_as_net_input(obs).detach().cpu().numpy().copy())
            frame_buf.append(_as_policy_obs(obs).detach().cpu().numpy().copy())
            act_buf.append(act.detach().cpu().numpy().copy())
            obs, _, _, _ = env.step(act)
    obs_np = np.concatenate(obs_buf, axis=0).astype(np.float32)
    act_np = np.concatenate(act_buf, axis=0).astype(np.float32)
    print(f"[EXPORT] captured {obs_np.shape[0]} observations of width {obs_np.shape[1]}")
    print(f"[EXPORT] |action| max {np.abs(act_np).max():.3f}  (no clip_actions is configured, so "
          f"this is genuinely unbounded)")

    # -- ONNX parity: the exported graph must BE the policy, measured not assumed ---------------
    onnx_path = outdir / "policy.onnx"
    parity = {"onnx": str(onnx_path), "checked": False}
    if onnx_path.is_file():
        import onnxruntime as ort

        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        in_name = sess.get_inputs()[0].name
        n_check = min(512, obs_np.shape[0])
        diffs = np.empty(n_check, dtype=np.float64)
        for i in range(n_check):
            out = sess.run(None, {in_name: obs_np[i : i + 1]})[0]
            diffs[i] = np.abs(out.reshape(-1) - act_np[i]).max()
        parity = {
            "onnx": str(onnx_path),
            "checked": True,
            "n": int(n_check),
            "max_abs_diff": float(diffs.max()),
            "mean_abs_diff": float(diffs.mean()),
        }
        print(f"[EXPORT] ONNX parity over {n_check} real observations: "
              f"max |diff| {diffs.max():.3e}, mean {diffs.mean():.3e}")
        if diffs.max() > 1e-3:
            print("[EXPORT] *** PARITY FAILED: the ONNX does not reproduce the PyTorch policy. "
                  "Do NOT deploy this graph. ***")
    else:
        print(f"[EXPORT] no {onnx_path} -- run scripts/rsl_rl/play.py once to export it, then re-run.")

    # -- the contract --------------------------------------------------------------------------
    target_rule = (
        "target(16) = default_ctrl_joint_pos + action_scale_vec * action, elementwise, in the order "
        "of ctrl_joint_names. There is NO reference table, NO gait clock, NO amplitude ramp and NO "
        "action clipping -- the policy authors the whole target. Clamp the result to "
        "soft_joint_pos_limits before it reaches a servo."
    )
    obs_rule = (
        f"obs({frame_dim}) = concat of obs_names in order, dims obs_dims. "
        "ASSEMBLE FROM obs_names -- do not hardcode the order, it is not the same for every task. "
        + (f"HISTORY WINDOW: the network input is flatten(history[{hist_len}, {frame_dim}]), "
           "newest frame LAST, one frame appended per policy step. The ring buffer is ZERO-filled on "
           "boot (the sim zeroes it on every reset), so the first frames see mostly zeros -- that is "
           "trained, do not pre-fill it with copies of the first frame. "
           if hist_len > 0 else "Single frame: NO history window. ")
        + "joint_pos_rel is the measured angle MINUS "
        "default_ctrl_joint_pos. `actions` is the RAW policy output of the PREVIOUS step (what went "
        "into the network's mouth last time, not the scaled target), zero-filled on boot."
        + ("" if not getattr(cfg, "drop_joint_obs", False) else
           " TRACK 3: this policy has NO joint_pos_rel and NO joint_vel block -- it never saw the "
           "potentiometers in training. Do not zero-fill those slots back in; the frame is 40 wide "
           "and the network's input layer is 40. The potentiometers may still be READ on the robot "
           "(the servos shake because the multiplexer scans them, which is independent of whether "
           "the policy consumes the numbers) -- they simply do not enter the observation.")
    )
    arm_lock_rule = (
        "The four arm joints in arm_joint_indices are a static trim on this checkpoint (p10 = median "
        "= p90). Holding them at default_ctrl_joint_pos + arm_lock_rad on the robot was MEASURED "
        "free at inference on three policies (99.1 % against a 99.5 % free control). Deploy with "
        "arm_lock_rad = zeros(4), i.e. the DEFAULT pose. Do NOT lock them mirrored-forward: that "
        "costs ~4 points and loses worst at high dv. The OBSERVATION must still report the arms' "
        "actual angles; only the TARGET is overridden."
    )
    command_rule = (
        "The Stand task pins commands to (0, 0, 0) -- command_lin_vel_{x,y}_range and "
        "command_ang_vel_z_range are all (0.0, 0.0). Publish three zeros. This policy does not "
        "walk; it stands and catches itself."
    )

    bundle = dict(
        # identity
        task=args_cli.task,
        env_cfg_class=type(cfg).__name__,
        checkpoint=str(ckpt),
        checkpoint_iteration=(it if it is not None else -1),
        push_scale_pinned=float(ceiling),
        transport_delay_range_ms=np.asarray(cfg.hifi.transport_delay_range_ms, dtype=np.float64),
        # the joint vector
        ctrl_joint_names=np.array(ctrl_names),
        leg_joint_names=np.array(list(LEG_JOINT_NAMES)),
        arm_joint_names=np.array(list(ARM_JOINT_NAMES)),
        arm_joint_indices=arm_idx,
        default_ctrl_joint_pos=default_pos,
        action_scale_vec=action_scale_vec,
        soft_joint_pos_limits=soft_limits,
        arm_lock_rad=(np.zeros(len(ARM_JOINT_NAMES), dtype=np.float64)
                      if arm_lock is None else np.asarray(arm_lock, dtype=np.float64)),
        # -- the bench, per controlled joint, in ctrl_joint_names order --------------------------
        # `bench_measured` is False for a joint with NO INSTRUMENTATION on the rig, which for a LEG
        # joint means exactly one thing: it has no potentiometer. The robot substitutes the command
        # chain for those, and the deployed controller has to rate-limit that substitute or it
        # reports joint velocities the servo cannot physically produce (measured 2026-08-10:
        # 33.4 rad/s p99 on `rb_servo_r_hip` against this table's 6.560). Shipping the flag and the
        # speed together means the on-robot side never has to hardcode either.
        bench_measured=np.array([bool(bench_sysid.BENCH[n].measured) for n in ctrl_names]),
        bench_loaded_speed_rad_s=np.array(
            [float(bench_sysid.BENCH[n].loaded_speed_rad_s) for n in ctrl_names], dtype=np.float64
        ),
        bench_dead_time_s=np.array(
            [float(bench_sysid.BENCH[n].dead_time_s) for n in ctrl_names], dtype=np.float64
        ),
        open_loop_rule=(
            "A LEG joint with bench_measured == False has no potentiometer: the robot reports its "
            "COMMAND in place of a measurement, and the naive velocity substitute "
            "(cmd - prev_cmd)/dt has no rate limit at all. Feed the command through a follower "
            "slew-limited to that joint's bench_loaded_speed_rad_s and difference THAT instead. "
            "Dead time is shipped for completeness and is deliberately NOT applied in the first "
            "cut -- the measured violation is a slew violation."
        ),
        # the loop
        policy_dt_s=float(u.step_dt),
        physics_dt_s=float(u.physics_dt),
        decimation=int(cfg.decimation),
        ema_alpha=float(cfg.ema_alpha),
        # the observation
        obs_dim=frame_dim,
        gait_clock_period_s=float(getattr(cfg, "gait_clock_period_s", 0.0) or 0.0),
        # Track 4 smooth (2026-11-16): the runner must clip the action and zero the clock when standing
        action_clip=float(getattr(cfg, "action_clip", 0.0) or 0.0),
        stand_clock_zero=bool(getattr(cfg, "stand_clock_zero", False)),
        history_len=hist_len,
        net_input_dim=int(obs_np.shape[1]),
        action_dim=int(cfg.action_space),
        obs_names=np.array(obs_names),
        obs_dims=obs_dims,
        obs_descriptions=np.array([d for _, _, d in layout]),
        # sensor ranges the sim modelled, so the robot can assert its own match
        imu_accel_clip=float(cfg.imu_accel_clip),
        imu_gyro_clip_torso=float(cfg.imu_gyro_clip_torso),
        imu_gyro_clip_foot=float(cfg.imu_gyro_clip_foot),
        imu_lowpass_hz=float(cfg.imu_lowpass_hz),
        # rules, spelled out because a number without its rule is how Track 1's bundle got misread
        target_rule=target_rule,
        obs_rule=obs_rule,
        arm_lock_rule=arm_lock_rule,
        command_rule=command_rule,
        ema_rule=(
            "The sim runs q_cmd(t) = ema_alpha*q_cmd(t-1) + (1-ema_alpha)*delayed_target at the "
            "PHYSICS rate (1 kHz), i.e. 10 substeps per policy step, and the servo model sits "
            "downstream of that. On the robot the servo IS the filter -- do not add a second EMA "
            "in the host loop unless you have measured that it is missing."
        ),
    )
    npz_path = outdir / "deploy_ref_track2.npz"
    np.savez(npz_path, **bundle)
    # obs AND the actions the PyTorch policy gave for them. The pair is what lets the ROBOT prove
    # its own onnxruntime reproduces this machine (`pi5_run.py --parity`); obs alone only supports
    # a self-consistency check, which would pass even if the board's runtime were wrong.
    np.save(outdir / "obs_sample.npy", obs_np)
    np.save(outdir / "act_sample.npy", act_np)
    if hist_len > 0:  # per-step frames too, so the board can rebuild the window itself and compare
        np.save(outdir / "frame_sample.npy", np.concatenate(frame_buf, axis=0).astype(np.float32))

    def _jsonable(v):
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, (np.floating, np.integer)):
            return v.item()
        return v

    readable = {k: _jsonable(v) for k, v in bundle.items()}
    readable["onnx_parity"] = parity
    readable["obs_sample_shape"] = list(obs_np.shape)
    (outdir / "deploy_contract.json").write_text(json.dumps(readable, indent=2, ensure_ascii=False))

    print(f"[EXPORT] wrote {npz_path}")
    print(f"[EXPORT] wrote {outdir / 'deploy_contract.json'}")
    print(f"[EXPORT] wrote {outdir / 'obs_sample.npy'}  {obs_np.shape}")
    print("[EXPORT] --- the contract, for the person wiring the robot ---")
    for i, n in enumerate(ctrl_names):
        lo, hi = soft_limits[i]
        print(f"  ch{i:2d}  {n:24s} default {default_pos[i]:+.4f}  scale {action_scale_vec[i]:.3f}"
              f"  limits [{lo:+.3f}, {hi:+.3f}]")
    off = 0
    for n, d, _ in layout:
        print(f"  obs[{off:2d}:{off + d:2d}]  {n}")
        off += d

    env.close()
    return 0


if __name__ == "__main__":
    code = main()
    simulation_app.close()
    raise SystemExit(code)
