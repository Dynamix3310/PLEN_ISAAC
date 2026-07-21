#!/usr/bin/env python3
"""Reference on-robot controller for the PLEN champion policy (Raspberry Pi 5 / 4B).

This is the whole control loop EXCEPT the two hardware-specific halves, which are isolated in
`RobotIO` -- `read_sensors()` and `write_joint_commands()`. Everything the policy needs around them
(frame assembly, history window, gait clock, stand deadband, residual reconstruction, EMA servo
chain) is implemented here and driven entirely by the constants in `deploy_ref.npz`, so it cannot
drift away from the trained behaviour.

Run the self-test FIRST, on the board, with the robot unpowered:

    python3 pi5_run.py --dry-run --duration 20 --model policy_fp16.onnx

It substitutes a fake IMU/encoder source, prints achieved loop rate, inference latency percentiles
and the servo-command range, and never touches hardware. Only once those numbers look right do you
implement `RobotIO` for your servo board and drop `--dry-run`.

Install on Raspberry Pi OS (64-bit REQUIRED -- there are no 32-bit onnxruntime wheels):

    sudo apt install python3-pip
    pip3 install onnxruntime numpy

Model choice: `policy_fp16.onnx` on a Pi 5 (Cortex-A76 has native FP16 arithmetic),
`policy_fp32.onnx` on a Pi 4B (Cortex-A72 does not). See README.md.
"""

from __future__ import annotations

import argparse
import math
import statistics
import time

import numpy as np
import onnxruntime as ort


class RobotIO:
    """Hardware boundary. Implement these two methods for your servo board and IMUs.

    Units and frames must match the simulator exactly -- see `frame_units` in deploy_ref.npz.
    Getting a sign or a frame wrong here is the single most likely cause of a policy that walked
    in sim and falls over on the robot.
    """

    def __init__(self, joint_names: list[str]):
        self.joint_names = joint_names  # servo channel order MUST follow this list

    def read_sensors(self) -> dict:
        """Return one sensor snapshot:

        joint_pos      (12,) rad, ABSOLUTE joint angles in `joint_names` order
        joint_vel      (12,) rad/s
        torso_acc      (3,)  m/s^2, torso IMU body frame
        torso_gyro     (3,)  rad/s, torso IMU body frame
        torso_gravity  (3,)  unit gravity vector expressed in the torso frame
        l_foot_acc / l_foot_gyro / r_foot_acc / r_foot_gyro  (3,) each, same units, foot frames
        """
        raise NotImplementedError("implement read_sensors() for your hardware")

    def write_joint_commands(self, q_cmd: np.ndarray) -> None:
        """Send absolute joint angles (12,) in rad, `joint_names` order, to the servos."""
        raise NotImplementedError("implement write_joint_commands() for your hardware")


class _FakeIO(RobotIO):
    """--dry-run stand-in: plausible-magnitude sensor data, no hardware access."""

    def __init__(self, joint_names, default_pos):
        super().__init__(joint_names)
        self._default = default_pos
        self._t = 0.0
        self._last_cmd = default_pos.copy()

    def read_sensors(self) -> dict:
        self._t += 0.01
        w = 2.0 * math.pi * self._t / 1.58
        return {
            "joint_pos": self._default + 0.2 * math.sin(w) * np.ones(12, dtype=np.float32),
            "joint_vel": (0.2 * 2 * math.pi / 1.58 * math.cos(w) * np.ones(12)).astype(np.float32),
            "torso_acc": np.array([0.0, 0.0, 9.81], dtype=np.float32),
            "torso_gyro": np.zeros(3, dtype=np.float32),
            "torso_gravity": np.array([0.0, 0.0, -1.0], dtype=np.float32),
            "l_foot_acc": np.array([0.0, 0.0, 9.81], dtype=np.float32),
            "l_foot_gyro": np.zeros(3, dtype=np.float32),
            "r_foot_acc": np.array([0.0, 0.0, 9.81], dtype=np.float32),
            "r_foot_gyro": np.zeros(3, dtype=np.float32),
        }

    def write_joint_commands(self, q_cmd: np.ndarray) -> None:
        self._last_cmd = q_cmd


class PlenController:
    """Policy + everything around it. Hardware-free and unit-testable."""

    def __init__(self, model_path: str, ref_path: str, threads: int = 2, ema_substeps: int = 10):
        d = np.load(ref_path, allow_pickle=True)
        self.ref_table = d["ref_table"].astype(np.float32)  # (n_samples, 12) unscaled offsets
        self.joint_names = [str(s) for s in d["leg_joint_names"]]
        self.default_pos = d["default_leg_joint_pos"].astype(np.float32)
        self.policy_dt = float(d["policy_dt_s"])
        self.cycle_time = float(d["gait_cycle_time_s"])
        self.action_scale = float(d["action_scale"])
        self.full_speed = float(d["imitation_full_speed"])
        self.amp_ramp_s = float(d["ref_amp_ramp_s"])
        self.residual = bool(d["residual_mode"])
        self.ema_alpha = float(d["ema_alpha"])
        self.dead_lin = float(d["stand_cmd_deadband_lin"])
        self.dead_ang = float(d["stand_cmd_deadband_ang"])
        self.history_len = int(d["student_history_len"])
        self.frame_dim = int(d["frame_dim"])
        self.ema_substeps = ema_substeps

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(model_path, opts, providers=["CPUExecutionProvider"])
        inp = self.sess.get_inputs()[0]
        self.input_name = inp.name
        self.input_dtype = np.float16 if inp.type == "tensor(float16)" else np.float32
        expected = self.history_len * self.frame_dim
        if inp.shape[-1] != expected:
            raise ValueError(f"model expects {inp.shape[-1]} inputs, bundle says {expected}")

        # boot state: history zero-filled, clock at 0, servo chain holding the default pose
        self.history = np.zeros((self.history_len, self.frame_dim), dtype=np.float32)
        self.prev_action = np.zeros(12, dtype=np.float32)
        self.phase = 0.0
        self.walk_time = 0.0  # seconds since the last stand->walk transition (drives the amp ramp)
        self.standing = True
        self.q_cmd = self.default_pos.copy()

    def _sample_ref(self, phase: float) -> np.ndarray:
        """Linear interpolation into the reference table, wrapping at the cycle boundary."""
        n = len(self.ref_table)
        x = (phase % 1.0) * n
        i0 = int(x) % n
        i1 = (i0 + 1) % n
        w = x - int(x)
        return (1.0 - w) * self.ref_table[i0] + w * self.ref_table[i1]

    def step(self, sensors: dict, command: np.ndarray) -> np.ndarray:
        """One 100 Hz policy step. Returns the absolute joint targets (12,) to send to the servos."""
        cmd = np.asarray(command, dtype=np.float32)
        standing = abs(cmd[0]) < self.dead_lin and abs(cmd[1]) < self.dead_lin and abs(cmd[2]) < self.dead_ang
        if standing:
            # freeze the clock; (0,0) is the stand signature the policy was trained on
            self.walk_time = 0.0
            clock = np.zeros(2, dtype=np.float32)
        else:
            if self.standing:
                self.walk_time = 0.0  # re-ramp the reference amplitude on every stand->walk edge
            self.phase = (self.phase + self.policy_dt / self.cycle_time) % 1.0
            clock = np.array(
                [math.sin(2.0 * math.pi * self.phase), math.cos(2.0 * math.pi * self.phase)], dtype=np.float32
            )
            self.walk_time += self.policy_dt
        self.standing = standing

        # -- assemble the 62-dim frame, in deploy_ref.npz's `frame_layout` order --
        frame = np.concatenate(
            (
                cmd,
                clock,
                sensors["torso_acc"],
                sensors["torso_gyro"],
                sensors["torso_gravity"],
                sensors["joint_pos"] - self.default_pos,  # RELATIVE to default, not absolute
                sensors["joint_vel"],
                self.prev_action,
                sensors["l_foot_acc"],
                sensors["l_foot_gyro"],
                sensors["r_foot_acc"],
                sensors["r_foot_gyro"],
            )
        ).astype(np.float32)
        if frame.shape[0] != self.frame_dim:
            raise ValueError(f"assembled frame is {frame.shape[0]}, expected {self.frame_dim}")

        # newest frame LAST
        self.history[:-1] = self.history[1:]
        self.history[-1] = frame

        x = self.history.reshape(1, -1).astype(self.input_dtype)
        action = self.sess.run(None, {self.input_name: x})[0][0].astype(np.float32)
        self.prev_action = action

        # -- residual reconstruction: the network only supplies a correction --
        amp = 0.0 if standing else min(abs(float(cmd[0])) / self.full_speed, 1.0)
        amp_eff = amp * min(self.walk_time / self.amp_ramp_s, 1.0) if self.amp_ramp_s > 0 else amp
        target = self.default_pos + self.action_scale * action
        if self.residual:
            target = target + amp_eff * self._sample_ref(self.phase)
        return target

    def servo_substeps(self, target: np.ndarray) -> np.ndarray:
        """EMA servo chain, matching the trained command path.

        In sim this ran at 1 kHz (10 substeps per policy step). Run it at whatever rate your servo
        bus sustains, but keep substeps-per-policy-step at 10 or the effective smoothing changes.
        """
        for _ in range(self.ema_substeps):
            self.q_cmd = self.ema_alpha * self.q_cmd + (1.0 - self.ema_alpha) * target
        return self.q_cmd


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="policy_fp16.onnx", help="fp16 on Pi 5, fp32 on Pi 4B")
    p.add_argument("--ref", default="deploy_ref.npz")
    p.add_argument("--threads", type=int, default=2, help="onnxruntime intra-op threads")
    p.add_argument("--cmd_vx", type=float, default=0.04, help="forward command m/s (0 = stand)")
    p.add_argument("--duration", type=float, default=10.0, help="seconds to run")
    p.add_argument("--dry-run", action="store_true", help="fake sensors, no hardware writes")
    p.add_argument("--clip_rad", type=float, default=1.6, help="safety clamp around the default pose")
    args = p.parse_args()

    ctrl = PlenController(args.model, args.ref, threads=args.threads)
    if args.dry_run:
        io = _FakeIO(ctrl.joint_names, ctrl.default_pos)
    else:
        io = RobotIO(ctrl.joint_names)  # implement it, then this line starts moving real servos
        print("[WARN] live mode: servos will move. Robot should be suspended for the first run.")

    command = np.array([args.cmd_vx, 0.0, 0.0], dtype=np.float32)
    n_steps = int(args.duration / ctrl.policy_dt)
    infer_ms, loop_ms = [], []
    t_next = time.perf_counter()
    print(f"[INFO] {args.model}: {n_steps} steps at {1 / ctrl.policy_dt:.0f} Hz, cmd_vx={args.cmd_vx} m/s")

    for _ in range(n_steps):
        t0 = time.perf_counter()
        sensors = io.read_sensors()
        t1 = time.perf_counter()
        target = ctrl.step(sensors, command)
        t2 = time.perf_counter()
        target = np.clip(target, ctrl.default_pos - args.clip_rad, ctrl.default_pos + args.clip_rad)
        io.write_joint_commands(ctrl.servo_substeps(target))
        infer_ms.append((t2 - t1) * 1e3)
        loop_ms.append((time.perf_counter() - t0) * 1e3)

        t_next += ctrl.policy_dt
        slack = t_next - time.perf_counter()
        if slack > 0:
            time.sleep(slack)
        else:
            t_next = time.perf_counter()  # overran the period; resync instead of accumulating debt

    infer_ms.sort()
    loop_ms.sort()
    budget = ctrl.policy_dt * 1e3
    over = sum(1 for v in loop_ms if v > budget)
    print(f"inference   mean {statistics.fmean(infer_ms):.3f} ms  p50 {infer_ms[len(infer_ms) // 2]:.3f}"
          f"  p95 {infer_ms[int(0.95 * len(infer_ms))]:.3f}  max {infer_ms[-1]:.3f}")
    print(f"whole loop  mean {statistics.fmean(loop_ms):.3f} ms  p95 {loop_ms[int(0.95 * len(loop_ms))]:.3f}"
          f"  max {loop_ms[-1]:.3f}   budget {budget:.1f} ms, overruns {over}/{len(loop_ms)}")
    print(f"last servo command range: [{ctrl.q_cmd.min():.3f}, {ctrl.q_cmd.max():.3f}] rad")


if __name__ == "__main__":
    main()
