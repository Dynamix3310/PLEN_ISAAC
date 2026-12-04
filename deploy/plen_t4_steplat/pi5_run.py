#!/usr/bin/env python3
"""ON-ROBOT CONTROLLER FOR THE TRACK 4 **TCN WALKER** (2026-11-16; copy of the Track 3 runner + gait clock).

TRACK 4 DELTA: the frame ends with `gait_clock` = (sin, cos)(2*pi*phase). `phase` starts at 0 and
advances by policy_dt / gait_clock_period_s each step BEFORE the frame is built (the sim's order).
The app already snapshots/restores `phase` around its warm-up. Arms: the sim drove them, the MCU
still parks them at default -- a known mismatch for this first hardware run.

ORIGINAL HEADER (Track 3 TCN student, symmetric, arms locked; 2026-11-10):

Derived from the wide19 bundle's runner. The ONE structural change: the network eats a HISTORY
WINDOW, flatten(window[history_len, obs_dim]) with the newest frame LAST, zero-filled on boot --
exactly what `plen_track2_env.py` builds (zeroed in `_reset_idx`, rolled and appended in
`_get_observations`). Everything below about joint order, arm lock and clamping is unchanged.
A bundle WITHOUT `history_len` (or with 0) still runs single-frame, so this file is a superset.

The window lives inside `history` (flat), so the app's warm-up snapshot/restore
(`snap = ctrl.history.copy(); ...; ctrl.history[:] = snap`) also restores the window to zeros
after the three throwaway inferences. Do not rebind any of the views.

ORIGINAL HEADER (wide19 single-frame runner) FOLLOWS.

The filename is `pi5_run.py` because `t10_walk_app/python/main.py` hardcodes it (`_find_champion`
looks for `pi5_run.py`, and the loader asks for `deploy_ref.npz` next to it). Keeping those two
names lets the ENTIRE board-side app stay byte-identical: point `PLEN_CHAMPION_DIR` at this
directory and the same 100 Hz loop, the same watchdog, the same calibration and the same MCU
sketch drive a completely different policy. Nothing about the transport, the enable gating or the
servo path changes, so none of it has to be re-qualified. The directory name carries the identity.

WHAT IS DIFFERENT FROM TRACK 1, and every one of these is load-bearing:

  * **16 joints, not 12.** Track 2 controls the four arm joints as well. The two elbows are
    `type="fixed"` in the robot model -- physically present, unwired, immobile -- so 16 is the whole
    machine, and it maps exactly onto the PCA9685's 16 channels.
  * **The arms are LOCKED at the default pose and the MCU already does it.** The sketch parks all
    16 channels at `DEFAULT_DEG` and `t10_targets` only ever updates the twelve leg channels, so
    the arm lock is the firmware's existing behaviour, not something to add. Locking at default was
    MEASURED free at inference on three policies (99.1 % survival against a 99.5 % free control);
    locking them mirrored-forward costs ~4 points. This controller therefore reports the arms to
    the policy as sitting at the lock, and discards the four arm actions.
  * **No gait clock, no reference table, no history window.** Track 1's student ate 50 frames of
    62; this policy eats ONE frame of 72 and authors the whole joint target itself:
    `target = default + action_scale * action`. Stage A2 deleted the reference layer outright.
  * **The observation is in TRACK 2's joint order** (right leg, left leg, arms), while
    `BridgeRobotIO` speaks Track 1's interleaved order. The permutation is done HERE, derived by
    NAME from the bundle, and `joint_names` deliberately reports Track 1's order so the app's
    ordering assertion still means what it meant.
  * **The policy output is unbounded and it is not small.** There is no `clip_actions` anywhere in
    the training config and the trained policy reaches |action| = 8.5, i.e. 2.1 rad of commanded
    offset through a 0.25 scale. In simulation PhysX's joint limits absorbed that; on the robot
    NOTHING does unless this file clamps it. Every target is clamped to the bundle's
    `soft_joint_pos_limits`, which are the exact limits the policy was trained against -- not the
    robot's measured range of motion, because reproducing training means reproducing its walls.

Offline self-test, on the board, with the SERVO POWER OFF:

    python3 pi5_run.py --dry-run --duration 20

and, if `obs_sample.npy` / `act_sample.npy` shipped with the bundle, the parity check that proves
this board's onnxruntime reproduces the machine the policy was exported on:

    python3 pi5_run.py --parity
"""

from __future__ import annotations

import argparse
import math
import os
import statistics
import time

import numpy as np
import onnxruntime as ort

# -- SWEEP MODE: a diagnostic that replaces the policy, not a control mode -----------------------
#
# Set `PLEN_SWEEP_DEG` to a non-zero amplitude and `step()` stops running the network and instead
# swings every LEG joint through `default +- amplitude` as one synchronised sinusoid. The command
# path is otherwise untouched -- same 100 Hz, same clamp, same EMA, same watchdog -- so the servos
# see exactly what they see under the policy.
#
# It exists to answer a specific question (2026-08-11, the operator's): the potentiometer wipers on
# this robot are TAPPED OUT of the servos for external readout, and if that tap disturbs a servo's
# own feedback divider then the servo will hunt. Under the policy every joint is moving for its own
# reasons and hunting cannot be separated from control. Under one known smooth sinusoid it can: fit
# the commanded waveform and look at what is left.
#
# ARMED BY A FILE, not by an environment variable: the app runs inside a container and an env var
# set in an SSH session never reaches it. Drop `sweep.json` next to this file --
#
#   {"deg": 15.0, "hz": 0.25}
#
# -- restart the app, and it sweeps. DELETE the file and restart to go back to the policy. The
# environment variables still work for the offline self-test, where there is no container.
#
# Arms are NOT swept: they are locked at the default pose and the MCU holds them there.
# An optional "joints" list restricts the sweep to those joints by NAME. Its purpose is the
# tapped-versus-untapped comparison: `rb_servo_r_hip` and `lb_servo_l_hip` are the only two joints
# on this robot with NO potentiometer wire tapped out of the servo, so sweeping only those two and
# watching the foot IMUs asks whether the jerking needs a tap to happen at all.
def _sweep_cfg() -> tuple[float, float, list]:
    import json as _json
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sweep.json")
    if os.path.exists(p):
        try:
            with open(p) as fh:
                d = _json.load(fh)
            return float(d.get("deg", 0.0)), float(d.get("hz", 0.25)), list(d.get("joints", []))
        except Exception as exc:  # noqa: BLE001
            print(f"[pi5_run] sweep.json unreadable ({exc}); ignoring it", flush=True)
    return (float(os.environ.get("PLEN_SWEEP_DEG", "0") or 0),
            float(os.environ.get("PLEN_SWEEP_HZ", "0.25") or 0.25), [])


SWEEP_DEG, SWEEP_HZ, SWEEP_JOINTS = _sweep_cfg()

# The joint order `BridgeRobotIO` hands to `read_sensors()` and expects back from
# `write_joint_commands()`. It is Track 1's policy order (left/right interleaved) and it is also
# the order the app asserts against, so it must be reproduced here EXACTLY. The permutation onto
# Track 2's order is derived from this list and the bundle's own names -- never hardcoded twice.
IO_JOINT_NAMES = [
    "lb_servo_l_hip", "rb_servo_r_hip", "l_hip_l_thigh", "r_hip_r_thigh",
    "l_thigh_l_knee", "r_thigh_r_knee", "l_knee_l_shin", "r_knee_r_shin",
    "l_shin_l_ankle", "r_shin_r_ankle", "l_ankle_l_foot", "r_ankle_r_foot",
]

N_LEG = 12
# Arm joints in PCA9685 channel order CH12-15 (by URDF inspection: torso_*_shoulder = fore-aft
# swing, *_shoulder_*s_servo = raise). The sketch reads t10_targets elements 12-15 in this order.
ARM_CH_ORDER = ["torso_r_shoulder", "torso_l_shoulder", "r_shoulder_rs_servo", "l_shoulder_ls_servo"]
ARM_SLEW_RAD_S = 6.560   # MG90S loaded speed, the same bench row the hip-yaw follower uses
ARM_OFF_MAX_DEG = 30     # mirror of the sketch's ARM_OFF_MAX_DEG


class RobotIO:
    """Hardware boundary -- identical contract to Track 1's, so `BridgeRobotIO` satisfies it as-is.

    read_sensors() returns, all in `IO_JOINT_NAMES` order and SI units:
        joint_pos (12,) rad ABSOLUTE, joint_vel (12,) rad/s,
        torso_acc/torso_gyro/torso_gravity (3,), l_foot_acc/l_foot_gyro/r_foot_acc/r_foot_gyro (3,)
    write_joint_commands(q) takes absolute radians (12,) in `IO_JOINT_NAMES` order.
    """

    def __init__(self, joint_names: list[str]):
        self.joint_names = joint_names

    def read_sensors(self) -> dict:
        raise NotImplementedError("implement read_sensors() for your hardware")

    def write_joint_commands(self, q_cmd: np.ndarray) -> None:
        raise NotImplementedError("implement write_joint_commands() for your hardware")


class _FakeIO(RobotIO):
    """--dry-run stand-in. Deliberately NOT a walking gait: this policy stands, so the fake data is
    a slow sway about the default pose plus a level gravity vector."""

    def __init__(self, joint_names):
        super().__init__(joint_names)
        self._t = 0.0
        self._rng = np.random.default_rng(0)
        self.last_cmd = np.zeros(N_LEG, dtype=np.float32)

    def read_sensors(self) -> dict:
        self._t += 0.01
        sway = 0.05 * np.sin(2.0 * np.pi * self._t / 3.0)
        # A real accelerometer is never still to the last bit, and `check_imu_alive` relies on
        # exactly that. A noiseless fake would trip the frozen-IMU watchdog after one second and
        # the dry run would "fail" on the one thing it is not testing.
        def acc():
            return (np.array([0.0, 0.0, 9.80665]) + self._rng.normal(0.0, 0.02, 3)).astype(np.float32)

        return {
            "joint_pos": (sway * np.ones(N_LEG)).astype(np.float32),
            "joint_vel": np.zeros(N_LEG, dtype=np.float32),
            "torso_acc": acc(),
            "torso_gyro": np.zeros(3, dtype=np.float32),
            "torso_gravity": np.array([0.0, 0.0, -1.0], dtype=np.float32),
            "l_foot_acc": acc(),
            "l_foot_gyro": np.zeros(3, dtype=np.float32),
            "r_foot_acc": acc(),
            "r_foot_gyro": np.zeros(3, dtype=np.float32),
        }

    def write_joint_commands(self, q_cmd: np.ndarray) -> None:
        self.last_cmd = np.asarray(q_cmd, dtype=np.float32)


class PlenController:
    """Policy plus everything around it. Hardware-free, and every constant comes from the bundle.

    The attribute surface is deliberately the same as Track 1's `pi5_run.PlenController`, including
    `history` and `phase`, which this policy does not have: the app snapshots and restores both
    around its pre-enable warm-up. They are inert here, and they are kept so that the app's warm-up
    -- which exists because onnxruntime's first inference used to blow the MCU's watchdog window --
    keeps working without an edit to a file that has been qualified on hardware.
    """

    def __init__(self, model_path: str, ref_path: str, threads: int = 2, ema_substeps: int = 10):
        d = np.load(ref_path, allow_pickle=True)
        self.task = str(d["task"])
        self.checkpoint = str(d["checkpoint"])
        self.ctrl_names = [str(s) for s in d["ctrl_joint_names"]]
        self.leg_names = [str(s) for s in d["leg_joint_names"]]
        self.arm_names = [str(s) for s in d["arm_joint_names"]]
        self.arm_idx = np.asarray(d["arm_joint_indices"], dtype=np.int64)
        self.default16 = d["default_ctrl_joint_pos"].astype(np.float32)
        self.scale16 = d["action_scale_vec"].astype(np.float32)
        self.limits16 = d["soft_joint_pos_limits"].astype(np.float32)
        self.arm_lock = d["arm_lock_rad"].astype(np.float32)
        self.policy_dt = float(d["policy_dt_s"])
        self.ema_alpha = float(d["ema_alpha"])
        self.obs_dim = int(d["obs_dim"])
        self.action_dim = int(d["action_dim"])
        self.obs_names = [str(s) for s in d["obs_names"]]
        self.obs_dims = np.asarray(d["obs_dims"], dtype=np.int64)
        self.history_len = int(d["history_len"]) if "history_len" in d.files else 0
        self.net_input_dim = self.obs_dim * max(1, self.history_len)
        self.ema_substeps = ema_substeps

        # -- the two joints the robot cannot measure, and the reason this class rate-limits them --
        #
        # A LEG joint flagged `bench_measured == False` has no potentiometer. `BridgeRobotIO`
        # substitutes the command chain for those: `pos = last command`, `vel = (cmd - prev)/dt`.
        # The position substitute is fine. The VELOCITY substitute is the derivative of a command
        # with no rate limit on it, and on 2026-08-10 it read **33.4 and 20.3 rad/s p99** while the
        # robot stood -- against a bench loaded speed of 6.560 rad/s. The robot was reporting its
        # hip yaws moving 5.1x faster than the servo can physically move, 11-14x outside anything
        # the policy saw in training, into a standing controller whose commands jitter BY DESIGN
        # (it trims balance every step). Track 1 validated this substitution for a WALKING policy,
        # whose commands are smooth and whose derivative is therefore honest.
        #
        # The fix is to make the substitute obey the servo: run the command through a follower that
        # cannot slew faster than the bench says, and difference THAT. Dead time
        # (`bench_dead_time_s`, 0.0386 s here) is deliberately not modelled -- the measured
        # violation is a slew violation, and a wrong dead time would be a new unmeasured error.
        if "bench_measured" in d.files:
            measured = np.asarray(d["bench_measured"], dtype=bool)
            self.ol_idx = np.array(
                [i for i in range(N_LEG) if not measured[i]], dtype=np.int64
            )
            self.ol_slew = np.asarray(d["bench_loaded_speed_rad_s"], dtype=np.float32)[self.ol_idx]
        else:
            # Older bundle: fall back to the two hip yaws by name and the median bench row they
            # both carry. Kept so a bundle exported before 2026-08-11 still runs.
            self.ol_idx = np.array(
                [i for i, n in enumerate(self.ctrl_names[:N_LEG]) if n.endswith("_hip")],
                dtype=np.int64,
            )
            self.ol_slew = np.full(len(self.ol_idx), 6.560, dtype=np.float32)
        _here = os.path.dirname(os.path.abspath(__file__))
        # ADDITIVE 2026-11-22: NOPOT. Every leg joint uses the slew-limited follower instead of its
        # potentiometer, so the board can run with ovs=0 -- measured 2026-08-12: scanning the wipers
        # is itself what shakes the tapped servos (3.5x less shake with ovs=0). Track 3's nopot
        # bundle walks/stands this way. Opt-in: PLEN_T4_NOPOT=1 or a file named NOPOT here.
        _nopot_default = "1" if os.path.exists(os.path.join(_here, "NOPOT")) else "0"
        self.nopot = os.environ.get("PLEN_T4_NOPOT", _nopot_default) == "1"
        if self.nopot:
            self.ol_idx = np.arange(N_LEG, dtype=np.int64)
            self.ol_slew = (np.asarray(d["bench_loaded_speed_rad_s"], dtype=np.float32)[:N_LEG]
                            if "bench_loaded_speed_rad_s" in d.files
                            else np.full(N_LEG, 6.560, dtype=np.float32))
        # ADDITIVE 2026-11-22: drive the arms (operator: all four servo signs +1, firmware takes
        # 16-element t10_targets frames). Opt-in so old firmware/bundles keep the lock: set
        # PLEN_T4_ARMS=1, or ship a file named ARMS_ON next to this script (the app's container does
        # not forward environment variables). The arms have no potentiometer, so they join the
        # slew-limited open-loop follower exactly like the hip yaws -- its state lives in `history`,
        # which keeps the app's warm-up snapshot/restore honest for them too.
        _arms_default = "1" if os.path.exists(os.path.join(_here, "ARMS_ON")) else "0"
        self.arms_on = os.environ.get("PLEN_T4_ARMS", _arms_default) == "1"
        # ADDITIVE 2026-11-23: LFOOT_FAKE. The left-foot MPU6050's accelerometer died (reads ~76 m/s^2
        # on x at rest, beyond its +-2 g range). Feed the policy a flat, still left foot instead:
        # acc (0, 0, 9.81) + N(0, 0.05), gyro N(0, 0.01). Sim trains frozen/noisy foot IMUs, so a quiet
        # constant is in distribution; the tiny noise keeps the frozen-IMU guard from tripping on it.
        # Opt-in: PLEN_T4_LFOOT_FAKE=1 or a file named LFOOT_FAKE here.
        _lfake_default = "1" if os.path.exists(os.path.join(_here, "LFOOT_FAKE")) else "0"
        self.lfoot_fake = os.environ.get("PLEN_T4_LFOOT_FAKE", _lfake_default) == "1"
        self._lfake_rng = np.random.default_rng(0)
        # 2026-11-23: RFOOT_FAKE, same for the right foot -- A/B test of whether the real feet's
        # rail-hitting gyro bursts (never seen in sim) feed back through the policy into the shake.
        _rfake_default = "1" if os.path.exists(os.path.join(_here, "RFOOT_FAKE")) else "0"
        self.rfoot_fake = os.environ.get("PLEN_T4_RFOOT_FAKE", _rfake_default) == "1"
        # 2026-11-26 FOOT_AUTOFAKE: use the REAL foot IMUs, but if one freezes mid-run (the left
        # MPU6050 does, ~30 s into walking) switch THAT foot to the flat+still fake instead of
        # stopping the policy. Opt-in: a file named FOOT_AUTOFAKE here or PLEN_T4_FOOT_AUTOFAKE=1.
        _af_default = "1" if os.path.exists(os.path.join(_here, "FOOT_AUTOFAKE")) else "0"
        self.foot_autofake = os.environ.get("PLEN_T4_FOOT_AUTOFAKE", _af_default) == "1"
        self.arm_ch_idx = np.array([self.ctrl_names.index(n) for n in ARM_CH_ORDER], dtype=np.int64)
        self.arm_cmd_deg = None    # CH12-15 whole-degree offsets for main.py; None = parked
        if self.arms_on:
            self.ol_idx = np.concatenate([self.ol_idx, self.arm_ch_idx]).astype(np.int64)
            self.ol_slew = np.concatenate(
                [self.ol_slew, np.full(len(self.arm_ch_idx), ARM_SLEW_RAD_S, dtype=np.float32)]
            ).astype(np.float32)
        self.ol_names = [self.ctrl_names[i] for i in self.ol_idx]

        if len(self.ctrl_names) != self.action_dim or self.action_dim != 16:
            raise ValueError(f"bundle says {self.action_dim} actions over {len(self.ctrl_names)} joints; expected 16")
        if self.leg_names != self.ctrl_names[:N_LEG]:
            raise ValueError("bundle's leg joints are not the first 12 of ctrl_joint_names")
        if sorted(self.leg_names) != sorted(IO_JOINT_NAMES):
            raise ValueError(f"bundle legs {self.leg_names} are not the twelve this robot is wired for")

        # -- the two permutations, derived by NAME so a reordering upstream cannot silently rotate
        #    the robot's legs. `t2_from_io` gathers sensor readings into Track 2 order;
        #    `io_from_t2` scatters targets back into the order BridgeRobotIO writes.
        self.t2_from_io = np.array([IO_JOINT_NAMES.index(n) for n in self.leg_names], dtype=np.int64)
        self.io_from_t2 = np.array([self.leg_names.index(n) for n in IO_JOINT_NAMES], dtype=np.int64)

        # The app checks `joint_names` against its own table and `default_pos` for a non-zero pose;
        # both are expressed at the IO boundary, which is Track 1's order.
        self.joint_names = list(IO_JOINT_NAMES)
        self.default_pos = self.default16[:N_LEG][self.io_from_t2].copy()

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(model_path, opts, providers=["CPUExecutionProvider"])
        inp = self.sess.get_inputs()[0]
        self.input_name = inp.name
        self.input_dtype = np.float16 if inp.type == "tensor(float16)" else np.float32
        if int(inp.shape[-1]) != self.net_input_dim:
            raise ValueError(f"model takes {inp.shape[-1]} inputs, bundle says "
                             f"{self.history_len} x {self.obs_dim} = {self.net_input_dim}")
        if int(self.obs_dims.sum()) != self.obs_dim:
            raise ValueError("bundle's obs_dims do not sum to obs_dim")

        # boot state.
        #
        # `history` is the app's warm-up snapshot slot, and it is NOT inert here: it is the storage
        # `prev_action` is a VIEW of. The app runs three throwaway inferences before it enables the
        # drivers (onnxruntime's first inference allocates its arenas, which used to blow the MCU's
        # 50 ms watchdog window), then restores `history` in place so the run begins from the
        # documented boot state. This policy's only carried state IS the previous action, so
        # backing it with `history` makes that existing restore do exactly the right thing without
        # a single edit to a `main.py` that has already been qualified on hardware. Write through
        # the view (`prev_action[:] = ...`); rebinding it would silently break the restore.
        # Three rows, because this controller now carries three pieces of state across a step and
        # the app restores `history` for all of them in one assignment: the previous action, and
        # the slew-limited follower's position and velocity for the un-instrumented joints.
        # FLAT: [prev_action | ol_pos | ol_vel | window(H x obs_dim)], every piece a VIEW.
        A = self.action_dim
        H = max(1, self.history_len)
        self.history = np.zeros(4 * A + H * self.obs_dim, dtype=np.float32)
        self.prev_action = self.history[0:A]
        self._ol_pos = self.history[A:2 * A]      # absolute rad; only `ol_idx` entries mean anything
        self._ol_vel = self.history[2 * A:3 * A]  # rad/s, bounded by `ol_slew` by construction
        # Track 4: the last SENT target, for the per-step slew limit (row 4 so the warm-up restore
        # resets it to the default pose together with everything else).
        self._sent16 = self.history[3 * A:4 * A]
        self.window = self.history[4 * A:].reshape(H, self.obs_dim)  # newest frame LAST
        self._ol_pos[:] = self.default16
        self._sent16[:] = self.default16
        # Max target change per policy step, rad. Sim check 2026-11-16 (scripts/t4_slew_eval.py, full
        # push): none 1.9 falls/env-min, 0.2 -> 2.8, 0.1 -> 4.1, 0.05 -> 7.4; walking kept in all.
        # PLEN_T4_SLEW=0 disables. The policy's `actions` observation stays the RAW output, as in sim.
        # Track 4 smooth bundles (2026-11-16) carry the two training-side changes in the contract:
        #   action_clip       the env clamped the action to +-action_clip BEFORE storing it, so the
        #                     `actions` observation and the target both use the clipped value.
        #   stand_clock_zero  stand episodes (all three commands exactly 0) saw a ZERO gait clock.
        # Older bundles lack both keys and keep their exact behaviour (no clip, live clock, slew 0.1).
        self.action_clip = float(d["action_clip"]) if "action_clip" in d.files else 0.0
        self.stand_clock_zero = bool(d["stand_clock_zero"]) if "stand_clock_zero" in d.files else False
        # A smooth bundle was trained WITHOUT a slew limit and its targets are already small, so the
        # limit defaults off for it (the limit itself cost falls in sim: 1.7 -> 5.0 falls/env-min).
        _slew_default = "0" if self.action_clip > 0.0 else "0.1"
        self.slew_rad = float(os.environ.get("PLEN_T4_SLEW", _slew_default))
        self.q_cmd = self.default_pos.copy()
        self.phase = 0.0        # Track 4 gait clock phase in [0, 1); inert when gait_period == 0
        self.gait_period = float(d["gait_clock_period_s"]) if "gait_clock_period_s" in d.files else 0.0
        # The slow walker saw periods drawn from 1.6-2.4 s each episode (it only observes the phase),
        # so the step period can be picked on the robot. Ignored for bundles without a gait clock.
        # A file named GAIT_PERIOD next to this script (one number, seconds) does the same for the
        # app, whose container does not forward environment variables. Stay inside 1.6-2.4.
        _pfile = os.path.join(os.path.dirname(os.path.abspath(__file__)), "GAIT_PERIOD")
        if self.gait_period > 0.0 and os.path.exists(_pfile):
            self.gait_period = float(open(_pfile).read().strip())
        if self.gait_period > 0.0 and os.environ.get("PLEN_T4_PERIOD"):
            self.gait_period = float(os.environ["PLEN_T4_PERIOD"])
        # Telemetry the app does not read but a person debugging on the bench will want.
        self.last_action = np.zeros(self.action_dim, dtype=np.float32)
        self.last_target16 = self.default16.copy()
        self.clamp_hits = np.zeros(self.action_dim, dtype=np.int64)
        self.steps = 0
        # frozen-IMU watchdog; see `check_imu_alive`. 100 steps = 1 s at the policy rate.
        self.imu_freeze_steps = 100
        self._imu_last = np.full((3, 3), np.nan, dtype=np.float32)
        self._imu_frozen = np.zeros(3, dtype=np.int64)
        # sweep diagnostic; see the module header. Zero amplitude = the policy runs as normal.
        self.sweep_deg = SWEEP_DEG
        self.sweep_hz = SWEEP_HZ
        self._sweep_t = 0.0
        self.sweep_cmd = 0.0
        if SWEEP_JOINTS:
            missing = [n for n in SWEEP_JOINTS if n not in self.ctrl_names[:N_LEG]]
            if missing:
                raise ValueError(f"sweep.json names joints that are not swept legs: {missing}")
            self.sweep_mask = np.zeros(N_LEG, dtype=bool)
            for n in SWEEP_JOINTS:
                self.sweep_mask[self.ctrl_names.index(n)] = True
        else:
            self.sweep_mask = np.ones(N_LEG, dtype=bool)
        # 2026-11-29 STEPLAT diagnostic (latency by step response). A file `steplat.json` next to this
        # script, e.g. {"deg": 3, "period_s": 1.0, "secs": 40, "joints": ["r_knee_r_shin"]}, turns the
        # policy OFF: default pose, and the listed joints toggle between default and default+deg every
        # period_s/2. Every step records host time, the offset sent and all three IMUs into
        # steplat_log.npz (rewritten every 100 steps). After `secs` it holds the default pose.
        self.steplat = None
        _sp = os.path.join(os.path.dirname(os.path.abspath(__file__)), "steplat.json")
        if os.path.exists(_sp):
            import json as _json
            with open(_sp) as fh:
                c = _json.load(fh)
            deg = float(min(5.0, max(0.0, abs(float(c.get("deg", 3.0))))))
            mask = np.zeros(N_LEG, dtype=bool)
            for n in c.get("joints", ["r_knee_r_shin"]):
                if n not in self.ctrl_names[:N_LEG]:
                    raise ValueError(f"steplat.json joint {n!r} is not a leg joint")
                mask[self.ctrl_names.index(n)] = True
            sign = float(c.get("sign", 1.0))
            self.steplat = dict(rad=math.radians(deg) * (1.0 if sign >= 0 else -1.0), half=max(1, int(round(float(c.get("period_s", 1.0)) * 50))),
                                n_end=int(round(float(c.get("secs", 40.0)) * 100)), mask=mask, rows=[],
                                out=os.path.join(os.path.dirname(os.path.abspath(__file__)), "steplat_log.npz"),
                                joints=list(c.get("joints", ["r_knee_r_shin"])), deg=deg)
            print(f"[pi5_run] *** STEPLAT MODE: {deg:.1f} deg square wave, period {c.get('period_s', 1.0)} s, "
                  f"{self.steplat['joints']}, {c.get('secs', 40)} s. THE POLICY IS NOT RUNNING. ***", flush=True)
        if self.sweep_deg > 0.0:
            which = ", ".join(SWEEP_JOINTS) if SWEEP_JOINTS else "all 12 legs"
            print(f"[pi5_run] *** SWEEP MODE: +-{self.sweep_deg:.1f} deg at {self.sweep_hz:.3f} Hz, "
                  f"{which}. THE POLICY IS NOT RUNNING. ***", flush=True)

    def check_imu_alive(self, sensors: dict) -> None:
        """Refuse to run on a FROZEN IMU, because nothing else on this robot will notice.

        2026-08-11: after a cold boot the left-foot MPU6050 came up answering on I2C but returning
        a constant. The MCU's per-IMU "responding" bit only means the device ACKs, so `blockers`
        read empty, the readiness check was all green, and the policy was fed a fixed
        `l_foot_acc = [9.964, 0.315, 9.261]` — six of its seventy-two observation slots were a lie
        for three separate recordings before anyone looked at the raw numbers. (The fix was
        `app stop` / `app start`, which makes the MCU re-run `setup()`.)

        A real accelerometer never repeats a float triple exactly: there is always a count of
        noise. So an EXACTLY identical reading held for a second is not a quiet robot, it is a dead
        sensor. Raising here is enough — the app's control thread catches whatever `step()` throws,
        stops the loop and shows the message.
        """
        cur = np.stack((sensors["torso_acc"], sensors["l_foot_acc"], sensors["r_foot_acc"])).astype(np.float32)
        same = np.all(cur == self._imu_last, axis=1)
        self._imu_frozen = np.where(same, self._imu_frozen + 1, 0)
        self._imu_last = cur
        bad = np.nonzero(self._imu_frozen > self.imu_freeze_steps)[0]
        if self.foot_autofake and len(bad):
            if 1 in bad and not self.lfoot_fake:
                self.lfoot_fake = True
                print("[pi5_run] l_foot IMU FROZEN -> switching left foot to fake (FOOT_AUTOFAKE)", flush=True)
            if 2 in bad and not self.rfoot_fake:
                self.rfoot_fake = True
                print("[pi5_run] r_foot IMU FROZEN -> switching right foot to fake (FOOT_AUTOFAKE)", flush=True)
            bad = bad[bad == 0]
        if len(bad):
            names = ("torso", "l_foot", "r_foot")
            which = ", ".join(f"{names[i]} (stuck at {np.round(cur[i], 3).tolist()})" for i in bad)
            raise RuntimeError(
                f"IMU FROZEN: {which} has not changed for {self.imu_freeze_steps} steps. "
                "The device is ACKing on I2C but not updating, which no readiness check sees. "
                "Remedy: `arduino-app-cli app stop` then `app start` so the MCU re-runs setup()."
            )

    def build_obs(self, sensors: dict, command: np.ndarray) -> np.ndarray:
        """The observation frame, assembled FROM THE BUNDLE'S `obs_names`, in that order.

        This used to hardcode the 72-wide Track 2 order. It is driven by the contract now because
        Track 3 exists: that policy was trained with NO potentiometer feedback at all, so its frame
        is 40 wide and simply has no `joint_pos_rel` / `joint_vel` blocks. Hardcoding the order
        would either ship a 72-wide frame into a 40-wide network, or -- worse -- tempt someone to
        zero-fill the missing slots, which sends the network a frame it never saw in training.
        Assembling from `obs_names` makes the two bundles interchangeable and makes an unknown block
        an immediate, named error instead of a silent misalignment.

        The arms have no potentiometer and are held at the lock, so their reported position is the
        lock offset and their velocity is zero. That is not an approximation of the training
        condition -- it IS the condition `track2_arm_lock_probe.py` measured as free.
        """
        cmd = np.asarray(command, dtype=np.float32).reshape(-1)[:3]
        pos_t2 = np.asarray(sensors["joint_pos"], dtype=np.float32)[self.t2_from_io]
        vel_t2 = np.asarray(sensors["joint_vel"], dtype=np.float32)[self.t2_from_io]

        pos_rel16 = np.zeros(self.action_dim, dtype=np.float32)
        vel16 = np.zeros(self.action_dim, dtype=np.float32)
        pos_rel16[:N_LEG] = pos_t2 - self.default16[:N_LEG]
        vel16[:N_LEG] = vel_t2
        pos_rel16[self.arm_idx] = self.arm_lock          # arms sit where the MCU parked them

        # The un-instrumented joints: replace the IO layer's unlimited command derivative with the
        # slew-limited follower. See the constructor for the measurement that made this necessary.
        if len(self.ol_idx):
            pos_rel16[self.ol_idx] = self._ol_pos[self.ol_idx] - self.default16[self.ol_idx]
            vel16[self.ol_idx] = self._ol_vel[self.ol_idx]

        block = {
            "commands": cmd,
            "torso_accel": sensors["torso_acc"],
            "torso_gyro": sensors["torso_gyro"],
            "torso_gravity": sensors["torso_gravity"],
            "joint_pos_rel": pos_rel16,
            "joint_vel": vel16,
            "actions": self.prev_action,
            "l_foot_accel": sensors["l_foot_acc"],
            "l_foot_gyro": sensors["l_foot_gyro"],
            "r_foot_accel": sensors["r_foot_acc"],
            "r_foot_gyro": sensors["r_foot_gyro"],
            "gait_clock": (np.zeros(2, dtype=np.float32) if self._standing(cmd) else
                           np.array([math.sin(2.0 * math.pi * self.phase),
                                     math.cos(2.0 * math.pi * self.phase)], dtype=np.float32)),
        }
        parts = []
        for name, width in zip(self.obs_names, self.obs_dims):
            if name not in block:
                raise ValueError(
                    f"bundle asks for observation block '{name}', which this script does not know "
                    f"how to build. Known blocks: {sorted(block)}"
                )
            v = np.asarray(block[name], dtype=np.float32).reshape(-1)
            if v.shape[0] != int(width):
                raise ValueError(
                    f"block '{name}' is {v.shape[0]} wide, bundle says {int(width)}"
                )
            parts.append(v)

        obs = np.concatenate(parts).astype(np.float32)
        if obs.shape[0] != self.obs_dim:
            raise ValueError(f"assembled observation is {obs.shape[0]}, expected {self.obs_dim}")
        return obs

    def _standing(self, cmd: np.ndarray) -> bool:
        """Sim stand episodes pin all three commands to exactly 0 and (smooth bundles) zero the clock.
        The phase keeps advancing underneath, exactly as in sim, so walking resumes mid-cycle."""
        return self.stand_clock_zero and bool(np.all(np.abs(cmd) < 1e-6))

    def infer(self, obs: np.ndarray) -> np.ndarray:
        x = obs.reshape(1, -1).astype(self.input_dtype)
        return self.sess.run(None, {self.input_name: x})[0][0].astype(np.float32)

    def step(self, sensors: dict, command: np.ndarray) -> np.ndarray:
        """One 100 Hz step. Returns the twelve absolute LEG targets, in `IO_JOINT_NAMES` order.

        The four arm targets are computed and discarded: the MCU holds those channels at the
        default pose already, and re-sending them would be the one way to break a lock that is
        currently guaranteed by firmware.
        """
        # The frozen-IMU guard protects the POLICY, which eats the IMUs. The sweep below never
        # reads them, so it must not die of a flaky left-foot connector (2026-11-22: the ankle
        # sweep is exactly the test we run while that connector is still being fixed).
        if self.lfoot_fake or self.rfoot_fake:
            sensors = dict(sensors)
        if self.rfoot_fake:
            sensors["r_foot_acc"] = (np.array([0.0, 0.0, 9.81]) + self._lfake_rng.normal(0.0, 0.05, 3)).astype(np.float32)
            sensors["r_foot_gyro"] = self._lfake_rng.normal(0.0, 0.01, 3).astype(np.float32)
        if self.lfoot_fake:
            sensors["l_foot_acc"] = (np.array([0.0, 0.0, 9.81]) + self._lfake_rng.normal(0.0, 0.05, 3)).astype(np.float32)
            sensors["l_foot_gyro"] = self._lfake_rng.normal(0.0, 0.01, 3).astype(np.float32)
        if self.steplat is not None:
            return self._steplat_step(sensors)
        if self.sweep_deg <= 0.0:
            self.check_imu_alive(sensors)

        if self.sweep_deg > 0.0:
            # DIAGNOSTIC PATH. No network, no observation dependence: one known waveform, so any
            # jitter left in the measured angle is the servo's, not the controller's.
            self._sweep_t += self.policy_dt
            off = math.radians(self.sweep_deg) * math.sin(2.0 * math.pi * self.sweep_hz * self._sweep_t)
            target16 = self.default16.copy()
            target16[:N_LEG] = target16[:N_LEG] + off * self.sweep_mask
            target16[self.arm_idx] = self.default16[self.arm_idx] + self.arm_lock
            target16 = np.clip(target16, self.limits16[:, 0], self.limits16[:, 1])
            self.last_target16 = target16
            self.sweep_cmd = float(off)
            self.steps += 1
            return target16[:N_LEG][self.io_from_t2].astype(np.float32)

        if self.gait_period > 0.0:   # sim order: advance the clock, THEN build the frame
            self.phase = (self.phase + self.policy_dt / self.gait_period) % 1.0
        obs = self.build_obs(sensors, command)
        if self.history_len > 0:
            self.window[:-1] = self.window[1:]   # numpy buffers the overlapping copy
            self.window[-1] = obs
            action = self.infer(self.window.reshape(-1))
        else:
            action = self.infer(obs)
        if self.action_clip > 0.0:          # the env clipped BEFORE storing: obs and target both clipped
            action = np.clip(action, -self.action_clip, self.action_clip).astype(np.float32)
        self.prev_action[:] = action        # in place: `prev_action` is a view into `history`
        self.last_action = action

        target16 = self.default16 + self.scale16 * action
        if not self.arms_on:
            target16[self.arm_idx] = self.default16[self.arm_idx] + self.arm_lock
        lo, hi = self.limits16[:, 0], self.limits16[:, 1]
        self.clamp_hits += ((target16 < lo) | (target16 > hi)).astype(np.int64)
        target16 = np.clip(target16, lo, hi)
        if self.arms_on:   # what the sketch can actually reach: whole degrees within +-30 of default
            a = self.arm_ch_idx
            off = np.clip(np.round(np.degrees(target16[a] - self.default16[a])),
                          -ARM_OFF_MAX_DEG, ARM_OFF_MAX_DEG)
            target16[a] = self.default16[a] + np.radians(off).astype(np.float32)
        if self.slew_rad > 0.0:
            target16 = self._sent16 + np.clip(target16 - self._sent16, -self.slew_rad, self.slew_rad)
            if not self.arms_on:
                target16[self.arm_idx] = self.default16[self.arm_idx] + self.arm_lock
        if self.arms_on:
            a = self.arm_ch_idx
            self.arm_cmd_deg = [int(round(math.degrees(float(target16[i] - self.default16[i]))))
                                for i in a]
        self._sent16[:] = target16           # in place: a view into `history`
        self.last_target16 = target16

        # Advance the follower with the target we are about to SEND, so the next observation reads
        # it -- which is the real timing: the robot's substitute reflects the previous command.
        if len(self.ol_idx):
            dt = self.policy_dt
            here = self._ol_pos[self.ol_idx]
            step_max = self.ol_slew * dt
            nxt = here + np.clip(target16[self.ol_idx] - here, -step_max, step_max)
            self._ol_vel[self.ol_idx] = (nxt - here) / dt
            self._ol_pos[self.ol_idx] = nxt

        self.steps += 1
        return target16[:N_LEG][self.io_from_t2].astype(np.float32)

    def _steplat_step(self, sensors: dict) -> np.ndarray:
        sl = self.steplat; k = self.steps
        on = k < sl["n_end"] and (k // sl["half"]) % 2 == 1
        off = sl["rad"] if on else 0.0
        target16 = self.default16.copy()
        target16[:N_LEG] = target16[:N_LEG] + off * sl["mask"]
        target16[self.arm_idx] = self.default16[self.arm_idx] + self.arm_lock
        target16 = np.clip(target16, self.limits16[:, 0], self.limits16[:, 1])
        self.last_target16 = target16
        if k < sl["n_end"]:
            row = [time.perf_counter(), off, float(k)]
            for key in ("torso_gyro", "torso_acc", "l_foot_gyro", "l_foot_acc", "r_foot_gyro", "r_foot_acc"):
                row.extend(float(v) for v in np.asarray(sensors[key]).reshape(-1)[:3])
            sl["rows"].append(row)
            if len(sl["rows"]) % 100 == 0 or k == sl["n_end"] - 1:
                try:
                    np.savez(sl["out"], rows=np.array(sl["rows"]), joints=np.array(sl["joints"]), deg=sl["deg"],
                             cols=np.array(["t", "off_rad", "step"] + [f"{a}_{x}" for a in ("tg", "ta", "lg", "la", "rg", "ra") for x in "xyz"]))
                except Exception as exc:  # noqa: BLE001
                    print(f"[pi5_run] steplat save failed: {exc}", flush=True)
        self.steps += 1
        return target16[:N_LEG][self.io_from_t2].astype(np.float32)

    def servo_substeps(self, target: np.ndarray) -> np.ndarray:
        """The EMA command chain, matching what the policy was trained behind (alpha 0.6, 10
        substeps per policy step -- 0.6^10 = 0.6 % residual, so this is very nearly a pass-through
        and is kept for fidelity rather than for smoothing)."""
        for _ in range(self.ema_substeps):
            self.q_cmd = self.ema_alpha * self.q_cmd + (1.0 - self.ema_alpha) * target
        return self.q_cmd


# ================================================================================================
# offline self-tests -- both run with the servo power OFF and touch no hardware
# ================================================================================================

def _parity(ctrl: PlenController, bundle_dir: str) -> int:
    """Prove THIS board reproduces the machine the policy was exported on.

    `obs_sample.npy` / `act_sample.npy` are real observations captured in simulation together with
    the actions the PyTorch policy produced for them. If this board's onnxruntime disagrees, the
    fault is in the runtime or the model file, and it is far better to find that here than to
    discover it as a robot that behaves subtly differently from the GUI the operator signed off.
    """
    o_path = os.path.join(bundle_dir, "obs_sample.npy")
    a_path = os.path.join(bundle_dir, "act_sample.npy")
    if not (os.path.exists(o_path) and os.path.exists(a_path)):
        print(f"[PARITY] need both {o_path} and {a_path}")
        return 2
    obs = np.load(o_path).astype(np.float32)
    act = np.load(a_path).astype(np.float32)
    n = min(len(obs), len(act), 512)
    f_path = os.path.join(bundle_dir, "frame_sample.npy")
    if ctrl.history_len > 0 and os.path.exists(f_path):
        fr = np.load(f_path).astype(np.float32)
        newest = obs[:, -ctrl.obs_dim:]
        e = np.abs(newest - fr[: len(newest)]).max()
        print(f"[PARITY] window layout: newest frame of every sample == captured frame, max |diff| {e:.1e}"
              + ("  OK" if e < 1e-6 else "  *** WRONG ORDER ***"))
        if e >= 1e-6:
            return 1
    diffs = np.array([np.abs(ctrl.infer(obs[i]) - act[i]).max() for i in range(n)])
    print(f"[PARITY] {n} samples   max |diff| {diffs.max():.3e}   mean {diffs.mean():.3e}")
    ok = diffs.max() < 1e-3
    print("[PARITY] PASS" if ok else "[PARITY] *** FAIL -- do not drive servos with this model ***")
    return 0 if ok else 1


def main() -> int:
    here = os.path.dirname(os.path.abspath(__file__))
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=os.path.join(here, "policy_fp32.onnx"))
    p.add_argument("--ref", default=os.path.join(here, "deploy_ref.npz"))
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--duration", type=float, default=10.0)
    p.add_argument("--dry-run", action="store_true", help="fake sensors, no hardware writes")
    p.add_argument("--parity", action="store_true", help="check this board against the export machine")
    args = p.parse_args()

    ctrl = PlenController(args.model, args.ref, threads=args.threads)
    print(f"[INFO] task       {ctrl.task}")
    print(f"[INFO] checkpoint {os.path.basename(ctrl.checkpoint)}")
    print(f"[INFO] history window {ctrl.history_len} frames -> network input {ctrl.net_input_dim}")
    print(f"[INFO] obs {ctrl.obs_dim}  actions {ctrl.action_dim}  legs driven {N_LEG}  "
          f"arms locked at {np.array2string(ctrl.arm_lock, precision=3)}")
    print(f"[INFO] action_clip {ctrl.action_clip:g} (0 = none), stand_clock_zero {ctrl.stand_clock_zero}, "
          f"target slew {ctrl.slew_rad:g} rad/step (0 = off; PLEN_T4_SLEW overrides)")
    print(f"[INFO] potentiometers {'IGNORED (NOPOT: all legs on the follower, run ovs=0)' if ctrl.nopot else 'read for instrumented joints (run ovs=1)'}")
    print(f"[INFO] arms {'DRIVEN (CH12-15, sign +1, +-%d deg)' % ARM_OFF_MAX_DEG if ctrl.arms_on else 'locked'}"
          f" (PLEN_T4_ARMS / ARMS_ON file)")
    print(f"[INFO] left-foot IMU faked (flat+still): {ctrl.lfoot_fake} (PLEN_T4_LFOOT_FAKE / LFOOT_FAKE file)")
    print(f"[INFO] gait clock period {ctrl.gait_period:g} s (0 = no clock; PLEN_T4_PERIOD overrides)")
    print(f"[INFO] no potentiometer, slew-limited substitute: "
          f"{', '.join(f'{n} @ {s:.3f} rad/s' for n, s in zip(ctrl.ol_names, ctrl.ol_slew))}")

    if args.parity:
        return _parity(ctrl, os.path.dirname(os.path.abspath(args.ref)))
    if not args.dry_run:
        print("[WARN] this file is a library for t10_walk_app's main.py. Standalone, only "
              "--dry-run and --parity do anything: there is no RobotIO here.")
        return 2

    io = _FakeIO(ctrl.joint_names)
    command = np.zeros(3, dtype=np.float32)     # the Stand task pins all three commands to zero
    n_steps = int(args.duration / ctrl.policy_dt)
    infer_ms, loop_ms = [], []
    t_next = time.perf_counter()
    for _ in range(n_steps):
        t0 = time.perf_counter()
        sensors = io.read_sensors()
        t1 = time.perf_counter()
        target = ctrl.step(sensors, command)
        t2 = time.perf_counter()
        io.write_joint_commands(ctrl.servo_substeps(target))
        infer_ms.append((t2 - t1) * 1e3)
        loop_ms.append((time.perf_counter() - t0) * 1e3)
        t_next += ctrl.policy_dt
        slack = t_next - time.perf_counter()
        if slack > 0:
            time.sleep(slack)
        else:
            t_next = time.perf_counter()

    infer_ms.sort()
    loop_ms.sort()
    budget = ctrl.policy_dt * 1e3
    over = sum(1 for v in loop_ms if v > budget)
    print(f"inference   mean {statistics.fmean(infer_ms):.3f} ms  p50 {infer_ms[len(infer_ms) // 2]:.3f}"
          f"  p95 {infer_ms[int(0.95 * len(infer_ms))]:.3f}  max {infer_ms[-1]:.3f}")
    print(f"whole loop  mean {statistics.fmean(loop_ms):.3f} ms  p95 {loop_ms[int(0.95 * len(loop_ms))]:.3f}"
          f"  max {loop_ms[-1]:.3f}   budget {budget:.1f} ms, overruns {over}/{len(loop_ms)}")
    print(f"|action| max {np.abs(ctrl.last_action).max():.3f}   "
          f"targets clamped on {int((ctrl.clamp_hits > 0).sum())} of {ctrl.action_dim} joints")
    for i, n in enumerate(ctrl.ctrl_names):
        if ctrl.clamp_hits[i]:
            print(f"   clamp {n:24s} {100.0 * ctrl.clamp_hits[i] / max(1, ctrl.steps):5.1f} % of steps")
    print(f"last servo command range: [{ctrl.q_cmd.min():.3f}, {ctrl.q_cmd.max():.3f}] rad")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
