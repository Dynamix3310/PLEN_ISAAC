"""T10 -- the champion policy on the real robot.

Everything before this was a question. This is the answer being run: `pi5_run.py`'s controller,
unmodified, wired to real potentiometers and real IMUs through `BridgeRobotIO`.

    http://<board-ip>:7091

WHAT THIS FILE IS. `pi5_run.py` isolates the hardware behind two methods -- `read_sensors()` and
`write_joint_commands()` -- precisely so the frame assembly, history window, gait clock, residual
reconstruction and EMA command chain never have to be re-implemented per board. This file implements
those two methods and nothing else about the policy. If you find yourself editing the observation
layout here, stop: it belongs to deploy_ref.npz and pi5_run.py, and a copy that drifts is a robot
that walked in sim and falls over on the bench.

TRANSPORT: BOTH DIRECTIONS ARE ONE-WAY NOTIFICATIONS (changed 2026-07-26 -- read this first).

    uplink    MCU -> host, `t10_frame`, one per 100 Hz tick. The MCU sends it unasked;
              `FrameSink.on_frame` receives it on the bridge client's read thread.
    downlink  host -> MCU, `t10_targets`, one per control step (0.219 ms one-way, measured, zero
              loss over 2000 frames).

Steady state therefore makes the MCU service **zero RPC requests**. That is not a micro-optimisation,
it is the fix for a hard failure: under the previous pull design the host called `t10_sense`
continuously and the MCU stopped answering after tens of seconds -- silently, permanently, no bytes
on the wire, only a reflash recovered it. It is not payload size (a one-value reply died the same
way) and not the ADC (both drain modes died); survival tracked the number of requests serviced. The
old poller survives as `SensorPoller` for A/B (`POST /api/mode?m=pull`) and is **known to break the
MCU** -- do not ship it.

The remaining RPC calls (`t10_status`, `t10_prof`, `t10_enable`, `t10_stop`, `t10_default_pose`, the
`t10_set_*` knobs) are one-shot and user-triggered. Nothing polls the MCU periodically. Keep it that
way: a "harmless" 1 Hz status poll puts the failing path back in the loop.

THREE THREADS, and the reason for each:

    read    -- the bridge client's own thread, delivering `t10_frame` into FrameSink. Not ours, and
               the handler on it must stay cheap: anything slow there delays every later message.
    control -- exactly 100 Hz. Reads the newest frame, runs the policy, sends targets. Cost per step
               is inference ~1.9 ms + 0.2 ms, leaving ~7 ms of slack.
    http    -- the UI. Its own thread, polling only host-local state, and it must never issue a
               periodic MCU call.

LATENCY LEDGER (all measured, all inside what the policy was shown):
    MCU tick               <= 10 ms   (6.5-7.5 ms measured once the in-tick bridge drains were
                                       removed -- they cost 1071 us each and made it 78 ms)
    sensor frame age        = one push interval, ~10 ms worst case, no round trip
    command period          = 10 ms
    -----------------------------------
    worst case             ~= 30 ms
`scripts/rsl_rl/delay_sweep.py` held the fall rate at 0.2-0.3 % from 0 to 30 ms with this same
checkpoint, so this sits at the top of the cleared band; the cliff is 50-70 ms. If `frame_age_ms` in
the UI runs much over 10 ms, fix that before adding anything to the loop.

THE TWO UNINSTRUMENTED JOINTS. Policy joints 0 and 1 are the hip yaws and have no potentiometer:
bench comparison of the 10-pot build against 12 showed no meaningful difference, so their position
and velocity are refilled from this side's own command chain (`_fill_open_loop`), exactly as
`scripts/rsl_rl/hipyaw_dropfb_ablation.py` modelled it. Every other joint is measured.

BEFORE YOU RUN IT:
  1. The body is hung up, off the ground. No exceptions (HARDWARE_ESP32.md section 8, last row).
  2. The calibration JSON is visible TO THIS APP and every wired channel in it is monotonic. T9
     writes it inside its own app filesystem (/home/app/...), which is not this app's ~, so the
     working route is: T9 UI -> 下載到這台電腦 -> drop the file into t10_walk_app/python/ -> upload
     this app. `_find_calibration` looks there first. This app refuses to enable the drivers without
     it -- an un-calibrated pot feeds the policy a number that is wrong in a way nothing downstream
     can detect.
  3. The champion bundle ships INSIDE this app at python/champion/ (policy_fp32.onnx, deploy_ref.npz,
     pi5_run.py -- T2 measured fp32 as the right variant for this board: no asimdhp, so fp16 buys
     nothing). Nothing needs to be scp'd; `~/plen_champion` is only a fallback, and note that this
     app's `~` is the container's home, not the one SSH shows.
  4. Stand first (cmd_vx = 0): the joints must hold the default pose and NOT drift. Only then walk.
"""

from __future__ import annotations

import importlib.util
import inspect
import json
import math
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from arduino.app_utils import App, Bridge

PORT = int(os.environ.get("T10_PORT", "7091"))


def _find_calibration() -> str:
    """Where T9's calibration file actually is.

    Each App Lab app runs in its own filesystem, so T9's "~/plen_pot_calibration.json"
    (/home/app/... in ITS environment) is NOT this app's ~. Relying on that path is how the file
    ends up "exported successfully" and invisible here.

    Order: explicit env var, then next to this file (download the JSON from T9's UI and drop it in
    t10_walk_app/python/ before uploading -- it ships with the app and is always visible), then the
    home-directory path for the case where the two apps really do share a filesystem."""
    env = os.environ.get("T10_CAL")
    if env:
        return env
    local = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plen_pot_calibration.json")
    if os.path.exists(local):
        return local
    return os.path.expanduser("~/plen_pot_calibration.json")


CAL_PATH = _find_calibration()
MOUNT_PATH = os.path.join(os.path.dirname(CAL_PATH), "plen_imu_mount.json")
def _find_champion() -> str:
    """Where the champion bundle (pi5_run.py + deploy_ref.npz + the ONNX) actually is.

    Same trap as the calibration file: this app's `~` is the App container's home (/home/app), not
    the home an SSH session sees, so a bundle scp'd to /home/arduino is invisible here. The reliable
    place is inside the app itself -- `python/champion/` ships with the upload, so Run is all that
    is needed and there is nothing to copy onto the board separately.

    Order: PLEN_CHAMPION_DIR, then python/champion/ next to this file, then ~/plen_champion for the
    case where the app really can see a shared home."""
    env = os.environ.get("PLEN_CHAMPION_DIR")
    if env:
        return env
    local = os.path.join(os.path.dirname(os.path.abspath(__file__)), "champion")
    if os.path.exists(os.path.join(local, "pi5_run.py")):
        return local
    return os.path.expanduser("~/plen_champion")


CHAMPION_DIR = _find_champion()
MODEL = os.environ.get("T10_MODEL", "policy_fp32.onnx")
THREADS = int(os.environ.get("T10_THREADS", "4"))

N_CH = 16
N_LEG = 12
N_IMU = 3

# Absolute cap on how far any joint may be commanded from its default pose, radians. Mirrors
# --clip_rad in pi5_run.py and CMD_CLAMP_DECI in the sketch. Three independent clamps because a
# joint driven into its mechanical stop under load is how servos die.
CLIP_RAD = 1.6

# ---- the three ordering tables. Mirrors of the sketch's copies; _check_tables asserts they agree
# with the calibration file, because a silent permutation is this project's most expensive bug. ----

JOINT_NAMES = [
    "右髖偏航", "右髖翻滾", "右髖俯仰", "右膝", "右踝俯仰", "右踝翻滾",
    "左髖偏航", "左髖翻滾", "左髖俯仰", "左膝", "左踝俯仰", "左踝翻滾",
    "右肩伸展", "左肩伸展", "右臂平舉", "左臂平舉",
]

# policy index -> PCA9685 channel (inverse of T7/T9's POLICY_INDEX).
POLICY_TO_CHANNEL = [6, 0, 7, 1, 8, 2, 9, 3, 10, 4, 11, 5]

# servo channel -> mux channel carrying that servo's wiper. As soldered 2026-07-25; the mux is NOT
# wired in servo order, and the right leg is scrambled inside itself (knee on mux 10).
SERVO_TO_MUX = [None, 5, 6, 10, 8, 9, None, 0, 1, 2, 3, 4, None, None, None, None]

# Composed: policy index -> mux channel. None = hip yaw, no pot. Mirror of POLICY_TO_MUX in sketch.
POLICY_TO_MUX = [SERVO_TO_MUX[c] for c in POLICY_TO_CHANNEL]

# Direction of each servo channel against the SIM's joint axis: +1 if driving the servo angle up
# moves the sim joint positive, -1 if it moves it negative. Indexed by PCA9685 channel, arms
# (CH12-15) left at +1. Measured on the robot 2026-07-26 by jogging each channel +20 deg in the T9
# UI and comparing with `scripts/rsl_rl/joint_sign_probe.py`'s fixed-base FK table (README's
# 「JOINT_SIGN 怎麼定」). Only the two hip yaws are reversed.
#
# This is a MIRROR of JOINT_SIGN in t9_pot_app/python/main.py, and the calibration file records the
# same numbers per channel. _validate refuses a file that disagrees: a flipped sign drives a joint
# the wrong way with no error anywhere, which is the single most expensive class of bug on this
# robot. The two hip yaws have no potentiometer, so for them the sign only affects the COMMAND
# direction -- which is exactly why nothing else would ever catch it.
JOINT_SIGN = [-1, 1, 1, 1, 1, 1, -1, 1, 1, 1, 1, 1, 1, 1, 1, 1]

POLICY_JOINT_NAMES = [
    "lb_servo_l_hip", "rb_servo_r_hip", "l_hip_l_thigh", "r_hip_r_thigh",
    "l_thigh_l_knee", "r_thigh_r_knee", "l_knee_l_shin", "r_knee_r_shin",
    "l_shin_l_ankle", "r_shin_r_ankle", "l_ankle_l_foot", "r_ankle_r_foot",
]

# Uplink frame layout -- mirror of buildFrame() in the sketch. Change both or neither.
#
# F_RAIL IS NOT A RAIL VOLTAGE. Mux channel 12 was never wired (confirmed by the operator
# 2026-07-27, and deploy/unoq_bringup/README.md says so too), so the MCU is sampling a floating
# input. Measured that day, 191 samples while a leg was moved by hand: it correlates +0.999 with
# policy 9 (mux8) and policy 10 (mux4) -- harness crosstalk from whichever wires physically run
# next to it, NOT sample-and-hold carry-over (the channel scanned immediately before it, mux9,
# correlates only +0.119). It read ~5400 counts at rest and "sagged" to 4182 during the first walk,
# which looked exactly like a 19 % supply droop and was written up as one. It is not.
# Wire C12 through the divider to the servo 5 V rail, or ignore this field. Do not rail-correct
# against it: plen_pot_calibration.json keeps rail_correction false for this reason.
F_TICK, F_STATUS, F_OVERRUNS, F_TICKUS, F_I2CERR, F_RAIL, F_ADCMAX = range(7)
F_POS = 7                    # 12 values, ADC counts, policy order (-1 = no pot)
F_VEL = F_POS + N_LEG        # 12 values, ADC counts/s
F_IMU = F_VEL + N_LEG        # 3 x 6, torso/left/right, (ax ay az gx gy gz) * 1000
F_HEAP_BIG = F_IMU + 6 * N_IMU    # largest malloc still served -- see the sketch's layout comment
F_HEAP_OK = F_HEAP_BIG + 1        # 1 while a 64-byte malloc still succeeds
F_CMDCOUNT = F_HEAP_OK + 1        # t10_targets messages the MCU has actually dispatched
F_RX_BUFFERED = F_CMDCOUNT + 1    # decoder bytes waiting to be parsed
F_RX_PKTSIZE = F_RX_BUFFERED + 1  # size the decoder settled on for the head packet
F_RX_DISCARD = F_RX_PKTSIZE + 1   # bytes/packets dropped to resynchronise
F_RX_POPREFUSED = F_RX_DISCARD + 1  # pop_packet refusals: nonzero means inbound is stalled for good
F_NOOPCOUNT = F_RX_POPREFUSED + 1
F_RX_TOTALREAD = F_NOOPCOUNT + 1  # cumulative bytes the decoder has taken off the wire
F_RX_HEAD = F_RX_TOTALREAD + 1    # 3 words = the first 12 buffered bytes, little-endian
F_RX_LVLAST = F_RX_HEAD + 3       # last leading_value_len verdict (0 ok / 1 incomplete / 2 invalid)
F_RX_LVLEN = F_RX_LVLAST + 1
F_RX_FEEDFAIL = F_RX_LVLEN + 1    # Unpacker::feed() refusals
F_WDTRIPS = F_RX_FEEDFAIL + 1     # sticky count of MCU watchdog trips (the bit alone lies)
F_RXDRAINS = F_WDTRIPS + 1        # mid-tick drains that kept the 64-byte RX ring from overflowing
F_MAXGAP = F_RXDRAINS + 1         # worst target-frame inter-arrival, ms (averages hide this)
F_GAPSOVERWD = F_MAXGAP + 1       # how many of those exceeded the MCU watchdog window
FRAME_TAIL_LEN = F_GAPSOVERWD + 1
# The three latency knobs, appended 2026-07-27 (raw_len 68 -> 71). Read only when present, so a
# board still running the older sketch keeps working and simply reports them as unknown.
F_PWMHZ = F_GAPSOVERWD + 1
F_I2CKHZ = F_PWMHZ + 1
F_WRITEALL = F_I2CKHZ + 1
FRAME_KNOBS_LEN = F_WRITEALL + 1
FRAME_LEN = F_IMU + 6 * N_IMU     # minimum accepted length; the heap fields are read when present

G_MPS2 = 9.80665

_bridge_lock = threading.Lock()


def _result(rpc):
    if hasattr(rpc, "result"):
        r = rpc.result
        return r() if callable(r) else r
    return rpc


def _call(method: str, *args):
    with _bridge_lock:
        return _result(Bridge.call(method, *args))


def _patch_bridge_read_loop() -> str:
    """Replace ClientServer._read_loop with one that rebuilds its unpacker after a decode error.

    The shipped version (arduino/app_utils/bridge.py) creates ONE `msgpack.Unpacker()` per
    connection and, on any exception out of `for msg in unpacker`, logs and `continue`s -- feeding
    more bytes to an unpacker whose read position is stranded mid-message. It never resynchronises,
    so the first bad field wedges the client permanently: `Invalid RPC message type received: None`,
    `Response for unknown msgid ...`, then every call times out at 10 s until the app restarts.
    Measured on this board: one wedge every ~40 s at 143 Hz, each costing ~20 s of dead sensor path
    even with the reconnect backstop below -- which is not survivable for a walking robot.

    This is a monkey-patch of a known-buggy method, so it is defensive: it checks the module looks
    the way it expects and reports what it did. If the library is fixed or restructured upstream,
    this returns "skipped" and `_bridge_reconnect` remains as the backstop."""
    try:
        import msgpack
        from arduino.app_utils import bridge as bm   # noqa: PLC0415 -- board-only import
    except Exception as exc:  # noqa: BLE001
        return f"skipped: {type(exc).__name__}: {exc}"

    cs = getattr(bm, "ClientServer", None)
    if cs is None or not hasattr(cs, "_read_loop") or not hasattr(cs, "_handle_msg"):
        return "skipped: bridge module does not look like the version this patches"

    def _read_loop(self):
        try:
            while not self._stop_event.is_set():
                # One unpacker per SYNC EPOCH, not per connection. Everything below exists to make
                # a decode error start a new epoch instead of poisoning the old one.
                unpacker = msgpack.Unpacker()
                resync = False
                while not resync and not self._stop_event.is_set():
                    try:
                        data = self._conn.recv(4096)
                    except ConnectionResetError as exc:
                        bm.logger.warning(f"Connection reset in read loop: {exc}")
                        return
                    except Exception as exc:  # noqa: BLE001
                        if self._stop_event.is_set():
                            return
                        bm.logger.error(f"Unexpected error in read loop recv: {exc}")
                        return
                    if not data:
                        bm.logger.info("Connection closed by router")
                        return
                    unpacker.feed(data)
                    try:
                        for msg in unpacker:
                            self._handle_msg(msg)
                    except Exception as exc:  # noqa: BLE001
                        # THE FIX. Buffered bytes are discarded with the unpacker -- at worst one
                        # in-flight reply is lost, against a permanent wedge if it is kept.
                        bm.logger.error(f"decode error, resynchronising unpacker: {exc}")
                        resync = True
        finally:
            self._fail_pending_callbacks(ConnectionError("Connection to router lost."))

    cs._read_loop = _read_loop
    return "patched"


def _bridge_reconnect() -> str:
    """Drop and rebuild the app's bridge client socket.

    THE BUG THIS EXISTS FOR (root-caused 2026-07-26; the README's 「橋接的鐵律」 blamed the wrong
    end). `arduino/app_utils/bridge.py::ClientServer._read_loop` is:

        unpacker = msgpack.Unpacker()
        while ...:
            try:
                data = self._conn.recv(4096)
                unpacker.feed(data)
                for msg in unpacker:
                    self._handle_msg(msg)
            except Exception as e:
                logger.error(f"Unexpected error in read loop: {e}")
                continue

    One malformed field -- what we see logged is `'utf-8' codec can't decode byte 0x91 ...` -- throws
    out of the `for msg in unpacker` loop with the unpacker's read position already advanced into the
    middle of a message. `continue` then feeds MORE bytes to that same misaligned unpacker. It never
    resynchronises and it is never rebuilt, so every later message is garbage: first `Invalid RPC
    message type received: None`, then `Response for unknown msgid ...`, then every call times out
    at 10 s forever. That is the "permanent desynchronisation", and it is entirely inside this
    process -- the MCU is still ticking and the router logs nothing, which is exactly what the
    evidence showed (no UART errors at all at the moment of death).

    `stop()` + `start()` is the supported way out: `_read_loop` builds a FRESH `msgpack.Unpacker()`
    on entry, so a reconnect is what clears the misalignment."""
    from arduino.app_utils.bridge import ClientServer   # noqa: PLC0415 -- board-only import

    cs = ClientServer()
    cs.stop()
    cs.start()
    return "reconnected"


def _notify(method: str, *args) -> bool:
    """One-way send. Returns False if this Bridge build has no notify(), in which case the caller
    falls back to a blocking call -- slower (the whole point of notify is the 0.219 ms), but the
    robot still works."""
    fn = getattr(Bridge, "notify", None)
    if fn is None:
        return False
    with _bridge_lock:
        fn(method, *args)
    return True


# ================================================================================================
# Calibration: ADC counts <-> radians. The MCU deals in counts and degrees and knows nothing else.
# ================================================================================================

def _rotation_between(a, b, np):
    """Smallest rotation taking unit vector `a` onto unit vector `b` (Rodrigues)."""
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    s_ = float(np.linalg.norm(v))
    if s_ < 1e-8:
        if c > 0:
            return np.eye(3, dtype=np.float32)
        # antiparallel: any perpendicular axis, half turn
        axis = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        if abs(a[0]) > 0.9:
            axis = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        axis = np.cross(a, axis)
        axis = axis / np.linalg.norm(axis)
        k = np.array([[0.0, -axis[2], axis[1]],
                      [axis[2], 0.0, -axis[0]],
                      [-axis[1], axis[0], 0.0]], dtype=np.float32)
        return (np.eye(3, dtype=np.float32) + 2.0 * (k @ k)).astype(np.float32)
    k = np.array([[0.0, -v[2], v[1]],
                  [v[2], 0.0, -v[0]],
                  [-v[1], v[0], 0.0]], dtype=np.float32)
    return (np.eye(3, dtype=np.float32) + k + (k @ k) * (1.0 / (1.0 + c))).astype(np.float32)


def load_mount(np) -> tuple[list, str]:
    """Per-IMU mounting-error rotations, identity where unmeasured.

    WHY THIS EXISTS. The torso MPU6050 is bolted on crooked -- T8 measured its resting gravity as
    (+0.289, +0.006, -0.957), about 17 degrees of pitch the robot does not actually have. Axis-sign
    correction cannot fix that: a mounting error is a rotation, not a sign. Remounting the part
    straight is the real fix; this cancels it in software until then.

    WHAT IT IS WORTH, measured rather than assumed (scripts/rsl_rl/grav_tilt_sensitivity.py). Feed
    the champion the same stationary observation twice, changing only the gravity direction, and the
    settled zero-command pose moves by at most 0.10 rad. So this is a real error worth removing, and
    it is NOT the explanation for the splayed stand: with perfectly upright gravity the policy still
    commands p2 = +0.575 and p3 = -0.560, within a few hundredths of what the robot actually holds.
    The splay is the policy's own standing posture, not a fault. (The operator caught this first --
    cancelling 17 degrees should not require laying the robot down to 90 to see a change.)

    Gravity fixes tilt only, which is all that matters here: yaw about gravity is unobservable at
    rest and irrelevant to a standing pose."""
    eye = [np.eye(3, dtype=np.float32) for _ in range(N_IMU)]
    if not os.path.exists(MOUNT_PATH):
        return eye, "未設定 IMU 安裝矯正（使用單位矩陣）"
    try:
        with open(MOUNT_PATH, encoding="utf-8") as fh:
            doc = json.load(fh)
        out = []
        for i in range(N_IMU):
            m = doc.get(str(i))
            out.append(eye[i] if m is None else np.array(m, dtype=np.float32).reshape(3, 3))
        return out, f"已載入 {MOUNT_PATH}"
    except Exception as exc:  # noqa: BLE001
        return eye, f"IMU 安裝矯正讀取失敗（{exc}），改用單位矩陣"


class Calibration:
    """T9's exported table, turned into the four conversions the control loop needs.

    rad(adc)      = (interp(adc2deg, adc) - default_deg) * sign * rad_per_deg
    rad_s(cnt_s)  = cnt_s * (local deg-per-count) * sign * rad_per_deg
    deci_deg(rad) = 10 * (default_deg + rad / (sign * rad_per_deg))

    `default_leg_joint_pos` in deploy_ref.npz is all zeros, so the sim's absolute joint angle and
    T9's "radians away from the mechanical origin" are the same number. If a future retrain ships a
    non-zero default pose, this is where the offset goes in -- both directions.

    The local deg-per-count for velocity is read off the breakpoint segment the joint is currently
    in, not from the endpoint-to-endpoint average: the whole reason the table is piecewise is that
    the ADC front end bends, and a velocity scaled by the average slope is wrong by exactly that
    bend at the ends of travel."""

    def __init__(self, doc: dict):
        self.doc = doc
        self.channels = {int(c["channel"]): c for c in doc.get("channels", [])}
        self.problems: list[str] = []
        self._validate()

    def _validate(self) -> None:
        if self.doc.get("schema") != "plen_pot_calibration_v1":
            self.problems.append(f"未知的標定檔格式：{self.doc.get('schema')!r}")
        for p in range(N_LEG):
            ch = POLICY_TO_CHANNEL[p]
            c = self.channels.get(ch)
            if c is None:
                self.problems.append(f"標定檔缺少舵機通道 {ch}（policy {p}）")
                continue
            if c.get("mux") != POLICY_TO_MUX[p]:
                # The calibration file records which mux channel it calibrated. If that disagrees
                # with this file's table, one of them was edited after the robot was rewired, and
                # trusting either would calibrate the wrong joint. Refuse rather than guess.
                self.problems.append(
                    f"policy {p}（舵機 {ch}）mux 不一致：標定檔 {c.get('mux')} vs 本檔 "
                    f"{POLICY_TO_MUX[p]} — 接線改過就要重跑 T9")
            if int(c.get("sign", 0)) != JOINT_SIGN[ch]:
                self.problems.append(
                    f"policy {p}（舵機 {ch}）sign 不一致：標定檔 {c.get('sign')} vs 本檔 "
                    f"{JOINT_SIGN[ch]} — 方向錯了不會報錯，只會把關節往反邊開")
            if POLICY_TO_MUX[p] is None:
                continue      # hip yaw: command path only, no table needed
            if len(c.get("adc2deg") or []) < 2:
                self.problems.append(f"policy {p}（舵機 {ch}）標定點不足（<2），跑 T9 補齊")
            elif not c.get("monotonic", False):
                self.problems.append(
                    f"policy {p}（舵機 {ch}）ADC 對角度非單調 — 電位器/mux/分壓接線有問題")

    # -- position ---------------------------------------------------------------------------------

    def _table(self, ch: int) -> list[tuple[float, float]]:
        return sorted(((float(a), float(d)) for a, d in self.channels[ch]["adc2deg"]),
                      key=lambda r: r[0])

    def _segment(self, t: list[tuple[float, float]], adc: float) -> tuple[float, float, float, float]:
        if adc <= t[0][0]:
            return t[0][0], t[0][1], t[1][0], t[1][1]
        if adc >= t[-1][0]:
            return t[-2][0], t[-2][1], t[-1][0], t[-1][1]
        for i in range(len(t) - 1):
            if t[i][0] <= adc <= t[i + 1][0]:
                return t[i][0], t[i][1], t[i + 1][0], t[i + 1][1]
        return t[0][0], t[0][1], t[1][0], t[1][1]

    def adc_to_rad(self, p: int, adc: float) -> float:
        ch = POLICY_TO_CHANNEL[p]
        c = self.channels[ch]
        t = self._table(ch)
        a0, d0, a1, d1 = self._segment(t, adc)
        deg = d0 if a1 == a0 else d0 + (d1 - d0) * (adc - a0) / (a1 - a0)
        return (deg - float(c["default_deg"])) * float(c["sign"]) * float(c["rad_per_deg"])

    def counts_to_rad_s(self, p: int, adc: float, counts_per_s: float) -> float:
        ch = POLICY_TO_CHANNEL[p]
        c = self.channels[ch]
        t = self._table(ch)
        a0, d0, a1, d1 = self._segment(t, adc)
        dpc = 0.0 if a1 == a0 else (d1 - d0) / (a1 - a0)
        return counts_per_s * dpc * float(c["sign"]) * float(c["rad_per_deg"])

    # -- command ----------------------------------------------------------------------------------

    def rad_to_deci_deg(self, p: int, rad: float) -> int:
        ch = POLICY_TO_CHANNEL[p]
        c = self.channels[ch]
        deg = float(c["default_deg"]) + rad / (float(c["sign"]) * float(c["rad_per_deg"]))
        return int(round(max(0.0, min(180.0, deg)) * 10.0))

    def default_deg(self, p: int) -> float:
        return float(self.channels[POLICY_TO_CHANNEL[p]]["default_deg"])


def load_calibration() -> tuple[Calibration | None, str]:
    if not os.path.exists(CAL_PATH):
        return None, (f"找不到標定檔 {CAL_PATH} — 在 T9 的 UI 按「下載到這台電腦」，把檔案放進 "
                      "t10_walk_app/python/ 再重新上傳這個 App（或用 T10_CAL 指定絕對路徑）")
    try:
        with open(CAL_PATH) as f:
            doc = json.load(f)
    except Exception as exc:  # noqa: BLE001
        return None, f"標定檔讀取失敗：{type(exc).__name__}: {exc}"
    cal = Calibration(doc)
    return cal, ""


# ================================================================================================
# Sensor plumbing
# ================================================================================================


class ObsRecorder:
    """Record what the POLICY sees, at control rate, for a bounded window.

    Why this exists: the sim's `obs_range_probe.py` reports the per-field distribution of the
    observation during training, and the single most common way a sim2real transfer dies is that
    the real observation distribution sits somewhere else. Comparing them needs the REAL numbers at
    the real rate -- polling /api/state over HTTP tops out around 14 Hz and aliases everything with
    a peak in it (foot gyros above all). So the recorder is fed from the control loop itself, one
    append per policy step, and the arithmetic is deferred to the summary call.

    Bounded on purpose: a fixed sample budget, allocated up front, so a forgotten recorder cannot
    grow without limit on a board with 4 GB and a robot standing on it."""

    FIELDS = (["joint_pos_%d" % i for i in range(N_LEG)]
              + ["joint_vel_%d" % i for i in range(N_LEG)]
              + ["torso_grav_%s" % a for a in "xyz"]
              + [f"{s}_{k}_{a}" for s in ("torso", "l_foot", "r_foot")
                 for k in ("acc", "gyro") for a in "xyz"])

    def __init__(self):
        self.rows: list[list[float]] = []
        self.want = 0
        self.t0 = 0.0
        self.secs = 0.0

    def arm(self, secs: float) -> int:
        self.secs = max(1.0, min(300.0, float(secs)))
        self.want = int(self.secs * 110)          # control rate is ~100 Hz; leave headroom
        self.rows = []
        self.t0 = time.perf_counter()
        return self.want

    @property
    def active(self) -> bool:
        return self.want > 0 and len(self.rows) < self.want and \
            (time.perf_counter() - self.t0) < self.secs

    def feed(self, s: dict) -> None:
        if not self.active:
            return
        self.rows.append(
            [float(v) for v in s["joint_pos"]] + [float(v) for v in s["joint_vel"]]
            + [float(v) for v in s["torso_gravity"]]
            + [float(v) for v in s["torso_acc"]] + [float(v) for v in s["torso_gyro"]]
            + [float(v) for v in s["l_foot_acc"]] + [float(v) for v in s["l_foot_gyro"]]
            + [float(v) for v in s["r_foot_acc"]] + [float(v) for v in s["r_foot_gyro"]])

    def summary(self) -> dict:
        n = len(self.rows)
        if n == 0:
            return {"n": 0, "error": "沒有樣本：錄製期間控制迴圈沒有在跑？"}
        out = {}
        for j, name in enumerate(self.FIELDS):
            col = sorted(r[j] for r in self.rows)
            q = lambda f: col[min(n - 1, max(0, int(f * (n - 1))))]      # noqa: E731
            out[name] = {"min": col[0], "p001": q(0.001), "p01": q(0.01), "p50": q(0.5),
                         "p99": q(0.99), "p999": q(0.999), "max": col[-1]}
        return {"n": n, "secs": round(time.perf_counter() - self.t0, 1),
                "hz": round(n / max(1e-3, time.perf_counter() - self.t0), 1), "fields": out}


class TrackRecorder:
    """Record COMMANDED joint angle against POTENTIOMETER-MEASURED angle, per control step.

    ADDITIVE, 2026-09-04. Why this exists and ObsRecorder does not answer it: the operator's
    verdict after the first hands-off standing trials was that the swing foot never leaves the
    ground, while simulation shows a clear flight phase. That is a tracking question -- does the
    joint go where it was told, and how late -- so it needs the COMMAND, which the observation does
    not contain, beside the measurement, at the real 100 Hz. Polling /api/state over HTTP tops out
    near 14 Hz and cannot see a 65-96 ms dead time at all.

    ONLY TEN JOINTS ARE REAL HERE. Policy indices 0 and 1 are the hip yaws and have no wiper tap,
    so read_sensors fills them from this side's own command chain (_fill_open_loop): their
    "measurement" IS the command, their lag is exactly zero by construction, and their tracking
    looks perfect no matter what the servo does. dump() hands back the measured index list so the
    analysis cannot quietly average them in.

    Needs the potentiometer scan ON (ovs>=1). At ovs=0 the MCU freezes potPos/potVel and every
    measured column goes flat -- which would read as infinitely bad tracking rather than as a
    missing input. dump() cannot detect that; the caller must check.

    Bounded up front, like ObsRecorder: a fixed sample budget allocated at arm time, so a forgotten
    recorder cannot grow without limit on a board with a robot standing on it."""

    def __init__(self):
        self.rows: list[list[float]] = []
        self.want = 0
        self.t0 = 0.0
        self.secs = 0.0

    def arm(self, secs: float) -> int:
        # Capped at 120 s rather than ObsRecorder's 300: each row here is 37 numbers against its 28,
        # and the whole thing comes back over HTTP as one JSON body.
        self.secs = max(1.0, min(120.0, float(secs)))
        self.want = int(self.secs * 110)          # control rate is ~100 Hz; leave headroom
        self.rows = []
        self.t0 = time.perf_counter()
        return self.want

    @property
    def active(self) -> bool:
        return self.want > 0 and len(self.rows) < self.want and \
            (time.perf_counter() - self.t0) < self.secs

    def feed(self, s: dict, target) -> None:
        if not self.active:
            return
        # Rounded to 5 decimals (1e-5 rad = 0.0006 deg) purely to keep the JSON body small; the
        # quantity being measured is tens of milliseconds and degrees.
        self.rows.append([round(time.perf_counter() - self.t0, 5)]
                         + [round(float(v), 5) for v in target]
                         + [round(float(v), 5) for v in s["joint_pos"]]
                         + [round(float(v), 5) for v in s["joint_vel"]])

    def dump(self) -> dict:
        n = len(self.rows)
        el = max(1e-3, time.perf_counter() - self.t0)
        return {"n": n,
                "secs": round(el, 1),
                "hz": round(n / el, 1) if n else 0.0,
                "active": self.active,
                "n_leg": N_LEG,
                # Indices with a real wiper tap. Everything else is an echo of the command.
                "measured": [p for p in range(N_LEG) if POLICY_TO_MUX[p] is not None],
                "names": list(POLICY_JOINT_NAMES),
                "cols": ("t, cmd[0..%d], pos[0..%d], vel[0..%d]"
                         % (N_LEG - 1, N_LEG - 1, N_LEG - 1)),
                "rows": self.rows}


TRK_REC = TrackRecorder()


OBS_REC = ObsRecorder()


class Frame:
    """One parsed uplink frame plus the wall-clock time it arrived (so its age is visible)."""

    __slots__ = ("raw", "t", "seq")

    def __init__(self, raw: list[int], seq: int):
        self.raw = raw
        self.seq = seq
        self.t = time.perf_counter()

    @property
    def status(self) -> int:
        return int(self.raw[F_STATUS])

    def bit(self, i: int) -> bool:
        return bool(self.status & (1 << i))

    def pos_counts(self) -> list[int]:
        return [int(v) for v in self.raw[F_POS:F_POS + N_LEG]]

    def vel_counts(self) -> list[int]:
        return [int(v) for v in self.raw[F_VEL:F_VEL + N_LEG]]

    def imu(self, i: int) -> list[float]:
        base = F_IMU + 6 * i
        return [float(v) / 1000.0 for v in self.raw[base:base + 6]]


class FrameSink:
    """PUSH mode receiver: the MCU sends `t10_frame` notifications, nothing asks for them.

    This is the whole point of push mode -- see the sketch's PUSH-mode comment for the code paths
    involved. The pull design made the MCU service a request per frame and it stopped answering after
    tens of seconds, permanently. A notification is decoded and dispatched with no `RPCRequest`, no
    read mutex and no response write, and `app_utils`' `_handle_msg` sends nothing back.

    Exposes the same `.latest` a `SensorPoller` does, so `BridgeRobotIO` and the readiness gate do
    not care which one is feeding them."""

    def __init__(self):
        self.latest: Frame | None = None
        self.frames = 0
        self.gaps = 0            # seq discontinuities: frames the router or the UART dropped
        self.bad = 0
        self.err = ""
        self.hz = 0.0
        self._last_seq = -1
        self._n_win = 0
        self._t_win = time.perf_counter()

    def on_frame(self, seq, raw) -> None:
        """Bridge notification handler. Runs on the client's read thread, so it must stay cheap --
        anything slow here delays every later message on the connection."""
        try:
            seq = int(seq)
            raw = [int(v) for v in raw]
        except Exception as exc:  # noqa: BLE001
            self.bad += 1
            self.err = f"frame parse: {type(exc).__name__}: {exc}"
            return
        if len(raw) < FRAME_LEN:
            self.bad += 1
            self.err = f"frame too short: {len(raw)} < {FRAME_LEN}"
            return
        if self._last_seq >= 0 and seq != self._last_seq + 1:
            self.gaps += 1
        self._last_seq = seq
        self.latest = Frame(raw, seq)
        self.frames += 1
        self.err = ""

        self._n_win += 1
        now = time.perf_counter()
        if now - self._t_win >= 1.0:
            self.hz = self._n_win / (now - self._t_win)
            self._n_win, self._t_win = 0, now

    # -- interface parity with SensorPoller, so callers need no branches --------------------------
    @property
    def polls(self) -> int:
        return self.frames

    @property
    def fails(self) -> int:
        return self.bad

    @property
    def rtt_ms(self) -> float:
        return 0.0          # nothing round-trips in push mode

    def stop(self) -> None:
        pass


class SensorPoller(threading.Thread):
    """PULL mode (fallback): republishes the newest MCU frame, paced just above the MCU's own tick
    rate. See the module docstring: the control loop must never block on a ~7 ms round trip.

    **This path is known to kill the MCU** -- it stops answering after tens of seconds of sustained
    calls and does not come back. Kept for A/B against push mode and as a bench fallback, not as the
    shipping configuration.

    PACING (2026-07-26). The first on-board run polled in a tight loop with no delay at all, which
    is strictly worse than useless: the frame only changes once per MCU tick (100 Hz), so a poll
    that lands between two ticks costs a ~250-byte MessagePack reply to re-send a frame the host
    already has. That reply is UART the MCU has to serialise while it is mid-ADC-sweep, and the
    README's 「橋接的鐵律」 says exactly that combination is what desynchronises the stream. So:
    poll a little FASTER than the tick (so no tick's frame is missed) and no faster than that.
    POLL_PERIOD_S = 0 restores the old unbounded behaviour for A/B."""

    # STARTS SLOW ON PURPOSE. 7 ms (~140 Hz) is the rate the control loop eventually wants -- every
    # 100 Hz tick picked up, ~40 % duplicates as the price of not being phase-locked. But while the
    # bridge still desynchronises under sustained load, booting at that rate kills the stream within
    # seconds and leaves no window to look at anything. 100 ms boots calm; POST /api/poll?period=
    # takes it up once the app is known good.
    POLL_PERIOD_S = 0.1

    def __init__(self):
        super().__init__(daemon=True)
        self.latest: Frame | None = None
        self.err = ""
        self.polls = 0
        self.fails = 0
        self.dups = 0            # replies carrying a tick we already had -- pure wasted UART
        self.consec_fail = 0     # a wedged client never recovers on its own; this is how it looks
        self.reconnects = 0      # how many times the client had to be rebuilt
        self.paused = True       # push mode is the default, so this thread starts silent
        self.rtt_ms = 0.0
        self.rtt_max_ms = 0.0
        self.hz = 0.0
        self._stop = threading.Event()

    # "t10_sense" (the real 50-value frame) or "t10_ping" (one value). Bench knob only: ping keeps
    # the call rate and drops the payload, which is how the reply size gets ruled in or out as the
    # thing that kills the MCU.
    METHOD = "t10_sense"

    # Consecutive failed polls before the bridge client is rebuilt. Each failure is one 10 s call
    # timeout, so this is ~20 s of downtime -- long enough not to fire on a single hiccup, short
    # enough that a bench run recovers by itself.
    RECONNECT_AFTER = 2

    def run(self) -> None:
        seq = 0
        last_tick = -1
        t_next = time.perf_counter()
        n_win, t_win = 0, time.perf_counter()
        while not self._stop.is_set():
            if self.paused:
                # Push mode: the MCU sends frames unasked, so this thread must send NOTHING. A
                # single stray call per second is still a request the MCU has to service.
                time.sleep(0.1)
                continue
            t0 = time.perf_counter()
            try:
                r = [int(x) for x in _call(self.METHOD, seq & 0x7FFF)]
                want = FRAME_LEN + 1 if self.METHOD == "t10_sense" else 1
                if len(r) < want or r[0] != (seq & 0x7FFF):
                    # Sequence echo mismatch means a stale or interleaved reply. Drop it: a stale
                    # sensor frame silently fed to the policy is worse than a skipped poll.
                    self.fails += 1
                    self.consec_fail += 1
                elif self.METHOD == "t10_sense":
                    tick = int(r[1 + F_TICK])
                    if tick == last_tick:
                        self.dups += 1
                    last_tick = tick
                    self.latest = Frame(r[1:], seq)
                    self.err = ""
                    self.consec_fail = 0
                else:
                    self.err = ""
                    self.consec_fail = 0
                self.polls += 1
            except Exception as exc:  # noqa: BLE001
                self.fails += 1
                self.consec_fail += 1
                self.err = f"{type(exc).__name__}: {exc}"
                time.sleep(0.02)
                # Two consecutive failures is already 20 s of dead sensor path -- the control loop
                # gave up at 100 ms. Nothing recovers on its own (see _bridge_reconnect), so rebuild
                # the client rather than sit in a timeout loop until someone restarts the app.
                if self.consec_fail >= self.RECONNECT_AFTER:
                    try:
                        _bridge_reconnect()
                        self.reconnects += 1
                        self.consec_fail = 0
                        print(f"[T10] bridge client rebuilt after {self.RECONNECT_AFTER} "
                              f"consecutive failures (#{self.reconnects})", flush=True)
                    except Exception as exc2:  # noqa: BLE001
                        self.err = f"reconnect failed: {type(exc2).__name__}: {exc2}"
            dt_ms = (time.perf_counter() - t0) * 1e3
            self.rtt_ms = dt_ms
            self.rtt_max_ms = max(self.rtt_max_ms, dt_ms)
            seq += 1

            n_win += 1
            now = time.perf_counter()
            if now - t_win >= 1.0:
                self.hz = n_win / (now - t_win)
                n_win, t_win = 0, now

            if self.POLL_PERIOD_S > 0.0:
                t_next += self.POLL_PERIOD_S
                slack = t_next - time.perf_counter()
                if slack > 0:
                    time.sleep(slack)
                else:
                    t_next = time.perf_counter()   # fell behind; resync, do not accumulate debt

    def stop(self) -> None:
        self._stop.set()


class SensorSource:
    """Whichever of push/pull is currently supplying frames.

    Everything downstream -- `BridgeRobotIO`, the readiness gate, the control loop -- reads `.latest`
    off this and never learns which transport produced it. That is what makes the two paths
    A/B-comparable at runtime instead of being a fork in the code."""

    def __init__(self, sink: FrameSink, poller: SensorPoller):
        self.sink = sink
        self.poller = poller
        self.mode = "push"

    @property
    def active(self):
        return self.sink if self.mode == "push" else self.poller

    @property
    def latest(self) -> Frame | None:
        return self.active.latest

    def set_mode(self, mode: str) -> str:
        """Switch transport. Both ends have to agree: the MCU stops pushing in pull mode, and the
        poller stays silent in push mode -- one stray call per second is still a request the MCU has
        to service, which is the thing being avoided."""
        if mode not in ("push", "pull"):
            raise ValueError("mode must be push or pull")
        _call("t10_set_push", 1 if mode == "push" else 0)
        self.sink._last_seq = -1        # the MCU restarts pushSeq at 0; that is not a gap
        self.poller.paused = (mode == "push")
        self.mode = mode
        return mode

    def stats(self) -> dict:
        s, p = self.sink, self.poller
        return {
            "mode": self.mode,
            "frames": s.frames, "gaps": s.gaps, "bad": s.bad,
            "push_hz": s.hz, "push_err": s.err,
            "polls": p.polls, "fails": p.fails, "dups": p.dups,
            "poll_hz": p.hz, "rtt_ms": p.rtt_ms, "rtt_max_ms": p.rtt_max_ms,
            "consec_fail": p.consec_fail, "reconnects": p.reconnects, "poll_err": p.err,
        }


class NoopProbe(threading.Thread):
    """Sends `t10_noop` notifications at control rate and nothing else.

    WHAT THIS ANSWERS. Push mode proved the MCU survives *sending* frames unasked. Walking also makes
    it *receive* one `t10_targets` notification per control step, 100 Hz, forever -- and an inbound
    notification still goes through the library's decode-and-dispatch path, the same path whose CALL
    variant killed the MCU inside 20-40 s. If the downlink is going to take the board down it must be
    found here, with the drivers off, not under a robot standing on one foot.

    `t10_noop` is that traffic minus every side effect: same transport, same decode, same dispatch,
    a counter increment for a body. Liveness is judged from the UPLINK (pushed frames keep arriving
    or they do not), which costs no RPC and is exactly what the control loop depends on.

    WHAT `t10_noop` DOES NOT COVER (2026-07-26, learned the hard way). It carries ONE int; a real
    `t10_targets` carries an int plus a TWELVE-element array. The 100 Hz soak that cleared the
    downlink was run in noop mode only, so the array payload had never been through the decoder at
    rate -- and the first time it was, on the stand test, the link desynchronised after ~14 frames
    (router: `invalid packet, expected array, got: int8`) and every RPC timed out until the app was
    restarted. `mode="targets"` closes that gap: same notification the control loop sends, holding
    the DEFAULT POSE, with the drivers still disabled. Nothing moves -- OE is high, and the targets
    are the pose the MCU already parks at -- but the exact bytes that walking sends are exercised."""

    def __init__(self):
        super().__init__(daemon=True)
        self.on = False
        self.hz = 100.0
        self.sent = 0
        self.errs = 0
        self.last_err = ""
        self.mode = "noop"           # "noop" | "targets"
        self.targets: list[int] = []  # deci-degrees, policy order; only used in targets mode
        self._stop = threading.Event()

    def run(self) -> None:
        seq = 0
        t_next = time.perf_counter()
        while not self._stop.is_set():
            if not self.on:
                time.sleep(0.1)
                t_next = time.perf_counter()
                continue
            try:
                if self.mode == "targets":
                    ok = _notify("t10_targets", seq & 0x7FFF, self.targets)
                else:
                    ok = _notify("t10_noop", seq & 0x7FFF)
                if not ok:
                    self.errs += 1
                    self.last_err = "this Bridge build has no notify()"
                else:
                    self.sent += 1
            except Exception as exc:  # noqa: BLE001
                self.errs += 1
                self.last_err = f"{type(exc).__name__}: {exc}"
            seq += 1
            period = 1.0 / max(1.0, self.hz)
            t_next += period
            slack = t_next - time.perf_counter()
            if slack > 0:
                time.sleep(slack)
            else:
                t_next = time.perf_counter()

    def stop(self) -> None:
        self._stop.set()


class TransportWatchdog(threading.Thread):
    """Restores the uplink if pushed frames stop arriving.

    Push mode has no request to time out, so a stall is *silent* -- the poller's `consec_fail`
    reconnect cannot see it. This is the equivalent: if no frame has arrived for STALE_S while push
    mode is selected, rebuild the bridge client (which re-registers `t10_frame` on reconnect) and
    re-arm the MCU's push flag.

    It does NOT re-enable the drivers. A stalled uplink means the MCU watchdog has already dropped OE
    and the control loop has already stopped itself; bringing the robot back is a human decision."""

    STALE_S = 2.0
    RETRY_EVERY_S = 5.0

    def __init__(self, source: SensorSource):
        super().__init__(daemon=True)
        self.source = source
        self.recoveries = 0
        self.last_err = ""
        self._stop = threading.Event()
        self._last_try = 0.0

    def run(self) -> None:
        while not self._stop.wait(0.5):
            if self.source.mode != "push":
                continue
            f = self.source.latest
            now = time.perf_counter()
            fresh = f is not None and (now - f.t) < self.STALE_S
            if fresh or (time.time() - self._last_try) < self.RETRY_EVERY_S:
                continue
            self._last_try = time.time()
            try:
                _bridge_reconnect()
                self.source.set_mode("push")     # re-arm the MCU; provide() is redone by _connect
                self.recoveries += 1
                self.last_err = ""
                print(f"[T10] uplink stalled >{self.STALE_S}s -- transport rebuilt "
                      f"(#{self.recoveries})", flush=True)
            except Exception as exc:  # noqa: BLE001
                self.last_err = f"{type(exc).__name__}: {exc}"

    def stop(self) -> None:
        self._stop.set()


class BridgeRobotIO:
    """`pi5_run.RobotIO` for the UNO Q bridge.

    read_sensors() -- newest frame -> the dict pi5_run wants, in SI units and policy order.
    write_joint_commands() -- absolute radians -> deci-degrees -> one-way notify.

    Sign, zero and frame conventions live in the calibration file and in the sketch's axisSign; this
    class only applies them. Getting one wrong here is the single most likely cause of a policy that
    walked in sim and falls over on the robot (pi5_run.py says so in as many words), which is why
    nothing in this class is allowed to "helpfully" adjust a value."""

    def __init__(self, cal: Calibration, source: SensorSource, np):
        self.cal = cal
        self.source = source
        self.np = np
        self.joint_names = list(POLICY_JOINT_NAMES)

        # Last commanded joint angles, radians -- the open-loop substitute for the two hip yaws.
        self.cmd_rad = np.zeros(N_LEG, dtype=np.float32)
        self._prev_cmd_rad = np.zeros(N_LEG, dtype=np.float32)
        self._ol_vel = np.zeros(N_LEG, dtype=np.float32)

        # Complementary filter state for the torso gravity direction.
        self._grav = np.array([0.0, 0.0, -1.0], dtype=np.float32)
        self._t_grav = None

        # Per-IMU mounting-error rotations (identity unless measured) -- see load_mount().
        self.mount, self.mount_msg = load_mount(np)
        print(f"[T10] IMU mount: {self.mount_msg}", flush=True)

        self.frame_age_ms = 0.0
        self.no_frame = 0
        self.sent = 0
        self.last_pos = np.zeros(N_LEG, dtype=np.float32)
        self.last_vel = np.zeros(N_LEG, dtype=np.float32)

    # -- gravity ----------------------------------------------------------------------------------

    def _gravity(self, acc, gyro, dt: float):
        """Unit gravity vector in the torso frame.

        The accelerometer alone gives it exactly -- while the robot is standing still. Walking adds
        linear acceleration that the accelerometer cannot distinguish from tilt, and the projected
        gravity vector is one of the observations the policy leans on hardest. So: rotate the last
        estimate by the measured body rate (correct on the timescale of a step, drifts slowly), and
        pull it back towards the accelerometer direction with a weak gain (correct on the timescale
        of seconds, immune to drift). Standard complementary filter, and the cheapest thing that is
        right in both regimes.

        The accelerometer measures the reaction to gravity, so gravity points the other way: at rest
        the feet read acc +z and the vector wanted here is (0, 0, -1). T8's tilt test confirmed both
        ends of that on the real parts."""
        np = self.np
        g = self._grav
        w = np.asarray(gyro, dtype=np.float32)
        # v_body(t+dt) = v_body(t) - w x v_body(t) * dt  -- the vector is fixed in the world, so in
        # the body frame it counter-rotates.
        g = g - np.cross(w, g) * dt
        n = float(np.linalg.norm(g))
        if n > 1e-6:
            g = g / n
        a = np.asarray(acc, dtype=np.float32)
        an = float(np.linalg.norm(a))
        if an > 1e-3:
            meas = -a / an
            # 0.02 per 10 ms step ~= 0.5 s time constant: fast enough to catch drift, slow enough
            # that a footfall's acceleration spike moves it by almost nothing.
            g = g + 0.02 * (meas - g)
            n = float(np.linalg.norm(g))
            if n > 1e-6:
                g = g / n
        self._grav = g.astype(np.float32)
        return self._grav

    # -- RobotIO ----------------------------------------------------------------------------------

    def read_sensors(self) -> dict:
        np = self.np
        f = self.source.latest
        now = time.perf_counter()
        if f is None:
            # No frame yet (startup, or the bridge died). Hand back the default pose at rest: the
            # policy's stand signature. The control loop separately refuses to run without frames,
            # so this only ever covers the first few milliseconds.
            self.no_frame += 1
            self.frame_age_ms = 999.0
            zeros3 = np.zeros(3, dtype=np.float32)
            up = np.array([0.0, 0.0, G_MPS2], dtype=np.float32)
            return {
                "joint_pos": np.zeros(N_LEG, dtype=np.float32),
                "joint_vel": np.zeros(N_LEG, dtype=np.float32),
                "torso_acc": up, "torso_gyro": zeros3,
                "torso_gravity": np.array([0.0, 0.0, -1.0], dtype=np.float32),
                "l_foot_acc": up, "l_foot_gyro": zeros3,
                "r_foot_acc": up, "r_foot_gyro": zeros3,
            }

        self.frame_age_ms = (now - f.t) * 1e3
        counts = f.pos_counts()
        vcounts = f.vel_counts()
        pos = np.zeros(N_LEG, dtype=np.float32)
        vel = np.zeros(N_LEG, dtype=np.float32)
        for p in range(N_LEG):
            if POLICY_TO_MUX[p] is None or counts[p] < 0:
                continue      # hip yaw -- filled open-loop below
            pos[p] = self.cal.adc_to_rad(p, float(counts[p]))
            vel[p] = self.cal.counts_to_rad_s(p, float(counts[p]), float(vcounts[p]))
        self._fill_open_loop(pos, vel)
        self.last_pos, self.last_vel = pos, vel

        dt = 0.01 if self._t_grav is None else max(1e-3, min(0.1, now - self._t_grav))
        self._t_grav = now
        # Mounting-error rotation, per IMU. Identity unless measured -- see load_mount(). Applied to
        # accelerometer and gyroscope alike, because a crooked mount rotates both.
        acc, gyro = [], []
        for i in range(N_IMU):
            six = f.imu(i)
            r = self.mount[i]
            acc.append(r @ np.array(six[0:3], dtype=np.float32))
            gyro.append(r @ np.array(six[3:6], dtype=np.float32))
        return {
            "joint_pos": pos,
            "joint_vel": vel,
            "torso_acc": acc[0],
            "torso_gyro": gyro[0],
            "torso_gravity": self._gravity(acc[0], gyro[0], dt),
            "l_foot_acc": acc[1],
            "l_foot_gyro": gyro[1],
            "r_foot_acc": acc[2],
            "r_foot_gyro": gyro[2],
        }

    def _fill_open_loop(self, pos, vel) -> None:
        """Policy joints 0 and 1 (the hip yaws) have no pot. Refill them from the command chain --
        the robot always knows what it just asked those joints to do -- and difference that for
        velocity, which is exactly the substitution hipyaw_dropfb_ablation.py evaluated. Bench
        comparison against a 12-pot build showed no meaningful difference, which is why the two
        wipers were never fitted."""
        for p in range(N_LEG):
            if POLICY_TO_MUX[p] is not None:
                continue
            pos[p] = self.cmd_rad[p]
            vel[p] = self._ol_vel[p]

    def write_joint_commands(self, q_cmd) -> None:
        np = self.np
        clip = np.clip(np.asarray(q_cmd, dtype=np.float32), -CLIP_RAD, CLIP_RAD)
        # Open-loop velocity for the un-instrumented joints, differenced from the command actually
        # sent (not from the pre-clip target), at the fixed policy rate.
        self._ol_vel = (clip - self._prev_cmd_rad) / 0.01
        self._prev_cmd_rad = clip.copy()
        self.cmd_rad = clip
        deci = [self.cal.rad_to_deci_deg(p, float(clip[p])) for p in range(N_LEG)]
        # notify() is the measured 0.219 ms path and the only one that keeps the step under budget.
        # The fallback exists so a Bridge build without notify() still walks: t10_targets returns
        # void, so a blocking call may complain about the empty reply on some RPClite versions --
        # if it does, that is the symptom of "this build has no notify", not a wiring fault.
        if not _notify("t10_targets", self.sent & 0x7FFF, deci):
            _call("t10_targets", self.sent & 0x7FFF, deci)
        self.sent += 1


# ================================================================================================
# The control loop
# ================================================================================================

class Controller(threading.Thread):
    """100 Hz. Owns the policy, the IO, and the only path that enables the drivers."""

    def __init__(self, source: SensorSource):
        super().__init__(daemon=True)
        self.source = source
        self.np = None
        self.ctrl = None
        self.io: BridgeRobotIO | None = None
        self.cal: Calibration | None = None
        self.err = ""
        self.ready = False
        self.running = False           # driving servos
        self._saw_outputs = False      # has a frame confirmed OE live since the last enable
        self.cmd = [0.0, 0.0, 0.0]     # vx, vy, wz
        self.step_ms = 0.0
        self.infer_ms = 0.0
        self.overruns = 0
        self.steps = 0
        self._stop = threading.Event()
        self._lock = threading.Lock()

    # -- setup ------------------------------------------------------------------------------------

    def load(self) -> bool:
        """Import numpy/onnxruntime, the champion bundle and the calibration. Any failure here is
        reported to the UI and leaves the robot exactly where it was: outputs disabled."""
        try:
            import numpy as np                      # noqa: PLC0415
        except Exception as exc:  # noqa: BLE001
            self.err = (f"numpy 匯入失敗（{exc}）。App 容器要 numpy 與 onnxruntime，"
                        "見 requirements.txt")
            return False
        self.np = np

        pi5 = os.path.join(CHAMPION_DIR, "pi5_run.py")
        if not os.path.exists(pi5):
            self.err = f"找不到 {pi5} — 把 deploy/plen_champion/ 整包 scp 到板子上"
            return False
        try:
            spec = importlib.util.spec_from_file_location("pi5_run", pi5)
            mod = importlib.util.module_from_spec(spec)
            sys.modules["pi5_run"] = mod
            spec.loader.exec_module(mod)            # imports onnxruntime
        except Exception as exc:  # noqa: BLE001
            self.err = f"pi5_run.py 載入失敗：{type(exc).__name__}: {exc}"
            return False

        cal, msg = load_calibration()
        if cal is None:
            self.err = msg
            return False
        self.cal = cal

        try:
            self.ctrl = mod.PlenController(
                os.path.join(CHAMPION_DIR, MODEL),
                os.path.join(CHAMPION_DIR, "deploy_ref.npz"),
                threads=THREADS,
            )
        except Exception as exc:  # noqa: BLE001
            self.err = f"策略載入失敗：{type(exc).__name__}: {exc}"
            return False

        if list(self.ctrl.joint_names) != POLICY_JOINT_NAMES:
            # The bundle is authoritative about joint order; this file's tables are derived from it.
            # If they ever disagree, every mapping below is meaningless.
            self.err = f"關節順序與 deploy_ref.npz 不符：{list(self.ctrl.joint_names)}"
            return False
        if (float(self.np.abs(self.ctrl.default_pos).max()) > 1e-6          # PLEN_CTL_PATCH_v1
                and any(str(n).startswith("joint_") for n in self.ctrl.obs_names)):
            # The ADC->rad conversion treats the mechanical origin as the sim's zero. A non-zero
            # default pose would need that offset added in both directions -- see Calibration.
            self.err = ("deploy_ref.npz 的 default_leg_joint_pos 不為零，標定換算需要加上偏移 "
                        "— 先改 Calibration 再跑")
            return False

        self.io = BridgeRobotIO(self.cal, self.source, self.np)
        self.ready = True
        self.err = ""
        return True

    # -- gating -----------------------------------------------------------------------------------

    def blockers(self) -> list[str]:
        """Everything that must be true before the drivers may be enabled. The UI shows this list
        and the enable path re-checks it -- there is no way to start the servos while any of it is
        outstanding."""
        out: list[str] = []
        if not self.ready:
            out.append(self.err or "尚未初始化")
            return out
        assert self.cal is not None
        out.extend(self.cal.problems)
        f = self.source.latest
        if f is None:
            out.append("還沒收到感測幀（MCU 沒跑或橋接不通）")
            return out
        if (time.perf_counter() - f.t) * 1e3 > 200:
            out.append("感測幀過舊（>200 ms）")
        if not f.bit(0):
            out.append("PCA9685 未初始化（看 I2C 錯誤碼）")
        if not f.bit(3):
            out.append("IMU 未初始化")
        for i, name in enumerate(("軀幹", "左足", "右足")):
            if not f.bit(5 + i):
                out.append(f"{name} IMU 沒回應")
        if not f.bit(4):
            out.append("電位器濾波尚未收斂")
        return out

    def start_walking(self) -> tuple[bool, str]:
        with self._lock:
            b = self.blockers()
            if b:
                return False, "；".join(b)
            # WARM THE POLICY BEFORE THE DRIVERS GO LIVE. onnxruntime allocates its arenas on the
            # first inference, which costs far more than the MCU's 50 ms watchdog window. On the
            # first stand test (2026-07-26) that cost cut OE within a fraction of a second of
            # enabling; the next target frame then cleared the tripped flag without restoring the
            # output, so the robot hung limp for a full minute while `running`, `steps`, `err` and
            # the frame counters all looked perfect. Both halves are fixed -- the flag latches now
            # -- but the trip itself has to not happen.
            #
            # History and phase are snapshotted and restored, so the run still begins from the
            # documented boot state (zero-filled history, clock at 0) and the warm-up cannot smear
            # the gait's starting point.
            assert self.ctrl is not None and self.io is not None
            snap_hist = self.ctrl.history.copy()
            snap_phase = float(self.ctrl.phase)
            try:
                zero_cmd = self.np.zeros(3, dtype=self.np.float32)
                for _ in range(3):
                    self.ctrl.step(self.io.read_sensors(), zero_cmd)
            except Exception as exc:  # noqa: BLE001
                return False, f"暖機失敗：{type(exc).__name__}: {exc}"
            finally:
                self.ctrl.history[:] = snap_hist
                self.ctrl.phase = snap_phase

            try:
                r = int(_call("t10_enable", 1))
            except Exception as exc:  # noqa: BLE001
                return False, f"{type(exc).__name__}: {exc}"
            if r != 1:
                return False, "MCU 拒絕啟用（PCA9685 未初始化）"

            # Feed the watchdog immediately: t10_enable starts its 50 ms clock, and the control
            # thread's first step still has a sensor read and an inference in front of it. Zeros
            # are the default pose, which is exactly what the MCU just parked at.
            try:
                self.io.write_joint_commands(self.np.zeros(N_LEG, dtype=self.np.float32))
            except Exception as exc:  # noqa: BLE001
                self.stop(f"first target frame failed: {exc}")
                return False, f"送出第一幀目標失敗：{type(exc).__name__}: {exc}"

            # Start from the default pose with a frozen clock, i.e. the stand signature.
            self.cmd = [0.0, 0.0, 0.0]
            self._saw_outputs = False
            self._ramp_left = 100 if float(self.np.abs(self.ctrl.default_pos).max()) > 1e-6 else 0
            self.running = True
            return True, ""

    def stop(self, reason: str = "") -> None:
        with self._lock:
            if self.running:
                self.last_stop = (time.time(), reason or "stop")
            self.running = False
            self.auto_off_at = None
            try:
                _call("t10_stop")
            except Exception as exc:  # noqa: BLE001
                print(f"[T10] stop() 呼叫失敗：{exc!r}", flush=True)
            if reason:
                print(f"[T10] STOP: {reason}", flush=True)

    def set_cmd(self, vx: float, vy: float, wz: float) -> None:
        # The champion was trained around 0.04 m/s (imitation_full_speed). Anything much beyond that
        # is outside what it ever saw; clamp rather than let a slider typo command a sprint.
        self.cmd = [max(-0.08, min(0.08, vx)), max(-0.05, min(0.05, vy)),
                    max(-0.5, min(0.5, wz))]

    # -- the loop ---------------------------------------------------------------------------------

    def run(self) -> None:
        np = None
        dt = 0.01
        t_next = time.perf_counter()
        while not self._stop.is_set():
            if not self.ready:
                time.sleep(0.1)
                continue
            if np is None:
                np = self.np
                dt = float(self.ctrl.policy_dt)

            t0 = time.perf_counter()
            _ao = getattr(self, "auto_off_at", None)
            if self.running and _ao is not None and time.time() >= _ao:
                self.stop("auto-off timer")
            if self.running:
                try:
                    self._step(np)
                except Exception as exc:  # noqa: BLE001
                    self.stop(f"control step raised {type(exc).__name__}: {exc}")
                    self.err = f"{type(exc).__name__}: {exc}"
            self.step_ms = (time.perf_counter() - t0) * 1e3
            if self.step_ms > dt * 1e3:
                self.overruns += 1

            t_next += dt
            slack = t_next - time.perf_counter()
            if slack > 0:
                time.sleep(slack)
            else:
                t_next = time.perf_counter()      # overran; resync instead of accumulating debt

    def _step(self, np) -> None:
        assert self.io is not None and self.ctrl is not None
        f = self.source.latest
        if f is None or (time.perf_counter() - f.t) > 0.1:
            # 100 ms without a fresh frame: the sensor path is gone. Do not keep commanding a
            # walking gait from stale observations -- go limp and let the MCU watchdog agree.
            self.stop("sensor frames stale (>100 ms)")
            return
        if f.bit(2):
            self.stop("MCU 看門狗跳脫")
            return
        # The drivers going off underneath us used to be invisible: the MCU watchdog cut OE, the
        # next target frame cleared the tripped flag without restoring it, and the loop went on
        # commanding a robot that was hanging limp -- for a full minute, with every host-side
        # number looking healthy. Never keep stepping without outputs.
        #
        # Only enforce it AFTER a frame has actually shown the outputs live. The first frames the
        # loop sees were captured before t10_enable landed and still read OE off, so checking them
        # stops the run instantly -- which is exactly what happened the first time this check was
        # added.
        if f.bit(1):
            self._saw_outputs = True
        elif self._saw_outputs:
            self.stop("MCU 已關閉輸出（OE），控制迴圈停止")
            self.err = "MCU 關閉了輸出 — 看門狗跳脫過，看 watchdog_trips"
            return

        _rl = getattr(self, "_ramp_left", 0)
        if _rl > 0:
            _a = 1.0 - (_rl - 1) / 100.0
            self.io.write_joint_commands(self.ctrl.default_pos * _a)
            self._ramp_left = _rl - 1
            self.steps += 1
            return
        sensors = self.io.read_sensors()
        # One append per policy step while armed -- this is the only place the real observation
        # exists at the real rate. Costs a list build; against the 2-3 ms inference that is noise,
        # and it is bounded by the recorder's own sample budget.
        OBS_REC.feed(sensors)
        t1 = time.perf_counter()
        target = self.ctrl.step(sensors, np.array(self.cmd, dtype=np.float32))
        self.infer_ms = (time.perf_counter() - t1) * 1e3
        target = np.clip(target, self.ctrl.default_pos - CLIP_RAD, self.ctrl.default_pos + CLIP_RAD)
        self.io.write_joint_commands(self.ctrl.servo_substeps(target))
        # ADDITIVE 2026-09-04: command beside measurement, for the swing-foot tracking question.
        # Placed AFTER the write so the timestamp is the moment the command was actually issued,
        # and returns immediately unless armed -- same shape as OBS_REC.feed() above.
        TRK_REC.feed(sensors, target)
        self.steps += 1


# ================================================================================================
# UI
# ================================================================================================

# ---- PLEN_CTL_POLICY_v1 ---------------------------------------------------------------------
POLICIES = {"wide19": "champion", "nopot": "champion_track3_nopot"}      # name -> directory under python/
_POLICY_MD5 = {"cc2ad4cbecbbbbbfbea4e2b6c249330c": "wide19",
               "718273a90409717733e4b424cbd97814": "nopot",
               "764154290bb26c611116d2a5b8872cb3": "track2-champion"}


def _policy_name() -> str:
    import hashlib
    try:
        with open(os.path.join(CHAMPION_DIR, "deploy_ref.npz"), "rb") as fh:
            return _POLICY_MD5.get(hashlib.md5(fh.read()).hexdigest(), "unknown")
    except OSError:
        return "unreadable"


def _switch_policy(ctrl, name):
    """Reload the controller from another bundle. Only while stopped; on failure the old bundle is restored."""
    global CHAMPION_DIR
    if name not in POLICIES:
        return False, "name 要是 " + " / ".join(POLICIES)
    new = os.path.join(os.path.dirname(CHAMPION_DIR), POLICIES[name])
    if not os.path.exists(os.path.join(new, "deploy_ref.npz")):
        return False, f"找不到 {new}/deploy_ref.npz"
    with ctrl._lock:
        if ctrl.running:
            return False, "策略執行中，先 OFF"
        old = CHAMPION_DIR
        ctrl.ready = False
        CHAMPION_DIR = new
        if ctrl.load():
            print(f"[T10] policy switched to {name} ({new})", flush=True)
            return True, ""
        err = ctrl.err
        CHAMPION_DIR = old
        ctrl.load()
        ctrl.err = f"切換到 {name} 失敗，已還原：{err}"
        return False, ctrl.err


# ---- PLEN_CTL_PATCH_v1: page ---------------------------------------------------------------
CTL_PAGE = r"""<!doctype html>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>PLEN 策略開關</title>
<style>
  :root { color-scheme: light dark; }
  body { font: 15px/1.5 system-ui, sans-serif; margin: 0; padding: 14px; max-width: 640px; }
  h1 { font-size: 18px; margin: 0 0 10px; }
  #big { font-size: 28px; font-weight: 800; padding: 14px; border-radius: 10px; text-align: center; }
  .on { background: #1a7f37; color: #fff; } .off { background: #666; color: #fff; }
  .bad { background: #b00; color: #fff; }
  button { font: inherit; padding: 14px 20px; border-radius: 10px; margin: 8px 8px 8px 0; }
  #off { background: #b00; color: #fff; font-weight: 800; font-size: 22px; padding: 22px 34px; }
  table { border-collapse: collapse; width: 100%; margin-top: 8px; }
  td { border-bottom: 1px solid #8884; padding: 4px 6px; } td:last-child { text-align: right; }
  #blk { color: #b00; margin-top: 8px; }
</style>
<h1>PLEN 策略開關（Track 3 站立）</h1>
<div id="big" class="off">…</div>
<div>
  <button id="off" onclick="off()">OFF（空白鍵）</button>
  <button onclick="on()">ON</button>
  自動關斷 <input id="auto" type="number" value="30" min="0" max="600" style="width:64px"> 秒（0＝不關）
</div>
<div>
  策略 <select id="pol" onchange="pickPolicy()"></select>
  <span id="polnote" style="opacity:.7"></span>
</div>
<div id="blk"></div>
<table id="t"></table>
<script>
async function post(p){ const r=await fetch(p,{method:'POST'}); return r.json(); }
async function off(){ await post('/api/off?why=UI-OFF'); poll(); }
async function on(){
  if(!confirm('雙腳是否已八字張開？手在旁邊準備接？')) return;
  const j=await post('/api/on?auto='+(document.getElementById('auto').value||0));
  if(!j.ok) alert(j.error); poll();
}
document.addEventListener('keydown',e=>{ if(e.code==='Space'){e.preventDefault();off();} });
let polBusy=false;
async function pickPolicy(){
  const v=document.getElementById('pol').value; polBusy=true;
  const j=await post('/api/policy?name='+v); polBusy=false;
  if(!j.ok) alert(j.error); poll();
}
function row(k,v){ return `<tr><td>${k}</td><td>${v}</td></tr>`; }
async function poll(){
  let j; try{ j=await (await fetch('/api/ctl')).json(); }catch(e){ big('連線中斷','bad'); return; }
  if(j.running && !j.outputs && !j.ramping) big('跑著但舵機沒出力（OE 關）','bad');
  else if(j.running) big(j.ramping?'ON（歸位中）':'ON','on'); else big('OFF','off');
  document.getElementById('blk').textContent=(j.blockers||[]).join('；')||j.err;
  const sel=document.getElementById('pol');
  if(sel.options.length!==(j.policies||[]).length){
    sel.innerHTML=(j.policies||[]).map(p=>`<option value="${p}">${p}</option>`).join('');
  }
  if(!polBusy && j.policy && [...sel.options].some(o=>o.value===j.policy)) sel.value=j.policy;
  sel.disabled=j.running||polBusy;
  document.getElementById('polnote').textContent=
    j.running?'（執行中不可切換）':(j.policy==='unknown'||j.policy==='track2-champion'?'（'+j.policy+'）':'');
  document.getElementById('t').innerHTML=
    row('outputs（OE 線）',j.outputs)+row('傾角',j.tilt_deg+'°（直立約 8–10）')+
    row('自動關斷剩',j.auto_off_left_s==null?'—':j.auto_off_left_s+' s')+
    row('看門狗跳脫 / 超時空檔',j.watchdog_trips+' / '+j.cmd_gaps_over_wd)+
    row('最大命令空檔',j.max_cmd_gap_ms+' ms')+row('步數 / overruns',j.steps+' / '+j.overruns)+
    row('感測幀 Hz / 幀齡',j.push_hz+' / '+j.frame_age_ms+' ms')+
    row('上次停止',j.last_stop?j.last_stop.reason+'（'+j.last_stop.age_s+' s 前）':'—')+
    row('待機姿態 (deg)',j.home_deg?j.home_deg.join(', '):'—');
}
function big(t,c){ const b=document.getElementById('big'); b.textContent=t; b.className=c; }
setInterval(poll,500); poll();
</script>
"""

PAGE = r"""<!doctype html>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>PLEN T10 -- walk</title>
<style>
  :root { color-scheme: light dark; }
  body { font: 13px/1.45 system-ui, sans-serif; margin: 0; padding: 12px; }
  h1 { font-size: 16px; margin: 0 0 8px; }
  .warn { background: #b00; color: #fff; padding: 8px 10px; border-radius: 6px; margin-bottom: 10px; }
  .bar { position: sticky; top: 0; background: Canvas; padding: 8px 0; display: flex;
         gap: 8px; align-items: center; flex-wrap: wrap; border-bottom: 1px solid #8884; }
  button { font: inherit; padding: 6px 12px; border-radius: 6px; }
  #stop { background: #b00; color: #fff; font-weight: 700; padding: 10px 18px; }
  .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(230px, 1fr)); gap: 6px;
          margin-top: 10px; }
  .j { border: 1px solid #8884; border-radius: 6px; padding: 6px 8px; }
  .j small { opacity: .6; }
  .ol { opacity: .6; }
  .k { display: inline-block; min-width: 110px; opacity: .7; }
  table { border-collapse: collapse; margin-top: 8px; }
  td, th { border: 1px solid #8884; padding: 3px 8px; text-align: right; }
  th:first-child, td:first-child { text-align: left; }
  #blockers { color: #b00; }
</style>
<h1>PLEN T10 — 冠軍策略上機</h1>
<div class="warn">機體必須吊起來離地。先站立（cmd 0）確認關節不漂，再走。</div>
<div class="bar">
  <button id="stop" onclick="post('/api/stop')">STOP</button>
  <button onclick="post('/api/start')">啟用並開始</button>
  <button onclick="post('/api/pose')">回預設姿態</button>
  <span>cmd_vx</span>
  <input type="range" id="vx" min="0" max="0.08" step="0.005" value="0"
         oninput="setCmd()" style="width:180px">
  <span id="vxv">0.000</span> m/s
  <button onclick="document.getElementById('vx').value=0;setCmd()">站立</button>
</div>
<div class="bar">
  <span>延遲旋鈕（改 PWM 前要先停用驅動）</span>
  <button onclick="post('/api/pwm_hz?hz=50')">PWM 50</button>
  <button onclick="post('/api/pwm_hz?hz=100')">PWM 100</button>
  <button onclick="post('/api/i2c_hz?hz=100000')">I2C 100k</button>
  <button onclick="post('/api/i2c_hz?hz=400000')">I2C 400k</button>
  <button onclick="post('/api/writeall?on=0')">半數軸</button>
  <button onclick="post('/api/writeall?on=1')">全 12 軸</button>
</div>
<div id="blockers"></div>
<div id="status"></div>
<div class="grid" id="joints"></div>
<script>
const NAMES = __PNAMES__, MUX = __P2M__, CH = __P2C__;
async function post(p, q) { const r = await fetch(p + (q || ''), {method:'POST'});
  const j = await r.json(); if (j.error) alert(j.error); poll(); }
function setCmd() {
  const v = parseFloat(document.getElementById('vx').value);
  document.getElementById('vxv').textContent = v.toFixed(3);
  fetch('/api/cmd?vx=' + v, {method: 'POST'});
}
function row(k, v) { return `<div><span class="k">${k}</span>${v}</div>`; }
async function poll() {
  let j;
  try { j = await (await fetch('/api/state')).json(); }
  catch (e) { document.getElementById('status').textContent = '連線中斷'; return; }
  document.getElementById('blockers').innerHTML =
    (j.blockers && j.blockers.length) ? '未就緒：' + j.blockers.join('；') : '';
  document.getElementById('status').innerHTML =
    row('狀態', j.running ? '<b>走行中</b>' : '停止') +
    row('感測幀', j.mode === 'push'
        ? `${j.frame_age_ms.toFixed(1)} ms 齡 / <b>推送</b> ${j.push_hz.toFixed(0)} Hz / ` +
          `${j.frames} 幀（漏序 ${j.gaps}、壞幀 ${j.bad}）`
        : `${j.frame_age_ms.toFixed(1)} ms 齡 / <b>拉取</b> ${j.rtt_ms.toFixed(1)} ms ` +
          `(最大 ${j.rtt_max_ms.toFixed(0)}) / ${j.poll_hz.toFixed(0)} Hz / ` +
          `${j.polls} 次（重複 ${j.dups}、失敗 ${j.fails}、連續失敗 ${j.consec_fail}、` +
          `重連 ${j.reconnects}）`) +
    ((j.mode === 'push' ? j.push_err : j.poll_err) ? row('橋接錯誤', `<b>${j.mode === 'push' ? j.push_err : j.poll_err}</b>`) : '') +
    row('控制環', `step ${j.step_ms.toFixed(2)} ms / 推論 ${j.infer_ms.toFixed(2)} ms / ` +
        `超時 ${j.overruns} / ${j.steps} 步`) +
    row('MCU', `tick ${j.mcu_tick} / 超時 ${j.mcu_overruns} / 上次 ${j.mcu_tick_us} us / ` +
        `I2C err ${j.i2c_err}`) +
    row('看門狗', `跳脫 ${j.watchdog_trips} 次 / 最大命令空檔 ${j.max_cmd_gap_ms} ms ` +
        `(逾窗 ${j.cmd_gaps_over_wd}) / 丟棄 ${j.rx_discard === undefined ? '—' : j.rx_discard}`) +
    row('延遲旋鈕', j.pwm_hz < 0
        ? '<b>舊韌體</b>（raw_len ' + j.raw_len + '，應為 71 — 重燒沒燒進去）'
        : `PWM ${j.pwm_hz} Hz / I2C ${j.i2c_khz} kHz / 每 tick 寫 ` +
          `${j.write_all ? '全部 12 軸' : '半數 8 軸'}`) +
    row('重力(軀幹)', j.gravity.map(x => x.toFixed(2)).join(', ')) +
    row('軌電位', `${j.rail} / ${j.adc_max} ` +
        `<b>— C12 未接線，此值是線束串音，不代表舵機 5 V 軌</b>`);
  const g = document.getElementById('joints');
  if (!g.children.length) {
    for (let p = 0; p < 12; p++) {
      const d = document.createElement('div');
      d.className = 'j' + (MUX[p] === null ? ' ol' : '');
      d.id = 'j' + p;
      g.appendChild(d);
    }
  }
  for (let p = 0; p < 12; p++) {
    const tag = MUX[p] === null ? '開環（無電位器）' : 'mux' + MUX[p];
    document.getElementById('j' + p).innerHTML =
      `<b>${NAMES[p]}</b> <small>policy ${p} / 舵機 CH${CH[p]} / ${tag}</small><br>` +
      `pos ${j.pos[p].toFixed(3)} rad　vel ${j.vel[p].toFixed(2)} rad/s<br>` +
      `<small>cmd ${j.cmd_rad[p].toFixed(3)} rad　adc ${j.adc[p]}</small>`;
  }
}
setInterval(poll, 400); poll();
</script>
"""


class Handler(BaseHTTPRequestHandler):
    ctrl: Controller
    source: SensorSource
    dog: TransportWatchdog
    probe: NoopProbe

    def log_message(self, fmt, *args):  # noqa: A003
        pass

    def _json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802
        path = urlparse(self.path).path
        if path == "/legacy":
            body = (PAGE.replace("__PNAMES__", json.dumps(
                        [JOINT_NAMES[c] for c in POLICY_TO_CHANNEL], ensure_ascii=False))
                        .replace("__P2M__", json.dumps(POLICY_TO_MUX))
                        .replace("__P2C__", json.dumps(POLICY_TO_CHANNEL))).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif path in ("/", "/ctl"):
            body = CTL_PAGE.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif path == "/api/ctl":
            import math as _m
            c = self.ctrl
            f = self.source.latest
            g = c.io._grav if c.io else [0.0, 0.0, -1.0]
            tilt = _m.degrees(_m.acos(max(-1.0, min(1.0, -float(g[2])))))
            ao = getattr(c, "auto_off_at", None)
            ls = getattr(c, "last_stop", None)
            self._json({
                "ready": c.ready, "running": c.running, "err": c.err, "blockers": c.blockers(),
                "outputs": bool(f.bit(1)) if f else False,
                "watchdog_trips": int(f.raw[F_WDTRIPS]) if f and len(f.raw) > F_WDTRIPS else 0,
                "cmd_gaps_over_wd": int(f.raw[F_GAPSOVERWD]) if f and len(f.raw) > F_GAPSOVERWD else 0,
                "max_cmd_gap_ms": int(f.raw[F_MAXGAP]) if f and len(f.raw) > F_MAXGAP else 0,
                "raw_len": len(f.raw) if f else 0,
                "push_hz": self.source.stats()["push_hz"],
                "frame_age_ms": c.io.frame_age_ms if c.io else 999.0,
                "steps": c.steps, "overruns": c.overruns, "step_ms": c.step_ms,
                "ramping": getattr(c, "_ramp_left", 0) > 0,
                "tilt_deg": round(tilt, 1),
                "auto_off_left_s": None if ao is None else max(0.0, round(ao - time.time(), 1)),
                "last_stop": None if ls is None else {"age_s": round(time.time() - ls[0], 1), "reason": ls[1]},
                "home_deg": [round(float(x) * 57.29578, 1) for x in c.ctrl.default_pos] if c.ctrl else None,
                "bundle": CHAMPION_DIR,
                "policy": _policy_name(), "policies": list(POLICIES),
            })
        elif path == "/api/state":
            self._json(self._state())
        elif path == "/api/imuraw":
            # ADDITIVE, READ-ONLY (2026-08-11). The three IMUs straight out of the newest uplink
            # frame, with the frame's time and sequence so a caller polling faster than 100 Hz can
            # drop duplicates. It exists because `holdpose` energises the servos WITHOUT running the
            # control loop, so ObsRecorder never fires and there is no way to ask an INDEPENDENT
            # sensor whether a joint commanded to a constant is actually moving. The potentiometers
            # cannot answer that alone: they glitch by 4-7 deg inside 9 ms, which is faster than the
            # servo can physically move. Touches no state and runs no RPC.
            _f = self.source.latest
            if _f is None:
                self._json({"error": "no frame yet"}, 503)
                return
            self._json({"t": _f.t, "seq": _f.seq,
                        "imu": [[float(x) for x in _f.imu(_i)] for _i in range(N_IMU)]})
        elif path == "/api/obsrec":
            self._json(OBS_REC.summary())
        elif path == "/api/trackrec":
            # ADDITIVE 2026-09-04. The raw time series, not a summary: lag is a cross-correlation
            # over the whole trace and cannot be recovered from quantiles.
            self._json(TRK_REC.dump())
        elif path == "/api/parsebench":
            # Is RpcDecoder::parse_packet() quadratic in buffered bytes? One buffer size per call --
            # the whole sweep in one handler blocked the MCU past the 10 s RPC timeout. Runs on the
            # MCU against a synthetic decoder, never touching the live bridge.
            q = parse_qs(urlparse(self.path).query)
            n = int(float(q.get("n", ["104"])[0]))
            valid = 0 if q.get("valid", ["1"])[0] in ("0", "false") else 1
            try:
                r = [int(x) for x in _call("t10_parsebench", n, valid)]
            except Exception as exc:  # noqa: BLE001
                self._json({"error": f"{type(exc).__name__}: {exc}", "n": n, "valid": valid}, 503)
                return
            if len(r) < 3:
                self._json({"error": "decoder slot unavailable", "raw": r}, 503)
                return
            self._json({"bytes": r[0], "valid": bool(r[1]), "us": r[2],
                        "us_per_byte": round(r[2] / r[0], 3) if r[0] else None})
        elif path == "/api/prof":
            # MCU tick profile, from the tail of t10_status. Deliberately a separate slow-path call:
            # it must not ride in the sensor frame, which the control loop reads every step.
            try:
                s = [int(x) for x in _call("t10_prof")]
            except Exception as exc:  # noqa: BLE001
                self._json({"error": f"{type(exc).__name__}: {exc}"}, 503)
                return
            keys = ("tick_us", "adc_us", "adc_n", "bridge_us", "bridge_n",
                    "imu_us", "pot_us", "servo_us", "frame_us",
                    "push_us", "predrain_us", "predrain_n",
                    "push_seq", "noop_count", "push_enabled",
                    "drain_mode", "sketch_prio", "bridge_prio")
            if len(s) < len(keys):
                self._json({"error": f"t10_prof too short ({len(s)}) -- sketch not reflashed?"}, 503)
                return
            out = dict(zip(keys, s))
            out["adc_us_each"] = round(s[1] / s[2], 1) if s[2] else None
            out["bridge_us_each"] = round(s[3] / s[4], 1) if s[4] else None
            out["accounted_us"] = s[5] + s[6] + s[7] + s[8]
            self._json(out)
        else:
            self._json({"error": "not found"}, 404)

    def _state(self) -> dict:
        c = self.ctrl
        f = self.source.latest
        io = c.io
        adc = f.pos_counts() if f else [0] * N_LEG
        return {
            "ready": c.ready,
            "running": c.running,
            "err": c.err,
            "blockers": c.blockers(),
            "frame_age_ms": io.frame_age_ms if io else 999.0,
            **self.source.stats(),
            "recoveries": self.dog.recoveries,
            "recover_err": self.dog.last_err,
            "noop_on": self.probe.on,
            "noop_mode": self.probe.mode,
            "noop_sent": self.probe.sent,
            "noop_errs": self.probe.errs,
            "noop_err": self.probe.last_err,
            "step_ms": c.step_ms,
            "infer_ms": c.infer_ms,
            "overruns": c.overruns,
            "steps": c.steps,
            "mcu_tick": int(f.raw[F_TICK]) if f else 0,
            "mcu_overruns": int(f.raw[F_OVERRUNS]) if f else 0,
            "mcu_tick_us": int(f.raw[F_TICKUS]) if f else 0,
            "i2c_err": int(f.raw[F_I2CERR]) if f else 0,
            # Status bit 1 is the only truthful answer to "are the servos actually being driven".
            # `running` just means the control loop is looping; the drivers are the MCU's OE line.
            "outputs": bool(f.bit(1)) if f else False,
            "watchdog_tripped": bool(f.bit(2)) if f else False,
            "watchdog_trips": (int(f.raw[F_WDTRIPS])
                               if f and len(f.raw) > F_WDTRIPS else 0),
            "rx_drains": (int(f.raw[F_RXDRAINS])
                          if f and len(f.raw) > F_RXDRAINS else 0),
            "max_cmd_gap_ms": (int(f.raw[F_MAXGAP])
                               if f and len(f.raw) > F_MAXGAP else 0),
            "cmd_gaps_over_wd": (int(f.raw[F_GAPSOVERWD])
                                 if f and len(f.raw) > F_GAPSOVERWD else 0),
            "raw_len": len(f.raw) if f else 0,
            # -1 = this board is running a sketch older than the latency knobs. Since raw_len is
            # also how a reflash is verified on this flaky flash, a -1 here after a reflash means
            # the flash did not take, not that the knobs are missing.
            "pwm_hz": (int(f.raw[F_PWMHZ]) if f and len(f.raw) >= FRAME_KNOBS_LEN else -1),
            "i2c_khz": (int(f.raw[F_I2CKHZ]) if f and len(f.raw) >= FRAME_KNOBS_LEN else -1),
            "write_all": (int(f.raw[F_WRITEALL]) if f and len(f.raw) >= FRAME_KNOBS_LEN else -1),
            "heap_big": int(f.raw[F_HEAP_BIG]) if f and len(f.raw) > F_HEAP_BIG else 0,
            **({} if not (f and len(f.raw) >= FRAME_TAIL_LEN) else {
                "rx_cmdcount": int(f.raw[F_CMDCOUNT]),
                "rx_buffered": int(f.raw[F_RX_BUFFERED]),
                "rx_pktsize": int(f.raw[F_RX_PKTSIZE]),
                "rx_discard": int(f.raw[F_RX_DISCARD]),
                "rx_poprefused": int(f.raw[F_RX_POPREFUSED]),
                "rx_noopcount": int(f.raw[F_NOOPCOUNT]),
                "rx_total_read": int(f.raw[F_RX_TOTALREAD]),
                "rx_head": [f"{(int(f.raw[F_RX_HEAD + k]) >> (8 * b)) & 0xFF:02x}"
                            for k in range(3) for b in range(4)],
                "rx_lv_last": int(f.raw[F_RX_LVLAST]),
                "rx_lv_len": int(f.raw[F_RX_LVLEN]),
                "rx_feed_fail": int(f.raw[F_RX_FEEDFAIL]),
            }),
            "heap_ok": int(f.raw[F_HEAP_OK]) if f and len(f.raw) > F_HEAP_OK else -1,
            "rail": int(f.raw[F_RAIL]) if f else 0,
            "adc_max": int(f.raw[F_ADCMAX]) if f else 0,
            "adc": adc,
            "pos": [float(x) for x in (io.last_pos if io else [0.0] * N_LEG)],
            "vel": [float(x) for x in (io.last_vel if io else [0.0] * N_LEG)],
            "cmd_rad": [float(x) for x in (io.cmd_rad if io else [0.0] * N_LEG)],
            "gravity": [float(x) for x in (io._grav if io else [0.0, 0.0, -1.0])],
            "cmd": c.cmd,
        }

    def do_POST(self):  # noqa: N802
        u = urlparse(self.path)
        q = parse_qs(u.query)
        try:
            if u.path == "/api/on":
                ok, msg = self.ctrl.start_walking()
                if ok:
                    a = max(0.0, min(600.0, float(q.get("auto", ["0"])[0])))
                    self.ctrl.auto_off_at = (time.time() + a) if a > 0 else None
                self._json({"ok": True} if ok else {"ok": False, "error": msg}, 200 if ok else 409)
            elif u.path == "/api/policy":
                ok, msg = _switch_policy(self.ctrl, q.get("name", [""])[0])
                self._json({"ok": True, "policy": _policy_name()} if ok else {"ok": False, "error": msg},
                           200 if ok else 409)
            elif u.path == "/api/off":
                self.ctrl.stop(q.get("why", ["OFF"])[0][:60])
                self._json({"ok": True})
            elif u.path == "/api/start":
                ok, msg = self.ctrl.start_walking()
                self._json({"ok": ok, "error": msg} if not ok else {"ok": True})
            elif u.path == "/api/stop":
                self.ctrl.stop("UI STOP")
                self._json({"ok": True})
            elif u.path == "/api/pose":
                self._json({"n": int(_call("t10_default_pose"))})
            elif u.path == "/api/reinit":
                # Re-runs pcaInit()/imuInitAll() on the MCU. The reason this exists: the per-IMU
                # presence bits gate enabling the drivers, and `左足 IMU 沒回應` shows up on its own
                # every so often (the AD0 time-multiplexing is timing-sensitive), but loop()'s
                # automatic retry only fires while `imuInitOk` is false -- once all three came up
                # once, a single IMU dropping out later never triggers another attempt.
                #
                # Safe with the servos powered: OE is untouched, so the outputs stay disabled
                # whatever the PCA9685 registers end up holding.
                r = int(_call("t10_reinit"))
                self._json({"pca": bool(r & 1), "imu": bool(r & 2)})
            elif u.path == "/api/imu_mount_zero":
                # Measure one IMU's mounting error against a robot the OPERATOR has confirmed is
                # upright and still, and store the rotation that cancels it. Gravity only fixes
                # tilt; yaw about gravity is unobservable at rest and does not matter here.
                #
                # Refuses while the drivers are on: a servo holding torque is not "still", and a
                # bad reference here is worse than no correction -- it would be indistinguishable
                # from the crooked mount it is meant to cancel.
                if self.ctrl.running:
                    self._json({"error": "控制迴圈執行中，先 STOP"}, 409)
                    return
                if self.ctrl.io is None:
                    self._json({"error": "尚未初始化"}, 409)
                    return
                which = int(q.get("which", ["0"])[0])
                if not 0 <= which < N_IMU:
                    self._json({"error": f"which 要在 0..{N_IMU - 1}"}, 400)
                    return
                np_ = self.ctrl.np
                acc = np_.zeros(3, dtype=np_.float64)
                got = 0
                deadline = time.perf_counter() + 3.0
                last_t = None
                while got < 100 and time.perf_counter() < deadline:
                    fr = self.source.latest
                    if fr is not None and fr.t != last_t:
                        last_t = fr.t
                        acc += np_.array(fr.imu(which)[0:3], dtype=np_.float64)
                        got += 1
                    else:
                        time.sleep(0.002)
                if got < 20:
                    self._json({"error": f"只收到 {got} 幀，感測路徑不穩"}, 503)
                    return
                acc /= got
                n = float(np_.linalg.norm(acc))
                if not 0.8 * G_MPS2 < n < 1.2 * G_MPS2:
                    # At rest the accelerometer must read exactly one g. Anything else means the
                    # robot is moving, or the scale calibration is wrong -- either way the direction
                    # is not trustworthy and baking it in would be worse than leaving it alone.
                    self._json({"error": f"|acc| = {n:.2f} m/s^2，不是靜止的 1 g，拒絕標定"}, 409)
                    return
                meas = (acc / n).astype(np_.float32)          # unit "up" in the sensor frame
                want = np_.array([0.0, 0.0, 1.0], dtype=np_.float32)
                r = _rotation_between(meas, want, np_)
                tilt_deg = float(np_.degrees(np_.arccos(max(-1.0, min(1.0, float(np_.dot(meas, want)))))))
                if tilt_deg > 30.0:
                    self._json({"error": f"量到 {tilt_deg:.1f}° 傾斜 — 超過 30°，"
                                         "先確認機體真的是直立的再標定"}, 409)
                    return
                doc = {}
                if os.path.exists(MOUNT_PATH):
                    try:
                        with open(MOUNT_PATH, encoding="utf-8") as fh:
                            doc = json.load(fh)
                    except Exception:  # noqa: BLE001
                        doc = {}
                doc[str(which)] = [[float(x) for x in row] for row in r]
                doc["_note"] = ("每顆 IMU 的安裝偏差旋轉，機體直立靜止時量得；"
                                "重裝模組或動到 IMU 之後要重量")
                try:
                    with open(MOUNT_PATH, "w", encoding="utf-8") as fh:
                        json.dump(doc, fh, ensure_ascii=False, indent=1)
                except Exception as exc:  # noqa: BLE001
                    self._json({"error": f"寫入 {MOUNT_PATH} 失敗：{exc}"}, 500)
                    return
                self.ctrl.io.mount[which] = r
                self._json({"which": which, "frames": got, "tilt_deg": round(tilt_deg, 2),
                            "measured_up": [round(float(x), 4) for x in meas],
                            "saved": MOUNT_PATH})
            elif u.path == "/api/rawnotify":
                # DIAGNOSTIC. Sends one notification with no reply expected. The point is to reach
                # the MCU when the CALL path is wedged: a burst of `t10_targets` at 100 Hz stops
                # every request/reply dead (measured 2026-07-26), and the open question is whether
                # the MCU is still RECEIVING. `t10_set_push` answers it visibly -- the uplink stops
                # or it does not -- without needing a reply that would never arrive.
                #
                # Allowlisted on purpose: notify has no reply, so a typo here would be a silent
                # command to the hardware. Nothing that can move a servo is on the list.
                m = q.get("m", [""])[0]
                if m not in ("t10_set_push", "t10_noop", "t10_default_pose"):
                    self._json({"error": "只允許 t10_set_push / t10_noop / t10_default_pose"}, 400)
                    return
                args = [int(a) for a in q.get("a", [])]
                ok = _notify(m, *args)
                self._json({"sent": ok, "m": m, "a": args})
            elif u.path == "/api/holdpose":
                # DIAGNOSTIC. Energises the servos at the default pose and NOTHING ELSE: the policy
                # never runs, so the only current is what twelve MG90S draw holding a pose they are
                # already in. Separates "servo current breaks the link" from "the policy's moving
                # commands break the link" -- the stand test died 14 frames (~140 ms) after the
                # drivers came on, and both were live at that instant.
                #
                # The targets probe is what feeds the MCU watchdog here; without it the outputs go
                # limp in 50 ms, which is why it is required rather than merely recommended.
                if not (self.probe.on and self.probe.mode == "targets"):
                    self._json({"error": "先啟動 targets 探針，否則看門狗 50 ms 內就會 limp"}, 409)
                    return
                if self.ctrl.running:
                    self._json({"error": "控制迴圈執行中"}, 409)
                    return
                b = self.ctrl.blockers()
                if b:
                    self._json({"error": "；".join(b)}, 409)
                    return
                r = int(_call("t10_enable", 1))
                self._json({"outputs": r})
            elif u.path == "/api/poll":
                # Bench knob for the bridge investigation: change the sensor poll period live
                # instead of restarting the app for every data point. Also resets the counters so
                # each setting gets a clean window.
                p = float(q.get("period", ["0.007"])[0])
                self.source.poller.POLL_PERIOD_S = max(0.0, min(2.0, p))
                self.source.poller.polls = self.source.poller.fails = self.source.poller.dups = 0
                self.source.poller.rtt_max_ms = 0.0
                self._json({"period_s": self.source.poller.POLL_PERIOD_S})
            elif u.path == "/api/noopprobe":
                # Downlink stress test. Judge it by whether pushed frames keep arriving, not by any
                # reply -- there isn't one.
                mode = q.get("m", ["noop"])[0]
                if mode not in ("noop", "targets"):
                    self._json({"error": "m 只能是 noop 或 targets"}, 400)
                    return
                want_on = q.get("on", ["1"])[0] not in ("0", "false", "")
                if want_on and mode == "targets":
                    # The control loop owns t10_targets while it runs; two senders would interleave
                    # sequence numbers and neither result would mean anything.
                    if self.ctrl.running:
                        self._json({"error": "控制迴圈執行中，不能同時打 t10_targets"}, 409)
                        return
                    if self.ctrl.cal is None:
                        self._json({"error": "標定未載入"}, 409)
                        return
                    # The default pose: the angles the MCU parks at anyway, so this cannot command
                    # motion even if OE were released underneath us.
                    self.probe.targets = [self.ctrl.cal.rad_to_deci_deg(p, 0.0)
                                          for p in range(N_LEG)]
                self.probe.hz = max(1.0, min(500.0, float(q.get("hz", ["100"])[0])))
                self.probe.mode = mode
                self.probe.on = want_on
                if self.probe.on:
                    self.probe.sent = self.probe.errs = 0
                    self.probe.last_err = ""
                self._json({"on": self.probe.on, "hz": self.probe.hz, "m": self.probe.mode,
                            "targets": self.probe.targets if mode == "targets" else None})
            elif u.path == "/api/mode":
                # push = MCU notifies frames unasked (default, and the only configuration that does
                # not make the MCU service a request per frame). pull = the old t10_sense polling,
                # kept for A/B -- it is what kills the MCU.
                try:
                    self._json({"mode": self.source.set_mode(q.get("m", ["push"])[0])})
                except Exception as exc:  # noqa: BLE001
                    self._json({"error": f"{type(exc).__name__}: {exc}"}, 400)
            elif u.path == "/api/pollmethod":
                m = q.get("m", ["t10_sense"])[0]
                if m not in ("t10_sense", "t10_ping"):
                    self._json({"error": "m must be t10_sense or t10_ping"}, 400)
                    return
                self.source.poller.METHOD = m
                self.source.poller.polls = self.source.poller.fails = self.source.poller.dups = 0
                self.source.poller.consec_fail = 0
                self._json({"method": m})
            elif u.path == "/api/servo_first":
                # 2026-08-09: move servoStep to the TOP of the MCU tick. Worth 5.4 ms of command
                # latency (10.5 -> 5.1 ms averaged over arrival phase) and it costs no tick time,
                # unlike /api/predrain which buys 4.4 ms for 1.1 ms of tick. Default off.
                on = q.get("on", ["1"])[0] not in ("0", "false", "")
                self._json({"servo_first": int(_call("t10_set_servo_first", 1 if on else 0))})
            elif u.path == "/api/pot":
                # Pot sampling cost knobs -- the pot block is 59 % of the tick. Omit any of the
                # three to leave it alone. `ovs` oversampling, `settle` microseconds, `rail` divisor.
                r = [int(x) for x in _call("t10_set_pot",
                                           int(float(q.get("ovs", ["-1"])[0])),
                                           int(float(q.get("settle", ["-1"])[0])),
                                           int(float(q.get("rail", ["-1"])[0])))]
                self._json({"oversample": r[0], "settle_us": r[1], "rail_div": r[2]})
            elif u.path == "/api/predrain":
                # Bridge.update() calls the tick makes before pushing -- the tick's own inbound
                # service point. Too few and the downlink backlog strangles the board; too many and
                # each idle call costs ~1071 us of tick budget.
                self._json({"n": int(_call("t10_set_predrain",
                                          int(float(q.get("n", ["2"])[0]))))})
            elif u.path == "/api/drain":
                # 0 = Bridge.update() after every conversion (the old rule), 1 = nothing, 2 = k_yield.
                self._json({"mode": int(_call("t10_set_drain",
                                              int(float(q.get("mode", ["0"])[0]))))})
            elif u.path == "/api/sketch_prio":
                # Zephyr priority of the SKETCH thread. Lower number = higher priority. The
                # library's update thread sits at 5, so anything > 5 here lets the bridge preempt
                # the tick instead of waiting for it to block.
                self._json({"prio": int(_call("t10_set_sketch_prio",
                                              int(float(q.get("prio", ["0"])[0]))))})
            elif u.path == "/api/pwm_hz":
                # PCA9685 refresh rate. 50 is the MG90S's nominal; 100 halves the age of the pulse
                # a servo is acting on, which is one of the three latency cuts. Rewriting PRESCALE
                # needs the chip asleep, so the MCU refuses this while the drivers are live (-2).
                r = int(_call("t10_set_pwm", int(float(q.get("hz", ["50"])[0]))))
                if r == -2:
                    self._json({"error": "先停用驅動再改 PWM 頻率（MCU 拒絕）"}, 409)
                elif r < 0:
                    self._json({"error": "hz 超出範圍（40-400）"}, 400)
                else:
                    self._json({"pwm_hz": r})
            elif u.path == "/api/i2c_hz":
                # 100000 or 400000 only. 400 kHz is the big tick saving (IMU reads + servo writes);
                # T7 once saw a first-read 0xFF at 400 kHz, so watch i2c_err and the IMU present
                # bits, and walk it back with the same call if the bus complains.
                r = int(_call("t10_set_i2c", int(float(q.get("hz", ["100000"])[0]))))
                if r < 0:
                    self._json({"error": "hz 只接受 100000 或 400000"}, 400)
                else:
                    self._json({"i2c_khz": r})
            elif u.path == "/api/writeall":
                # 1 = every servo channel every tick (what 100 Hz PWM wants), 0 = alternating halves.
                # The MCU rescales its slew limiter to match, so this cannot silently halve it.
                self._json({"write_all": int(_call("t10_set_writeall",
                                                   1 if q.get("on", ["1"])[0] not in ("0", "false")
                                                   else 0))})
            elif u.path == "/api/obsrec":
                # Record the policy's own observation at control rate for N seconds; read the
                # per-field distribution back with GET /api/obsrec. Compare against the sim's
                # scripts/rsl_rl/obs_range_probe.py -- a field whose real p0.1/p99.9 sits outside
                # what training ever saw is a sim2real failure waiting to happen, and no amount of
                # gait-watching will show it.
                n = OBS_REC.arm(float(q.get("secs", ["60"])[0]))
                self._json({"armed": True, "secs": OBS_REC.secs, "budget": n})
            elif u.path == "/api/trackrec":
                # ADDITIVE 2026-09-04. Arm the command-vs-measurement recorder. Requires the
                # potentiometer scan to be on (POST /api/pot?ovs=1) -- at ovs=0 the measured
                # columns are frozen and the result is meaningless, not merely noisy.
                n = TRK_REC.arm(float(q.get("secs", ["30"])[0]))
                self._json({"armed": True, "secs": TRK_REC.secs, "budget": n,
                            "measured": [p for p in range(N_LEG)
                                         if POLICY_TO_MUX[p] is not None]})
            elif u.path == "/api/cmd":
                self.ctrl.set_cmd(float(q.get("vx", ["0"])[0]), float(q.get("vy", ["0"])[0]),
                                  float(q.get("wz", ["0"])[0]))
                self._json({"cmd": self.ctrl.cmd})
            else:
                self._json({"error": "not found"}, 404)
        except Exception as exc:  # noqa: BLE001
            self._json({"error": f"{type(exc).__name__}: {exc}"}, 500)


def _wait_for_mcu() -> bool:
    """Wait for the sketch to answer, but bounded.

    The retry budget used to be 300 attempts. Every failed attempt is a 10 s bridge timeout, so a
    sketch that never registers hung the whole app for fifty minutes with no UI and one line of log
    (2026-07-26: an oversized t10_status reply did exactly that). Sixty seconds is long enough for a
    normal MCU reset and short enough to go and look."""
    print("[T10] waiting for MCU registration...", flush=True)
    deadline = time.time() + 60.0
    attempt = 0
    while time.time() < deadline:
        attempt += 1
        try:
            st = [int(x) for x in _call("t10_status")]
        except Exception as exc:  # noqa: BLE001
            print(f"[T10] t10_status attempt {attempt} failed: {exc!r}", flush=True)
            time.sleep(0.02)
            continue
        print(f"[T10] MCU alive. PCA9685={'ok' if st[0] else 'FAILED'} "
              f"IMU={'ok' if st[1] else 'FAILED'} I2C err={st[4]}", flush=True)
        return True
    print("[T10] MCU never answered. Sketch not running, a reply that overflows the 256-byte RPC "
          "buffer, or BRIDGE_BAUD != arduino-router's --serial-baudrate "
          "(systemctl show arduino-router -p ExecStart)", flush=True)
    return False


def serve() -> None:
    # Fix the client's read loop BEFORE anything talks to the bridge, then force one reconnect so
    # the already-running read thread returns and re-enters through the patched method.
    print(f"[T10] bridge read-loop patch: {_patch_bridge_read_loop()}", flush=True)
    try:
        _bridge_reconnect()
    except Exception as exc:  # noqa: BLE001
        print(f"[T10] initial bridge reconnect failed: {exc!r}", flush=True)

    # Deliberately NOT gated on the MCU answering: the UI is the only way to see WHY it did not,
    # and every blocker it lists is computed host-side. A dead bridge shows up as an empty frame.
    _wait_for_mcu()
    sink = FrameSink()
    poller = SensorPoller()
    poller.start()
    source = SensorSource(sink, poller)

    # 2026-08-09: servoStep to the TOP of the MCU tick, every boot.
    #
    # It sits behind the whole tick otherwise -- imu + pot + buildFrame + push, 5.5 ms of work --
    # and inbound is NOT serviced while the tick runs (measured under a live 100 Hz downlink:
    # bridge_n and rx_drains both 0, preDrainN 0). So a command waits for the tick to end and then
    # for the NEXT tick's servo write: 10.5 ms averaged over arrival phase, against 5.1 ms with the
    # write at the top. Its tick cost is measured at ZERO (8252-8523 us with the flag on and off,
    # one continuous run, flag flipped live).
    #
    # HONEST EVIDENCE LEVEL: the 5.4 ms is the tick structure, which is measured. The end-to-end
    # A/B on |cmd_rad - pos| could NOT resolve it (-0.0032 rad against a 0.0161 within-arm spread),
    # because that error is dominated by the servo's own 17-37.5 ms dead time. Adopted because the
    # mechanism is measured, the cost is zero and it cannot make latency worse -- not because the
    # end-to-end test showed a win.
    #
    # The sketch default stays 0 so the flash itself remains a no-op and the old behaviour is one
    # call away.
    try:
        r = _call("t10_set_servo_first", 1)
        print(f"[T10] servo_first = {int(r)} (servoStep at the top of the tick)", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[T10] servo_first NOT set ({exc!r}) -- running with servoStep last", flush=True)

    # 2026-08-09: pot oversampling 4 -> 1, every boot. Worth 1.1 ms of the tick.
    #
    # POT_OVERSAMPLE 4 was there because "4x oversample halves the ADC noise that the velocity
    # difference then amplifies" (sketch.ino). MEASURED, on a fresh boot with the robot hung and the
    # drivers off, three ovs=4 controls bracketing each test block and every block asserting the
    # setting the board reports:
    #
    #     ovs=4  sd 7.93 / 7.94 / 8.87 counts   (control spread 0.95)
    #     ovs=2  sd 7.22        ovs=1  sd 8.17  -- both INSIDE the control spread
    #
    # 1/sqrt(N) predicts ovs 4->1 costs x2.00 of the noise. It costs x1.03. Oversampling buys
    # nothing here, and the reason is structural: the four samples are taken back to back inside
    # ~150 us, so they only average noise faster than ~7 kHz, while what dominates these channels
    # (mechanical micro-motion, wiper contact, supply ripple) is slower than that and is common to
    # all four.
    #
    # CAVEAT, stated because it is the obvious way this could be wrong: measured AT REST, limbs limp.
    # The noise environment under servo load has not been checked. The mechanism above does not
    # depend on load, but the measurement does not cover it. One line to revert.
    #
    # `settle` stays at 120 us: its test was running when servo power was cut and is void. It is the
    # smallest of the three levers (660 us) and its failure mode is crosstalk BIAS, not noise.
    try:
        r = [int(x) for x in _call("t10_set_pot", 1, -1, -1)]
        print(f"[T10] pot oversample={r[0]} settle={r[1]}us rail_div={r[2]}", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[T10] pot knobs NOT set ({exc!r}) -- running at the sketch defaults", flush=True)

    # Register the push handler BEFORE telling the MCU to push, or the first frames are routed
    # nowhere. Bridge.provide() is also what makes the router forward `t10_frame` to this app.
    try:
        Bridge.provide("t10_frame", sink.on_frame)
        print(f"[T10] push handler registered; mode={source.set_mode('push')}", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[T10] PUSH SETUP FAILED ({exc!r}) -- falling back to pull", flush=True)
        try:
            source.set_mode("pull")
        except Exception as exc2:  # noqa: BLE001
            print(f"[T10] pull fallback also failed: {exc2!r}", flush=True)

    dog = TransportWatchdog(source)
    dog.start()
    probe = NoopProbe()
    probe.start()

    ctrl = Controller(source)
    if not ctrl.load():
        print(f"[T10] not ready: {ctrl.err}", flush=True)   # UI still comes up and shows why
    ctrl.start()

    Handler.ctrl = ctrl
    Handler.source = source
    Handler.dog = dog
    Handler.probe = probe
    srv = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    print(f"[T10] UI on http://<board-ip>:{PORT}/", flush=True)
    print("[T10] outputs start DISABLED. Body hung up. Stand (cmd 0) before walking.", flush=True)
    try:
        srv.serve_forever()
    finally:
        ctrl.stop("http server exiting")


_started = False


def loop_once() -> None:
    global _started
    if not _started:
        _started = True
        threading.Thread(target=serve, daemon=True).start()
    time.sleep(1.0)


def _start() -> None:
    params = inspect.signature(App.run).parameters
    if "user_loop" in params:
        App.run(user_loop=loop_once)
    elif "user_thread" in params:
        App.run(user_thread=serve)
    else:
        print(f"[T10] unexpected App.run signature: {list(params)} -- running standalone", flush=True)
        serve()


_start()
