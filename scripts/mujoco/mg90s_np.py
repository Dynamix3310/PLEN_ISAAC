"""NumPy port of the Isaac env's MG90S command chain (servo_model="physical"), for the MuJoCo sim2sim.

Mirrors `plen_track2_env.py` (_pre_physics_step -> _apply_action -> _apply_physical_servo) and
`actuators_hifi.mg90s_physical_step` at NOMINAL parameters (no domain randomisation):

  policy step   target16 -> quantize (0.0043 rad pulse grid) -> ZOH latch (every step, 100 Hz)
  each 1 ms     transport ring buffer (delay_steps ago) -> EMA alpha 0.6 -> servo dead-time ring
                (per joint: FREQ_FIT pure delay - 5 ms bench rig) -> physical servo (latched P on
                the pot error with deadband, back-EMF speed feedback, DC torque-speed line, gear
                lash, rotor) -> output friction -> torque on the joint (clip +-stall)

Every constant is read from the same `bench_sysid.py` / `actuators_hifi.py` the env reads, loaded by
file path so this needs neither Isaac nor torch. `scripts/mujoco/dump_isaac_params.py` dumps the
env's live tensors so the two can be compared number by number.
"""
from __future__ import annotations

import importlib.util
import math
import re
import sys
from pathlib import Path

import numpy as np

_PKG = Path(__file__).resolve().parents[2] / "source/PLEN_ISSAC/PLEN_ISSAC/tasks/direct/plen_track2"


def _load(name: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, _PKG / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


bench_sysid = _load("bench_sysid")


def _hifi_defaults() -> dict:
    """Mg90sHiFiCfg field defaults, parsed from source (the module imports torch)."""
    src = (_PKG / "actuators_hifi.py").read_text()
    body = src.split("class Mg90sHiFiCfg")[1].split("\nMG90S_PARAMS")[0]
    out = {}
    for m in re.finditer(r"^    (\w+): [\w\[\], .|]+ = (.+?)$", body, re.M):
        try:
            out[m.group(1)] = eval(m.group(2).split("#")[0])
        except Exception:
            pass
    return out


HIFI = _hifi_defaults()


class ServoChain:
    def __init__(self, names: list[str], transport_ms: float, stall_nm: float = 0.12, pband_rad: float = 0.14,
                 ema_alpha: float = 0.6, dt: float = 1e-3, torque_scale: float = 0.9):
        # torque_scale: the env's per-episode `torque_derate_range` (0.8, 1.0) -> its mean. It scales the
        # motor's stall AND the PhysX effort clip, which is MG90S_PARAMS.saturation_effort (0.19), not
        # the task's stall (the asset cfg is built from the defaults).
        h = HIFI
        self.names = list(names); J = len(names); self.dt = dt
        self.transport_steps = int(round(transport_ms * 1e-3 / dt))
        dead = [(bench_sysid.FREQ_FIT[n][1] * 1e-3 if n in bench_sysid.FREQ_FIT else bench_sysid.MEDIAN_DEAD_TIME_S)
                for n in names]
        self.dead_steps = np.maximum(np.round((np.array(dead) - bench_sysid.BENCH_RIG_LATENCY_S) / dt).astype(int),
                                     int(round(h["servo_dead_time_floor_s"] / dt)))
        self.err_deadband = np.array(bench_sysid.joint_vector(names, "servo_deadband_rad"))
        self.play = np.array(bench_sysid.joint_vector(names, "backlash_rad")) * h["phys_play_scale"]
        self.stall = np.full(J, stall_nm * torque_scale)
        self.effort_clip = np.full(J, float(h["saturation_effort"]) * torque_scale)
        self.omega0 = float(h["phys_no_load_speed_rad_s"])
        self.pband = float(pband_rad)
        self.kv = float(h["phys_vel_feedback_s"]); self.k_gear = float(h["phys_gear_stiffness"])
        self.c_gear = float(h["phys_gear_damping"]); self.j_motor = float(h["phys_motor_inertia"])
        self.fric_m = float(h["phys_motor_friction"]); self.fric_out = float(h["phys_output_friction"])
        self.n_sub = int(h["phys_inner_substeps"]); self.frame_steps = int(h["phys_frame_steps"])
        self.quant = float(h["quantization_rad"]); self.alpha = float(ema_alpha)
        self.J = J
        # 2026-11-30 fit-to-real knobs (steplat on the robot: 3 deg responds almost like 5 deg, which the
        # nominal kv / play / dead time cannot reproduce). Unset = nominal, identical to the env.
        import os as _os
        if _os.environ.get("SIM2SIM_KV"):
            self.kv = float(_os.environ["SIM2SIM_KV"])
        if _os.environ.get("SIM2SIM_PLAY_SCALE"):
            self.play = self.play * float(_os.environ["SIM2SIM_PLAY_SCALE"]) / float(h["phys_play_scale"])
        if _os.environ.get("SIM2SIM_DEAD_SCALE"):
            self.dead_steps = np.round(self.dead_steps * float(_os.environ["SIM2SIM_DEAD_SCALE"])).astype(int)
        if _os.environ.get("SIM2SIM_OMEGA0"):
            self.omega0 = float(_os.environ["SIM2SIM_OMEGA0"])
        if _os.environ.get("SIM2SIM_DB_SCALE"):
            self.err_deadband = self.err_deadband * float(_os.environ["SIM2SIM_DB_SCALE"])

    def reset(self, default: np.ndarray):
        d = np.asarray(default, dtype=np.float64)
        self.target = d.copy()
        self.tbuf = np.tile(d, (self.transport_steps + 1, 1))   # newest LAST
        self.ema = d.copy()
        self.dbuf = np.tile(d, (int(self.dead_steps.max()) + 1, 1))
        self.theta = d.copy(); self.omega = np.zeros(self.J); self.duty = np.zeros(self.J)
        self.substep = 0

    def set_target(self, target16: np.ndarray):
        t = np.asarray(target16, dtype=np.float64)
        self.target = np.round(t / self.quant) * self.quant if self.quant > 0 else t

    def torque(self, q: np.ndarray, qd: np.ndarray) -> np.ndarray:
        # transport
        self.tbuf = np.roll(self.tbuf, -1, axis=0); self.tbuf[-1] = self.target
        delayed = self.tbuf[0] if self.transport_steps > 0 else self.tbuf[-1]
        # EMA at 1 kHz
        self.ema = self.alpha * self.ema + (1.0 - self.alpha) * delayed
        # servo's own dead time
        self.dbuf = np.roll(self.dbuf, -1, axis=0); self.dbuf[-1] = self.ema
        depth = self.dbuf.shape[0] - 1
        cmd = self.dbuf[depth - self.dead_steps, np.arange(self.J)]
        # physical servo
        latch = (self.substep % max(self.frame_steps, 1)) == 0
        self.substep += 1
        if latch:
            e = cmd - q
            e = np.sign(e) * np.maximum(np.abs(e) - self.err_deadband, 0.0)
            self.duty = e / self.pband
        h = self.dt / self.n_sub
        acc = np.zeros(self.J)
        for i in range(self.n_sub):
            qi = q + qd * (i * h)
            d = self.theta - qi
            dz = d - np.clip(d, -self.play, self.play)
            eng = (dz != 0.0).astype(float)
            tg = self.k_gear * dz + self.c_gear * (self.omega - qd) * eng
            drive = np.clip(self.duty - self.kv * self.omega / self.pband, -1.0, 1.0)
            tm = self.stall * np.clip(drive - self.omega / self.omega0, -1.0, 1.0)
            w = self.omega + h * (tm - tg) / self.j_motor
            fi = h * self.fric_m / self.j_motor
            self.omega = np.where(np.abs(w) <= fi, 0.0, w - np.sign(w) * fi)
            self.theta = self.theta + h * self.omega
            acc += tg
        tau = acc / self.n_sub - self.fric_out * np.tanh(qd / 0.05)
        return np.clip(tau, -self.effort_clip, self.effort_clip)   # IdealPD effort_limit clip
