#!/usr/bin/env python3
"""Open-loop frequency response of a deployed bundle's policy: which sensor channel does the
network amplify at a given frequency?  (2026-11-27, real robot shakes at 6-7 Hz, sim does not.)

1. run the MuJoCo sim2sim walk once and record the sensor dicts the controller was fed;
2. replay them open-loop through fresh controllers, once clean and once per channel with a small
   sinusoid added; the target difference at that frequency / perturbation amplitude = gain.

    python scripts/mujoco/policy_freq_response.py --bundle deploy/plen_t4_noarm_h24_9048 [--delay 70]
Output: deg of knee/ankle/hip-pitch command per unit of input (rad/s, m/s^2, unit gravity), and phase.
"""
import argparse, copy, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sim2sim as S  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--bundle", required=True); p.add_argument("--delay", type=float, default=70.0)
p.add_argument("--freqs", default="1,2,4,6.5,9"); p.add_argument("--walk-s", type=float, default=12.0)
a = p.parse_args()
B = Path(a.bundle)
rec = []
_orig = S.load_controller
def _lc(bundle):
    mod, ctrl = _orig(bundle); f = ctrl.step
    def step(sensors, cmd):
        rec.append(({k: np.array(v, copy=True) for k, v in sensors.items()}, np.array(cmd, copy=True)))
        return f(sensors, cmd)
    ctrl.step = step; return mod, ctrl
S.load_controller = _lc
args = argparse.Namespace(friction=0.65, stall=0.12, pband=0.14, torque_scale=0.9, acc_noise=0.05, gyro_noise=0.01,
                          joint_friction=0.0115, solref=None)
out = S.episode(B, a.delay, 0, 0.015, a.walk_s, args)
print("[FR] recording episode:", {k: out[k] for k in ("fell", "walk_s_survived", "swings")}, "steps", len(rec))
S.load_controller = _orig

def replay(pert=None):
    mod, ctrl = _orig(B); T = []
    for k, (s, c) in enumerate(rec):
        s2 = {kk: vv.copy() for kk, vv in s.items()}
        if pert is not None:
            key, ax, eps, f = pert; s2[key][ax] += eps * np.sin(2 * np.pi * f * k * 0.01)
        ctrl.step(s2, c); T.append(np.array(ctrl.last_target16, dtype=np.float64))
    return np.array(T), list(ctrl.ctrl_names)

T0, names = replay()
groups = {"knee": ["l_knee_l_shin", "r_knee_r_shin"], "ankle_p": ["l_shin_l_ankle", "r_shin_r_ankle"],
          "hip_p": ["l_thigh_l_knee", "r_thigh_r_knee"], "ankle_r": ["l_ankle_l_foot", "r_ankle_r_foot"]}
gi = {g: [names.index(n) for n in v] for g, v in groups.items()}
chans = [(k, ax, eps) for k, eps in (("torso_gyro", 0.2), ("torso_acc", 0.5), ("torso_gravity", 0.02),
                                       ("l_foot_gyro", 0.2), ("l_foot_acc", 0.5), ("r_foot_gyro", 0.2), ("r_foot_acc", 0.5))
         for ax in range(3)]
freqs = [float(x) for x in a.freqs.split(",")]
k0 = int(3.5 / 0.01); n = len(T0)
tt = np.arange(n) * 0.01
print(f"[FR] gain = deg of command per unit input (gyro rad/s, acc m/s^2, gravity unit), mean |.| over L/R; window t>=3.5 s")
print("channel            " + "  ".join(f"{f:>4g}Hz knee/ankP/hipP" for f in freqs))
for key, ax, eps in chans:
    row = []
    for f in freqs:
        T1, _ = replay((key, ax, eps, f)); D = (T1 - T0)[k0:]; ph = np.exp(-2j * np.pi * f * tt[k0:])
        z = {g: np.mean([abs(2 * np.mean(D[:, j] * ph)) for j in idx]) for g, idx in gi.items()}
        row.append("%5.1f/%5.1f/%5.1f" % tuple(np.degrees(z[g]) / eps for g in ("knee", "ankle_p", "hip_p")))
    print(f"{key:14s}[{'xyz'[ax]}]  " + "   ".join(row), flush=True)
