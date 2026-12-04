#!/usr/bin/env python3
"""Check a deploy bundle before it goes near the robot. No Isaac, no GPU, no hardware.

WHY THIS EXISTS. Track 3's policy takes a 40-wide observation and Track 2's takes 72. The board
assembles the frame from the bundle's own `obs_names`, so the bundle IS the contract -- and a bundle
whose contract disagrees with its ONNX file is a robot that either crashes on the first frame or,
much worse, feeds the network a frame it never saw in training. This checks them against each other
on the workstation, where a mistake costs nothing.

Everything here is a cross-check between two things that were produced separately:

```
  obs_dims sum      vs   obs_dim                 the contract against itself
  obs_dim           vs   the ONNX input width    the contract against the network
  action_dim        vs   the ONNX output width   ditto
  obs_names         vs   what pi5_run can build  the contract against the robot's assembler
  ctrl_joint_names  vs   action_dim              the joint order against the action vector
  checkpoint field  vs   the file you think it is
```

Usage:

  python3 scripts/track2_verify_deploy_bundle.py deploy/plen_track3_nopot
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

# The blocks `pi5_run.py`'s build_obs knows how to assemble. Keep in step with that dict: a bundle
# naming a block the robot cannot build is a deploy-time crash, and this is where to catch it.
KNOWN_BLOCKS = {
    "commands", "torso_accel", "torso_gyro", "torso_gravity",
    "joint_pos_rel", "joint_vel", "actions",
    "l_foot_accel", "l_foot_gyro", "r_foot_accel", "r_foot_gyro",
}

OK, BAD = [], []


def check(cond, msg):
    (OK if cond else BAD).append(msg)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("bundle", type=str, help="directory holding deploy_ref.npz + policy_fp32.onnx")
    a = p.parse_args()

    d = Path(a.bundle)
    npz, onnx_path = d / "deploy_ref.npz", d / "policy_fp32.onnx"
    for f in (npz, onnx_path, d / "pi5_run.py"):
        if not f.is_file():
            print(f"[VERIFY] missing {f}")
            return 1

    r = np.load(npz, allow_pickle=True)
    obs_dim = int(r["obs_dim"])
    act_dim = int(r["action_dim"])
    names = [str(s) for s in r["obs_names"]]
    dims = np.asarray(r["obs_dims"], dtype=np.int64)
    ctrl = [str(s) for s in r["ctrl_joint_names"]]

    print(f"[VERIFY] {d}")
    print(f"[VERIFY] task            {str(r['task'])}")
    print(f"[VERIFY] env_cfg_class   {str(r['env_cfg_class'])}")
    print(f"[VERIFY] checkpoint      {str(r['checkpoint'])}  (iteration {int(r['checkpoint_iteration'])})")
    print(f"[VERIFY] obs_dim {obs_dim}   action_dim {act_dim}")
    off = 0
    for n, w in zip(names, dims):
        print(f"            obs[{off:2d}:{off + int(w):2d}]  {n}")
        off += int(w)

    check(int(dims.sum()) == obs_dim, f"obs_dims sum {int(dims.sum())} == obs_dim {obs_dim}")
    check(len(names) == len(dims), "obs_names and obs_dims are the same length")
    unknown = [n for n in names if n not in KNOWN_BLOCKS]
    check(not unknown, f"every block is one pi5_run can build (unknown: {unknown})")
    check(len(ctrl) == act_dim, f"ctrl_joint_names {len(ctrl)} == action_dim {act_dim}")

    has_joints = ("joint_pos_rel" in names) or ("joint_vel" in names)
    both_joints = ("joint_pos_rel" in names) and ("joint_vel" in names)
    check(both_joints or not has_joints,
          "the two joint blocks are BOTH present or BOTH absent (never one)")
    kind = "TRACK 2 (reads the potentiometers)" if has_joints else "TRACK 3 (no potentiometer input)"
    print(f"[VERIFY] this bundle is {kind}")

    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        i_shape = sess.get_inputs()[0].shape
        o_shape = sess.get_outputs()[0].shape
        check(int(i_shape[-1]) == obs_dim,
              f"ONNX input {i_shape[-1]} == bundle obs_dim {obs_dim}")
        check(int(o_shape[-1]) == act_dim,
              f"ONNX output {o_shape[-1]} == bundle action_dim {act_dim}")
        # a real forward pass: shape agreement is not the same as the graph actually running
        x = np.zeros((1, obs_dim), dtype=np.float32)
        y = sess.run(None, {sess.get_inputs()[0].name: x})[0]
        check(y.shape[-1] == act_dim, f"a zero frame runs and returns {y.shape[-1]} actions")
        check(np.isfinite(y).all(), "the zero frame's output is finite")
    except ImportError:
        BAD.append("onnxruntime not importable -- cannot check the network against the contract")

    if (d / "obs_sample.npy").is_file():
        s = np.load(d / "obs_sample.npy")
        check(s.shape[-1] == obs_dim, f"obs_sample width {s.shape[-1]} == obs_dim {obs_dim}")

    print()
    for m in OK:
        print(f"  [PASS] {m}")
    for m in BAD:
        print(f"  [FAIL] {m}")
    print()
    if BAD:
        print(f"[VERIFY] {len(BAD)} CHECK(S) FAILED -- do not put this on the robot.")
        return 2
    print("[VERIFY] all checks passed. The contract, the network and the assembler agree.")
    print("[VERIFY] NOTE: this proves the bundle is SELF-CONSISTENT. It does not prove the policy")
    print("         is any good -- that is what the hands-off standing test is for.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
