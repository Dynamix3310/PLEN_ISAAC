"""Phase 9 -- quantize the exported policy for Raspberry Pi 5 / 4B and benchmark it.

Takes the ONNX actor written by `play.py` (`exported/policy.onnx`) and produces FP32 / FP16 /
INT8-dynamic / INT8-static variants, then reports, for each: file size, numerical parity against
the FP32 graph (on REAL observations captured with `play.py --dump_obs`, not random noise) and
single-sample latency at 1 and 4 threads.

Why all four variants: the two deploy targets have different SIMD capabilities.
  * Pi 5   -- Cortex-A76, ARMv8.2: native FP16 arithmetic (FEAT_FP16) and INT8 dot product (SDOT).
              Both FP16 and INT8 can be a genuine speedup, not just a size reduction.
  * Pi 4B  -- Cortex-A72, ARMv8.0: FP16 is storage/convert-only (no fp16 arithmetic), and there is
              no SDOT, so INT8 falls back to slower widening paths. FP32 is often the best choice.
The numbers this script prints are measured on THIS x86 box and are only a relative sanity check --
architecture-specific speedups must be re-measured on the boards themselves (Phase 10).

Usage (no Isaac/GPU needed, pure CPU):

    python scripts/rsl_rl/quantize_policy.py \
        --onnx logs/rsl_rl/plen_student_ft/<run>/exported/policy.onnx \
        --obs  logs/rsl_rl/plen_student_ft/<run>/exported/obs_sample.npy \
        --outdir deploy/plen_champion
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import time

import numpy as np
import onnx
import onnxruntime as ort
from onnxconverter_common import float16
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_dynamic, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process


def _sess(path: str, threads: int) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])


def _run_all(path: str, obs: np.ndarray, threads: int = 1) -> np.ndarray:
    sess = _sess(path, threads)
    name = sess.get_inputs()[0].name
    dtype = np.float16 if sess.get_inputs()[0].type == "tensor(float16)" else np.float32
    return np.concatenate([sess.run(None, {name: obs[i : i + 1].astype(dtype)})[0] for i in range(len(obs))])


def _bench(path: str, obs: np.ndarray, threads: int, runs: int, warmup: int = 50) -> dict:
    sess = _sess(path, threads)
    name = sess.get_inputs()[0].name
    dtype = np.float16 if sess.get_inputs()[0].type == "tensor(float16)" else np.float32
    samples = [obs[i % len(obs) : i % len(obs) + 1].astype(dtype) for i in range(min(runs, 256))]
    for i in range(warmup):
        sess.run(None, {name: samples[i % len(samples)]})
    lat = []
    for i in range(runs):
        t0 = time.perf_counter()
        sess.run(None, {name: samples[i % len(samples)]})
        lat.append((time.perf_counter() - t0) * 1e3)
    lat.sort()
    return {
        "mean_ms": round(statistics.fmean(lat), 4),
        "p50_ms": round(lat[len(lat) // 2], 4),
        "p95_ms": round(lat[int(0.95 * len(lat))], 4),
    }


class _ObsCalibrationReader(CalibrationDataReader):
    """Feeds the captured real observations to the static-INT8 calibrator."""

    def __init__(self, obs: np.ndarray, input_name: str):
        self._it = iter([{input_name: obs[i : i + 1].astype(np.float32)} for i in range(len(obs))])

    def get_next(self):
        return next(self._it, None)


def _verify_frame_layout(obs: np.ndarray, ref_npz: str, fp32_onnx: str) -> dict:
    """Check `deploy_ref.npz`'s history/frame contract against the captured observations.

    The on-robot loop reconstructs the 3100-dim input by hand, so a wrong field order or a
    newest-frame-first ring buffer is the most dangerous silent deployment bug there is. Two
    falsifiable checks, both on real data:

      1. window t+1 must equal window t shifted by exactly one frame (newest LAST);
      2. the `previous_action` slice of the newest frame at t+1 must equal the network's own
         output at t -- which pins the field offsets, not just the frame size.
    """
    d = np.load(ref_npz, allow_pickle=True)
    hist_len, frame_dim = int(d["student_history_len"]), int(d["frame_dim"])
    w = obs.reshape(len(obs), hist_len, frame_dim)
    shift_err = float(np.abs(w[1:, :-1] - w[:-1, 1:]).max())

    off, cursor = {}, 0
    for name, width in d["frame_layout"]:
        off[name] = (cursor, cursor + int(width))
        cursor += int(width)
    a0, a1 = off["previous_action"]
    acts = _run_all(fp32_onnx, obs[:-1])
    action_err = float(np.abs(w[1:, -1, a0:a1] - acts).max())
    print(f"[INFO] layout check: history shift err {shift_err:.2e}, previous_action slice "
          f"[{a0}:{a1}] vs net output err {action_err:.2e}")
    if shift_err > 1e-6 or action_err > 1e-2:
        raise SystemExit("deploy_ref.npz's frame/history contract does NOT match the captured data")
    return {"history_shift_max_err": shift_err, "previous_action_slice_max_err": action_err}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--onnx", required=True, help="FP32 policy.onnx exported by play.py")
    p.add_argument("--obs", required=True, help="obs_sample.npy captured by play.py --dump_obs")
    p.add_argument("--outdir", required=True, help="directory to write the quantized variants into")
    p.add_argument("--runs", type=int, default=1000, help="timed iterations per benchmark")
    p.add_argument("--action_scale", type=float, default=0.25, help="rad per unit action (for error in rad)")
    p.add_argument("--policy_dt_ms", type=float, default=10.0, help="control period, for the latency budget")
    args = p.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    obs = np.load(args.obs).astype(np.float32)
    print(f"[INFO] {len(obs)} real observation samples, dim {obs.shape[1]}, "
          f"range [{obs.min():.3f}, {obs.max():.3f}]")

    # FP32 baseline: shape-inferred/pre-processed copy, which is also what the quantizers consume.
    fp32 = os.path.join(args.outdir, "policy_fp32.onnx")
    quant_pre_process(args.onnx, fp32, skip_symbolic_shape=True)
    input_name = ort.InferenceSession(fp32, providers=["CPUExecutionProvider"]).get_inputs()[0].name

    # FP16: keep_io_types so the on-robot loop still feeds/reads float32 and only the weights and
    # internal math drop to half precision.
    fp16 = os.path.join(args.outdir, "policy_fp16.onnx")
    onnx.save(float16.convert_float_to_float16(onnx.load(fp32), keep_io_types=True), fp16)

    # INT8 dynamic: weights quantized offline, activation ranges computed per inference. No
    # calibration data needed, but the per-step range computation costs time on small models.
    int8_dyn = os.path.join(args.outdir, "policy_int8_dynamic.onnx")
    quantize_dynamic(fp32, int8_dyn, weight_type=QuantType.QInt8, per_channel=True, reduce_range=False)

    # INT8 static (QDQ): activation ranges calibrated from the real observations. This is the
    # variant that can actually hit the A76's SDOT path.
    int8_static = os.path.join(args.outdir, "policy_int8_static.onnx")
    quantize_static(
        fp32,
        int8_static,
        _ObsCalibrationReader(obs, input_name),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
    )

    variants = {
        "fp32": fp32,
        "fp16": fp16,
        "int8_dynamic": int8_dyn,
        "int8_static": int8_static,
    }

    ref_npz_src = os.path.join(os.path.dirname(args.onnx), "deploy_ref.npz")
    layout_check = None
    if os.path.exists(ref_npz_src):
        layout_check = _verify_frame_layout(obs, ref_npz_src, fp32)

    ref = _run_all(fp32, obs)
    print(f"[INFO] FP32 reference actions: |a| max {np.abs(ref).max():.3f}, mean {np.abs(ref).mean():.3f}")

    report = {
        "source_onnx": os.path.abspath(args.onnx),
        "n_obs": int(len(obs)),
        "layout_check": layout_check,
        "variants": {},
    }
    for name, path in variants.items():
        out = _run_all(path, obs).astype(np.float32)
        err = np.abs(out - ref)
        entry = {
            "file": os.path.basename(path),
            "size_kb": round(os.path.getsize(path) / 1024, 1),
            "max_abs_err_action": float(err.max()),
            "mean_abs_err_action": float(err.mean()),
            "max_abs_err_rad": float(err.max() * args.action_scale),
            "max_abs_err_deg": float(np.rad2deg(err.max() * args.action_scale)),
            "bench_1_thread": _bench(path, obs, 1, args.runs),
            "bench_4_threads": _bench(path, obs, 4, args.runs),
        }
        report["variants"][name] = entry
        print(
            f"{name:<13} {entry['size_kb']:>7.1f} KB | max err {entry['max_abs_err_action']:.5f} "
            f"({entry['max_abs_err_deg']:.3f} deg of joint target) | "
            f"1T {entry['bench_1_thread']['mean_ms']:.3f} ms | 4T {entry['bench_4_threads']['mean_ms']:.3f} ms"
        )

    report["notes"] = (
        "Latencies measured on this x86 development box, NOT on a Pi -- they rank the variants but "
        "do not predict board numbers. Pi 5 (Cortex-A76, ARMv8.2) has native FP16 math and SDOT, so "
        "fp16/int8_static can genuinely speed up there; Pi 4B (Cortex-A72, ARMv8.0) has neither, so "
        "fp32 is the expected best there and fp16 buys size only. Re-measure on both boards in "
        f"Phase 10. Control period is {args.policy_dt_ms} ms -- inference must stay well under it."
    )
    with open(os.path.join(args.outdir, "quantization_report.json"), "w") as f:
        json.dump(report, f, indent=2)

    # ship the deployment bundle next to the models so nothing can drift apart
    ref_npz = os.path.join(os.path.dirname(args.onnx), "deploy_ref.npz")
    if os.path.exists(ref_npz):
        shutil.copy2(ref_npz, os.path.join(args.outdir, "deploy_ref.npz"))
    print(f"[INFO] Wrote {args.outdir}/quantization_report.json")


if __name__ == "__main__":
    main()
