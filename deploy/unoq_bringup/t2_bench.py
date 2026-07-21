#!/usr/bin/env python3
"""T2 -- does onnxruntime run here, and how fast?

Benchmarks every policy variant in ../plen_champion on this board and compares the result
against the x86 dev-machine numbers recorded in quantization_report.json.

    pip3 install onnxruntime numpy
    python3 t2_bench.py                      # all variants, 1/2/4 threads
    python3 t2_bench.py --models policy_fp32.onnx --threads 2

Pass criteria:
  * p95 of the winning variant well under 10 ms (the control period). Anything under ~3 ms
    leaves comfortable room for sensor IO and the bridge round trip.

The err column is measured against this board's own fp32 output on one synthetic observation, so
its absolute value is NOT comparable with quantization_report.json (that used real rollout
observations). Use it to rank variants here, not to re-validate the report.

Expectation on Cortex-A53: fp32 wins. fp16 has no native arithmetic (see T1's asimdhp check)
and int8 was already 4x slower than fp32 on x86.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import statistics
import time

import numpy as np

try:
    import onnxruntime as ort
except ImportError:  # the whole point of T2 is finding out whether this import works
    raise SystemExit(
        "onnxruntime not installed.\n"
        "  pip3 install onnxruntime numpy\n"
        "If pip says 'no matching distribution': check `uname -m` is aarch64 (T1) and that\n"
        "python3 is >= 3.8. There is no 32-bit ARM wheel."
    )

HERE = pathlib.Path(__file__).resolve().parent
BUNDLE = HERE.parent / "plen_champion"


def make_session(path: pathlib.Path, threads: int) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def bench(sess: ort.InferenceSession, x: np.ndarray, iters: int, warmup: int) -> dict:
    name = sess.get_inputs()[0].name
    for _ in range(warmup):
        sess.run(None, {name: x})
    samples = []
    for _ in range(iters):
        t0 = time.perf_counter()
        sess.run(None, {name: x})
        samples.append((time.perf_counter() - t0) * 1e3)
    samples.sort()
    return {
        "mean_ms": round(statistics.fmean(samples), 4),
        "p50_ms": round(samples[len(samples) // 2], 4),
        "p95_ms": round(samples[int(0.95 * len(samples))], 4),
        "max_ms": round(samples[-1], 4),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bundle", default=str(BUNDLE), help="directory holding the policy_*.onnx files")
    p.add_argument("--models", nargs="*", default=None, help="subset of filenames (default: all found)")
    p.add_argument("--threads", type=int, nargs="*", default=[1, 2, 4])
    p.add_argument("--iters", type=int, default=2000)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--out", default="t2_bench_unoq.json")
    args = p.parse_args()

    bundle = pathlib.Path(args.bundle)
    names = args.models or sorted(f.name for f in bundle.glob("policy_*.onnx"))
    # fp32 must go first: every other variant's error is measured against it
    names.sort(key=lambda n: (n != "policy_fp32.onnx", n))
    if not names:
        raise SystemExit(f"no policy_*.onnx under {bundle}")

    ref_report = {}
    report_path = bundle / "quantization_report.json"
    if report_path.exists():
        ref_report = json.loads(report_path.read_text()).get("variants", {})

    print(f"onnxruntime {ort.__version__}   providers={ort.get_available_providers()}")
    print(f"bundle: {bundle}")

    # one fixed random observation, reused everywhere so the accuracy check is apples-to-apples
    probe = make_session(bundle / names[0], 1)
    n_obs = int(probe.get_inputs()[0].shape[-1])
    rng = np.random.default_rng(0)
    obs32 = rng.standard_normal((1, n_obs), dtype=np.float32) * 0.3
    print(f"input dim: {n_obs}\n")

    baseline = None
    results = {}
    for name in names:
        path = bundle / name
        sess = make_session(path, args.threads[0])
        dtype = np.float16 if sess.get_inputs()[0].type == "tensor(float16)" else np.float32
        x = obs32.astype(dtype)
        out = np.asarray(sess.run(None, {sess.get_inputs()[0].name: x})[0], dtype=np.float32).ravel()
        if baseline is None or name == "policy_fp32.onnx":
            baseline = out
        err = float(np.max(np.abs(out - baseline)))

        entry = {
            "size_kb": round(path.stat().st_size / 1024, 1),
            "input_dtype": str(np.dtype(dtype)),
            "max_abs_err_action_vs_fp32": round(err, 6),
            # the policy output is scaled by 0.25 before it becomes a joint-angle residual
            "max_abs_err_deg": round(np.degrees(err * 0.25), 4),
        }
        for t in args.threads:
            entry[f"threads_{t}"] = bench(make_session(path, t), x, args.iters, args.warmup)
        results[name] = entry

        key = name.replace("policy_", "").replace(".onnx", "")
        ref = ref_report.get(key, {}).get("bench_1_thread", {}).get("p95_ms")
        best = min(entry[f"threads_{t}"]["p95_ms"] for t in args.threads)
        best_t = min(args.threads, key=lambda t: entry[f"threads_{t}"]["p95_ms"])
        line = f"{name:<26} {entry['size_kb']:>7.1f} KB   best p95 {best:6.3f} ms (threads={best_t})"
        if ref:
            line += f"   [x86 dev 1-thread p95 {ref:.3f} ms -> {best / ref:.1f}x slower]"
        if err:
            line += f"   err {entry['max_abs_err_deg']:.4f} deg"
        print(line)

    budget_ms = 10.0
    winner = min(results, key=lambda n: min(results[n][f"threads_{t}"]["p95_ms"] for t in args.threads))
    winner_p95 = min(results[winner][f"threads_{t}"]["p95_ms"] for t in args.threads)
    verdict = "PASS" if winner_p95 < budget_ms * 0.3 else ("TIGHT" if winner_p95 < budget_ms else "FAIL")
    print(f"\nfastest: {winner}  p95 {winner_p95:.3f} ms   vs {budget_ms:.0f} ms control period -> {verdict}")
    if winner != "policy_fp32.onnx":
        print("note: a non-fp32 variant won -- check its err column before adopting it "
              "(int8_static was 0.55 deg on the dev machine, which is too coarse).")

    payload = {"onnxruntime": ort.__version__, "n_obs": n_obs, "iters": args.iters, "variants": results}
    pathlib.Path(args.out).write_text(json.dumps(payload, indent=1))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
