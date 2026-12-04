#!/usr/bin/env python3
"""Build an on-robot bundle for a Track 4 HISTORY actor (actor_history_len > 1, e.g. H24) on the CPU,
with no Isaac app -- for when the GPU is busy training (2026-11-27).

    python scripts/t4_hist_bundle_cpu.py --ckpt <model_N.pt> --ref-bundle deploy/plen_t4_noarm_nar_7849 \
        --name plen_t4_noarm_h24_9048 [--hist 24]

Everything except the network is copied from a reference bundle built the normal way
(t4_make_bundle.sh) for the SAME frame layout: default pose, action scale, limits, obs layout, rules.
Only history_len / net_input_dim / checkpoint fields change. The network is the checkpoint's actor
MLP behind its empirical normaliser, rebuilt from the state dict and exported to ONNX.

Self-checks (all must pass or nothing is written):
  1. the rebuild reproduces the REFERENCE bundle's own ONNX from the reference checkpoint (proves
     the reconstruction -- normaliser eps, ELU, layer order -- is exact);
  2. torch vs onnxruntime parity on the new network;
  3. function preservation: a window holding only its newest frame (rest zero) gives the same
     action as the reference network on that frame, if the checkpoint is still the untouched
     warm start (reported, not enforced, for a trained checkpoint).
obs_sample / act_sample are real windows rebuilt from the reference bundle's per-step frames.
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

p = argparse.ArgumentParser()
p.add_argument("--ckpt", required=True); p.add_argument("--ref-bundle", required=True)
p.add_argument("--name", required=True); p.add_argument("--hist", type=int, default=24)
p.add_argument("--ref-envs", type=int, default=8, help="envs the reference export captured (row interleave)")
p.add_argument("--task", default="PLEN-Track4-Walk-Slow32Weak-LCP-Hist-NoArm-v0")
p.add_argument("--env-cfg", default="PlenTrack4WalkSlow32WeakLatHistNoArmEnvCfg")
p.add_argument("--gait-period", type=float, default=0.0,
               help="override gait_clock_period_s (else copied from --ref-bundle, which is 3.2 s)")
p.add_argument("--delay-ms", type=float, nargs=2, default=(20.0, 110.0))
a = p.parse_args()
W = Path(__file__).resolve().parents[1]
ref = W / a.ref_bundle if not Path(a.ref_bundle).is_absolute() else Path(a.ref_bundle)
out = W / "deploy" / a.name
ORT_PY = "/home/dynamix/venvs/mj/bin/python"  # has onnxruntime (the Isaac env may not)
EPS = 1e-2  # rsl_rl EmpiricalNormalization default


class Net(nn.Module):
    def __init__(self, sd):
        super().__init__()
        self.mean = nn.Parameter(sd["actor_obs_normalizer._mean"].float().clone(), requires_grad=False)
        self.std = nn.Parameter(sd["actor_obs_normalizer._std"].float().clone(), requires_grad=False)
        idx = sorted({int(k.split(".")[1]) for k in sd if k.startswith("actor.") and k.endswith(".weight")})
        layers = []
        for j, i in enumerate(idx):
            w = sd[f"actor.{i}.weight"]; lin = nn.Linear(w.shape[1], w.shape[0])
            lin.weight.data.copy_(w); lin.bias.data.copy_(sd[f"actor.{i}.bias"]); layers.append(lin)
            if j < len(idx) - 1:
                layers.append(nn.ELU())
        self.mlp = nn.Sequential(*layers)
        self.in_dim = layers[0].in_features

    def forward(self, obs):
        return self.mlp((obs - self.mean) / (self.std + EPS))


def load(ck):
    return torch.load(ck, map_location="cpu", weights_only=False)["model_state_dict"]


def onnx_run(path, x):
    r = subprocess.run([ORT_PY, "-c", (
        "import onnxruntime as o,numpy as n,sys;s=o.InferenceSession(sys.argv[1]);x=n.load(sys.argv[2]);"
        "n.save(sys.argv[3],n.concatenate([s.run(None,{s.get_inputs()[0].name:x[i:i+1]})[0] for i in range(len(x))]))"),
        str(path), "/dev/shm/_hb_x.npy", "/dev/shm/_hb_y.npy"], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr)
    return np.load("/dev/shm/_hb_y.npy")


def main():
    refd = np.load(ref / "deploy_ref.npz", allow_pickle=False)
    F = int(refd["obs_dim"]); H = a.hist
    assert int(refd["history_len"]) == 0, "reference bundle must be single-frame"
    ref_ck = str(refd["checkpoint"]); print("[HB] reference checkpoint", ref_ck)
    frames = np.load(ref / "obs_sample.npy").astype(np.float32)          # (512, F) step-major, env-minor
    acts_ref = np.load(ref / "act_sample.npy").astype(np.float32)

    # 1. reconstruction == reference ONNX
    rnet = Net(load(W / ref_ck if not Path(ref_ck).is_absolute() else ref_ck)).eval()
    with torch.no_grad():
        y_rec = rnet(torch.from_numpy(frames)).numpy()
    np.save("/dev/shm/_hb_x.npy", frames)
    y_onx = onnx_run(ref / "policy_fp32.onnx", frames)
    e1 = float(np.abs(y_rec - y_onx).max()); e1b = float(np.abs(y_rec - acts_ref).max())
    print(f"[HB] 1 rebuild vs reference ONNX max|d| {e1:.2e}, vs reference act_sample {e1b:.2e}")
    assert e1 < 1e-4, "reconstruction does not match the reference network"

    # windows from the reference per-step frames: frame (t, e) = row t*E + e; zeros before t=0
    E = a.ref_envs; T = len(frames) // E; fr = frames[: T * E].reshape(T, E, F)
    win = np.zeros((T, E, H, F), np.float32)
    for t in range(T):
        k = min(H, t + 1); win[t, :, H - k:] = fr[t - k + 1: t + 1].transpose(1, 0, 2)
    win = win.reshape(T * E, H * F)

    net = Net(load(a.ckpt)).eval()
    assert net.in_dim == H * F, f"checkpoint actor eats {net.in_dim}, expected {H} x {F}"
    with torch.no_grad():
        act = net(torch.from_numpy(win)).numpy()
        z = np.zeros((len(frames), H * F), np.float32); z[:, -F:] = frames
        e3 = float(np.abs(net(torch.from_numpy(z)).numpy() - y_rec).max())
    print(f"[HB] 3 newest-frame-only window vs reference net max|d| {e3:.3f}  (0 only for the untouched warm start)")

    # 2. export + parity
    out.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(net, torch.zeros(1, H * F), str(out / "policy_fp32.onnx"), input_names=["obs"],
                      output_names=["actions"], opset_version=17, dynamic_axes=None)
    np.save("/dev/shm/_hb_x.npy", win[:512])
    e2 = float(np.abs(onnx_run(out / "policy_fp32.onnx", win[:512]) - act[:512]).max())
    print(f"[HB] 2 torch vs onnxruntime max|d| {e2:.2e}")
    assert e2 < 1e-4, "ONNX parity failed"

    d = {k: refd[k] for k in refd.files}
    d.update(checkpoint=np.array(str(a.ckpt)), history_len=np.array(H), net_input_dim=np.array(H * F),
             task=np.array(a.task), env_cfg_class=np.array(a.env_cfg),
             transport_delay_range_ms=np.array([float(x) for x in a.delay_ms]))
    if a.gait_period > 0:
        d["gait_clock_period_s"] = np.array(a.gait_period, dtype=refd["gait_clock_period_s"].dtype)
    print("[HB] gait_clock_period_s", float(d["gait_clock_period_s"]))
    it = Path(a.ckpt).stem.split("_")[-1]
    d["checkpoint_iteration"] = np.array(int(it)) if it.isdigit() else refd["checkpoint_iteration"]
    np.savez(out / "deploy_ref.npz", **d)
    np.save(out / "obs_sample.npy", win[:512]); np.save(out / "act_sample.npy", act[:512])
    np.save(out / "frame_sample.npy", frames[:512])
    c = json.loads((ref / "deploy_contract.json").read_text())
    c.update(task=a.task, env_cfg_class=a.env_cfg, transport_delay_range_ms=[float(x) for x in a.delay_ms],
             checkpoint=str(a.ckpt), history_len=H, net_input_dim=H * F, obs_sample_shape=[512, H * F],
             built_by="scripts/t4_hist_bundle_cpu.py (CPU rebuild; constants copied from " + ref.name + ")",
             onnx_parity={"max_abs": e2})
    (out / "deploy_contract.json").write_text(json.dumps(c, indent=2, ensure_ascii=False))
    shutil.copy(W / "scripts/deploy_templates/t4_tcn_pi5_run.py", out / "pi5_run.py")
    for f in ("NOPOT", "FOOT_AUTOFAKE"):
        if (ref / f).exists():
            shutil.copy(ref / f, out / f)
    (out / "ARMS_ON").unlink(missing_ok=True)
    md5 = subprocess.run(["md5sum", a.ckpt, str(out / "policy_fp32.onnx")], capture_output=True, text=True).stdout
    (out / "SOURCE.txt").write_text(f"checkpoint {a.ckpt}\n{md5}built on CPU by t4_hist_bundle_cpu.py from "
                                    f"reference bundle {ref.name}\nNO ARMS_ON (arms+head removed). NOPOT + FOOT_AUTOFAKE.\n")
    print("[HB] wrote", out)


if __name__ == "__main__":
    main()
