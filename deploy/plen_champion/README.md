# PLEN champion deployment bundle (Phase 9)

Everything the on-robot controller needs for the project champion policy
**`model_1800.pt`** (Phase 8 student PPO fine-tune v3, `entropy_coef=0.001`, GUI-verified faster and
more stable than both the v13 teacher and the v2 distilled student).

Source run: `logs/rsl_rl/plen_student_ft/2026-07-20_03-03-32/` (archived at
`logs/stages/phase8_student_ft_v3/`). Lineage: teacher `plen_teacher/2026-07-17_21-28-46/model_8400.pt`
→ student `plen_student/2026-07-18_21-53-41/model_1799.pt` → this FT.

## Files

| file | what |
|---|---|
| `policy_fp32.onnx` | full-precision actor (shape-inferred copy of the exported `policy.onnx`) |
| `policy_fp16.onnx` | half-precision weights/math, **float32 in and out** (`keep_io_types`) |
| `policy_int8_dynamic.onnx` | INT8 weights, activation ranges computed per inference |
| `policy_int8_static.onnx` | INT8 QDQ, activations calibrated on 512 real observations |
| `deploy_ref.npz` | gait reference table + every control constant (see "Control loop" below) |
| `quantization_report.json` | the measurements reproduced in the table below |

Input: `obs`, shape `(1, 3100)` = `student_history_len(50) × frame_dim(62)`, newest frame LAST,
ring buffer zero-filled on boot. Output: `actions`, shape `(1, 12)`. Observation normalization is
**inside** the graph — feed raw proprio frames.

## Measured (x86 dev box — see the caveat)

Accuracy is against the FP32 graph on 512 real observations captured in closed loop; the degree
column converts the action error to actual joint-target error (`action_scale = 0.25` rad).

| variant | size | max action err | as joint target | 1 thread | 4 threads |
|---|---|---|---|---|---|
| fp32 | 624 KB | 0 | 0° | 0.124 ms | 0.127 ms |
| fp16 | 323 KB | 0.00094 | **0.013°** | 0.130 ms | 0.123 ms |
| int8_dynamic | 203 KB | 0.0384 | 0.55° | 0.520 ms | 0.478 ms |
| int8_static | 220 KB | 0.1012 | **1.45°** | 0.073 ms | 0.127 ms |

**These latencies are x86, not Pi.** They rank the variants; they do not predict board numbers.
Re-measure on the real hardware in Phase 10 — that is the phase gate, per `PLAN.md`.

Closed-loop check in sim (`cmd_speed_probe.py --policy_onnx`, 64 envs, same commands, fall% = share
of (env, step) pairs that fell): every variant matched the torch checkpoint, 0.0% falls everywhere.
Achieved speed at full command: torch 0.0262 m/s, fp32 0.0257, fp16 0.0252, int8_dynamic 0.0256,
int8_static 0.0241. Only `int8_static` showed a visible dip mid-range (0.0151 vs 0.0211 m/s at 80%
command) — consistent with its 1.45° target error.

## Which file to ship

- **Raspberry Pi 5 (Cortex-A76, ARMv8.2)** → **`policy_fp16.onnx`**. The A76 has native FP16
  arithmetic (FEAT_FP16), so half precision is a real speedup there, and the accuracy cost is
  0.013° of joint target — far below the servo's own backlash (0.0262 rad ≈ 1.5°). `int8_static`
  can use the A76's SDOT path and was the fastest variant even on x86, but it is the only variant
  that measurably changed the gait; try it only if FP16 misses the latency budget.
- **Raspberry Pi 4B (Cortex-A72, ARMv8.0)** → **`policy_fp32.onnx`**. The A72 has no FP16
  arithmetic (convert-only) and no SDOT, so FP16 buys size but not speed, and INT8 falls back to
  slow widening paths. `policy_fp16.onnx` is still the right pick if flash/RAM is the binding
  constraint rather than time.
- Budget check: the control period is **10 ms** (100 Hz policy). The model is 0.6 MB and runs in
  well under 1 ms on x86; even a 10× slowdown on an A72 leaves the budget intact. The end-to-end
  <20 ms target from `PLAN.md` is dominated by sensor read + servo write, not by this graph.
- `int8_dynamic` is dominated on every axis here (slower AND less accurate than fp16) — it is kept
  only as the calibration-free fallback if the static quantizer ever has to be re-run without
  observation data.

## Control loop (READ THIS — the ONNX actor alone is NOT a controller)

This policy is **residual**: the network outputs a correction on top of a feedforward gait
reference. Reproducing that reconstruction on the robot is mandatory. Every constant below is in
`deploy_ref.npz`, and its `target_rule` / `clock_rule` / `ema_rule` / `history_rule` string fields
are the authoritative spec — read them at load time rather than hardcoding.

```
per policy step (100 Hz):
  1. read sensors -> build the 62-dim proprio frame (same order as the "policy" obs group)
  2. push it into a 50-frame ring buffer (newest LAST), flatten -> (1, 3100) -> policy.onnx
  3. phase += policy_dt_s / gait_cycle_time_s, wrapped to [0,1)
     clock obs = (sin 2*pi*phase, cos 2*pi*phase)
     STAND (|cmd_vx| < stand_cmd_deadband_lin and |cmd_vy| < same and |cmd_wz| <
     stand_cmd_deadband_ang): freeze phase, publish (0, 0) as the clock obs -- sin^2+cos^2 = 0 is
     the unique stand signature the policy was trained on
  4. amp     = clamp(|cmd_vx| / imitation_full_speed, 0, 1)          (0 while standing)
     amp_eff = amp * clamp(t_since_start / ref_amp_ramp_s, 0, 1)     (re-ramp on every stand->walk)
     target  = default_leg_joint_pos + amp_eff * interp(ref_table, phase) + action_scale * action
  5. servo command chain at 1 kHz (10 substeps): q_cmd = ema_alpha*q_cmd + (1-ema_alpha)*target
```

Zero action while standing therefore holds the default pose exactly.

## Reproducing this bundle

```bash
source scripts/isaac_env.sh
RUN=logs/rsl_rl/plen_student_ft/2026-07-20_03-03-32
CKPT=$PWD/$RUN/model_1800.pt

# export actor + deployment constants, then capture real observations for calibration/parity
python scripts/rsl_rl/play.py --task PLEN-Flat-StudentFT-v0 --headless --device cuda --num_envs 4 \
    --load_run 2026-07-20_03-03-32 --checkpoint $CKPT --dump_ref
python scripts/rsl_rl/play.py --task PLEN-Flat-StudentFT-v0 --headless --device cuda --num_envs 16 \
    --load_run 2026-07-20_03-03-32 --checkpoint $CKPT --dump_obs 512

python scripts/rsl_rl/quantize_policy.py --onnx $RUN/exported/policy.onnx \
    --obs $RUN/exported/obs_sample.npy --outdir deploy/plen_champion

# validate a DEPLOYMENT artifact in closed loop (headless numbers, then the GUI verdict)
python scripts/rsl_rl/cmd_speed_probe.py --headless --device cuda --num_envs 64 \
    --fractions 0.0,0.5,0.8,1.0 --checkpoint $CKPT --policy_onnx deploy/plen_champion/policy_fp16.onnx
DISPLAY=:0 python scripts/rsl_rl/play.py --task PLEN-Flat-StudentFT-v0 --device cuda --num_envs 16 \
    --load_run 2026-07-20_03-03-32 --checkpoint $CKPT --policy_onnx deploy/plen_champion/policy_fp16.onnx
```
