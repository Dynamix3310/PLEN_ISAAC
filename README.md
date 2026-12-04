# PLEN-ISAAC — bipedal walking on $2 servos

**Sim-to-real deep reinforcement learning for a 3D-printed humanoid built from eighteen MG90S hobby
servos.** The premise: most legged-locomotion research runs on actuators that cost more per joint
than this entire robot. If software can compensate for cheap hardware, humanoid research stops
being gated on a five-figure budget.

<p align="center">
  <img src="docs/media/plen_walking_sim.gif" width="620" alt="PLEN walking in NVIDIA Isaac Lab">
  <br>
  <em>Champion policy in Isaac Lab — teacher–student distillation, proprioception only.</em>
</p>

Undergraduate research project funded by Taiwan's **National Science and Technology Council (NSTC)**.
Advisor: Prof. Chia-Feng Juang, Intelligent Information Laboratory, Department of Electrical
Engineering, National Chung Hsing University.

---

## Status — read this before anything else

This repository is an **honest work log, not a highlight reel.** Negative results are kept, dated,
and left in place.

| | state |
|---|---|
| Policy walks in simulation | ✅ Teacher, distilled student, and PPO-fine-tuned student all confirmed |
| Policy runs on the robot's own compute | ✅ ONNX on an Arduino UNO Q — **p95 1.909 ms**, 0 / 30 000 control-loop overruns in a 5-minute soak |
| Robot walks **suspended** | ✅ 2026-07-27 — **1.57 s gait cycle measured against the sim's 1.58 s**, zero watchdog trips across 22 509 control steps; a 3-minute soak ran 17 867 steps clean |
| Robot stands unaided **on the ground** | ✅ Track 3 (2026-11) — the symmetric policy stands hands-off; with the policy off the robot also holds its default pose for >10 s |
| Robot **walks hands-off on the ground** | ✅ **2026-12-03, Track 4** — a slow quasi-static gait walked **18.6 s and 15.3 s** before falling, servo outputs enabled throughout. Every faster gait before it fell within 1.4–5 s |
| Walks indefinitely | ❌ **Not yet.** Both runs end in a fall; the torso rocks about **2× more** than in simulation and leans a fixed 4–5° sideways that the simulation does not have |
| Simulator ranks policies the way the robot does | ⚠️ Only after a fix found 2026-12-05 — see [Track 4](#track-4--walking-on-the-floor). Before it, the simulator ranked the gait that walked **last** |

**The gap between "walks in simulation" and "walks on the floor" is what this project is actually
about**, and most of the measurement work below exists because of it.

---

## Track 4 — walking on the floor

Arms removed, 12 leg servos, ~0.77 kg, one MLP policy with a 24-step observation history at 100 Hz,
no potentiometer feedback. Full state, bundles and the running queue: [`TRACK4_STATUS.md`](TRACK4_STATUS.md).

**What made it walk** was not a stronger policy but a *slower* one. Candidate S keeps both feet on
the ground about half of each 3.2 s cycle and is penalized whenever its centre of mass leaves the
(shrunk) support polygon, so it never needs a fast catch step. Three robot-side fixes were also
required, each found from a first-step fall: a fixed gait-clock phase at the stand→walk switch, a
hip-yaw clamp, and clearing the policy's history between runs.

**The simulator disagreed.** In a MuJoCo knife-edge test (48 random small perturbations: CoM ±mm,
hip height, IMU mount angle), S walked the *fewest* cells:

| servo model in the test | B (fell in 1–5 s) | R (fell in 2–5 s) | **S (walked 15–18 s)** |
|---|---|---|---|
| fitted to the robot **hanging in the air** (no-load speed 3 rad/s) | 34 / 48 | 25 / 48 | 14 / 48 |
| same, no-load speed **halved** (1.5 rad/s) | 2 / 48 | 3 / 48 | **28 / 48** |
| same, torque reduced instead (0.13 Nm) | 3 / 48 | 0 / 48 | 1 / 48 |

The servo model had been fitted from step responses recorded while the robot was suspended. Halving
the motor's no-load speed — what a loaded servo looks like — is the first change that makes the
simulator rank the three policies the way the robot did, and the result holds on a second set of
cells. Reducing torque alone does not: everything collapses together. Isaac Lab's own fall-rate
metric does not correlate with the robot at all (the candidate it scores best walks 0 / 48 cells).
The next generation is being trained with randomized servo speed and selected with the
half-speed test.

---

## Why cheap servos are hard

An MG90S costs about USD $2. Its datasheet promises 10.47 rad/s. Here is what ten of them actually
do, measured on a bench rig, per joint:

| | datasheet / naive sim | measured (10 leg servos) |
|---|---|---|
| Loaded speed | 10.47 rad/s (no load) | **4.45 – 9.13** rad/s (median 6.0) |
| Backlash deadband | 0.0262 rad (assumed) | **0.026 – 0.069** rad (median 0.038) |
| Dead time | modelled separately | **40.5 – 96.3 ms** |
| t90 | — | **120 – 197 ms** |

**The finding that matters is not the spread — it is that the spread is *fixed*.** Dead time varies
2.4×, speed 2.1×, backlash 2.6× across joints, and the slow joint is *always* the slow joint. It is
a per-unit manufacturing signature, not noise.

Standard domain randomization samples once per episode, so every joint inside a sampled world still
shares one value. **That is a structural mismatch, not a constant waiting to be retuned.**

Two further measured defects, both invisible in simulation:

- **Steady-state error is a torque shortfall, not deadband.** Three competing hypotheses were tested
  against 342 recorded trajectories; two were falsified. Error grows with *both* load and amplitude
  (1.68× and 1.95× worse weight-bearing than suspended, on two independent joints) — the signature
  of insufficient torque. A leg joint stalls when the supported centre of mass is **43–51 mm** from
  its axis, on a **133 mm** leg.
- **Scanning the potentiometer wipers disturbs the servos' own feedback.** The ten servos whose
  wipers are tapped for joint feedback tremble; the four arm servos and two hip yaws — same board,
  same rail, no tap — do not. A 10 kΩ series resistor on five channels changed nothing, as expected:
  it cannot stop the ADC's charge injection, only slow the recovery.

---

## Method

Three-stage privileged (teacher–student) learning, following Lee et al., Kumar et al. and
Hwangbo et al., with the architecture adapted from Katayama et al. (arXiv:2504.00614).

```
Stage 1 ─ PPO teacher            privileged: terrain, friction, contact state, external force
   │                             + RND intrinsic reward, to escape the stand-still local optimum
   ▼
Stage 2 ─ TCN belief encoder     student sees proprioception only; a temporal convolutional
   │                             network over 50 frames (0.5 s @ 100 Hz) reconstructs the
   │                             privileged state it cannot observe
   ▼
Stage 3 ─ asymmetric fine-tune   critic keeps the privileged observations, actor does not
```

| | dim | contents |
|---|---|---|
| Actor (`policy`) | **62** | proprioception + gait-clock sin/cos |
| Critic (`state`) | **114** | 62 proprioceptive + 52 privileged |
| Student history | 50 × 62 | 0.5 s window consumed by the TCN |
| Actions | **12** | leg joint position targets |

**Simulation** — NVIDIA Isaac Lab; physics at 1 kHz, decimation 10 → **100 Hz control**;
**4 096 parallel environments** on one GPU.

**Domain randomization** — friction, restitution, gravity perturbation, external push, body mass,
centre of mass, actuator gain, IMU noise, system latency.

**Sensing** — three MPU-6050 IMUs (both feet + torso) synchronized over I²C at 100 Hz. Rigid printed
feet cannot carry force-torque sensors, so the TCN infers terrain from foot vibration instead. Joint
feedback comes from potentiometer taps on 10 of the 12 leg channels.

> **Joint feedback is load-bearing, and this was measured rather than assumed.** Feeding the policy
> its own commands instead of measured joint state makes the robot **walk backwards and fall ~150×
> more often.** The potentiometer teardown could not be skipped.

---

## Deployment

Policy exported to ONNX and quantized, with numerical parity checked against **real captured
observations** rather than synthetic input.

| variant | size | max joint-target error | note |
|---|---|---|---|
| `policy_fp32.onnx` | 624 KB | 0 (reference) | **ship this on cores without `asimdhp`** |
| `policy_fp16.onnx` | 323 KB | **0.0134°** | an order of magnitude under the servo's own 1.5° backlash |
| `policy_int8_dynamic.onnx` | 203 KB | 0.550° | calibration-free fallback |
| `policy_int8_static.onnx` | 203 KB | 1.45° | fastest measured, and the **only** variant that changed the gait |

Closed-loop check at 64 environments: every variant matched the Torch checkpoint with **0.0 % falls.**

**On the real board — Arduino UNO Q (QRB2210 Linux side + STM32U585 real-time side):**

| test | result |
|---|---|
| `policy_fp32.onnx` inference | **p95 1.909 ms** |
| 5-minute soak | **0 / 30 000 overruns**, loop p95 2.976 ms, 48 °C plateau, no heatsink |
| UART bridge @ 1 Mbaud | one-way push **0.219 ms**, 2000 / 2000 delivered |
| Control loop | pipelined, not request/response — 2.7 ms per cycle instead of 8.5 |

**fp16 is *slower* than fp32 on this board.** The QRB2210's Kryo-V2 cores lack `asimdhp`, so
half-precision falls back to widening paths. Advice that holds for a Pi 5 inverts here — which is
why the board was measured instead of assumed.

**The largest hardware win was one line of configuration.** Raising the I²C clock from 100 kHz to
400 kHz took the MCU tick from **10.2 ms to 6.5 ms** and killed overruns outright (45.4/s → 0).
Writing all twelve channels then cost +138 µs and 100 Hz PWM another +116 µs — both affordable only
*because* of the bus change.

---

## What the simulator was getting wrong

| | sim assumed | measured on hardware |
|---|---|---|
| Transport latency | 0–10 ms, uniform | **26–42 ms**, tail to **74–111 ms** |
| Full control loop | 34 ms (summed at full width) | **22.4 ms** — tick, command period and PWM frame are each *half*-period phasing terms |
| PWM update | 50 Hz zero-order hold | 100 Hz |
| Command quantization | 0.01 rad | 0.0043 rad (PCA9685 LSB) |
| Torso IMU mount | ideally aligned | **11.17° off**, measured, now corrected in software |

Retraining against the *measured* latency produced the current Track 2 champion: acceptance-band
survival **64.9 % → 88.0 %**, arm asymmetry 10× better with no arm reward term at all. Survival is
monotone in latency — 64.9 % at 34 ms, 88.0 % at 22.4 ms, 95.2 % at 8.5 ms. **There is no knee.
Every millisecond counts, and the last ones count most.**

---

## Negative results (kept on purpose)

- **The simulator's favourite gait was the robot's worst, twice.** In Track 4 the MuJoCo knife-edge
  test ranked the gait that walked 15–18 s on the floor last of three, and Isaac Lab's fall rate
  picked a candidate that walks none of the half-speed cells. Both were measuring a servo fitted
  with no load on it. *Validate the validator against the robot before using it to choose.*
- **More training made the numbers better and the gait worse.** `model_3999` beat `model_1800` on
  every scalar — mean reward −27 → 68, episode length 18.6 → 735 — and lost the side-by-side visual
  comparison. `model_1800` remains the champion. *Watch the robot, not the curves.*
- **A centre-of-mass randomization ramp** peaked at iteration 2700, then declined for 1000 more.
  Reverted.
- **Rejected actuator-model levers**, each tested, each a dead end: global acceleration bound, joint
  friction, torque scaling, a second-order servo loop (9 of 10 joints improved 0 %; fits came back
  overdamped, ζ 2.45–3.00), deadband ×1.5/×2.0, gear lash ×1.5.
- **The arm asymmetry is latency-driven. The torso roll is not.** Retraining fixed the arms 10× and
  moved the roll by 0.01°. They were one problem in the plan and are two in reality.
- **Four "model errors" that turned out to be measurement errors:** medians pooled over different
  amplitude sets; a median-across-amplitudes applied as a hard slew cap; a feedback lag that
  double-counted the loop's own phase; a ±20 % tolerance band narrower than the reference's own
  repeat scatter. → *Before treating a residual as a model error, check that the two numbers being
  compared are the same measurement.*

The actuator model now carries **zero fitted parameters** — every value is measured. It still fails
11 of 25 gate criteria (speed 4/24, median absolute deviation 13.6 %; t90 6/25, 10.3 %), all at
15–30° amplitude. The bench's own repeat scatter at 15° is 25.9 %. **Fitting below that is fitting
noise**, which this project has done twice and does not intend to do again.

---

## Repository layout

```
source/PLEN_ISSAC/          Isaac Lab extension — env, rewards, actuator proxy, TCN student
scripts/rsl_rl/             train / play / distill, ONNX quantization, and the probe suite
scripts/tools/              URDF conversion, robot inspection, stand check
deploy/plen_champion/       four ONNX variants + on-robot reference controller
deploy/HARDWARE_UNOQ.md     Arduino UNO Q bring-up (written as a diff against the ESP32 plan)
deploy/unoq_bringup/        the five bring-up tests and their measured results
PLAN.md                     11-phase roadmap
HANDOFF.md                  full session-by-session state
TRACK2_SIM2REAL.md          every measured sim/real gap, with evidence strength per row
TRACK2_LOG.md               dated experiment log — hypotheses, refutations, derivations
TRACK4_STATUS.md            Track 4 (floor walking): current state, acceptance test, queue
scripts/mujoco/             MuJoCo sim2sim, servo fits, knife-edge robustness grid
deploy/plen_t4_noarm_ws_*/  Track 4 on-robot bundles (S = walked hands-off, T = next)
deploy/plen_t4_steplat/     on-robot servo latency probe (step input while suspended)
```

Long-lived worktrees: **track 1** (12-DOF, deployment, hardware), **track 2** (18-DOF, terrain,
high-fidelity MG90S; Track 3 standing grew out of it) and **track 4** (floor walking). GPU work is
serialized between them.

---

## Reproducing

Requires [Isaac Lab](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html).

```bash
python -m pip install -e source/PLEN_ISSAC
python scripts/list_envs.py                              # available tasks
python scripts/rsl_rl/train.py --task=<TASK> --headless  # train
python scripts/rsl_rl/play.py  --task=<TASK>             # watch a checkpoint
python scripts/rsl_rl/play.py  --task=<TASK> --policy_onnx deploy/plen_champion/policy_fp32.onnx
python scripts/rsl_rl/quantize_policy.py                 # quantize + parity + benchmark
```

Deployment details, joint mapping, calibration order and packet semantics are in
`deploy/plen_champion/README.md` and `deploy/HARDWARE_ESP32.md`.

---

## Hardware

| | |
|---|---|
| Platform | PLEN2 derivative, re-modelled for MG90S mounts |
| Structure | 3D-printed PETG; ~0.77 kg as built (the first model assumed 0.36 kg) |
| Actuation | 18 × MG90S in the full body, 12 of them in the legs (Track 4 walks with the arms removed), driven through a PCA9685 |
| Sensing | 3 × MPU-6050 (both feet + torso) @ 100 Hz I²C; potentiometer taps on 10 leg joints |
| Compute | Arduino UNO Q (QRB2210 + STM32U585); Raspberry Pi 4B/5 + ESP32 also supported |

---

## References

Katayama et al., arXiv:2504.00614 · Lee et al. (2020) · Kumar et al. (2021) · Hwangbo et al. (2019)
· Burda et al. (RND, 2018) · Bai et al. (TCN, 2018) · Gu et al. (Humanoid-Gym) · Radosavovic et al.
· Haarnoja et al. (2024)

Built on the [Isaac Lab project template](https://github.com/isaac-sim/IsaacLabExtensionTemplate)
and the open-source [PLEN2](https://plen.jp/) platform.

---

## Author

**Yun-Wei (Aaron) Tsai** — National Chung Hsing University
[github.com/Dynamix3310](https://github.com/Dynamix3310) · fatibrother@gmail.com
