<div align="center">

# PLEN-ISAAC

### Bipedal walking on $2 servos — sim-to-real reinforcement learning for a 3D-printed humanoid

[![Isaac Sim](https://img.shields.io/badge/Isaac%20Sim-5.1-76B900?logo=nvidia&logoColor=white)](https://docs.isaacsim.omniverse.nvidia.com/)
[![Isaac Lab](https://img.shields.io/badge/Isaac%20Lab-2.x-76B900)](https://isaac-sim.github.io/IsaacLab/)
[![MuJoCo](https://img.shields.io/badge/MuJoCo-4.0-1f6feb)](https://mujoco.org/)
[![Python](https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.7-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Platform](https://img.shields.io/badge/platform-linux--64-lightgrey)](#getting-started)
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow.svg)](LICENSE)
[![Robot](https://img.shields.io/badge/robot-walks%20hands--off-brightgreen)](#results)

[**Results**](#results) · [**Method**](#method) · [**Deployment**](#deployment) · [**Getting started**](#getting-started) · [**Hardware**](#hardware) · [**Work log**](TRACK4_STATUS.md)

<table>
  <tr>
    <th>Real robot — hands-off, real time</th>
    <th>Same policy — MuJoCo sim2sim</th>
  </tr>
  <tr>
    <td align="center"><a href="docs/media/real_walk_floor.mp4"><img src="docs/media/real_walk_floor.gif" height="420" alt="PLEN walking hands-off on a wooden floor"></a></td>
    <td align="center"><a href="docs/media/sim_mujoco_S.mp4"><img src="docs/media/sim_mujoco_S.gif" height="420" alt="The same policy walking in MuJoCo"></a></td>
  </tr>
</table>

<sub>Policy <b>S</b> (quasi-static gait, 3.2 s cycle), 2026-12-03. Click a clip for the full-length video. No strap, no hands.</sub>

</div>

---

Most legged-locomotion research runs on actuators that cost more per joint than this entire robot.
**PLEN-ISAAC asks whether software can make up for hardware**: a 3D-printed PLEN2-derived humanoid,
twelve USD $2 MG90S hobby servos in the legs, three MPU-6050 IMUs, and a policy trained entirely in
simulation that runs on the robot's own Arduino UNO Q.

Undergraduate research project funded by Taiwan's **National Science and Technology Council (NSTC)**.
Advisor: Prof. Chia-Feng Juang, Intelligent Information Laboratory, Department of Electrical
Engineering, National Chung Hsing University.

This repository is an **honest work log, not a highlight reel**: negative results are kept, dated,
and left in place.

## News

- **2026-12-05** — Found why the simulator ranked the walking policy *last*: the servo model was
  fitted with the robot hanging in the air. Halving the motor's no-load speed (a loaded servo) makes
  the simulator rank policies the way the robot does. Next generation now trains with randomized
  servo speed. → [Results](#why-the-simulator-picked-the-wrong-gait)
- **2026-12-03** — 🎉 **First hands-off walk on the floor**: 18.6 s and 15.3 s with a slow
  quasi-static gait. Every faster gait before it fell within 1.4–5 s.
- **2026-11** — Track 3: the symmetric policy stands hands-off on the ground.
- **2026-07-27** — Robot walks **suspended**: 1.57 s gait cycle against the simulator's 1.58 s, zero
  watchdog trips over 22 509 control steps.
- **2026-07** — Policy runs on the robot's own compute: ONNX on an Arduino UNO Q, p95 1.909 ms.

## Highlights

| | |
|---|---|
| 🦿 **Walks on the floor, hands-off** | 18.6 s / 15.3 s on a 0.77 kg robot driven by $2 servos, policy trained only in simulation |
| 🔬 **Measured, not assumed** | per-joint servo speed, backlash and dead time on a bench rig; latency measured on the robot; the actuator model carries zero fitted parameters |
| 🔁 **Isaac Lab → MuJoCo → robot** | every candidate is checked in a second simulator against 48 random perturbations before it touches hardware |
| 🧠 **Runs on the robot** | 100 Hz closed loop on an Arduino UNO Q; ONNX parity checked against real captured observations |
| 📉 **Negative results kept** | the simulator's favourite gait was the robot's worst — twice. Both are documented with the fix |

## Status

| | state |
|---|---|
| Walks in simulation | ✅ Isaac Lab and MuJoCo, every track |
| Runs on the robot's own compute | ✅ Arduino UNO Q — **p95 1.909 ms** inference, 0 / 30 000 overruns in a 5-minute soak |
| Walks **suspended** | ✅ 2026-07-27 — gait cycle within 1 % of the simulator |
| Stands unaided on the ground | ✅ Track 3 — policy on; with the policy off the robot also holds its pose for >10 s |
| **Walks hands-off on the ground** | ✅ **2026-12-03** — 18.6 s and 15.3 s, servo outputs enabled throughout |
| Walks indefinitely | ❌ **Not yet.** Both runs end in a fall. The torso rocks ~2× more than in simulation and leans a fixed 4–5° sideways that the simulation does not have |
| Simulator ranks policies like the robot | ⚠️ Since 2026-12-05 only, and only with the loaded-servo test below |

---

## Results

### Sim2Sim2Real

| Isaac Lab (training, Track 1) | MuJoCo (sim2sim check, Track 4) | Real robot (Track 4) |
|---|---|---|
| <img src="docs/media/plen_walking_sim.gif" height="260" alt="Isaac Lab"> | <a href="docs/media/sim_mujoco_S.mp4"><img src="docs/media/sim_mujoco_S.gif" height="260" alt="MuJoCo"></a> | <a href="docs/media/real_walk_desk.mp4"><img src="docs/media/real_walk_desk.gif" height="260" alt="Real robot on a desk"></a> |

Full-length videos: [floor, 22 s](docs/media/real_walk_floor.mp4) · [desk, 18 s](docs/media/real_walk_desk.mp4) ·
[MuJoCo S, 20 s](docs/media/sim_mujoco_S.mp4) · [MuJoCo T, 20 s](docs/media/sim_mujoco_T.mp4).

### What made it walk

The robot walked once the policy got **slower**, not stronger. Policy S keeps both feet on the ground
for about half of each 3.2 s cycle and is penalized whenever its centre of mass leaves a support
polygon shrunk to 60 % of the sole, so it never needs a fast catch step. Three robot-side fixes were
also required, each traced from a first-step fall:

| fix | symptom it removed |
|---|---|
| Gait clock jumps to a fixed phase (0.15) at the stand→walk switch | from a bad phase the robot fell ~1 s after the walk command |
| Hip-yaw clamp ±0.25 rad | the robot turned 30–45° on its first steps |
| Policy history cleared on every STOP→START | each run started from the pose the previous run fell in |

| policy | gait | hands-off on the robot |
|---|---|---|
| B | 1.6–2.4 s cycle | falls backwards in 1.4–5 s |
| R | B + generalized CoM/mass | falls backwards in 2–5 s |
| **S** | **quasi-static, 3.2 s cycle** | **18.6 s and 15.3 s** |

### Why the simulator picked the wrong gait

Every candidate is screened in MuJoCo against 48 random small perturbations (CoM −6…+3 mm and ±2 mm
sideways, hip mount ±1 mm, IMU mount ±2° pitch / ±1° roll). The screen ranked S **last**. The servo
model in that screen had been fitted from step responses recorded while the robot was suspended:

| servo model in the screen | B | R | **S** |
|---|---|---|---|
| fitted **suspended** (no-load speed 3 rad/s) | 34 / 48 | 25 / 48 | 14 / 48 |
| torque reduced to 0.13 Nm | 3 / 48 | 0 / 48 | 1 / 48 |
| **no-load speed halved** (1.5 rad/s) | 2 / 48 | 3 / 48 | **28 / 48** |
| same, second set of cells | 4 / 48 | 8 / 48 | **29 / 48** |

Cells walked to the end. Halving the no-load speed — what a loaded servo looks like — is the first
change that reproduces the robot's ranking; reducing torque alone collapses everything together.
Isaac Lab's own fall-rate metric does not correlate with the robot at all (its best-scored candidate
walks 0 / 48 cells). The half-speed screen is now the acceptance test, and the next generation is
trained with servo speed randomized from 1.0 to 5.2 rad/s.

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

The project runs in **tracks**, each a long-lived branch with its own question:

| track | question | outcome |
|---|---|---|
| 1 | Can a 12-DOF policy trained in Isaac Lab run on the robot's own board? | ✅ walks suspended, gait cycle within 1 % |
| 2 | 18-DOF full body, terrain, a high-fidelity MG90S model | actuator model with zero fitted parameters; latency measured |
| 3 | Can it stand on the floor? | ✅ symmetric policy stands hands-off |
| 4 | Can it walk on the floor? | ✅ 18.6 s hands-off — see [Results](#results) |

### Track 4 policy (the one that walks)

| | |
|---|---|
| Network | MLP actor (512-256-128) over a **24-step (0.24 s) history** of 42-dim observations (1 008 inputs), asymmetric critic with privileged state, Lipschitz-constrained policy (LCP) gradient penalty for smooth actions |
| Observations | command, torso accelerometer / gyro / gravity vector, both foot IMUs, previous action, gait-clock sin/cos — **no joint encoders** |
| Actions | joint position targets at 100 Hz (12 legs; arms removed on the robot) |
| Actuator | physical MG90S model: DC torque–speed line, proportional band, gear lash, dead time, with per-env randomization of stall torque, band, latency and (from 2026-12-05) no-load speed |
| Training | PPO, 4 096 parallel envs, Isaac Lab; each candidate fine-tuned from its predecessor |
| Acceptance | MuJoCo sim2sim + the 48-cell loaded-servo screen, then hands-off timing on the robot |

### Track 1 pipeline (teacher–student)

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

**Track 4 bundles** (`deploy/plen_t4_noarm_ws_*_ph015_yaw25/`) carry the ONNX policy, the reference
controller `pi5_run.py`, and the robot-side switches `START_PHASE`, `YAW_CLAMP`, `NOPOT`,
`FOOT_AUTOFAKE`. Each is parity-checked (`python pi5_run.py --parity`, max error ~1e-6) before it is
pushed with `scripts/t4_push_bundle.sh`.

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

| | sim assumed (Track 4) | measured on hardware |
|---|---|---|
| Servo no-load speed | 3 rad/s (fitted suspended) | behaves like ~1.5 rad/s under load (inferred from ranking, not yet measured directly) |
| Torso sway while walking | — | ~2× the simulation |
| Static torso roll | 0° | 4–5°, cause unknown |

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

## Getting started

Requires [Isaac Lab](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html)
(tested with Isaac Sim 5.1) and, for sim2sim, a separate Python env with `mujoco` and `onnxruntime`.

```bash
python -m pip install -e source/PLEN_ISSAC
python scripts/list_envs.py                                   # available tasks

# train a Track 4 candidate (fine-tune from a checkpoint)
python scripts/rsl_rl/train.py --headless --num_envs 4096 \
    --task PLEN-Track4-Walk-QuasiStatic-LCP-Hist-NoArm-v0 \
    --resume --load_run <run> --checkpoint model_<N>.pt

# sim2sim: run an on-robot bundle in MuJoCo
python scripts/mujoco/sim2sim.py --bundle deploy/plen_t4_noarm_ws_S_15244_ph015_yaw25 \
    --delays 40 --stall 0.20 --pband 0.10 --walk-s 20 --video out.mp4

# acceptance: the loaded-servo knife-edge screen (48 random cells, 18 s walk)
KNIFE_OMEGA0=1.5 KNIFE_WALK_S=18 python scripts/mujoco/knife_grid.py \
    deploy/plen_t4_noarm_ws_T_16543_ph015_yaw25 --mc 48
```

Track 1 (12-DOF) quick start, quantization and board bring-up are in `deploy/plen_champion/README.md`,
`deploy/HARDWARE_UNOQ.md` and `deploy/HARDWARE_ESP32.md`.

## Repository layout

```
source/PLEN_ISSAC/           Isaac Lab extension — envs, rewards, MG90S actuator models, robot assets
scripts/rsl_rl/              train / play / distill, ONNX export and quantization, probes
scripts/mujoco/              MuJoCo sim2sim, servo fits, knife-edge robustness screen
scripts/t4_*.py|sh           Track 4 evaluation, bundling and training queue
deploy/plen_t4_noarm_ws_*/   Track 4 on-robot bundles (S = walked hands-off, T = next)
deploy/plen_t4_steplat/      on-robot servo latency probe (step input while suspended)
deploy/plen_champion/        Track 1 bundle: four ONNX variants + reference controller
deploy/HARDWARE_UNOQ.md      Arduino UNO Q bring-up
TRACK4_STATUS.md             Track 4: current state, acceptance test, running queue
TRACK2_SIM2REAL.md           every measured sim/real gap, with evidence strength per row
TRACK2_LOG.md                dated experiment log — hypotheses, refutations, derivations
paper/                       draft paper: "What $2 Servos Actually Do"
```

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

## Citation

```bibtex
@misc{tsai2026plenisaac,
  title  = {PLEN-ISAAC: Sim-to-Real Bipedal Walking on \$2 Hobby Servos},
  author = {Tsai, Yun-Wei},
  year   = {2026},
  howpublished = {\url{https://github.com/Dynamix3310/PLEN_ISAAC}},
  note   = {NSTC undergraduate research project, National Chung Hsing University}
}
```

## Acknowledgements

Built on [Isaac Lab](https://github.com/isaac-sim/IsaacLab) and its
[extension template](https://github.com/isaac-sim/IsaacLabExtensionTemplate),
[RSL-RL](https://github.com/leggedrobotics/rsl_rl), [MuJoCo](https://github.com/google-deepmind/mujoco),
and the open-source [PLEN2](https://plen.jp/) platform. Method references: Katayama et al.
(arXiv:2504.00614), Lee et al. (2020), Kumar et al. (2021), Hwangbo et al. (2019), Burda et al.
(RND, 2018), Bai et al. (TCN, 2018), Gu et al. (Humanoid-Gym), Radosavovic et al., Haarnoja et al. (2024).

## License

Released under the [MIT License](LICENSE). Files that came from the Isaac Lab extension template keep
their original BSD-3-Clause headers. The PLEN2 platform it builds on is a separate open-source project
with its own license.

## Author

**Yun-Wei (Aaron) Tsai** — National Chung Hsing University ·
[github.com/Dynamix3310](https://github.com/Dynamix3310) · fatibrother@gmail.com
