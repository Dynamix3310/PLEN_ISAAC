# Track 2 standing champion — on-robot bundle

Built 2026-08-10. This is the deployment bundle for **Track 2's** push-recovery *standing* policy.
It is not Track 1's walker and the two are not interchangeable: 16 actions against 12, a single
72-wide observation against a 50-frame history of 62, and no gait clock at all.

```
task        PLEN-Track2-Stand-RealLat-v0
checkpoint  logs/rsl_rl/plen_teacher/2026-08-10_01-40-18/model_3749.pt
verdict     GUI-confirmed by the operator, 2026-08-10
transport   17.134-27.678 ms  (the MEASURED loop, not the old 26-42 overestimate)
```

| file | what it is |
|---|---|
| `pi5_run.py` | the controller. Named for Track 1's file **on purpose** — see below |
| `deploy_ref.npz` | the deployment contract: joint order, default pose, scales, limits, obs layout |
| `deploy_contract.json` | the same, readable |
| `policy_fp32.onnx` | actor, `obs[1,72] -> actions[1,16]`, normalizer baked in |
| `obs_sample.npy` / `act_sample.npy` | 2048 real observations and the PyTorch actions for them |

## Why the filename is `pi5_run.py`

`t10_walk_app/python/main.py` hardcodes it: `_find_champion()` looks for `python/champion/pi5_run.py`
and the loader reads `deploy_ref.npz` next to it. Keeping both names means **the board-side app is
byte-identical** — the same bridge, the same watchdog, the same enable gating, the same calibration
and the same MCU sketch. None of that has to be re-qualified to run a different policy. The
directory name carries the identity; on the board the switch is a rename:

```bash
# to Track 2 (current state)
mv python/champion python/champion_track1 && mv python/champion_track2 python/champion
# back to Track 1
mv python/champion python/champion_track2 && mv python/champion_track1 python/champion
```

## No firmware change, and that is a measured fact rather than a hope

The sketch already parks **all 16** PCA9685 channels at `DEFAULT_DEG` and `t10_targets` only ever
updates the **twelve leg** channels — its own comment says "the six locked arm channels never
move". That is exactly Track 2's deployment configuration, because the arms are locked at the
default pose. `track2_arm_lock_probe.py` measured that lock as free at inference on three separate
policies (99.1 % survival against a 99.5 % free control, 4149 push events). Do **not** lock them
mirrored-forward: that costs ~4 points and loses worst at high dv.

So the MCU is untouched. No reflash, no decoder patch to re-apply, no `raw_len` to re-verify.

## The one thing this file adds that Track 1's did not need: a clamp

There is no `clip_actions` anywhere in the training config, and the trained policy reaches
**|action| = 8.5**, i.e. 2.1 rad of commanded offset through a 0.25 scale. In simulation PhysX's
joint limits absorbed that. On the robot nothing does, so every target is clamped to the bundle's
`soft_joint_pos_limits` — **the limits the policy trained against**, not the robot's measured range
of motion, because reproducing training means reproducing its walls.

Measured over 2048 real observations, the legs sit inside those limits on 99.8–100 % of steps; the
saturation is entirely in the two shoulder-abduction joints, which are locked anyway.

## The slew limiter on the two hip yaws (added 2026-08-11)

The hip yaws have no potentiometer. `BridgeRobotIO._fill_open_loop` substitutes the command chain:
`pos = last command`, `vel = (cmd - prev_cmd)/dt`. The position substitute is fine; the velocity
substitute is **the derivative of a command with no rate limit on it**.

Measured on the robot while standing, 2026-08-10:

```
  joint             REAL |vel| p99    SIM |vel| p99   bench loaded speed
  rb_servo_r_hip        33.37             2.45             6.560
  lb_servo_l_hip        20.25             1.83             6.560
```

The robot was reporting its hip yaws moving **5.1× faster than the servo can physically move**, and
11–14× outside the training distribution, into a standing controller whose commands jitter by
design — it trims balance every step. Track 1 validated this substitution for a WALKING policy,
whose commands are smooth and whose derivative is therefore honest. It was never tested against a
controller that jitters on purpose.

`pi5_run.py` now runs the two commanded targets through a follower that cannot slew faster than
`bench_loaded_speed_rad_s` and differences **that** instead. The joint set is derived from the
bundle's `bench_measured` flag — a LEG joint with no bench instrumentation is exactly a leg joint
with no potentiometer — so nothing is hardcoded on the robot side. Dead time (`bench_dead_time_s`,
0.0386 s) is shipped but deliberately **not** applied: the measured violation is a slew violation,
and a wrong dead time would be a new unmeasured error.

Verified offline: the reported velocity is bounded at 6.560 rad/s even under an adversarial
step-to-step square wave between the joint limits, where the unlimited substitute reports 206 rad/s.

## Ordering, and why it is derived rather than typed

`BridgeRobotIO` speaks Track 1's interleaved leg order; Track 2's policy uses right-leg-then-left.
`pi5_run.py` derives both permutations **by name** from the bundle and deliberately reports Track 1's
order as `joint_names`, so `main.py`'s ordering assertion still means what it meant. The PCA9685
channel map is unchanged and needs no re-jog: CH0–5 right leg, CH6–11 left leg, CH12–15 arms, same
`JOINT_SIGN`, same calibration file.

## Offline self-tests — run with the SERVO POWER OFF

```bash
~/plen_venv/bin/python3 pi5_run.py --parity              # this board vs the export machine
~/plen_venv/bin/python3 pi5_run.py --dry-run --duration 10
```

Measured on the UNO Q, 2026-08-10:

```
PARITY   512 samples, max |diff| 1.907e-06     identical to the dev machine
inference   mean 1.056 ms  p95 1.110  max 2.261
whole loop  mean 1.420 ms  p95 1.479  max 2.717   budget 10.0 ms, 0/1000 overruns
```

Track 1's TCN cost 2.5 ms of the loop's latency budget; this MLP costs 1.06. **That is ~1.4 ms off
the control loop for free**, and on this robot every millisecond of loop delay is worth survival —
the dose-response is close to linear with the last milliseconds worth the most.

## Before the policy is enabled

* The Stand task pins its velocity command to `(0, 0, 0)`. **Do not touch the UI's speed slider** —
  a non-zero command is outside everything this policy was trained on.
* The potentiometers are powered from the servo rail, so with servo power off they read 0–6 counts
  and the readiness check will (correctly) refuse. That is not a fault.
* Hanging the robot is **out of distribution** for a standing policy — useful only to confirm the
  loop runs, nothing moves violently, and no watchdog trips. The behaviour verdict needs the ground.
