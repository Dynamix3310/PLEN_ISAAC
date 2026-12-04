# Track 2 / T2-P2 — high-fidelity MG90S actuator: design & verification

Written 2026-07-21. Implements `TRACK2_PLAN.md` decision **D6**. Companion to
`TRACK2_PHASE1_DESIGN.md` (18-DOF, the env this phase inherits unchanged) and `TRACK2_LOG.md`
(dated journal; every deviation from the plan is recorded there, not by editing the plan).

**State: code complete, CPU-gated, NOT trained.** The GPU run needs a free card and user go.

---

## What T2-P2 changes — and what it deliberately does not

The sim2real gap this phase attacks is entirely on the actuator side. T2-P1 drives all 18 joints
through `ImplicitActuatorCfg`: PhysX solves the PD loop internally and clips the result at a flat
`effort_limit_sim`. That model says a servo can deliver its full stall torque at any shaft speed,
which is exactly the assumption a real MG90S violates hardest — and it violates it precisely where
a walking robot needs torque, at the fast end of a swing.

Everything the *policy* touches is untouched: action 18, obs 80, state 144, same reward set, same
reference gait, same flat ground. That is not incidental — **D5 sanctions warm-starting T2-P2 from
the T2-P1 final checkpoint, and that is only legal while every policy-facing width and its
semantics are unchanged.** The smoke test asserts the two cfgs' dims are equal for exactly this
reason.

| D6 element | Where it lives | Note |
|---|---|---|
| Torque-speed line (four-quadrant DC-motor curve) | `assets_track2.py` → `DCMotorCfg` | `saturation_effort=0.19` (stall) > `effort_limit=0.18` (continuous), `velocity_limit=11.0` |
| Reflected geartrain inertia | `DCMotorCfg.armature=2e-5` kg·m² | Initial guess; Phase 5b fits it |
| 50 Hz zero-order hold | `plen_track2_env.py::_pre_physics_step` | Servo latches its input register once per 20 ms PWM frame = every 2nd policy step, per-env random phase |
| Command quantization | same, `quantize_targets(..., 0.01)` | ~PCA9685 pulse LSB in shaft angle |
| Battery-sag torque derate | `mdp/events.py::randomize_torque_derate` | ×(0.8, 1.0) per episode on the continuous cap |
| Joint friction DR | stock `mdp.randomize_joint_parameters` | (0.003, 0.02), `operation="abs"` |
| Backlash spread | `_deadband_rad` tensor + `apply_mg90s_backlash` | nominal 0.0262 rad × (0.5, 1.5) per episode |
| Command delay widened | `system_delay_max_steps` 10 → 30 | 0–30 ms, D6 |

All of it reads from **one** dataclass instance, `MG90S_PARAMS` in `actuators_hifi.py` — D6's
explicit requirement, so that PLAN.md Phase 5b (real bench system-ID) replaces guesses with fitted
values in a single edit.

## Files (all new or additive inside the Track 2 package — zero edits to main-line files)

| Path | Role |
|---|---|
| `plen_track2/actuators_hifi.py` | **new.** `MG90S_PARAMS` single source of truth + `quantize_targets`, `apply_zero_order_hold`, `apply_mg90s_backlash` (per-env-deadband variant of the shared proxy). |
| `plen_track2/assets_track2.py` | `PLEN_CFG_HIFI`: the same articulation with `DCMotorCfg` actuator groups. T2-P1's `PLEN_CFG` is untouched. |
| `plen_track2/plen_track2_env_cfg.py` | `mg90s_hifi` flag (off) + `hifi` params on the base cfg; new `HiFiEventCfg` and `PlenTrack2HiFiEnvCfg`. |
| `plen_track2/plen_track2_env.py` | ZOH/quantization in `_pre_physics_step`, per-env backlash in `_apply_action`, register seeding in `_reset_idx` — every one behind `if self.cfg.mg90s_hifi`. |
| `plen_track2/mdp/events.py` | `randomize_torque_derate` appended. |
| `plen_track2/__init__.py` | registers `PLEN-Track2-Flat-HiFi-v0`. |
| `scripts/track2_smoke.py` | `--hifi` gate mode + the shared `[PROBE:*]` zero-action statistics line. |

## Design notes (the non-obvious choices)

### A separate task ID, not a flag flip

`TRACK2_PLAN.md` enumerates four task IDs and T2-P2 is not among them — the plan implicitly
assumed T2-P2 mutates the T2-P1 env in place. It is registered as a fifth ID,
`PLEN-Track2-Flat-HiFi-v0`, so that **the T2-P1 result stays reproducible after T2-P2 lands**: a
`PlenTrack2EnvCfg` instantiated tomorrow is still bit-for-bit the config the T2-P1 checkpoint was
trained under. A flag flip on the shared ID would have silently rebased that checkpoint's meaning.
Deviation recorded in `TRACK2_LOG.md`.

### Where the discretization sits in the chain

```
policy action ─┬─► residual target a(t)   [100 Hz]
               │
               ├─► quantize to 0.01 rad          ← what the driver can express
               ├─► zero-order hold, 50 Hz        ← what the servo's register can accept
               ├─► delay buffer, 0–30 ms         ← control-loop latency
               ├─► EMA filter (α=0.6)  [1000 Hz] ← the servo's internal loop
               ├─► backlash + slew (per-env)     ← the gearbox
               └─► DCMotor PD + torque-speed clip [PhysX, 1000 Hz]
```

Quantization and the hold go **first**, before the delay: they describe what the control software
actually ships, so every stage downstream must see the discretized signal, never the continuous
one. Quantization is memoryless, so its order relative to the hold is free; it is applied before so
the register only ever holds an expressible value — a property the smoke test asserts on every
step, including across resets.

The hold's phase is randomized **per env**. Without that, all 1024 envs would latch on the same
policy steps and the 50 Hz frame would become one global beat the policy can learn to sit inside,
which is the opposite of the robustness the term is meant to buy.

### Reset seeding

`_reset_idx` seeds the servo register with the pose the robot actually spawns in — default for a
standing reset, the RSI pose for a mid-gait one — and quantizes it. Leaving the register at default
after an RSI spawn would hold a leg's command a whole swing away for up to one 20 ms frame; leaving
it un-quantized would put a command on the servo that no policy step could have produced. (The
un-quantized version is what the first smoke run actually caught.)

### Torque derate must not compound

`randomize_torque_derate` snapshots each actuator's configured `effort_limit` on first call and
always scales **that**, never the previously derated value — otherwise a few hundred resets walk
the cap toward zero. For `DCMotor` it also recomputes the cached corner velocity
`_vel_at_effort_lim`, since a stale one would apply the derated clamp at the wrong point on the
torque-speed line. The smoke test asserts both the range and the non-compounding property.

### Deviation: joint friction units

D6 states joint friction DR in **Nm**. Isaac Lab's `randomize_joint_parameters` sets PhysX's
*unitless* joint friction coefficient; there is no Nm-valued knob to set. The numeric range
(0.003, 0.02) is kept and reinterpreted as that coefficient — small in either reading, and Phase 5b
bench data is what will make it physical. Recorded in `TRACK2_LOG.md`.

### Not tracked into the privileged observation

The derate, the friction draw and the deadband draw are all per-episode ground truth that a
privileged critic could legitimately see. They are deliberately **not** added: any new privileged
slot widens `state_space` and forfeits the D5 warm-start. If a later phase re-trains T2-P2 from
scratch, adding them is a one-line change to `_get_observations` plus the smoke's `N_PRIV_FIXED`.

## Verification performed (CPU only, 2026-07-21)

`python -u scripts/track2_smoke.py --hifi --num_envs 8 --steps 60 --device cpu` → **29/29 PASS**,
including:

- dims identical to T2-P1 → the D5 warm-start is legal;
- `mg90s_hifi` off on `PlenTrack2EnvCfg` → T2-P1 config unchanged by this phase;
- both actuator groups are `DCMotor`, all 18 joints covered, armature in the sim, stall > cap;
- derate within (0.8, 1.0) and still within range after repeated resets;
- per-env deadband within (0.5, 1.5) × nominal;
- ≤ 1 command update per 2 policy steps (+1 per reset), and never frozen;
- every commanded angle on the 0.01 rad grid, on every step;
- obs/rewards finite.

T2-P1 regression (`--build --num_envs 4 --steps 5`, no `--hifi`): **24/24 PASS**, i.e. the T2-P1
env is behaviorally untouched by this phase. The longer 800-step regression + ringing A/B did NOT
complete — see below.

### Ringing probe (T2-P2's stated kill condition)

Explicit PD at dt = 1 ms can ring where the implicit solver did not. Measured by the shared
`[PROBE:*]` line — zero action in residual mode means "track the reference open-loop", so this
isolates the actuator model. Survival counts and joint-space motion only; **no velocity-of-travel
figure is quoted from an open-loop rollout** (standing project rule — falling contaminates it).

8 envs × 800 steps (8.0 s), CPU, same flags both sides:

| env | terminations | mean \|joint_vel\| | peak \|joint_vel\| |
|---|---|---|---|
| `PLEN-Track2-Flat-v0` (T2-P1, implicit) | NOT MEASURED | — | — |
| `PLEN-Track2-Flat-HiFi-v0` (T2-P2, DCMotor) | NOT MEASURED | — | — |

**Status 2026-07-21: this probe has not been run.** Both sides were launched in parallel on CPU
and the machine ran out of resources (disk was 95% full, RAM 14 GB with a 1024-env main-line GPU
run already holding ~9 GB); the processes were killed before printing. Two Isaac apps at ~3-4 GB
each alongside the trainer does not fit — **run the two sides ONE AT A TIME**. Disk was since
cleared to 88% / 9.7 GB free, so the remaining constraint is RAM: one Isaac app at a time. The
probe is a pre-GPU gate for T2-P2 — run it before the T2-P2 launch, not after (T2-P1's launch does
not depend on it).

Response if the hi-fi peak is far above the T2-P1 peak: halve `MG90S_PARAMS.damping` and re-probe,
**before** spending GPU hours (D6 / T2-P2 kill condition). Do not touch `stiffness` first — the
empirical note in `plen_issac/assets/plen.py` documents why 20.0 is where it is.

## Launch recipe (NOT run yet — needs user go AND a free GPU)

```bash
cd /home/dynamix/ws/PLEN_ISAAC/.claude/worktrees/track2
export PYTHONPATH=$PWD/source/PLEN_ISSAC:$PYTHONPATH
# warm-start from the T2-P1 final checkpoint (D5's one sanctioned exception), 4000 iters:
nohup python -u scripts/rsl_rl/train.py --task PLEN-Track2-Flat-HiFi-v0 --headless --device cuda \
  --num_envs 1024 --max_iterations 4000 --seed 0 \
  --resume --load_run <t2p1-timestamp> --checkpoint model_<N>.pt \
  > ~/isaac_logs/train_t2_p2.log 2>&1 &
```

From-scratch fallback: drop the three resume flags, `--max_iterations 6000`.

Immediately verify the fresh run dir's `params/env.yaml` shows `action_space: 18` **and** the
DCMotor actuator class — anything else means stale main-line code via PYTHONPATH; kill the run.

**Gates** (per plan): **+300** — no torque-limit oscillation (watch `rew_joint_torques`, the
action-rate terms). **Final** — velocity-tracking RMSE within 10% of T2-P1's, then GUI A/B vs
T2-P1: no new vibration, no limp. **Kill** — sustained ringing at contact → halve damping, re-tune
on CPU, then relaunch.

## Risks / open items

- **Explicit-PD stability** — the headline risk; probed on CPU above, but 1024 envs on GPU with
  contact-rich walking is the real test. Fallback ladder: halve damping → raise solver iterations →
  worst case keep `ImplicitActuatorCfg` and bolt ZOH/quantization/sag onto the proxy stage only
  (loses torque-speed coupling, keeps the rest of the fidelity win).
- **ZOH aliasing** against the 100 Hz policy — mitigated by the per-env random phase; if the policy
  still learns a 50 Hz limp, randomize `zoh_period_steps` per env as well.
- **All D6 numbers are engineering guesses.** `saturation_effort`, `armature`, the friction range
  and the derate range are not measured. PLAN.md Phase 5b (hardware-gated bench system-ID) replaces
  them; until then T2-P2 buys *structure* (the right nonlinearities exist), not calibration.
- **Warm-start regression risk** — a policy tuned to an idealized actuator can collapse when the
  actuator gets harder. The +300 gate is what catches that; from-scratch is the fallback.
