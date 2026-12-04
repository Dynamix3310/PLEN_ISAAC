# Brief: redesign the D15 catch-step for PLEN Track 2

You are a fresh agent brought in to rethink ONE stuck problem. This is a **design discussion first**,
not a "go train something" task — propose and defend an approach before any code or GPU time. Assume
the reader (me) will push back. Everything below is established fact from four failed training runs;
do not re-derive it, argue with it or build on it.

## The goal (D15, unchanged)

PLEN is a small 18-DOF humanoid (12 leg + 6 arm joints) trained in Isaac Lab to walk at 2–3 cm/s with
a natural arm counter-swing. It walks well: foot-lift, arm-swing, no falling on flat ground — the
user GUI-passed the gait. D15 adds ONE capability: when a lateral impulse shoves the walking robot
sideways, it must take a **visible outward catch-step** (plant a foot wide in the push direction to
arrest the fall), not stiffen and ride the shove out with a static lean. The acceptance test is the
**GUI, judged by the user's eyes** — scalars have twice overturned a "pass". The user's exact failure
words across the runs: *"站著也倒、走著也倒、完全沒有接步"*, *"一推就倒沒有要救的感覺"*, *"還是無"*.

## Robot / sim facts (fixed, do not question)

- Action space 18 (12 legs + 6 arms, order frozen by the `deploy_ref.npz` v2 contract), policy obs 80,
  privileged 64, critic state 144. Dims must NOT change (breaks warm-start + the deploy contract).
- **Residual action space**: the policy outputs a residual on top of an open-loop reference gait
  (`residual_mode = True`). This was A/B-tested and confirmed load-bearing: zero the policy and the
  bare reference gets 0% survival, can't even stand. So the policy does real balance work — the gait
  is NOT reference playback.
- **The reference gait has only ~9.9 mm foot lift and NO lateral-stepping primitive.** It is a
  forward-walking clock. There is no catch-step template in the reference for the policy to residual
  around — a lateral catch-step must be invented entirely from the ±0.25 rad residual range.
- Push model: `push_robot_impulse` (`mdp/events.py`) applies a one-step base-velocity kick (transient
  impulse, planar dv peak, yaw kick), on a 2–5 s interval, curriculum-ramped 0.3→1.0 over 2000 iters.
  It is essentially invisible in `play.py` (one step), which is why the user "沒有在推的感覺" there;
  the only way to SHOW a push is `scripts/track2_push_recovery_probe.py --gui` (synchronized, timed,
  known-direction kick on all envs at once).
- Base mass ~0.36 kg. 50 Hz control. MG90S-class hobby servos (a hi-fi actuator model exists but is
  a separate, untrained phase — current runs use the default actuator).

## What has been tried, and the exact way each failed

All four runs: 4096 envs (mandatory — 1024 hits a false plateau), `entropy_coef 0.0007` (solved, do
not touch), warm-started within Track 2 (legal, dims unchanged).

1. **v0 impulse fix** — replaced an always-on push with the transient impulse + privileged dv obs +
   curriculum + recovery-window forgiveness (zeroed the stride-SHAPE penalties for 0.5 s after a push).
   GUI: *"完全沒有接步"*. Diagnosis: forgiveness only REMOVED penalties; a catch-step still cost
   effort and earned nothing, so stiffening was cheapest.
2. **v1 displacement reward** — also forgave the four EFFORT terms in-window AND added
   `rew_push_step = 40.0 * clamp(outward_foot_displacement - 0.035 m deadzone)`. GUI: *"直接倒"*.
   Probe `lateral_step_m` ~0.010–0.014 m. Diagnosis: the 0.035 m deadzone (nominal stance half-width,
   set so normal walking can't farm it) is WIDER than the ~0.012 m step the policy achieves, so the
   median env gets zero gradient. Also this run late-decayed (cmd 0.93→0.63) from too many iterations.
3. **v2 foot-velocity reward** — added `rew_push_step_vel = 20.0 * outward_foot_velocity_in_window`
   (gradient from the first frame of a swing, no deadzone, a stiff stance earns nothing). It FIRED
   strongly (0→~0.045) but displacement stayed ~0.003: **the reward was farmed by fast foot motion
   with no net outward step.** GUI: *"一樣一推就倒"*.
4. **v3 lower impulse** — user's hypothesis that the shove exceeded the recovery envelope; cut
   `velocity_range` ±0.35→±0.30. Improved nothing. GUI: *"還是無"*.

### The pattern that says "stop tuning rewards"

- `lateral_step_m` is pinned at **~0.009–0.015 m** and torso lean at **~12°** across ALL of v1/v2/v3,
  every dv, every reward setting. The recovery is invariantly "stiffen + ~12 mm weight-shift + ride".
- **dv-0.2 push survival REGRESSED monotonically: 0.828 → 0.719 → 0.625** as the velocity reward was
  chased — i.e. the reward traded away stability for farmable motion and never bought a step.
- Undisturbed gait stayed good the whole time. The failure is specific to the disturbance response.

## Hard constraints on any proposal

- GUI (user's eyes) is the only acceptance test. Every proposal must end in a `--gui` push view.
- Dims frozen (18/80/144), action order frozen, `residual_mode` stays True, `entropy_coef 0.0007`
  fixed, 4096 envs, cap `--max_iterations` ~700 past warm-start (additive, not absolute) to dodge
  late-decay. GPU runs need explicit user go; one Isaac app at a time; no commits.
- Additive-only package `tasks/direct/plen_track2/`; the 12-DOF baseline peaks cmd_scale ~0.82, so
  0.85 is unreachable — 0.78+ is baseline-class.

## The question for you

Reward-shaping is exhausted. **Propose a STRUCTURAL redesign of how the catch-step is elicited**, and
defend it against the evidence above. Some directions worth reasoning about (not a menu — critique,
combine, or reject them, and bring your own):

1. **Give the policy a catch-step primitive to residual around** — inject a push-triggered lateral
   step into the *reference* itself (a parametric side-step template keyed to the measured CoM/velocity
   error), so the residual isn't inventing a lateral step from nothing against a forward clock.
2. **Reward the physically correct target, not foot displacement** — a capture-point / extrapolated-
   CoM objective: reward placing the swing foot at where the capture point lands, penalize CoM leaving
   the support polygon. The current rewards never encode "step to where you're falling toward."
3. **Observability** — does the policy obs actually carry the CoM lateral velocity error in time to
   react (privileged dv decays; is the state estimate the policy sees enough)? A catch-step is a
   feedback response and may be starved of the signal.
4. **Curriculum / task decomposition** — learn a standing lateral catch-step in isolation first
   (push a standing robot, reward a committed side-step), then fold it into the walking gait, rather
   than asking a forward-walking policy to discover it mid-stride.
5. **Action/phase structure** — a fixed gait clock may forbid breaking stride to step out; consider a
   phase-resettable or asymmetric-step-capable formulation for the recovery window.
6. **Feasibility check first** — is a 0.36 kg robot on MG90S-class servos physically ABLE to
   catch-step at these speeds, or is ankle/hip torque the real ceiling? If it's infeasible, say so and
   redefine D15 (e.g. accept a stabilized weight-shift) rather than train forever.

Start by telling me which of these (or what else) you'd bet on and WHY, what single experiment would
falsify it fastest, and what you'd need to see in the probe + GUI to call it. Do not touch the GPU.
Full evidence and file map: `TRACK2_HANDOFF.md`, `TRACK2_LOG.md` (entries 2026-07-24 / 2026-07-25).
