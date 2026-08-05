# Track 2 / T2-P1 — 18-DOF flat walking: design & verification

Companion to `TRACK2_PLAN.md` (decisions D2–D5) and `TRACK2_LOG.md` (dated journal). Written
2026-07-20, before any T2-P1 GPU run. Scope: unlock the 6 arm joints into the action space and
give them a counter-swing reference, on flat ground, with no regression vs the 12-DOF gait.

## What "18 DOF" actually means

The PLEN2 model already has 18 revolute joints — 12 legs plus 6 arms — and the arms were already
simulated; the main line simply held them at the zero pose with stiff gains (stiffness 50.0,
damping 1.0) and never put them in the action space. The head joint is `fixed` in the URDF. So
T2-P1 needs **no URDF or USD change**: it re-gains the arm actuator group and widens the action /
observation vectors.

## Files (all new, all inside the Track 2 package — zero edits to main-line files)

| File | Role |
|---|---|
| `tasks/direct/plen_track2/assets_track2.py` | Imports `PLEN_CFG` from `plen_issac` and `.replace()`s the arm actuator group with the leg servo model (D3). |
| `tasks/direct/plen_track2/plen_track2_env_cfg.py` | `LEG_JOINT_NAMES` / `ARM_JOINT_NAMES` / `CTRL_JOINT_NAMES` (D2), dims 18 / 80 / 144 (D5), arm knobs (D4). |
| `tasks/direct/plen_track2/plen_track2_env.py` | 18-wide actuator pipeline, obs, rewards, RSI; legs-only imitation + deviation cull. |
| `scripts/track2_smoke.py` | The CPU gate: registration, dimensional self-consistency, stub cfgs, live build + zero-action rollout, `--baseline` A/B against the main-line env. |
| `scripts/track2_arm_fk_probe.py` | Static FK measurement of the shoulder/hip pitch axis directions — the source of `ref_arm_swing_sign`. |

## Design

### D2 — action order (deploy contract, frozen)

`CTRL_JOINT_NAMES = LEG_JOINT_NAMES + ARM_JOINT_NAMES`:

```
[0:12]  rb_servo_r_hip, r_hip_r_thigh, r_thigh_r_knee, r_knee_r_shin, r_shin_r_ankle, r_ankle_r_foot,
        lb_servo_l_hip, l_hip_l_thigh, l_thigh_l_knee, l_knee_l_shin, l_shin_l_ankle, l_ankle_l_foot
[12:18] torso_r_shoulder, r_shoulder_rs_servo, re_servo_r_elbow,
        torso_l_shoulder, l_shoulder_ls_servo, le_servo_l_elbow
```

`find_joints(..., preserve_order=True)` pins the articulation lookup to this list, and the smoke
test asserts the live env order matches it. Legs occupying `[0:12]` is load-bearing: every
leg-only consumer is a `[:, :12]` slice, and every leg-local index (hip yaw, knee) is unchanged in
the 18-wide vector. This order goes into `deploy_ref.npz` v2 (T2-P7) — never reorder it.

### D3 — arm actuators

The arms are the same MG90S hardware as the legs, so they get the leg gains: stiffness 20.0,
damping 0.05, `effort_limit_sim` 0.18 Nm, `velocity_limit_sim` 10.5 rad/s (the limits were already
identical). They ride the identical action pipeline as the legs — delay buffer → EMA → MG90S
backlash/slew proxy → `set_joint_position_target` — because every stage is shape-generic. Arm
gains are also included in the actuator-gain domain randomization now that they are real servos.

### D4 — arm reference, authority, posture

**Reference.** The keyframe motion file (`46_Walk_Forward.json`) has no arm channels, so the arm
reference is synthesized: each shoulder-pitch joint tracks the **opposite-side hip-pitch reference
column**, mean-removed and renormalized to `ref_arm_swing_amp = 0.12` rad, times a measured
per-side sign. Building it from the leg column rather than from a fresh sinusoid makes the
counter-swing exactly anti-phase to the same-side hip *by construction*, and keeps it anti-phase
after `ref_sagittal_gain` amplification and the ankle push-off bump reshape the leg reference — a
hand-placed sinusoid would silently drift out of phase with the gait it is supposed to counter.
Shoulder roll and elbow keep reference 0; the policy residual can still move them.

**Sign calibration (measured, not assumed).** The shoulder-pitch axes are mirror-opposite between
sides, and the shoulder-vs-hip relationship is not derivable on paper. `track2_arm_fk_probe.py`
holds the base static, writes each joint to ±0.12 rad and reads the hand/foot displacement along
the torso forward axis. Measured 2026-07-20:

| joint | probe body | d(forward)/dq [m/rad] |
|---|---|---|
| `torso_r_shoulder` | `r_hand` | +0.0742 |
| `torso_l_shoulder` | `l_hand` | −0.0742 |
| `r_thigh_r_knee` (right hip pitch) | `r_foot` | +0.0764 |
| `l_thigh_l_knee` (left hip pitch) | `l_foot` | −0.0768 |

Each shoulder is axis-opposite to the hip it is driven from ⇒ `ref_arm_swing_sign = (-1.0, -1.0)`.
Re-run the probe after any URDF or USD-conversion change.

**Authority.** Per-joint action scale replaces the scalar: legs 0.25 rad, arms 0.15 rad. The arms
sit high on the torso, so full-authority arm residuals are the cheapest angular momentum PPO can
buy — i.e. windmilling.

**Posture penalty.** `rew_arm_posture = -0.5`, quadratic, scored against the arm **reference**
(default + amp-scaled swing) rather than D4's literal "from default" — see the deviation note in
`TRACK2_LOG.md` (2026-07-20). `arm_posture_vs_default = True` restores the literal form.

**Scoring split.** Joint-space penalties (position / velocity / acceleration / torque) cover all
18 joints; the imitation reward and the reference-deviation termination stay legs-only. Rationale:
penalties should cover everything that can absorb energy or flail, while the imitation *score*
must reflect only the real PLEN2 ground truth — and an arm must never be able to kill an episode.

### D5 — dimensions

| Quantity | Value | Composition |
|---|---|---|
| action | **18** | 12 legs + 6 arms |
| policy obs | **80** | commands 3 + gait clock 2 + torso IMU 9 + 3×18 (pos, vel, last action) + foot IMUs 12 |
| privileged | **64** | 28 fixed + 2×18 noiseless joint pos/vel |
| critic state | **144** | 80 + 64 |

The 28 fixed privileged entries: root lin vel 3, projected gravity 3, push force 3, push torque 3,
feet contact forces 6, contact flags 2, target-contact flags 2, added mass 1, COM displacement 3,
friction 1, restitution 1. (Friction is **1**-wide in code, not 2.) The smoke test re-derives all
of this from the joint lists — it never compares against a hardcoded 80/144.

**Resume rule.** T2-P1 trains from scratch. These dims are incompatible with every main-line
checkpoint; `--resume` across tracks is forbidden.

## Verification performed (CPU only, 2026-07-20)

`python -u scripts/track2_smoke.py --build --num_envs 4 --steps 5 --device cpu` → **24/24 PASS**,
including: four Track 2 ids registered by auto-discovery; action/obs/state dims self-consistent;
live tensors `policy (4, 80)` / `critic (4, 144)`; controlled-joint order equals the D2 contract;
reference table `(160, 18)`; arm reference confined to the shoulder-pitch columns at peak 0.12 rad;
shoulder-vs-opposite-hip correlation −0.999 on both sides; obs and rewards finite.

`-u` is required — buffered stdout is swallowed by the Isaac app teardown.

## Launch recipe (NOT run yet — needs user go AND a free GPU)

```bash
source ~/miniforge3/etc/profile.d/conda.sh && conda activate env_isaaclab
export TMPDIR=~/pip_tmp OMNI_KIT_ACCEPT_EULA=Y LD_LIBRARY_PATH=~/isaac_compat_libs:$LD_LIBRARY_PATH
cd <track2-worktree>
export PYTHONPATH=$PWD/source/PLEN_ISSAC:$PYTHONPATH   # the editable install points at the MAIN checkout
nohup python -u scripts/rsl_rl/train.py --task PLEN-Track2-Flat-v0 --headless --device cuda \
  --num_envs 1024 --max_iterations 6000 --seed 0 > ~/isaac_logs/train_t2_p1.log 2>&1 &
```

Then, before trusting a single iteration: `params/env.yaml` in the fresh run dir must show
`action_space: 18` (isolation contract #5 — a silent stale-code run is the #1 footgun), and
TensorBoard :6006 must be up with a `t2_teacher:` logdir label.

Gates (from the plan): **+300** alive reward dominant, no NaN, `Curriculum/mean_cmd_scale` off its
floor — a crash-and-burn here means arm destabilization, kill and apply the D4 fallback ladder.
**+1500** mean reward clearly positive and rising, cmd_scale > 0.6. **Final** cmd_scale ≥ 0.85,
then the GUI verdict: walks forward, arms swing subtly, no windmilling; A/B against teacher v13.

New telemetry to watch: `Episode_Reward/arm_posture` (how hard the leash is pulling) and
`Episode_Reward/arm_swing_abs` (mean |shoulder-pitch angle|, the read-out for D12's ≤0.15 rad
naturalness gate).

## Risks / open items

- **Arms pump energy into the torso and destroy balance.** Fallback ladder: (1)
  `ref_arm_swing_amp = 0.0`, `rew_arm_posture = -1.0`, `arm_posture_vs_default = True` — arms
  near-frozen but still learned; (2) `action_scale_arms = 0.05`.
- **Swing direction reads wrong in the GUI** despite the FK sign calibration (the probe fixes
  joint-space phase, not aesthetic judgement): flip `ref_arm_swing_sign` and re-run the GUI check;
  no retraining of the legs is implied.
- **Arm posture vs. `rew_joint_positions` double-counting.** Both now touch the arm joints (L1 vs
  quadratic). If `Episode_Reward/arm_posture` dominates early training, cut `rew_arm_posture`
  before touching `action_scale_arms`.
- **Elbow / shoulder-roll drift.** Their reference is 0 and only the posture penalty holds them;
  watch for a policy that parks them at a limit for a static balance advantage.
