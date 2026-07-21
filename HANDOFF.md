# Session handoff — read this first

Last updated **2026-07-21 (evening — UNO Q hardware session)**. Sim work for this lineage is closed;
the live track is hardware bring-up. Phase 6 (teacher) and Phase 7 (student distillation) **fully
consolidated**. **Phase 8 (PPO fine-tune) v3 (`entropy_coef=0.001`) is a GUI-VERIFIED WIN** — first
FT config to beat both the teacher and the pre-FT student. Launched, ran to iter 1800/4000, killed
mid-run for a GUI spot-check (numeric gates were ambiguous — see record below), user verdict on
`model_1800.pt`: **"looks better than ever, walks faster than teacher and student, still shaking
but not affecting balance"**, confirmed again on direct A/B against teacher `model_8400` and student
`model_1799`: **"better than teacher and student (faster and more stable)."**

**RESOLVED (2026-07-21): run WAS resumed to the full 4000-iter budget** (run dir
`logs/rsl_rl/plen_student_ft/2026-07-20_04-55-09/`, final `model_3999.pt`, completed 2026-07-20
06:32). Scalars looked like further improvement (`mean_reward` -27→68, `mean_episode_length`
18.6→735, `forward_progress` 0.002→0.081 across the resume) but the **GUI A/B verdict: "1800 比 3999
好" (1800 better than 3999)** — more training made the numbers look better and the gait look worse.
**`model_1800.pt` stays the champion. `model_3999.pt` is a confirmed dead end — no further action
needed on it.** Once again: GUI is the verdict, not scalars (same lesson as v6-v9 / Phase 7).
Deep history: `NOTES_INSTALL.md`, `PLAN.md` (11-phase roadmap), `GUI_GUIDE.md`, `PHASE7_DESIGN.md`,
`PHASE8_DESIGN.md`. Auto-memory: `~/.claude/projects/-home-dynamix-ws-PLEN-ISAAC/memory/` (read
`phase-status-plen.md`).

**Sim work is finished for this lineage. The live work is hardware** — see the UNO Q section below.

---

## Branch layout (changed 2026-07-21 — the old branch names are gone)

`worktree-phase9-quantize` and `worktree-stage1-reward-rebalance` were **fast-forwarded into
`master` and deleted** (both were strictly linear on top of it, so no merge commits). Everything
through Phase 9 plus the UNO Q hardware work is on **`master`**, deliberately unpushed — the user
curates and pushes history manually.

**Two tracks, two worktrees, and that is the whole layout:**

| worktree | branch | what |
|---|---|---|
| `.claude/worktrees/track1` | `worktree-track1` | the main line — 12-DOF champion, deployment, UNO Q hardware. Fast-forward into `master` at milestones |
| `.claude/worktrees/track2` | `worktree-track2` | the parallel 18-DOF + terrain + MG90S-fidelity track (its own plan, uncommitted work in progress) |

`track1` is **persistent** — do not create a throwaway worktree per task and do not delete it when a
task ends. The symmetry with `track2` is the point: two long-lived names are much harder to delete
by accident than a rotating set of task-named ones. (This session lost checkpoints exactly that
way; see below.) GPU work stays serialised between the two tracks.

### Checkpoints lost 2026-07-21 (do not go looking for these paths)

`logs/` is gitignored, so `git worktree remove` deleted it **without warning and without needing
`--force`**. Three un-archived run dirs died with the two removed worktrees:

| gone | recoverable? |
|---|---|
| teacher v13 `plen_teacher/2026-07-17_21-28-46/model_8400.pt` | **actor lost.** Its critic survives inside `logs/stages/phase8_student_ft_v3/model_0.pt` (student-actor + teacher-critic merge). Its direct predecessor is intact: `logs/stages/stage2_walking_v2/model_5999.pt` (v10, GUI-verified forward walking). Rebuilding v13 = resume that with `entropy_coef=0.002` to ~8400 iters, ~3-4 h GPU |
| v2 student `plen_student/2026-07-18_*` | **recovered** as `logs/stages/student_v2_recovered/student_v2_actor_from_ft_init.pt` (the FT init's actor is the student before any FT gradient step) |
| FT variant `plen_student_ft/2026-07-20_04-55-09` (the dead-end 3999 run) | gone, and not wanted — it was GUI-verified worse than 1800 |

**Nothing else was affected**: the champion and every stage milestone live in `logs/stages/`,
which exists precisely for this.

### Archiving rule (user directive, 2026-07-21)

Checkpoints **stay in the worktree's `logs/`** — that is the working area. `logs/stages/` is a
**curated shortlist, not a backup**: copy a run dir out only when it is a genuinely new milestone,
and keep it lean.

Copy out when the run is a GUI-verified stage champion, the **first** time a capability appears
(first standing, first foot lift, first forward travel), or something later work starts from
(resume base, distillation teacher, deployment source). Do **not** copy intermediate iterations,
runs superseded within the same stage, dead ends, or smoke tests — and an old archive that a newer
milestone supersedes may be deleted.

**Before removing any worktree, look at its `logs/`** (`du -sh <worktree>/logs/`): it is gitignored,
so `git status` hides it and `git worktree remove` deletes it without warning, no `--force` needed.
Full rule in `logs/stages/README.md`.

---

## PHASE 9 DONE sim-side (2026-07-21) — deployment bundle exists for both Pi 5 and Pi 4B

(Branch names in this section are historical — that work is on `master`/`worktree-track1` now.)
Deliverable: **`deploy/plen_champion/`** — four ONNX variants of
champion `model_1800.pt` (fp32 / fp16 / int8_dynamic / int8_static), `deploy_ref.npz`,
`quantization_report.json`, and a README carrying the full on-robot control-loop spec. Read that
README before touching deployment; the summary is:

- **Pi 5 (Cortex-A76, ARMv8.2 → native FP16 math + SDOT): ship `policy_fp16.onnx`.** Half the size,
  max error 0.013° of joint target — an order of magnitude under the servo's own 1.5° backlash.
- **Pi 4B (Cortex-A72, ARMv8.0 → no FP16 arithmetic, no SDOT): ship `policy_fp32.onnx`.** FP16 buys
  size only there; INT8 falls back to slow widening paths.
- `int8_static` was the fastest variant measured but is the ONLY one that changed the gait (1.45°
  target error; closed-loop speed dipped 0.0211→0.0151 m/s at 80% command). `int8_dynamic` is
  dominated on both axes — keep only as the calibration-free fallback.
- Latencies in the report are **x86, not Pi** — they rank variants, they do not predict board
  numbers. The authoritative measurement is a Phase 10 task on the real boards.

**Two gaps closed on the way:** the champion run dir had no `deploy_ref.npz` (only the dead-end
3999 run did — its config fields are identical, but the champion's own bundle is now regenerated in
place), and there was no way to fly an exported artifact instead of a checkpoint. New tooling:
`scripts/rsl_rl/quantize_policy.py` (quantize + parity on REAL captured observations + benchmark),
`play.py --dump_obs N` (capture the exact 3100-dim `student_history` inputs policy.onnx eats),
`play.py --policy_onnx` and `cmd_speed_probe.py --policy_onnx` (drive the sim from the ONNX graph).
Closed-loop check at 64 envs: every variant matched the torch checkpoint with 0.0% falls.

**GUI verdict on the fp16 artifact is the open item** — a `play.py --policy_onnx policy_fp16.onnx`
session was launched 2026-07-21; the user's eye is the gate, per this project's standing rule.

## HARDWARE: Arduino UNO Q validated on the real board (2026-07-21) — the live track

A second deployment target next to Pi 5 + ESP32: **one Arduino UNO Q** doing both jobs (QRB2210
Linux side runs the policy, STM32U585 runs real-time IO). The board is in hand and **all five
bring-up tests have been run on it**. Docs: `deploy/HARDWARE_UNOQ.md` (written as a diff against
`deploy/HARDWARE_ESP32.md` — power rules, joint map, calibration order and packet semantics are
referenced there, not duplicated), test kit + measured results in `deploy/unoq_bringup/README.md`.

Board is at **`arduino@dynamix.local` (192.168.100.20)**; it has no `rsync`, so use `scp` or
tar-over-ssh. App Lab apps live under `~/ArduinoApps/`.

| test | verdict |
|---|---|
| T1 sysinfo | aarch64, Debian 13, Python 3.13.5, 4 GB, Kryo-V2 x4 @2016 MHz, **no `asimdhp`** |
| T2 onnxruntime | **`policy_fp32.onnx` p95 1.909 ms**, 12.4x slower than the x86 dev box. fp16 is *slower* than fp32 here (no native FP16 math) — this contradicts the Pi 5 advice above, which stands only for Pi 5 |
| T3 5-min soak | **0/30000 overruns**, loop p95 2.976 ms, all four cores held 2016 MHz, 48 C plateau — **no heatsink needed** |
| T4 bridge | at 1 Mbaud: round trip p95 **5.962 ms** (fixed 3.0 + payload 2.9), one-way push **0.219 ms, 2000/2000 delivered** |
| T5 I2C | only `i2c-0` is free on the Linux side; `i2c-1` is kernel-owned, `i2c-2` is the anx7625 display AUX channel (ACKs every address) |

**Design consequence — the control loop is pipelined**, not request/response: the MCU pushes sensor
frames on its own 100 Hz clock and Python pushes targets back, each direction one-way. MPU cost per
cycle is then ~2.7 ms (inference 2.5 + push 0.2) instead of 8.5 ms. Price is one control cycle of
added latency, **which was verified in sim and passed** (next section).

### Hardware gotchas (each cost real time — all are in the docs too)

- **RouterBridge is a physical UART**, `/dev/ttyHS1` at **115200 by default**, MessagePack-RPC via a
  Go daemon. That default cannot carry 100 Hz at full payload (needs 12 kB/s against an 11.5 kB/s
  ceiling) and measured p95 16.2 ms. Raise it on **both** sides: a systemd drop-in with
  `--serial-baudrate 1000000` **and** `Bridge.begin(1000000)` in the sketch. Mismatch = total silence.
- **A systemd drop-in without a `[Service]` header is silently ignored.** `systemctl cat` still
  prints the file, so it looks applied. Verify with `systemctl show arduino-router -p ExecStart`.
  The `--after-ready` gpioset argument must be copied verbatim (it releases the MCU) and quoted with
  double quotes, not single.
- **MessagePack picks integer encoding by value, not by declared type.** An RPC parameter declared
  `uint8_t` rejects every value below 128 (`Wrong type parameter in position: 0`) — it failed
  exactly 3056/6000 calls, identically at both baud rates, which is what exposed it.
  **Bridge parameters must be `int32_t`.**
- App Lab's `App.run` takes **`user_loop=`** (called repeatedly, Arduino-style), not `user_thread=`.
- Sketches are flashed to STM32 **flash via SWD/OpenOCD**, independent of the bridge — a broken
  bridge config can always be reflashed.

### Open item — the only one left

**Does the header I2C reach Linux or the MCU?** An empty bus scan proves nothing; attach a real
device (PCA9685 at 0x40, or an MPU6050 at 0x68) and scan from both sides. This decides whether a
**TCA9548A** is needed for the three MPU6050s (they only have two addresses). **Do not buy that
part until this is answered.** After it: write the real firmware per `HARDWARE_ESP32.md` section 9,
adapted by `HARDWARE_UNOQ.md` section 5 (`SerialRobotIO` becomes `BridgeRobotIO`; `pi5_run.py`
itself does not change — that is what the `RobotIO` boundary is for).

## Latency verification — the pipelined design passed (2026-07-21)

The sim **already models control latency** (`system_delay_max_steps = 10`: a per-env delay drawn
from [0, 10] ms, applied to the target joint position before the EMA filter), so the champion was
trained under 0-10 ms. The pipelined bridge adds ~10 ms more, landing at 15-20 ms — outside that.

`scripts/rsl_rl/delay_sweep.py` pins every env to a fixed delay (new cfg field
`system_delay_min_steps`; set min == max) and sweeps. With `model_1800.pt`, 128 envs, cmd 0.0445 m/s:

| delay ms | 0 | 5 | 10 | 15 | 20 | 30 |
|---|---|---|---|---|---|---|
| actual m/s | 0.0293 | 0.0251 | 0.0260 | 0.0261 | 0.0271 | 0.0238 |
| fall step % | 0.2 | 0.3 | 0.2 | 0.3 | 0.3 | 0.2 |

Falls are flat across the whole range and velocity does not decay monotonically (20 ms beats 5 ms),
so the spread is noise. Even 30 ms — three times the trained range — still stands. **No
delay-aware retrain is needed.** (Achieved speed is ~60% of command at every level alike: that is
the pre-existing tracking error, not a latency effect.)

## #1 NEXT ACTION — hardware I2C ownership test (see the UNO Q section above); sim side is closed

**v3 (`entropy_coef=0.001`) GUI-verified as a win over both teacher and pre-FT student, and its
resume-to-completion (`model_3999.pt`) GUI-verified WORSE than `model_1800.pt` — see result box
above.** Run dir `logs/rsl_rl/plen_student_ft/2026-07-20_03-03-32/` (paused-at-1800 run) /
`2026-07-20_04-55-09/` (resumed-to-3999 run). `model_1800.pt` is the final answer for this
lineage — do not resume `model_3999.pt` further or chase it. If a future session wants to keep
consolidating from here, resume from **`model_1800.pt`**, not `model_3999.pt`.

**COM ramp (2026-07-21) also tried and also lost the GUI verdict.** Discovered first that "mass DR
untested at 0.1" was stale — `mass_distribution_params` lives in the shared base env cfg and was
already `(0.0, 0.1)` during `model_1800.pt`'s own actual training (confirmed via its recorded
`params/env.yaml`), so push and mass were BOTH already consolidated into the champion. COM
(`±0.01`) was the one real remaining axis; ramped to `±0.02`, resumed from `model_1800.pt`, 2000
iters (dir `2026-07-21_11-41-31` → resumed after a mid-run process kill → `2026-07-21_12-06-04`,
final `model_3799.pt`). Peaked at iter 2700 (reward 95.7, gait_imitation 3.88, contact_state 1.57)
then declined for the last ~1000 iters to reward -20.3 by the end — user chose to let it ride
rather than kill early. Fixed-cmd GUI A/B (same command for both, via new `cmd_compare_gui.py`) of
the peak checkpoint `model_2700.pt` vs `model_1800.pt`: **"1800 walks same speed but less shake
than 2700, both still good."** Net: not an improvement. **`model_1800.pt` stays champion. Push,
mass, and COM have all now been tried at their Table-IV-equivalent ceilings for this lineage — no
further DR-axis ramp is queued.** Next real next-steps are outside this training lineage: hardware
deployment prep (a `deploy_ref.npz` bundle now exists for `model_1800.pt`, see exported/ under its
run dir) or Track 2 (18-DOF+terrain, separate worktree).

**Reusable tooling added this session:** `scripts/rsl_rl/cmd_speed_probe.py` (headless closed-loop
command-tracking sweep across fractions 0.0-1.0, reports real achieved speed + fall-step % per
level — useful any time a "does the policy actually speed up with higher commands" question comes
up) and `scripts/rsl_rl/cmd_compare_gui.py` (GUI, splits envs into groups each pinned to a
fixed/different command fraction, for a visually controlled A/B instead of play.py's default
per-env-random-command sampling).

**Ops gotcha from this session:** a background training process was silently killed mid-run (no
traceback, no OOM — GPU went fully idle) coinciding with an unrelated session-level hiccup that
also dropped active `Monitor` tasks. If this happens again: check `pgrep -af train.py` — if it's
gone with no error in the log, just resume from the last autosaved checkpoint (saved every 50
iters), don't assume the run itself failed.

**Numeric gates were ambiguous at the point of the kill** (this is why it was a GUI call, not an
auto-continue): at iter 300 `gait_imitation`/`contact_state` were 3.34/1.34 (strong), dipped at 800
(1.55/0.69), recovered at 1000/1500 (3.15/1.38, 2.57/1.04), then drifted back down by iter 1787
(2.03/0.89) — oscillating at/below the v1-failure reference points (v1 iter~700: 3.7/1.6; iter~1500:
2.2/0.9) rather than cleanly diverging from them. **`std` was the reassuring signal**: flat at 0.15
from iter ~1050 onward (not still collapsing like v2's 0.15→0.07 death spiral), and `Mean reward`
stayed positive (59–132) the whole time. The GUI overruled the ambiguous scalars, per this project's
standing rule — see the v1/v2/v3 record below for the full comparison table.

**Two prior real launches, both real failures, opposite mechanisms — read this before touching
entropy_coef/desired_kl again:**

- **v1** (`entropy_coef=0.002`, `desired_kl=0.01`, curriculum ADAPTIVE, 6000 iters, run
  `2026-07-19_02-38-45`, final `model_5999.pt`): regressed the whole run. `gait_imitation` 3.7→1.3,
  `contact_state` 1.6→0.6, mean reward 150→26, curriculum eased 0.92→0.61 in lockstep (masking the
  decline behind an easier task instead of exposing it — same shape as teacher v11's regression).
  **GUI verdict: "still a little slower and more sha[ky] then teacher."**
- **v2** (`entropy_coef=0.0005`, `desired_kl=0.005`, curriculum FROZEN at 0.89, 9000 iters, run
  `2026-07-19_08-53-12`, final `model_8999.pt`): overcorrected. `std` collapsed monotonically the
  ENTIRE run (0.15→0.13→0.10→0.07 — well below the teacher's healthy 0.28-0.31 band),
  `gait_imitation`/`contact_state` fell even further (~0.4-0.6 / ~0.2), mean reward went NEGATIVE.
  **GUI verdict: "feet didn't lift, walk very slowly"** — dead-exploration collapse, the same
  mechanism as teacher v11's pinned-std regression, just from starving entropy instead of
  over-supplying it.
- Curriculum-freeze (`cmd_curriculum_frozen=True` in `PlenIssacStudentFTEnvCfg`, added before v2) is
  NOT implicated in either failure — keep it; it just removes a confound.

**v3 config (written, worktree, NOT YET LAUNCHED): `entropy_coef=0.001`** in
`agents/rsl_rl_student_ft_cfg.py` — splits the difference between v1 (too high) and v2 (too low).
`desired_kl` stays at `0.005`, curriculum stays frozen. Syntax-checked (`py_compile` clean), NOT
GPU-smoke-tested yet, NOT launched.

**Launch command** (env activation block is below in "Environment activation"; run the 5-iter/256-env
smoke test first per project convention before committing to a real run):

```bash
python -u scripts/rsl_rl/train.py --task PLEN-Flat-StudentFT-v0 --headless --device cuda \
  --num_envs 1024 --max_iterations <N> --seed 0 \
  --resume --load_run 00_init --checkpoint model_0.pt
```

This resumes from `logs/rsl_rl/plen_student_ft/00_init/model_0.pt` (the pre-built FT-init
checkpoint — see below), which makes `TCNActorCritic.load_state_dict` take its `student.*→actor.*`
remap branch and return `False`, so the run starts a FRESH optimizer at iteration 0 (not a real
resume) — this is by design, verified by both prior GPU launches.

**Gates while it runs — WATCH `gait_imitation`/`contact_state` DIRECTLY, not just reward/curriculum**
(both prior failures were visible in these two terms hundreds of iterations before the GUI
confirmed them; curriculum is frozen this time so it can't mask anything):
- **+300 sanity**: `gait_imitation`/`contact_state` not below their iter-1 values; `std` in
  0.15–0.35 and NOT monotonically trending toward either edge over several checkpoints (both prior
  failures showed a clean, sustained trend by iter ~1000-2000, not just noise — a `std` that keeps
  moving the same direction checkpoint after checkpoint is the real tell, not any single reading).
- **~800-1000 kill-gate**: if `gait_imitation`/`contact_state` are BELOW their v1-at-the-same-iter
  values (v1: iter~700 gait 3.7/contact 1.6; iter~1500 gait 2.2/contact 0.9), something is still
  wrong — kill and reassess rather than hoping it recovers (v2 gave a false-positive recovery signal
  at iter 2011 — gait_imitation climbed 1.26→2.63 — then collapsed hard by iter 3020; don't trust one
  good checkpoint as a trend).
- **Final verdict = GUI, not scalars** — this project's lesson has now repeated on Phase 8 itself,
  not just earlier phases. Compare: FT checkpoint vs pre-FT `model_1799.pt` (Phase 7 v2 student) vs
  teacher `model_8400`. Success = walks ≥ teacher speed at cmd ~0.9, no new jitter, feet actually
  lift, gait character preserved.

**If a v3 kill-or-continue call is ambiguous: ask the user rather than guessing** — v2's std-collapse
was flagged to the user at iter 4028 (well before the run finished at 9000); they chose to let it
ride, and it did fully collapse by the end. Surfacing the call early was right even though the
answer was "keep going" — it meant the collapse was diagnosed and explained immediately when the
run finished, instead of needing fresh investigation.

## What's already done for Phase 8 (this session, 2026-07-18/19)

1. **Code**: `TCNActorCritic(ActorCritic)` in `agents/tcn_student_teacher.py` (actor = the existing
   `TCNStudentNet`, critic = stock 114-dim MLP matching the teacher's shape exactly, so its weights
   slot in); new `agents/rsl_rl_student_ft_cfg.py`; new gym id `PLEN-Flat-StudentFT-v0`; new env cfg
   `PlenIssacStudentFTEnvCfg` (adaptive curriculum from 0.89); `play.py` export path generalized to
   dispatch on any net with `.history_len` (student OR FT actor); `--dump_ref` now records
   `student_history_len`/`frame_dim`. `train.py` needed **zero changes**. Full design rationale:
   `PHASE8_DESIGN.md`.
2. **CPU smoke** (`scripts/rsl_rl/test_tcn_actor_critic.py`): ALL PASS — construction, PPO contract,
   distill-checkpoint load (remap → `False`, missing-critic warns), merged FT-init load (→ `False`,
   critic warm-started), self round-trip (→ `True`), one real `PPO.update()` finite. Phase-7's own
   smoke (`test_tcn_student.py`) re-run clean, no regression from the shared-file edit.
3. **v2 distillation finished + GUI-verified** (was in flight when Phase 8 code was written):
   `logs/rsl_rl/plen_student/2026-07-18_21-53-41/model_1799.pt`, 1800/1800 iters, curriculum-pin fix
   worked (`mean_cmd_scale` ended **0.89**, matching the teacher exactly — v1 had drifted to 0.34).
   **User GUI verdict: "it walks faster and less shake then student v1, but still slower then v13
   teacher."** This is now the Phase 8 pre-FT A/B baseline — no need to re-run this GUI pass before
   launching.
4. **FT-init checkpoint built**: `make_student_ft_init.py --student model_1799.pt --teacher
   model_8400.pt --std 0.2` → `logs/rsl_rl/plen_student_ft/00_init/model_0.pt` (actor from the v2
   student, critic + critic-normalizer warm-started from the teacher, `std` reset to 0.2). CLI
   verified end-to-end on synthetic checkpoints during CPU verification.
5. **Isaac GPU smoke test PASSED** (`--num_envs 256 --max_iterations 5`, log
   `~/isaac_logs/phase8_gpu_smoke.log`): obs groups resolved clean (`policy: ['student_history'],
   critic: ['critic']`, no unclaimed-group error); **fresh-optimizer load proven structurally** — the
   FT-init checkpoint has no `optimizer_state_dict` key, so a `True`/resume return would have
   KeyError'd immediately, and it didn't (5 iters ran clean); value loss converged fast
   27.0→13.2→3.9→3.0→2.96 (consistent with a warm, not random, critic); `std` held flat at 0.20;
   curriculum adaptive and stable (0.889→0.865); episode length rising (20→35); no NaN/Inf anywhere.
   Process exited clean, GPU freed.
6. **None of this is committed** (worktree convention: user commits at milestones). Nothing has
   touched `master`.

## Replay / checkpoint rules (CRITICAL — mode-bound semantics)

- **v10+ teacher checkpoints (runs `2026-07-16_23-18-37` and later): `residual_mode=True`.
  Pre-v10: False. NEVER `--resume` across the flag.** Probe scripts force False internally —
  correct, don't "fix" that.
- **Distillation/FT student checkpoints are a DIFFERENT observation/action contract** — 3100-dim
  flattened history in, 12-dim action out. Task IDs are distinct per stage:
  `PLEN-Flat-Direct-v0` (teacher), `PLEN-Flat-Distill-v0` (distillation), `PLEN-Flat-StudentFT-v0`
  (Phase 8 PPO fine-tune). Don't cross-`--resume` between them.
- Key checkpoints:

| what | where |
|---|---|
| **Phase 8 FT v3 — THE CHAMPION** | **`logs/stages/phase8_student_ft_v3/model_1800.pt`** (archived copy; the original run dir is gone) |
| teacher champion (v13) | **DELETED 2026-07-21** — was `logs/rsl_rl/plen_teacher/2026-07-17_21-28-46/model_8400.pt`. Nearest live substitute: `logs/stages/stage2_walking_v2/model_5999.pt` |
| v2 distill student | **run dir deleted**; actor recovered at `logs/stages/student_v2_recovered/student_v2_actor_from_ft_init.pt` |
| Phase 8 FT-init (v3's start point, iter 0 — student actor + teacher critic merged) | `logs/stages/phase8_student_ft_v3/model_0.pt` |
| deployment artifacts (in git, not gitignored) | `deploy/plen_champion/policy_{fp32,fp16,int8_*}.onnx` + `deploy_ref.npz` |
| Phase 8 FT v1 (superseded — regressed, GUI "slower/shakier than teacher") | `logs/rsl_rl/plen_student_ft/2026-07-19_02-38-45/model_5999.pt` |
| Phase 8 FT v2 (superseded — dead-exploration collapse, GUI "feet didn't lift") | `logs/rsl_rl/plen_student_ft/2026-07-19_08-53-12/model_8999.pt` |
| Phase 8 GPU smoke (throwaway, 5 iters only, NOT a real run) | `logs/rsl_rl/plen_student_ft/2026-07-19_02-25-01/` |
| training logs | `~/isaac_logs/phase8_gpu_smoke.log`, `play_v2_distill_student.log`, `train_phase7_student.log`, `train_v13.log` |

## Environment activation (ALWAYS first)

```bash
source ~/miniforge3/etc/profile.d/conda.sh && conda activate env_isaaclab
export TMPDIR=~/pip_tmp OMNI_KIT_ACCEPT_EULA=Y LD_LIBRARY_PATH=~/isaac_compat_libs:$LD_LIBRARY_PATH
export PYTHONPATH=/home/dynamix/ws/PLEN_ISAAC/.claude/worktrees/stage1-reward-rebalance/source/PLEN_ISSAC
cd /home/dynamix/ws/PLEN_ISAAC/.claude/worktrees/stage1-reward-rebalance
```
- **PYTHONPATH IS MANDATORY** — editable install points at MAIN checkout; without the prepend you
  silently run stale code. Verify via the run's `params/env.yaml` (check e.g. `residual_mode`).
- `TMPDIR=~/pip_tmp` mandatory (`/tmp` tmpfs breaks Isaac). GUI needs `DISPLAY=:0`. Driver 580.
- **TensorBoard** (scope to `logs/rsl_rl` to see all three experiments — teacher/student/student_ft):
  ```bash
  curl -s -o /dev/null -w "%{http_code}\n" http://localhost:6006 --max-time 3   # check alive first
  setsid nohup tensorboard --logdir /home/dynamix/ws/PLEN_ISAAC/.claude/worktrees/stage1-reward-rebalance/logs/rsl_rl --port 6006 --bind_all > ~/isaac_logs/tensorboard.log 2>&1 < /dev/null & disown
  ```

## Training / resume / play recipes

```bash
# Phase 8 launch (see #1 NEXT ACTION above for the full command + gates)

# teacher train (resume): --max_iterations is ADDITIONAL, numbering continues
python -u scripts/rsl_rl/train.py --task PLEN-Flat-Direct-v0 --headless --device cuda \
  --num_envs 4096 --max_iterations <N> --seed 0 \
  --resume --load_run <RUN_DIR_NAME> --checkpoint <model_XXXX.pt>

# distillation train (teacher checkpoint via --load_run/--checkpoint, NOT --resume; 1024 envs, not
# 2048 -- OOMs at 2048 on this GPU's 7.62 GiB)
python -u scripts/rsl_rl/train.py --task PLEN-Flat-Distill-v0 --headless --device cuda \
  --num_envs 1024 --max_iterations <N> --seed 0 \
  --load_run <teacher_run_dir> --checkpoint <teacher_model_XXXX.pt>

# play / GUI verdict (user judges by EYE; --checkpoint needs an ABSOLUTE or repo-relative FULL PATH
# to the .pt file -- NOT --load_run/--checkpoint-by-name, passing --checkpoint at all bypasses that
# resolution path entirely (bit us this session). --task must match the checkpoint's origin:
# PLEN-Flat-Direct-v0 teacher / PLEN-Flat-Distill-v0 distill student / PLEN-Flat-StudentFT-v0 FT)
DISPLAY=:0 python scripts/rsl_rl/play.py --task <task id above> \
  --num_envs 4 --checkpoint logs/rsl_rl/<experiment>/<run>/model_XXXX.pt
# --dump_ref flag writes deploy_ref.npz next to policy.onnx -- REQUIRED for deployment. Implemented
# (now also records student_history_len/frame_dim for TCN policies), still never run for real
# deployment prep (only exercised transiently during Phase 7 dev).
```
- **TEMP-VIEW pattern for forward-cmd viewing** (REVERT after): `command_lin_vel_x_range=(0.04,0.05)`,
  y/ang 0, `cmd_curriculum_init=1.0`; tag edits `# TEMP-VIEW`, grep to confirm reverted.
- Std-surgery pattern (proven v5/v12): load checkpoint, set `model_state_dict['std']` to target,
  save as `model_XXXX_stdreset.pt`, resume from that. Obs-normalizer stats untouched. (Phase 8's
  FT-init checkpoint already does this via `make_student_ft_init.py --std`, no manual surgery
  needed for that path.)

## User habits & etiquette (standing rules)

- **After every run: show final model in GUI** (`play.py`, `DISPLAY=:0`). **GUI is the verdict, NOT
  scalars** (v6-v9 had positive forward_progress and still marched; Phase 7's converged losses
  didn't predict the speed gap either).
- **Get user sign-off before any GPU run >15-20 min.** Report numbers, wait for explicit go — a
  smoke test alone does not imply approval for the full run; ask again.
- **Commit only at big-progress milestones.** User curates history, **pushes manually — NEVER push.**
- Close GUI/probe procs BEFORE training — they hold ~4 GB, don't auto-exit, OOM a run.
  `pkill -9 -f play.py` etc. as its OWN command; verify `nvidia-smi`.
- User likes to GUI-compare checkpoints back-to-back before deciding (kill one, launch the next,
  wait for verdict) rather than trusting scalars alone — expect this pattern to repeat.
- Findings → `NOTES_INSTALL.md`; roadmap → `PLAN.md`; handoff → this file; memory → auto-memory dir.

## Ops gotchas (each has bitten us)

- **Compound-command trap**: `pkill …;` aborts the rest of the Bash call on nonzero exit — run
  kill/launch as SEPARATE commands.
- `pgrep -af foo` matches its own wrapper — filter `| grep -v "eval '" | grep -v pgrep`.
- RSL-RL resume writes a NEW timestamped run dir, CONTINUES iteration numbering.
- Foreground `sleep` blocked by harness — use `timeout`-bounded until-loops / background jobs.
- `gym env.step` returns a 5-tuple.
- **2048 envs OOMs the distillation/FT tasks on this GPU (7.62 GiB) — use 1024.** PPO teacher runs
  are fine at 4096 (much smaller per-env observation; no 3100-dim history storage).
- **`play.py --checkpoint <name>` alone does NOT search `--load_run`** — it calls
  `retrieve_file_path()` on whatever string you pass, so it must be a real (repo-relative or
  absolute) path to the `.pt` file, not just a filename. Bit us launching the v2 distill GUI check
  this session.
- **`OnPolicyRunner.load()` unconditionally reads `loaded_dict["infos"]`** — any hand-built
  checkpoint (like an FT-init merge) MUST include an `"infos"` key (`None` is fine) or `load()`
  KeyErrors. `make_student_ft_init.py` already does this.
- **TorchScript export of custom nn.Module attributes**: avoid `Optional[Tensor]`/`X | None`
  annotations under `from __future__ import annotations` in anything that gets `torch.jit.script`'d
  — use an always-real-Tensor sentinel instead, or `@torch.jit.unused` the method (root-caused in
  Phase 7, the fix pattern is now baked into `TCNStudentNet`, no need to redo it).
- **Stock ONNX exporter assumes `nn.Sequential` actors** — any future non-MLP student/actor
  architecture needs the same `_export_tcn_policy_as_onnx`-style workaround in `play.py` (already
  generalized for Phase 8's FT actor, dispatches on any net with `.history_len`).
- **Open-loop free-base velocity probes are falling-contaminated** — never judge propulsion
  direction from them (`open-loop-probe-falling-artifact` memory). Fixed-base probes
  (`fk_foot_traj.py` geometry, `pd_track_probe.py` tracking) are the trustworthy oracles.
- Stand-mode deadband (`stand_cmd_deadband_lin/ang` 0.005/0.05): cmd inside deadband → frozen
  phase, clock obs (0,0), both-stance targets. Deploy rule: Pi must reproduce this.
- **Standalone `import PLEN_ISSAC.tasks...` (or any isaaclab import) cannot run without the Sim app
  launched** — the chain hits `from pxr import Usd`, which only resolves once Isaac Sim's app is up.
  Don't try to sanity-import task/cfg modules from a bare python REPL outside `hydra_task_config`;
  use `py_compile` for syntax checks and the real Isaac smoke test for import/registration checks.

## Teacher consolidation record (for context — champion already decided, don't re-litigate)

| | v11 | v12 | v13 (champion) |
|---|---|---|---|
| run dir | `2026-07-17_09-24-22` | `2026-07-17_12-08-52` | `2026-07-17_21-28-46` |
| entropy_coef | 0.001 | 0.003 | **0.002** |
| peak checkpoint | `model_6500`, ep 1354, fwd 0.190, cmd 0.87 | `model_7000`, ep ~1390, fwd 0.27, std 0.31, cmd 0.81 | `model_8400`, std flat 0.28-0.30 |
| GUI verdict | "looks great, walks stable" (slow, low leg lift) | "faster, more standard pose, but joints shake" | **"win both" — faster + less shake than either** |

`entropy_coef` 0.002 is the validated anti-jitter fix (v12's 0.003 let `noise_std` re-inflate
0.35→0.52; v13 held it flat and jitter measurably dropped). Reused as-is in Phase 8's `StudentFTPPOCfg`.

## Phase 7 distillation record (for context — pipeline validated, don't re-litigate)

Three real bugs were found+fixed getting a student walking in the GUI: (1) `train.py`'s teacher
checkpoint-path resolver assumed `agent_cfg.experiment_name`, 404'd on distillation's
`plen_student` dir instead of the teacher's `plen_teacher` dir — fixed with a
`"Distillation" in algorithm.class_name` substring check. (2) `TCNStudentNet._last_belief` as
`Optional[Tensor]` broke `torch.jit.script` under `from __future__ import annotations` — fixed to
an always-real-Tensor sentinel (see Ops gotchas above). (3) Stock ONNX exporter assumed
`nn.Sequential` — fixed with a custom exporter keyed on `.history_len`/`.frame_dim` (also see Ops
gotchas). v1 distillation (`model_8499`) walked but underperformed the teacher (GUI: "like v11, not
v13") — root cause was `Curriculum/mean_cmd_scale` drifting to 0.34 during BC training instead of
staying near the teacher's 0.89. **v2 fixed this** (`cmd_curriculum_frozen=True,
cmd_curriculum_init=0.89` in `PlenIssacDistillEnvCfg`) and reached `mean_cmd_scale=0.89` exactly —
GUI-verified faster and smoother than v1, though still slower than the teacher (see #1 NEXT ACTION
above — this residual gap is exactly what Phase 8's PPO fine-tune targets).

## Phase 8 FT v1/v2/v3 record (for context — v3 is champion, don't re-litigate)

| | v1 | v2 | v3 (champion) |
|---|---|---|---|
| run dir | `2026-07-19_02-38-45` | `2026-07-19_08-53-12` | `2026-07-20_03-03-32` |
| entropy_coef | 0.002 | 0.0005 | **0.001** |
| desired_kl | 0.01 | 0.005 | 0.005 |
| curriculum | adaptive | frozen 0.89 | frozen 0.89 |
| iters run | 6000 (full) | 9000 (full) | 1800/4000 (paused) |
| std trend | n/a (not the failure mode) | monotonic collapse 0.15→0.07 | flat 0.15 from iter ~1050 |
| final checkpoint | `model_5999.pt` | `model_8999.pt` | `model_1800.pt` |
| GUI verdict | "slower and shakier than teacher" | "feet didn't lift, walk very slowly" | **"better than teacher and student — faster and more stable"** |

`entropy_coef=0.001` (splitting v1/v2's difference) is the validated fix. `desired_kl=0.005` and
`cmd_curriculum_frozen=True` (both introduced before v2) are not implicated in either prior failure
and carried into v3 unchanged.

## Robot facts (quick reference)

0.36 kg PLEN2, 12 leg DOF (hip yaw/ROLL, knee ×2, ankle pitch/ROLL — rolls EXIST), 6 arm joints
locked, MG90S servos (0.18 Nm cap, 10.5 rad/s no-load; Kp=20, Kd=0.05, DR (0.5,1.5) — plant is
CORRECT, the 2026-07-16 plant-limit theory was refuted by `pd_track_probe.py`), 100 Hz policy /
1 kHz physics, self-collisions OFF (only soft proximity penalties keep legs apart). Reference gait:
`motions/46_Walk_Forward.json`, 1.58 s cycle, sagittal gain 1.4 + ankle push-off 0.15 + hip yaw
0.15. Teacher-student per Katayama et al. 2504.00614; deploy target Raspberry Pi 5. Phases 5b/10/11
blocked on physical hardware.
