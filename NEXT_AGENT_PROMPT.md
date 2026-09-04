# Track 2 — brief for the next agent

> ## ⚠️ READ THIS FIRST — STATE AS OF 2026-09-04. It supersedes the 2026-08-12 block below
>
> **The robot has now stood on the ground under policy control, hands off, and fallen: median 5.75 s
> over four valid trials. The shake question is CLOSED. The blocker is somewhere new.**
>
> ```
> board          192.168.0.173:7091   (still port 7091; `ssh unoq` still points at a stale IP)
> active bundle  champion/  = Track 3, no potentiometer input   md5 718273a90409717733e4b424cbd97814
> kept           champion_track2/ = the Track 2 champion        md5 764154290bb26c611116d2a5b8872cb3
>                rollback is one command: deploy/track3_push_to_board.sh rollback
>                ALWAYS `POST /api/pot?ovs=1` BEFORE rolling back -- see the ovs=0 warning below
> firmware       patched with potScanOn   md5 2be1ee0fdcb5ed27c42e9868bc7cafa7
>                original kept on the board as sketch.ino.bak_potscan (4259a5362f02d6a5c7e81ef92692a657)
>                and in the track1 worktree
> ```
>
> ### Three things in the 2026-08-12 block below are now WRONG. Do not act on them.
>
> * **"DO NOT BUY THE OP-AMPS YET" is settled as "do not buy them at all."** `ovs=0` — a new firmware
>   flag that stops the potentiometer scan entirely — cuts the shake **3.5x** with complete
>   separation (n=4 vs 4, permutation p ≈ 0.014), and the torso returns to the limp floor
>   (0.00–0.05 %). What is left at `ovs=0` is what energised servos do on their own; no wiring change
>   removes it. **Unplugging the wiper taps therefore buys essentially nothing either**, and would
>   permanently destroy the champion — the only GUI-verified on-robot baseline and the only possible
>   control arm. Evidence: `logs/stages/2026-09-04_potscan_off_ab/`.
> * **"ovs=4 is roughly double the shake" was refuted on 2026-08-21.** The dose-response is
>   superlinear: 1→8 is a clean 2.3x replication, but 1→4 measures +0.49 points, 95 % CI
>   [−0.63, +1.61], against +2.45 predicted. The `t10_set_pot` timeout is still a bug; it is not a
>   silent doubling.
> * **"the robot has never landed" (TRACK2_SIM2REAL.md §0) is out of date.** It has, repeatedly, on
>   2026-09-04.
>
> ### THE NEW FINDING, and it is the operator's eyes, so it outranks every scalar here
>
> > 在模擬中跨步時機器人會有一段時間是懸空的,但目前實體機器人是沒看到這事發生,雙腳基本上都是
> > 地上。確實有左右腳輪流嘗試往前 or 往後跨步,但馬達速度很快,很像在溜冰時為了不跌倒快速左右腳
> > 輪替前後,但終究會跌倒。也有可能是腳底材質是 PETG,沒有足夠的摩擦力給他支撐。
>
> **The swing foot never clears the ground.** The policy is asking for a motion the hardware does not
> deliver. That is a different failure from sliding — no floor is slippery enough to stop a foot
> being *lifted* — so treat them as two problems.
>
> This verdict is trustworthy because the 264 s run it came from had `outputs` True throughout,
> `watchdog_trips` 0 and `overruns` 7: everything the operator saw was the policy, not friction.
>
> ### YOUR FIRST JOB — no GPU, no training, no parts
>
> **Record commanded joint angle against potentiometer-measured angle while the policy runs, and
> compute lag and steady-state error.** If the swing-leg joints cannot keep up, the missing flight
> phase has a direct, measured cause. Use `ovs=1` for this run: Track 3's observation contains no
> joint block, so scanning only adds a little shake and changes nothing the policy sees.
> `/api/obsrec` exists. Then, second and cheaper still: stick grip material on the PETG soles and
> re-run three hands-off trials — sim randomises ground friction over **static 0.4–1.0, dynamic
> 0.3–0.9**, and PETG on a typical floor is roughly 0.3–0.45, at or below anything it trained on.
> Weighing the robot against the URDF mass comes third, because a mismatch there means retraining.
>
> ### THE STANDING METRIC HAS A SECOND HALF NOW
>
> Hands-off seconds-to-fall is still the only valid measurement, **and the trial is only valid if
> `outputs` (MCU status bit 1, the OE line) stayed True for all of it.** On 2026-09-04 a timer that
> watched torso tilt alone scored a limp robot at 60 s — it was held up by servo friction at 8.2 deg,
> and the operator's eyes caught it. `main.py` had already documented this exact trap and calls
> `outputs` *"the only truthful answer to whether the servos are actually being driven"*; `running`
> only means the host loop is looping. Use `deploy/track3_handsoff_timer.py`, which now enforces all
> of it: outputs/running polled every 0.25 s (armed only after outputs are first seen live, or a
> pre-`t10_enable` frame voids the trial at 0.00 s), a start-pose gate at 14 deg (**upright reads
> 8–10 deg, not 0** — that is the IMU mounting angle), watchdog counters printed, and the left-foot
> IMU watched for freezes throughout. `deploy/track3_run_open.py` starts the loop and leaves it
> running for eyes-on testing.
>
> ### `ovs=0` IS NOT SAFE FOR EVERY POLICY
>
> It freezes `potPos`/`potVel`. Correct for Track 3, whose observation was verified to contain no
> joint block; **fatal for the champion**, which would read a stuck joint state — worse than noise.
>
> ### THE LEFT-FOOT IMU IS THE DAY'S BIGGEST OBSTACLE
>
> Six failures on 2026-09-04, in two shapes: fully frozen (one distinct value for thousands of
> frames, with plausible-looking values), and misconfigured (`|a|` = 1.66 instead of 9.8, with a
> constant 1.5 rad/s bias on all three gyro axes while the robot is still — *worse*, because it looks
> alive). **`POST /api/reinit` reports `imu: true` while fixing neither.** Escalate:
> reinit twice → `app stop`/`app start` → full power-down and reseat the connector (that worked, and
> the pattern looks like a bad contact). The policy eats `l_foot_acc`/`l_foot_gyro`, so validate with
> distinct-values **and** `|a|` in 7.5–12 **and** gyro < 0.5 at rest — never the presence bit alone.
> A frozen axis stuck above 0.5 rad/s adds exactly 11.11 % (= 1/9) to the shake metric; suspiciously
> round numbers like that mean the instrument, not the robot.
>
> ### Track 3 vs the champion, in simulation: A TIE. Do not report otherwise
>
> ```
>                  seed 0    seed 1    that arm's own seed-to-seed spread
> Track 3           99.3      99.0      0.3
> control           97.7      99.5      1.8
> ```
>
> The between-arm gap is smaller than the control's own seed spread. Seed 0's 1.6-point Track 3 win
> was seed noise and was retracted. In the bin that matches the real robot (`dv <= 0.28`, no push at
> all) **all four runs read 100.0 %** — simulation cannot discriminate there at all. Track 3 went on
> the robot because removing an input that costs nothing in sim can only help where that input is a
> known noise source, not because it scored better.
>
> ---
>

> ## ⚠️ READ FIRST — STATE AS OF 2026-08-12
>
> **The robot still cannot stand. What changed is that we now know why it shakes, and that the
> shaking is not the reason it falls.** Nothing on 2026-08-12 made it stand.
>
> ```
> board          192.168.0.173:7091   (port 7091, NOT 8080; `ssh unoq` still points at a stale IP)
> after a cold boot the app does NOT autostart:
>                ssh -i ~/.ssh/id_ed25519_unoq arduino@192.168.0.173
>                arduino-app-cli app start user:t10_walk_app     (~40 s, reflashes the sketch)
> `/api/start`   may answer `TimeoutError: Request 't10_enable' timed out after 10s` once or twice
>                and then succeed. DO NOT reboot the board over it
> bundle         deploy/plen_track2_champion/  ->  board ~/ArduinoApps/t10_walk_app/python/champion/
>                board copy and archive are byte-identical (md5-checked 2026-08-12)
> Track 1 kept   .../python/champion_track1/   switching back is one `mv`
> ```
>
> **THE SHAKING IS THE MEASUREMENT ITSELF — settled 2026-08-12, and the operator's eye settled it:**
>
> > the ten servos with a potentiometer tap shake; the four arms and both hip yaws (no tap) do not.
>
> Same PCA9685, same servo rail, same command frame — a 10-vs-6 natural control. Tapping the servo's
> internal wiper and scanning it through the mux/ADC disturbs the servo's own feedback node, and the
> servo answers by slamming at full speed under a CONSTANT command. Dose-response on two independent
> knobs confirms it (oversampling 1→8: 6.00 %→15.11 %; settle 120→600 µs: 6.00 %→9.34 %), against a
> servos-off floor of **0 events in 18387 samples**. **Five 10 kΩ series resistors on the right leg
> did nothing** — a series resistor cannot stop the ADC's charge injection, only slow the recovery.
>
> **BUT IT DOES NOT EXPLAIN A ROBOT THAT CANNOT STAND, SO DO NOT BUY THE OP-AMPS YET.**
> `scripts/track2_lurch_probe.py` injects the measured lurch (6.56 rad/s for 30 ms = 11.3°, random
> sign, per leg joint) into the sim. At the measured 4/s the champion survives **97.5 % against a
> 99.7 % control**. And that control is the point: in simulation the champion essentially never
> falls, while the real robot cannot stand *with no push at all*. The gap is somewhere else.
>
> **YOUR FIRST JOB, no GPU and no parts, ~30-40 min:** run the four measured defects
> **SIMULTANEOUSLY** — lurch 4/s, potentiometer glitch (5-8° inside 11 ms), backlash at 4-8× bench,
> rest tremor 0.0166-0.0466 rad. Each is worth a few survival points alone and **nobody has ever run
> them together.** If the combination falls off a cliff you have found it and a training run is then
> justified. If it does not, the simulator is missing something structural and the answer is more
> measurement on the robot, not GPU time.
>
> **THE ONLY VALID STANDING METRIC IS HANDS-OFF SECONDS-TO-FALL.** Three 60 s runs were recorded on
> 2026-08-12 and all three are worthless: the operator was holding the robot the whole time. Run 3
> reads beautifully — median tilt 11.0°, no excursion over 45° in the first 35 s, `overruns` down
> from 141 to 4 — and it measures his hands. The same mistake was made on run 1 earlier the same day.
> Agree what "let go" means with the operator first, then report seconds-to-fall and nothing else.
>
> **Do not re-chase any of these. Each was killed by a control:**
>
> * **The IMUs.** Verified axis by axis on 2026-08-11 and re-zeroed. Mount tilts 3.2° / 0.6°.
> * **Servo torque under load.** Refuted: tracking error is *larger* hung (8.57°) than on the
>   ground (5.87°).
> * **A static calibration offset.** Refuted by the static hold: nine of ten joints within 0.0-2.2°.
> * **The hip-yaw open-loop velocity.** Real, already fixed, slew-limited at the bench's 6.560 rad/s.
> * **PWM / `write_all` corrupting the pulse** (2026-08-12): the arms share that path and do not shake.
> * **Multiple servos fighting over the supply** (2026-08-12): one servo alone shakes, and six shake
>   *more* than twelve.
> * **"Both feet shake together, so it is a common electrical event"** (2026-08-12): with only the
>   right leg powered, 98.8 % of events are right-dominant and the left foot sees 11 % of the
>   amplitude. That is the hanging body transmitting one leg's kick.
>
> **Two traps that each cost a measurement on 2026-08-12:**
>
> * `/api/state`'s `adc`/`pos`/`vel`/`cmd_rad` are in the **BOARD's** joint order (`main.py`'s
>   `POLICY_JOINT_NAMES`, left/right interleaved), **not** the bundle's (`deploy_ref.npz`'s
>   `ctrl_joint_names`, right leg first). `pi5_run.py` L238-243 maintains both permutations on
>   purpose. Mixing them makes every row of a comparison wrong. Authoritative table:
>   `logs/stages/2026-08-10_track2_deploy_bundle/MANIFEST.md`.
> * **`rail` is not a voltage.** `main.py`'s own comment: mux channel 12 was never wired, so the MCU
>   samples a floating input and reads harness crosstalk off the neighbouring wires.
>
> **A cold boot can bring an IMU up dead while every readiness check stays green** (2026-08-11). The
> remedy is `app stop` / `app start` so the MCU re-runs `setup()`. `pi5_run.check_imu_alive` now
> raises on it. **Start the app only once per cold boot** — repeated restarts made things worse.
>
> **A dead servo battery looks exactly like a healthy one in `adc` until it collapses**: on
> 2026-08-12's second standing run all ten channels fell together to ~750 counts at t≈15 s and the
> rest of that recording is void. Charge it, and record `rail` and the ten `adc` alongside anything
> you intend to compare.
>
> **Everything from 2026-08-12** — every capture, the full settle/oversampling sweep, the servos-off
> IMU control the 2026-08-11 finding never had, and the lurch dose-response — is in
> `logs/stages/2026-08-12_wiper_tap_disturbance/README.md`, outside the worktree. The derivation is
> `TRACK2_LOG.md`, 2026-08-12.
>
> ---
>
> **The champion, unchanged.** GPU is idle, disk has ~5.7 GB free.
>
> ```
> champion   logs/rsl_rl/plen_teacher/2026-08-10_01-40-18/model_3749.pt
> task       PLEN-Track2-Stand-RealLat-v0        (transport 17.134-27.678 ms, the MEASURED loop)
> recipe     env.rew_lean_bias=-80.0             (both arm terms 0.0 -- unchanged from the last champion)
> from       model_1250, seed 0, 4096 envs, 2500 iterations in ONE process -> model_3749
> archived   logs/stages/2026-08-10_reallat_champion_candidate/   (outside the worktree)
> ```
>
> **GUI-CONFIRMED by the operator on 2026-08-10**, so it clears hard rule 6 as well as the numbers.
> To look at it again:
>
> ```bash
> DISPLAY=:0 python -u scripts/track2_play_stand.py --num_envs 16 \
>   --task PLEN-Track2-Stand-RealLat-v0 \
>   --checkpoint $PWD/logs/rsl_rl/plen_teacher/2026-08-10_01-40-18/model_3749.pt
> ```
>
> **The full account of the night that produced it is
> `logs/stages/2026-08-09_night/NIGHT_REPORT.md`** (in Chinese, with every table), and the same
> material is in `TRACK2_LOG.md`'s last entry. Two things there outrank everything else:
>
> * **`--resume` restarts the push curriculum.** It silently destroyed one comparison. See the
>   standing rules in `TRACK2_HANDOFF.md`.
> * **The arm asymmetry is latency-driven and the torso roll is NOT.** Cutting a third of the
>   transport delay fixed the arms 10x and moved the roll by 0.01 deg. They are two problems.

You are picking up the PLEN humanoid Sim2Real project, **Track 2**. Work in the git worktree
`/home/dynamix/ws/PLEN_ISAAC/.claude/worktrees/track2` (branch `worktree-track2`). You are already
isolated there — do not create another worktree.

**Read in this order:** `TRACK2_HANDOFF.md` (state) → `TRACK2_LOG.md`'s **last entry, 2026-08-10/11**,
which is the deployment and is the only one that describes the real machine → `TRACK2_PLAN.md` for
the stage you are working on. Before anything touches the physical robot, read `TRACK2_SIM2REAL.md`
**and** `deploy/plen_track2_champion/README.md`. `docs/track2/TRACK2_SYSTEM_OVERVIEW_zh.md` is a
plain-language tour of the reward set, the domain randomization, the algorithm and the network — read
it if you want the whole system in one file.

**The operator wants replies in Chinese, pitched as if explaining to a schoolchild.** Technical terms
are fine — explain each one the first time it appears. Numbers need "big means X, small means Y", not
a bare table.

---

## THE 12-HOUR GPU GRANT OF 2026-08-08 IS SPENT — this section is kept for its rules only

The operator granted **12 hours of unsupervised GPU** with this instruction: *「能進行的測試都先測試，
有需要選擇時通知我」* — run everything that can be run, and only interrupt them when a real choice
appears. So:

* **Do not ask permission to train.** Ask only when two paths diverge and the answer changes what you
  do next.
* **Still never two Isaac apps at once**, and still `timeout` + `grep -c "^Traceback"` + `pgrep`
  before believing anything finished.
* Report at the end with numbers and a GUI, not with a plan.

A 400-iteration screening run is ~33 min. A full 2500-iteration run (the comparable recipe) is
~3.5 h. Budget accordingly: roughly **two long runs plus four screens**, or three long runs.

---

## Where the project actually is

**The reward design is finished, the lean is fixed, and the electronics are what stop it.**

The champion is `logs/rsl_rl/plen_teacher/2026-08-08_05-11-23/model_3749.pt` — v2's recipe plus one
new reward term. Operator's GUI verdict: 「他現在身體確實沒什麼歪，但右手還是伸出來，左手則保持原位，
接步感覺差不多，常常感覺該接步時沒接導致跌倒，但感覺是延遲問題。」

| | v2 (previous) | **champion** |
|---|---|---|
| standing roll | −10.44° | **−2.48°** |
| survival, planar dv 0.409–0.56 | 63.0 % | **64.9 %** |
| survival, planar dv 0.56–0.70 | 25.3 % | **40.5 %** |
| `lateral_step_m` (top band) | 21.0 mm | **23.8 mm** |
| impulse → plant | 160 ms | **150 ms** |

### The five things that were closed on 2026-08-07/08

1. **`lateral_step_m` measured** at last, on all four latency variants: 14.0 / 16.0 / 18.6 / 19.8 mm
   with plant at 160 / 140 / 120 / 130 ms for 34 / 17 / 8.5 / 0 ms of transport. The step gets
   **shorter and later** with latency; lift-off is passive (10 ms, the impulse throws the foot).
2. **The latency knee does not exist.** 34 / 17 / 8.5 / 0 ms recovers 0 / 38 / 64 / 100 % of the
   available benefit — close to linear in absolute delay, with the *last* milliseconds worth the most.
   There is no "good enough" latency to stop at.
3. **"Stand taller" is dead.** The robot already stands at full extension (the nominal pose is every
   joint at zero). The reachable CoM ceiling is +4…7 mm = +2.8 ms of divergence time, not +10 ms.
4. **The lean is solved** — see below. It was path dependence, not physics.
5. **Three assumptions were broken**: `action_scale` is not the reach ceiling (no `clip_actions`,
   policy commands |action| = 2.0); `1/ω` is not a cliff; and the lean was not free.

### How the lean was solved, because the shape of it matters

> **CORRECTED 2026-08-09, and the correction is the more important half.** Everything below is still
> true about `rew_lean_bias` — it does separate a permanent lean from a recovery roll, and it does
> straighten the roll axis. What it does NOT do is remove the asymmetry: the roll it takes away
> reappears in the ARMS (mismatch 0.153 → 0.553) and in PITCH (−3.19°), and every later term moved it
> again. See item 0 of the order of work. The lean was not solved; it was relocated.

`rew_lean_bias` penalises the square of a **2-second low-pass** of the lateral gravity component. A
permanent lean pays in full; a 0.3 s recovery roll reaches ~15 % of amplitude and ~2 % of the cost.
Ratio ~45×. Roll only — pitch is left alone because a forward lean is how a biped accelerates into a
step.

Two things about it are load-bearing and easy to get wrong:

* **Do not use `rew_base_rotation` instead.** It is instantaneous and a catch step IS a roll.
  Measured: −60 straightens the robot to −0.64° **and halves survival** (50.9 → 24.8 %) while the
  step collapses 11.7 → 3.8 mm and the plant slides 185 → 290 ms.
* **The term must be present from the START.** On an already-leaning checkpoint it barely works
  (−80 moves −12.0 → −9.6° in 400 iterations). From `model_1250` the lean never develops.

---

## YOUR ORDER OF WORK

**Rewritten 2026-08-12. Items 0 and 1 below are new; the old item 0 ("why a locked joint moves 28°")
is ANSWERED and its answer turned out not to be the blocker. Everything from item 3 down is
unchanged and still open.**

```
 0. the four defects TOGETHER          lurch + pot glitch + backlash + tremor, one probe.
                                       Nobody has ever run them together        ~40 min, no GPU
 1. hands-off seconds-to-fall          the ONLY valid standing metric. Needs the operator
                                       and an agreed definition of "let go"     ~10 min, hardware
 2. the torso roll                     not latency, unexplained, costs nothing        unscoped
 3. the 200 Hz tick                    firmware, worth ~+2.2 survival points          ~1 day
 4. sensor-path rate                   the half of the loop nobody has attacked       unscoped
```

**Item 0 exists because of what 2026-08-12 found and did not find.** The shaking is explained (the
measurement disturbs the servo — see the READ FIRST block) but the champion survives it in
simulation at 97.5 % against a 99.7 % control, so it is not on its own why the robot falls. Four
defects have now been measured on the robot and each has been priced ALONE at a few survival points:
lurch 4/s, potentiometer glitch, backlash at 4-8× bench, rest tremor 0.0166-0.0466 rad. Run them
simultaneously against the champion. `scripts/track2_lurch_probe.py` is the template — it already
does the multi-group, one-app, binned-by-dv accounting with a clean control, which is the part that
takes the time to get right.

**If the combination does NOT cross a cliff, do not start a training run.** The simulator would then
be missing something structural, and the next move is measurement on the robot, not GPU time.

**Item 1 is ten minutes and it is the number this project does not have.** Place the robot, agree
that "let go" means no contact at all, release, count seconds. Three trials, report the median.
Every other standing statistic is contaminated the moment a hand touches the robot — proven twice on
2026-08-12, both times caught only by asking the operator.

---

### (superseded, kept because the reasoning still holds) ITEM 0 AS IT STOOD ON 2026-08-11

**IT WAS SETTLED ON 2026-08-11 AND IT LOOKED LIKE A SOLDERING JOB.** The wire was repaired on
2026-08-12, the acceptance test passed, and the robot still could not stand. The series-resistor
experiment it recommends was run and produced no improvement. Read it for the method, not the plan. With the servos powered, holding a
constant pose, hung and untouched — no controller, no feedback, nothing of ours running — the FOOT
IMUs read peaks of **8.71 rad/s**, 400× their noise floor and *above* the servo's own 6.56 rad/s
loaded speed. The servos slam at full speed 491 times in 25 seconds. That happens inside the servo's
own control loop, whose only feedback is the internal potentiometer whose wiper is tapped out of all
ten instrumented joints down a long unshielded wire. **Do the 10 kΩ series-resistor test**
(`l_shin_l_ankle` CH10/mux3, control `r_shin_r_ankle` CH4/mux8 — a matched pair), re-run
`/api/imuraw` under `holdpose`, compare the two feet. Details and the wiring rules — resistor at the
SERVO end, never a capacitor on the wiper — are in `TRACK2_LOG.md`, 2026-08-11 addendum 3.

Everything below remains true about how that was reached.

**ITEM 0 IS NOT A MODEL PROBLEM AND NOT A CONTROL PROBLEM.** Lock every joint at the default pose
(`/api/noopprobe?m=targets` then `/api/holdpose`) and the robot twitches hard enough to nearly fall
over, with joints commanded to a CONSTANT travelling up to 28.6°. No policy, no sensor feedback, no
command computation — one fixed frame repeated at 100 Hz. Hung behaves the same, so it is not load.

**Everything measurable was already priced in simulation and none of it explains a robot that scores
zero**: the broken-sensor glitch −0.2/−1.3 points, the rest tremor +0.2, backlash at 4–8× bench
−1.9/−2.6. And six hypotheses are dead, each to a control — servo torque under load, static
calibration offset, potentiometer sampling rate, multiplexer power, harness contact, and the
PCA9685 rail (whose handoff entry was simply STALE). Read `TRACK2_LOG.md`, 2026-08-11, before
proposing any of them again.

Two cheap next tests, both hardware-side: expose `t10_status`'s `currentDeci` tail and compare a
constant command against what the MCU latched (settles "is the downlink corrupting frames?"), and a
**10 kΩ series resistor** on one servo's wiper versus its mirror joint (settles "is the tap
disturbing the servo's own feedback?"). Neither needs the GPU.

**ITEM 0 IS THE WHOLE JOB RIGHT NOW.** Details are in the READ FIRST block and the arithmetic is in
`TRACK2_LOG.md`, 2026-08-10/11. Sketch:

```python
  slew = 6.560                      # rad/s, bench_sysid.BENCH -- the median row both hip yaws carry
  pos += clip(target - pos, -slew*dt, +slew*dt)
  vel  = (pos - pos_prev)/dt
```

Dead time (0.0386 s) is deliberately left out of the first cut: the violation is a slew violation,
and a wrong dead time is a new unmeasured error. Do it with the robot on the bench so the fix and
the re-measurement land in the same session.

**Only if a gap survives that fix does a training run make sense**, and the candidate is then
`TRACK2_SIM2REAL.md` §3.3 — put the observation substitution into TRAINING rather than patching it
at deploy time. Do not start there.

**ITEM 1 — THE TORSO ROLL, and it is the only genuinely open question left in the sim.** Every
previous reading tied the standing asymmetry to latency. For the ARMS that reading survived and was
confirmed. For the ROLL it is now dead: a third of the transport delay came out, the arms fixed
themselves 10x with no arm reward, survival rose 1.4x — and the roll did not move at all
(-2.48 -> -2.49 deg). Something else sets it.

Before you propose a reward for it, read section 0 below: three posture penalties have already been
tried and all three RELOCATED the asymmetry instead of removing it. Candidates nobody has tested:
the hip rolls being PARALLEL rather than mirrored in the URDF, the ~10.8 deg sole-edge rest tilt,
and `com_displacement` randomization interacting with a policy that has settled on one stance.

**DEPLOY IT — DONE 2026-08-10/11, and two of the warnings it carried turned out to be stale.**
The arms are locked at the DEFAULT pose and the MCU was already doing it. The "track2 needs 18
channels where the PCA9685 has 16" note in `TRACK2_SIM2REAL.md` §2(4) is **obsolete**: Stage A made
both elbows `type="fixed"`, so Track 2 controls 16 joints and the map onto the board is an identity
(CH0–5 right leg, CH6–11 left leg, CH12–15 arms) — no re-jog was needed. The hip-roll limit note is
still live but the champion trained with `hip_roll_limit_override: null`, i.e. against the USD's own
limits, and the deployment clamps to **those** limits rather than the robot's measured travel,
because reproducing training means reproducing its walls.

**Why the two closed items are closed.** RealLat: acceptance-band survival 64.9 -> 88.0 %, arms 10x,
`load_share` 0.616 -> 0.489, plant 150 -> 140 ms, and the previous champion re-probed at the SAME
latency still loses every high-dv bin. Arm lock: 96.7 / 98.0 / 99.1 % against controls of
96.6 / 98.4 / 99.5 % on three policies. Both are written up in `TRACK2_HANDOFF.md`.

### 0. READ THIS FIRST: penalising a lean does not remove it

Three reward terms were tried against the standing lean on 2026-08-08/09 and all three RELOCATED it:

```
                        pitch     roll   arm mismatch   transport
  nothing constrained   +0.27   -10.44     0.1521        26-42 ms
  roll constrained      -3.19    -2.48     0.5531        26-42     <- CHAMPION
  + arms (instant)      +2.87    -9.32     0.0275        26-42
  + arms (low-pass)     -7.07    -4.63     0.0083        26-42
  ---- control ----
  QuarterLat            +2.21    -3.29     0.0173       6.5-10.5
  zero latency          +0.44    -2.55     0.1339            0
```

The bottom two rows are the point: at low latency **every axis is small with no arm term at all**.
**Do not spend a run on another posture penalty.** If you think you have a better one, explain first
why it will not simply move the asymmetry to an axis nobody is watching -- which is exactly how the
pitch column got discovered, by the operator's eye and not by any probe.

### 1. THE RealLat RUN (`logs/rsl_rl/plen_teacher/2026-08-09_13-37-47`)

Champion recipe at the MEASURED loop delay instead of the overestimated one. The loop is **22.4 ms**
(sensor 9.15 + inference 2.5 + command 10.7), not the 26-42 the sim has always used -- the tick, the
command period and the PWM frame had been summed at full width when each costs half a period on
average. `PLEN-Track2-Stand-RealLat-v0`, `transport_scale` 0.659 -> 17.1-27.7 ms.

Three predictions to check against `track2_lean_probe.py` and `track2_step_timing.py`:

* survival in the acceptance band should rise toward the dose-response's ~18 % (from 8 % implied by
  the old training condition);
* the LEAN should shrink **without any new penalty**;
* the ARMS should come right **on their own**.

If all three move together, the "asymmetry is latency" reading is confirmed and the champion should
be replaced by this run. If survival moves but the lean does not, the reading is wrong and the lean
needs its own explanation again.

### 2. LOCK THE ARMS AT DEPLOY (operator's idea, ~30 min, no training)

The champion's arm joints read p10 = median = p90 (`r_shoulder_rs_servo` -124.5 mrad;
`torso_r_shoulder` +711.5 / +735.9 / +758.6). They are **pinned, not used dynamically**, so holding
the four arm servos at the default pose on the robot removes a static offset, not a function -- and
it makes the visible arm defect disappear at deployment with no retraining.

**Measure first**: the FORE-AFT CoM shift of that 42 deg swing. The LATERAL shift is +1.41 mm
(measured); the fore-aft one has never been computed, and 42 deg of a pitch joint moves the arm
mostly fore-aft. `track2_symmetry_probe.py`'s pinned-base machinery does this without training.
If the shift is small, lock the arms and the whole arm question closes.

### 3. THE 200 Hz MCU TICK -- the only firmware lever left, and its return is modest

Everything cheap is banked. Measured on the board 2026-08-09:

```
  transport            0.55 ms   54.9 bytes at 1 Mbaud -- 3.7 % of the delay. NOT the problem
  servo_first          shipped   command path 16.1 -> 10.7 ms, on at every boot
  pot oversampling     shipped   4 -> 1 buys 1.2 ms of tick at ZERO measured noise cost
  PWM 100 -> 200 Hz    REJECTED  tracking error 0.099 / 0.130 / 0.148 rad at 100 / 150 / 200 Hz,
                                 monotone, with the 5 V rail sagging further. MG90S will not take it
```

A 200 Hz tick would cut the MCU wait 5.1 -> 2.6 ms (the PWM latch's 5.0 ms stays -- it is a hard
floor now). The budget is the problem: loaded tick is **8.5 ms measured**, the 200 Hz budget is 5.0,
and oversampling only takes it to ~7.3. Reaching 5 ms needs the sensor block SPLIT across ticks
(IMU on one, pots on the next), which keeps both at their present 100 Hz rate but is a real
restructure of `tick()`. **Worth ~2.5 ms of a 22.4 ms loop. Do item 4's arithmetic before starting.**

### 4. THE SENSOR HALF OF THE LOOP -- unattacked, and it is 9.15 ms

```
  3.16 ms  imu + pot age inside the tick before buildFrame
  0.94 ms  push + wire
  5.05 ms  half the 99.0 Hz uplink period
```

Nobody has tried to shrink this. The 5.05 ms is the uplink rate; the 3.16 is where the sensor read
sits in the tick. Both are structural and neither has been costed. **Note the ceiling before
spending anything**: the command path is 10.7 ms of a 22.4 ms loop, so even taking it to ZERO only
reaches the dose-response's 17 ms point (23 % survival). The 95 % at QuarterLat needs the WHOLE loop
at ~8.5 ms, i.e. every clock doubled -- host, uplink and tick. That is a systems project, and it
should be costed against item 1's result before anyone starts it.

### 5. A — the UART: ANSWERED, and it was never the lever

Kept because two sessions were nearly spent on it. **Measured 2026-08-09**: a command is 54.9 bytes,
and at 1 Mbaud that is **0.55 ms** — 3.7 % of the loop. The board's own three-minute soak at 100 Hz
passed the project's pass condition (zero gaps over 50 ms) with the drivers off. There is a steady
**4.3 % downlink command loss**, rate-independent and upstream of the MCU decoder, but it costs
`10 ms x p/(1-p)` = **0.36 ms** on average and cannot produce the 50 ms gaps (four consecutive
losses, p = 1.5e-6). **Do not spend a night on DMA receive.**

Full write-up, including the three measurement mistakes it took to get there, is in
`deploy/unoq_bringup/README.md` on the **`worktree-track1`** branch.

## Open questions nobody has answered

* **`load_share` right foot 0.616** on the champion (p10 0.390, p90 0.833) against v2's 0.528. The
  torso is straight but the weight distribution is wider and right-biased. P9 says these servos are
  1.68–1.95× worse weight-bearing than hung, so this matters before deployment. **PARTLY ANSWERED
  2026-08-08**: the arm-fix run reads 0.506, so an even load and symmetric arms come together — and
  they come with the torso lean. Whatever the asymmetry is, `load_share` moves with it.

* **The training-log lean statistic and the standing probe disagree on the lb160 run** (1.55 deg
  against 7.61) while agreeing on the champion (2.43 against 2.48). The log is an RMS over pushed
  360-step episodes; the probe is a settled stand with the push OFF. That policy appears to stand
  straighter while being pushed than when left alone, which nobody has explained. Every lean verdict
  on this project uses the probe.
* **The training-log episode statistic disagrees with the controlled probe** at the top of the
  curriculum: dv 0.50 reads 4.6 % for the champion against v2's 8.0 %, while the deterministic
  per-push probe favours the champion at every band. The champion ends at `noise_std` 0.56 against
  0.51, so part of it is exploration noise during training. Not resolved — say which measurement you
  are quoting.
* **The hip rolls are PARALLEL, not mirrored** (`l_hip +0.25` and `r_hip +0.25` both move their foot
  ~20 mm to the robot's LEFT). Same-sign commands shift the stance sideways; opposite-sign commands
  splay it. A modelling convention rather than a bug, but it is why a symmetric posture needs
  antisymmetric commands and why nothing was asking for one.
* **The feet stand rolled ~10.8° on one sole edge each**, giving ~50 Hz contact flicker. Any new
  step detector must debounce it (`--min_air_ms 40` is what `track2_step_timing.py` uses).

---

## Hard rules — each has already cost this project a session

```bash
source ~/miniforge3/etc/profile.d/conda.sh && conda activate env_isaaclab
export TMPDIR=~/pip_tmp OMNI_KIT_ACCEPT_EULA=Y LD_LIBRARY_PATH=~/isaac_compat_libs:${LD_LIBRARY_PATH:-}
cd /home/dynamix/ws/PLEN_ISAAC/.claude/worktrees/track2
export PYTHONPATH=$PWD/source/PLEN_ISSAC:${PYTHONPATH:-}
```

1. `PYTHONPATH` first, every time, or you silently train **Track 1's** code.
2. `python -u` for every Isaac script.
3. **Never two Isaac apps at once.** GPU training is pre-approved for 12 hours; concurrency is not.
4. **Do not commit, do not push.** The operator curates history.
5. Additive only: no edits to `tasks/direct/plen_issac/`, nothing under `scripts/` that is not
   `track2_*`. New reward terms default to 0.0 so no existing checkpoint changes meaning.
6. **The GUI and the operator's eyes are the final verdict, never the scalars.** This has now
   overturned a scalar conclusion **six** times, and on 2026-08-08 it produced the arm finding that
   no measurement had looked for.
7. 4096 envs is mandatory for training.
8. **Isaac does not reliably exit on error, and `pkill` returning does not mean it died.** Wrap runs
   in `timeout`, `grep -c "^Traceback"` before believing exit code 0, and after killing anything
   **verify with `pgrep` and escalate to `kill -9`**. Also: **`pkill -f track2_lean_probe` matches
   your own shell wrapper and kills your session** — always use a pattern anchored on
   `^python -u scripts/…`.
9. **`--max_iterations` is ADDITIVE on `--resume`.**
10. Hydra overrides work: `env.rew_lean_bias=-80.0` on the `train.py` command line, no code edit
    needed for an A/B. Verify it took by grepping the run's own `params/env.yaml`.

## The habit that found everything

**Before treating a difference as real, ask whether the two numbers are the same measurement.** It
has now caught eleven defects on this project, six of them mine on 2026-08-07/08:

1. **Contact flicker counted as steps** — 6 "steps" per second, 3 mm long, 30 ms after the impulse.
   That is the sole-edge bounce. Debounce on air time.
2. **`dist(ξ,S)` read 300 mm** — that is `capture_point_flight_dist`, returned when both feet are
   airborne. A constant, not an excursion.
3. **`--task` ignored when building the cfg** — would have measured the latency ablations at full
   latency, i.e. answered the latency question with the latency put back.
4. **Comparing at iteration 2050** when the phenomenon under test only appears after 3450. I chose
   the comparison point to save GPU and chose it before the thing existed.
5. **A/B with no control** — both arms of the SwapRoll test moved −10.4 → −12°, because 400 more
   iterations deepens the lean by itself. Without the control the report would have been backwards.
6. **"The lean is free"** — computed from the penalty weight, contradicted by the logged penalty the
   policy actually pays (43 % of its alive stream).

Anchor on what the *null behaviour* would produce, not on the other run.

## Before reporting anything done

```bash
python -u scripts/track2_bench_table.py
python -u scripts/track2_smoke.py --build          # then again with --hifi
python -u scripts/track2_actuator_gate.py --headless --num_envs 64      # must read 11
python -u scripts/track2_capture_point_gate.py --isaac --num_envs 64    # must read 35/35
git status --short -- source/PLEN_ISSAC/PLEN_ISSAC/tasks/direct/plen_issac   # must be empty
```

And show the operator a GUI:

```bash
python -u scripts/track2_play_stand.py --checkpoint <model_*.pt> --task <Stand id> --num_envs 16
```

That script pins the push, derives the ceiling from the checkpoint's own iteration and refuses to
exceed it, and now also resolves the cfg from `--task` so an ablation is never shown at the wrong
latency. Launch it with `DISPLAY=:0`, and kill it with a pattern anchored on
`^python -u scripts/track2_play_stand`.

## The measurement tools you have

```
track2_step_timing.py     lateral_step_m, plant timing, dist(xi,S) — per PUSH EVENT, debounced,
                          dead episodes excluded and reported separately
track2_lean_probe.py      standing lean: base roll, CoM offset, per-leg load, hip-roll command vs
                          position vs ROM stop, ARM posture. `--nominal` = policy-free control
track2_symmetry_probe.py  sensor symmetry, action symmetry, pinned kinematic mirror test, and the
                          arithmetic cost of a lean
track2_height_probe.py    policy-free ceiling on CoM height
track2_stance_diag.py     stance width, support polygon, foot tilt on BOTH axes, contact force
track2_splay_probe.py     dv_stand / dv_step — but see item 3, its action sweep is too narrow
compare4.sh               four-way dose-response binned by dv, in the job tmp dir; it reads the
                          training logs, so copy it somewhere durable if you want to keep it
```
