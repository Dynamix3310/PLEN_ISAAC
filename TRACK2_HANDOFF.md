# Track 2 handoff — current state, 2026-09-05

## 2026-09-05 16:36 — 模擬機器人只有實機一半重。這是目前最大的 sim2real 缺陷

**實測：整機含配重約 800 g。模擬的 URDF 是 356 g。** 完整零件表、質量帳與推導在 `BOM.md`
（本專案第一份 BOM）。

```
電子＋線材＋五金    236.0 g   29.5%   模型完全沒有這個類別
沒建模的 8 顆舵機   120.0 g   15.0%   全部在腿上
配重（訓練後才加）   74.0 g    9.2%
既有 10 顆低估       14.0 g    1.8%   13.6 -> 15 g
合計缺口            444.0 g   55.5%
```

**擺腿慣量是最要命的一項**：模型一條腿 39.4 g，實機 115.8 g（6 顆舵機 ×15 g ＋ 結構），
**2.94 倍** —— 同樣力矩只有 34% 的加速度。這直接對上「模擬跨步會懸空、實機腳抬不起來」。

**已建好並在訓練中**：`PLEN-Track3-Stand-Mass-v0`，run `2026-09-05_16-36-14_mass`，
4096 envs / 2500 迭代 / seed 0，約 20:15 完成，之後自動接離地高度、站立時間、推力存活三項量測。
全部新增，`PLEN_CFG` 與所有既有 checkpoint 意義不變；四道 gate 全過。

**三個順帶修掉的舊錯誤**：

1. **`com_range` 從來不是全身毫米** —— 事件只移動 `torso` 一個剛體（舊模型 17.5%），所以
   「重心後移 2cm」實際只移全身 4 mm。數字沒錯、標籤錯了，敏感度是原本以為的五倍。新 task
   改打 `torso` + `battery`（43.1%，增益 0.431 mm/mm、零串擾）。**不要改成打全部剛體**：
   實測會把 39% 的橫向偏移串進純前後請求。
2. **`TRACK2_SIM2REAL.md:467`「雙肘實機沒有舵機」是錯的** —— 操作者確認 18 軸全裝，只有雙肘
   未接線。`TRACK2_PLAN.md:295` 才對。
3. **`add_base_mass` 改對稱** U(−50, +50) g（舊的 U(0, +100) 在量出質量之後等於系統性偏重）。

## 2026-09-05 08:51 — 劑量反應跑完了：純速度懲罰是錯的旋鈕。ANSWERED

兩趟都完成（各 2500 迭代、零 Traceback、`push_scale` 都收在 1.0）。全部數字與方法在
`logs/stages/2026-09-05_jv_dose_response/README.md`（worktree 外）。

```
                            control      jv20x      jv50x
權重                        -0.0005      -0.01     -0.025
原始關節速度 = 付的錢/權重     16.5       13.9       10.1
落腳次數 / 秒                  2.05       2.24       2.19   <- 反而變多
alive                         0.967      1.030      0.808
推力存活 ALL（窗 3 s）         80.1       81.3       62.9
重心後移 2cm  dv<=0.28         90.1       81.9       78.6   <- 最貼近實機那格
```

三個讀法：

1. **旋鈕有效但買錯東西。** 關節確實變慢（單調），**落腳頻率卻上升** —— 它把大動作換成更多
   小碎步。純速度懲罰連正常跨步一起罰，最省錢的解法就是每步做小做多。
2. **50 倍把接步刪掉了**，形狀很好認：不推時 99.9% 完全正常，一被推就崩（dv 0.56 是
   52.4 → 21.0）。與當年 `rew_base_rotation=-60` 同型態，差別是這次有對照組與劑量。
3. **jv20x 在正常重心下的 +1.2 分落在 seed 雜訊裡**（本專案量過同設定換 seed 差 1.8 分），
   但在電池包重心下掉 8.2 分、n≈2500、約 8 個標準誤，**那個不是雜訊**。重心正常打平、偏心就輸。

方法上兩件要帶走的：**「原始關節速度 = 付的錢 ÷ 權重」才是行為錨點**（只看 logged penalty
會把「權重變大」誤讀成「行為改變」，null 行為給的就是剛好 20 倍）；**落腳次數必須除以回合秒數**
（回合變長會免費多收落腳，jv20x 回合長 6%）。不推的站立時間三組全零跌倒，天花板效應，別再拿它
當鑑別指標。

**GUI 判定尚未做** —— 上面全部是純量，這專案的眼睛已經推翻過純量六次。

**接續中**：08:53 自動開了交接文件預留的備案 `as5x`（`rew_action_smoothness` -0.004 → -0.02，
罰二階差分＝罰抖不罰走），約 13:00 完成。砍法 `pkill -f '^python -u scripts/rsl_rl/train\.py'`。

---


## 2026-09-05 凌晨 —— 明天第一件事，以及目前最大的 gap

**最大的 sim2real gap 是重心後移，而且實機那邊已經有一個定性印證等著被量化。**

先把兩邊放在同一種量測上（這是第一次）：

```
模擬  預設條件、完全不推、30720 機器人秒   0 次跌倒（全部撐到 20 秒上限）
實機  ovs=0、放手、無外力                  中位 2.77 秒（0.40 - 10.02，散 25 倍）
```

重心掃描，判定窗 3 秒，**前向當對照組**：

```
判定窗一律 3 秒（--window 300），model_2499，2048 envs，PLEN-Track3-Stand-NoPot-v0
                              ALL              dv<=0.28（幾乎沒推，等同實機放手）
基準  重心隨機化 ±1cm        80.1%  n=10042    100.0%  n=2263
重心前移 2cm ← 對照組        83.0%  n=9730      98.3%  n=2216
重心後移 2cm（電池包方向）   62.5%  n=11159     90.1%  n=2414
重心後移 3cm                 45.2%  n=12591     64.9%  n=2812
```

* **前移 2cm ~= 基準**，後移 2cm 明顯掉。兩者同樣偏離訓練的 ±1cm 一倍，所以**不是**
  「離開訓練分布就崩」，是**往後特別糟**。對照組成立，結論才收斂。
* `dv<=0.28`（推力接近零，等同實機放手）之前在所有條件下都是 100.0%，含摩擦 0.30/0.25。
  **後移 3cm 是第一個打破它的（64.9%）** —— 唯一能在模擬重現實機「自己倒」的條件。

### 明天第一件事：量實機加配重的站立秒數

操作者 2026-09-04 深夜已試過在機器人前面加配重，回報站立時間「高很多」，**但沒量秒數**。
在拿到這個數字之前不要開重訓，也不要據此計算 gap 大小 —— 目前只有方向，沒有量值。

量的時候：

* `deploy/track3_handsoff_timer.py`，全程確認 `outputs` 為 True（見 `standing-metric-needs-hands-off`）
* 至少三趟比中位數，對照無配重基準 `0.40 1.41 1.59 1.91 2.77 4.41 7.09 9.43 10.02`
* **記下配重重量與相對腳踝的水平距離**，否則換算不回重心偏移量，兩條修法就沒得選
* 25 倍變異還在，單趟不算數

拿到之後二選一：加配重／移電池（快，治標，模擬的分布違反還在）；或把 `com_displacement`
的 `com_range`（現在每軸 ±0.01 m）拉大到涵蓋實機真值後重訓（4096 envs，治本）。
Track 2 走路會動態移重心，那邊多半躲不掉治本。

### 順帶確立的

* **判定窗 0.25 秒 vs 3 秒：同一顆策略 ALL 99.2% vs 80.1%。** 引用存活率一律要標判定窗。
* 摩擦掃描要重做（舊結論已作廢），觀測分布要用可比取樣重做，左膝 `adc2deg` 方向反了要修。

---


## 2026-09-04 EVENING — this half-retracts the section below it. Read both

The morning section is right about the hardware and the procedure. It is wrong about **where the
gap is**, and the correction came from the operator watching the GUI rather than from any number.

### The measurement everything had been leaning on does not measure standing

```python
push_recovery_window_steps = 25      # 25 steps @ 100 Hz = 0.25 seconds
```

`track2_survival_probe.py`'s "99 % survival" means **"did not fall within a quarter second of a
push"**. Take a shove, hold 250 ms, topple two seconds later -- that push scores as SURVIVED.
`n=16324` counts push events, not episodes. `dv<=0.28 -> 100.0 %` is near-trivial under that
definition.

**Void, therefore:** "sim 99 % versus robot 2.77 s" as a statement of the gap, and the same day's
friction sweep conclusion. The sweep numbers are kept for the record but prove nothing about
friction, because the metric is insensitive to it:

```
baseline randomised 0.4-1.0 / 0.3-0.9   ALL 99.2 %   dv<=.28 100.0 %
PETG upper 0.45 / 0.40                  ALL 99.4 %   dv<=.28 100.0 %
PETG lower 0.30 / 0.25                  ALL 99.5 %   dv<=.28 100.0 %
```

Right tools now exist: `scripts/track2_standtime.py` (no pushes, distribution of seconds-to-fall)
and `--window N` on the survival probe.

### Cleared by measurement -- do not re-derive these

```
actuator tracking   one analysis, both sides:
                    sim loaded   gain 0.501  lag 100 ms
                    robot loaded gain 0.684  lag 110 ms
                    robot hung   gain 0.744 / 0.795  lag 100 ms
                    the SIM's actuator is the pessimistic one. No retrain for it.
flight phase        sim's own Stand policy lifts a foot a MEDIAN 1.2 mm for 55 ms;
                    6.9 % of lift-offs clear 10 mm. The premise was wrong; SIM2REAL 1c
                    is marked RETRACTED.
IMU mounting angle  torso_grav reaches [0,0,-1] on the robot -- plen_imu_mount.json works,
                    the policy is not fed a permanent lean.
default pose, sign  operator had already verified URDF vs servo defaults; sign is -1 only
                    on CH0/CH6.
```

The control that proves the instrument: the two hip yaws have no potentiometer, so the board fills
them from its own command chain and must score exactly gain 1.000 at 10 ms lag. Every capture did.

### The hardware fault that made the morning's numbers worse than they should have been

**The left-knee servo's ground wire had come off** -- found by the operator. It is the servo's
drive return AND the potentiometers' reference, so one wire took out all ten ADC channels, made the
servos jitter, dropped standing from a 5.75 s median to 1.19 s, and made the pre-pose tilt swing
7-22 deg where a locked pose should be flat. After the repair the pre-pose sat still at 13.4 deg
and the next trial ran **10.02 s, the project record**. It broke twice in one day: **add strain
relief**.

Two-minute test for a dead pot supply: compare a WIRED mux channel against an UNWIRED one (mux 7,
11, 12, 13, 14, 15 are free). If the wired one reads no higher than an empty pin, the reference or
ground is gone. Measured: mux 0 moved 7 -> 126 counts across a 50 deg sweep while empty mux 12 read
875-929.

### Board and toolchain traps found this session

* **Push mode may not come up after a cold boot.** Uplink drops to 11 Hz while `/api/state`'s
  `frames` and `push_hz` freeze at stale values and look fine. Check `push_enabled` in
  `/api/prof`; fix with `POST /api/mode?m=push`. Verify this before any standing trial.
* **`max_cmd_gap_ms` is a cumulative maximum**, not per-trial. Record the baseline before each
  trial. `cmd_gaps_over_wd` is the one that says a gap really exceeded the watchdog.
* **A `watchdog_trips` of 1 is usually the startup window**, not a fault, when
  `cmd_gaps_over_wd` is 0 for the same run.
* **Isaac hangs on clean exit** after printing its results; a sequential script blocks on a process
  that has already finished. Judge by the log's mtime, kill with a pattern anchored on
  `^python -u scripts/<name>\.py`, and give each condition its own `timeout`.
* `--trackrec` with `--ovs 0` silently recorded ten frozen columns and scored gain 0.000 on every
  joint. It now refuses.

### Calibration changed

`plen_pot_calibration.json` ch8 `default_deg` 100 -> 120 and ch9 67 -> 60, after the operator
remounted those two servo horns during the repair. Backup:
`plen_pot_calibration.json.bak_20260904_before_ch8_ch9`. **The app must be restarted to load it** --
the calibration is read once at startup and there is no reload endpoint.

**The left knee's measurement is inverted** in three separate captures (-0.35, -0.57, -0.40). Fix
its `adc2deg` table, **not** its `sign`: `sign` is used by `rad_to_deci_deg` as well, so flipping it
reverses the commanded direction too. Not urgent for Track 3, mandatory before the Track 2 champion.

### Where to look next, in order

1. **COM offset from the battery pack.** The operator's own observation: the robot feels like it
   leans backwards under the weight on its back. Sim randomises COM over **+-1 cm** only, so a
   larger real offset is a distribution violation, exactly like the friction argument.
   `--com X Y Z` pins it. **Run the forward direction as a control**: if forward hurts equally, the
   problem is not the battery's position but any COM offset at all, and the fix is completely
   different (a counterweight versus a retrain).
2. Friction, re-measured with a metric that can see it.
3. Observation distribution, sampled comparably -- the 2026-09-04 capture is unusable because the
   robot spent most of it falling while the sim mostly stood.
4. Mass against the URDF. Needs a scale, and a mismatch means retraining.

**Unexplained, and possibly the best clue:** the robot's nine valid hands-off trials span
**0.40 to 10.02 s, a 25x spread**, and the straighter it starts the faster it falls. The sim shows
no such variance.

Tools committed as `eb278cf`. Data and a 123-line README:
`logs/stages/2026-09-04_track3_cmd_tracking/`.

---


## WHAT CHANGED ON 2026-09-04 — read this before the 08-12 section, which it partly supersedes

**The robot stood on the ground under policy control, hands off, and fell: median 5.75 s over four
valid trials. The shake question is closed. The blocker moved.**

```
on the board now          champion/ = Track 3, no potentiometer input
                          md5 718273a90409717733e4b424cbd97814
champion kept             champion_track2/  md5 764154290bb26c611116d2a5b8872cb3, intact
                          rollback: deploy/track3_push_to_board.sh rollback
                          ALWAYS POST /api/pot?ovs=1 FIRST -- ovs=0 freezes potPos/potVel and the
                          champion reads joints; a stuck joint state is worse than noise
firmware                  potScanOn patch applied and flashed
                          md5 2be1ee0fdcb5ed27c42e9868bc7cafa7
                          original kept: sketch.ino.bak_potscan, 4259a5362f02d6a5c7e81ef92692a657
why the servos shake      CLOSED. ovs=0 (scan nothing at all) cuts it 3.5x, complete separation,
                          n=4 vs 4, permutation p ~ 0.014; the torso returns to the limp floor
DO NOT BUY THE OP-AMPS    now permanent, not "not yet". And unplugging the wiper taps buys
                          essentially nothing either -- ovs=0 already achieves "nothing reads the
                          wiper", reversibly, and unplugging would destroy the champion
standing, Track 3 + ovs=0 4.41 / 7.09 / 0.40 / 9.43 s, median 5.75 s
champion (with pots)      under 5 s, operator-confirmed as visibly driven, not limp
Track 3 vs control IN SIM a TIE. 99.3/99.0 vs 97.7/99.5; the between-arm gap is smaller than the
                          control's own seed spread. dv<=0.28 is 100.0 % in all four runs
```

### The finding that matters, and it is the operator's eyes

> 在模擬中跨步時機器人會有一段時間是懸空的,但目前實體機器人是沒看到這事發生,雙腳基本上都是地上。
> 確實有左右腳輪流嘗試往前 or 往後跨步,但馬達速度很快,很像在溜冰時為了不跌倒快速左右腳輪替前後,
> 但終究會跌倒。也有可能是腳底材質是 PETG,沒有足夠的摩擦力給他支撐。

**The swing foot never clears the ground.** The policy asks for a motion the hardware does not
deliver. Sliding is a separate problem — no floor is slippery enough to stop a foot being lifted.

The verdict is usable because the 264 s run it came from held `outputs` True throughout, with
`watchdog_trips` 0 and `overruns` 7. Nothing in that window was friction holding the robot up.

### First job next session — no GPU, no training, no parts

1. **Command tracking.** Record commanded joint angle against pot-measured angle while the policy
   runs; compute lag and steady-state error. Swing-leg joints that cannot keep up would explain the
   missing flight phase directly. Use `ovs=1` — Track 3's observation has no joint block, so
   scanning changes nothing the policy sees. `/api/obsrec` exists.
2. **Foot friction.** Sim randomises ground friction over static 0.4–1.0, dynamic 0.3–0.9; PETG on a
   typical floor is roughly 0.3–0.45, at or below anything the policy trained on. Add grip to the
   soles, re-run three hands-off trials.
3. **Weigh the robot** against the URDF mass. Last, because a mismatch means retraining.

### The standing metric gained a second half

Hands-off seconds-to-fall, **and `outputs` must have stayed True for the whole trial**. A timer that
watched torso tilt alone scored a limp robot at 60 s on 2026-09-04; it sat at 8.2 deg held up by
servo friction, and only the operator's eyes caught it. `main.py` already documented that trap and
calls `outputs` *"the only truthful answer to whether the servos are actually being driven"*.
`deploy/track3_handsoff_timer.py` enforces this, plus a 14 deg start-pose gate (**upright reads
8–10 deg, not 0** — IMU mounting angle) and a left-foot freeze watch.
`deploy/track3_run_open.py` starts the loop and leaves it up for eyes-on testing.

### Left-foot IMU: six failures in one day, and `reinit` lies about it

Two shapes — fully frozen (one distinct value for thousands of frames, values that look normal), and
misconfigured (`|a|` 1.66 instead of 9.8, constant 1.5 rad/s on all three gyro axes at rest, which is
worse because it looks alive). `POST /api/reinit` returns `imu: true` while fixing neither. Escalate
reinit ×2 → `app stop`/`start` → power down and reseat the connector. Validate with distinct values
**and** `|a|` in 7.5–12 **and** gyro < 0.5 at rest. A stuck axis above 0.5 rad/s adds exactly 11.11 %
(= 1/9) to the shake metric.

Also unresolved: `max_cmd_gap_ms` reached 100 ms against a 150 ms watchdog during the open run — the
same UART latency tail seen while walking on 2026-07-27, with 50 ms of margin left.

Evidence: `logs/stages/2026-09-04_potscan_off_ab/`,
`logs/stages/2026-09-04_track3_first_standing/`, `logs/stages/2026-09-03_track3_seed1_and_export/`,
`logs/stages/2026-08-21_ovs_ab/`. Derivation: `TRACK2_LOG.md`, 2026-08-21 → 2026-09-04.

---


## WHAT CHANGED ON 2026-08-12 (read this before the 08-11 section below, which it supersedes in part)

**The shaking is explained. It is still not why the robot cannot stand. Nothing today made it stand.**

```
CH11 potentiometer wire      REPAIRED, acceptance passed: adc[10] 3986 -> 363 counts
why the servos shake         SETTLED: tapping the wiper and scanning it through the mux/ADC
                             disturbs the servo's own feedback node. Ten tapped servos shake,
                             the four arms and both hip yaws (no tap) do NOT -- operator's eye,
                             a 10-vs-6 natural control on the same board and rail
10 kOhm series resistors     five installed on the right leg. NO IMPROVEMENT. Expected: a series
                             resistor cannot stop the ADC's charge injection, only slow recovery
is the shaking the blocker?  NO, not on its own. track2_lurch_probe.py: at the measured rate the
                             champion survives at 97.5 % against a 99.7 % control.
                             DO NOT BUY THE OP-AMPS YET
standing                     three 60 s runs, all failures. Every tilt statistic in those
                             recordings measures the OPERATOR'S HANDS -- he was holding it
```

**The one thing to do first next session, and it needs no GPU and no parts:** run the four measured
defects SIMULTANEOUSLY — lurch 4/s, pot glitch 5-8 deg in 11 ms, backlash at 4-8x bench, rest tremor
0.0166-0.0466 rad. Each is worth a few survival points alone; **nobody has ever run them together**,
and the sim control sits at 99.7 % while the real robot cannot stand unpushed. ~30-40 min.

**The only valid standing metric is hands-off seconds-to-fall.** Agree what "let go" means with the
operator first. Tilt, `overruns` and excursion counts are meaningless while a hand is on the robot,
and that error was made twice on 2026-08-12.

**Two traps that cost measurements on 2026-08-12:**

* `/api/state`'s `adc`/`pos`/`vel`/`cmd_rad` use the BOARD's joint order (interleaved), not the
  bundle's (right leg first). `pi5_run.py` L238-243 keeps both on purpose. Table in
  `logs/stages/2026-08-10_track2_deploy_bundle/MANIFEST.md`.
* `rail` is **not** a voltage — it is a floating mux input reading harness crosstalk.

Operational: API on **port 7091**; the app does not autostart after a cold boot; `/api/start` may
return `t10_enable timed out` once or twice and then succeed — do not reboot the board.

Everything above is derived in `TRACK2_LOG.md`, 2026-08-12, and the raw data plus the dose-response
tables are in `logs/stages/2026-08-12_wiper_tap_disturbance/`.

---

# (2026-08-11 and earlier)

**This file states where things stand. It is not a journal.** Every experiment, every rejected
hypothesis and the derivation of every number is in `TRACK2_LOG.md`, dated. The day-by-day handoff
this replaces is archived at `docs/track2/archive/TRACK2_HANDOFF_stageB_journal_2026-08-06.md` —
read it only if you need to know *how* a number was arrived at and the log is not enough.

`TRACK2_PLAN.md` is the runbook and comes first. `TRACK2_SIM2REAL.md` (repo root, deliberately) is
the measured-robot data and must be read before anything touches the physical machine.

---

## THE JOINTS DO NOT HOLD POSITION, AND IT IS NOT THE CONTROLLER (2026-08-11, and this outranks everything below)

**Lock every joint at the default pose with `/api/noopprobe?m=targets` + `/api/holdpose` — no
policy, no sensor feedback, no command computation, one constant frame repeated at 100 Hz — and the
robot still twitches hard enough to nearly topple.** Joints commanded to a constant travel up to
**28.6°**, hung as well as standing, while the median sag under the robot's own weight is only 1.14°.

That one run eliminates the policy, the reward set, the observation assembly, the latency and the
slew substitution: **none of them was running.** Do not spend a session on any of them.

**BUT THE 28.6° IS NOT ALL JOINT MOTION — a large part of it is the potentiometer reading
glitching, and that changes what has to be fixed.** The clean re-run (servos powered, hung,
untouched, constant command, 172 Hz sampling with **zero gaps over 20 ms** across 3780 samples)
settles it arithmetically:

```
  largest single-sample change      259-435 counts = 4-7 deg, inside <= 9 ms
  what the servo can physically do  6.56 rad/s = 376 deg/s  ->  3.4 deg in 9 ms
```

**A 4–7° step in 9 ms is faster than the actuator can move.** Those events are electrical, in the
sensing path, not mechanical. And the two runs of that same test disagree 3× on total travel
(21.2° against 7.5° median), so no single travel number is trustworthy on its own.

**SETTLED THE SAME EVENING, and the answer is that both are real and separate.** `/api/imuraw` was
added to the board's `main.py` (14 lines, read-only, backup at `main.py.bak_20260811`) so an
independent sensor could be asked. Servos powered, constant pose, hung, untouched, 2231 frames:

```
  r_foot gyro x   p99 2.80   max 8.71 rad/s = 499 deg/s      noise floor ~0.005-0.02 rad/s
  l_foot gyro y   p99 1.15   max 7.30                        491 of 20079 samples above 0.5 rad/s
```

**400× the noise floor on a sensor that shares nothing with the potentiometers, and 8.71 rad/s is
ABOVE the bench's 6.56 rad/s loaded speed — the servo is not drifting, it is slamming at full
speed**, 491 times in 25 seconds. So:

* **the servos really do move at rest** — this is what stops the robot standing;
* **the potentiometers really do glitch electrically** — separate defect, feeds the policy false
  observations, but not the cause.

And (1) happens **inside the servo's own control loop** with nothing of ours running. A servo's only
feedback is its internal potentiometer, whose wiper is tapped out of all ten instrumented joints
down a long unshielded wire beside the motor supply and the PWM. **The operator's original
hypothesis is the only explanation still standing**, every competitor having been killed by a
control the same day.

Two traps worth carrying forward. The potentiometers still read a plausible 5000–9500 counts with
the **servo rail off**, so an `adc` array that looks healthy is NOT evidence that the servos are
powered — one 22-minute experiment was run and thrown away for exactly that (check `/api/holdpose`
returning `outputs: 1`, and ask the operator). And the first 28.6° capture was taken while the
operator was catching a toppling robot, so it carries the fall as well.

**Every degradation measurable on the robot was then priced in simulation, and none is the answer:**

```
  broken-sensor glitch, at the measured rate    -0.2 / -1.3 points
  rest tremor raised to the robot's level       +0.2 points
  gear backlash x4 / x8 of bench                -1.9 / -2.6 points
  champion in sim                               99.7 %      the robot                zero
```

**Also killed, each by a control** (full numbers in `TRACK2_LOG.md`, 2026-08-11): servo torque under
load (the hung control has the error *larger*), a static calibration offset (nine of ten joints
within 2.2° of the commanded pose), potentiometer sampling rate (no dose-response over 1x–8x), the
multiplexer being powered (A/B/A/B — pair 1 convincing, pair 2 null), and intermittent harness
contact (150 s wiggle at 165 Hz: zero jumps over 500 counts).

**Three hardware candidates remain**: the servo's own feedback being corrupted through the tapped
wiper wire, a corrupted-but-decodable downlink target frame, or supply. The two cheapest next tests
are (a) expose `t10_status`'s `currentDeci` tail so a constant command can be compared against what
the MCU actually latched — this needs the first edit to the board's `main.py` in weeks — and (b) a
**10 kΩ series resistor** on one servo's wiper, compared against its mirror joint; it changes no DC
reading, so calibration survives, and raise `/api/pot?settle=` to ~400 µs behind it. **Never put a
capacitor on the wiper node** — it sits inside the servo's feedback path.

`pi5_run.py` gained a `sweep.json`-armed diagnostic mode that replaces the policy with one known
sinusoid over a chosen joint set; that is what made all of this measurable.

---

## THE BROKEN WIRE (found and repaired 2026-08-11) — real, and NOT the explanation

**`l_ankle_l_foot`'s potentiometer wire is broken — PCA9685 channel 11, CD74HC4067 input 4.** Found
physically by the operator after the data pointed at exactly that channel. A floating mux input
returns whatever the sample-and-hold kept from the previously scanned channel, so roughly one sample
in eight told the policy that its **load-bearing left ankle roll** was 40° from where it actually
was, and `counts_to_rad_s` differenced that jump into an enormous fake velocity.

```
  energised, hung, held at the default pose, 15 s
  l_ankle_l_foot   adc range 3986 counts, 53/60 samples at ~4690 and the rest at ~8500
  the other nine   adc range 47-308,  offset from the commanded pose 0.0-2.2 deg (median 1.1)
```

**BUT THE WIRE DOES NOT EXPLAIN THE FAILURE, and the operator was right to say so.** The claim was
tested rather than asserted: `scripts/track2_sensor_fault_probe.py` injects the measured fault into
the observation the champion reads — 0.94 rad on 11.7 % of steps, plus the 94 rad/s spike that
differencing the jump produces — as three groups inside one Isaac app, with a clean control.

```
  3044 push events, 384 envs        overall survival     hardest two dv bins
  clean (control)                       99.8 %             98.2 / 100.0
  position slot corrupted               99.6 %             97.2 / 100.0
  position AND velocity corrupted       98.5 %             87.0 /  71.4
```

**0.2 to 1.3 points.** The wire is worth repairing — the velocity corruption really does cost 27
points at the hardest push — but a robot that cannot stand at all is not explained by it. **The real
gap is larger than any single sensor fault: the champion survives 99.8 % of pushes in simulation and
the machine cannot hold a still stand.** Whatever accounts for that is not modelled at all, and it
is still unidentified.

**Draw no simulation, reward or training conclusion from any standing test before the repair** —
the data is uninterpretable, which is a separate and weaker statement than the one above.
Three separate hypotheses were chased and killed on the way there — the slew substitution (real, and
fixed), servo torque under load (refuted by a hung control: error is *larger* hung, 8.57° against
5.87°), and a static calibration offset (refuted by the static hold: nine of ten joints inside
2.2°). The full account with every number is `TRACK2_LOG.md`, 2026-08-11.

**Acceptance test after the repair — two minutes, no code.** `POST /api/noopprobe?m=targets`, then
`POST /api/holdpose` (that probe's fixed targets equal `default_deg` on every channel, so the
commanded angle is 0 rad everywhere), sample `/api/state`'s **`adc`** for 15 s and convert with the
calibration table. Channel 11's range must fall from 3986 counts to under ~300. Note that
`/api/state`'s `pos` is written only by `read_sensors()` inside the control loop, so with the loop
stopped **it is a stale snapshot of the last policy step** — use `adc`, not `pos`.

Also live and not yet a fault: `l_hip_l_thigh` is the twitchiest healthy joint at hold (2.67° std
against the others' 0.95–1.38°). The tremor itself is normal MG90S deadband hunting — bench deadband
0.97°, backlash 1.89°, and the sim models it as `REST_BAND_RAD`.

---

## IT IS ON THE ROBOT (2026-08-10/11), AND STANDING FAILS FOR A REASON IN THE GLUE

The champion now runs on the UNO Q. Board is **192.168.0.173** (`ssh unoq`'s 192.168.100.20 is
stale). Bundle is `deploy/plen_track2_champion/`; on the board it is
`~/ArduinoApps/t10_walk_app/python/champion/`, with Track 1 preserved beside it as
`champion_track1/` — switching back is one `mv`. **`main.py` and the MCU sketch were not edited**:
Track 2's controller is named `pi5_run.py` so the app's hardcoded loader finds it, and the sketch
already parks all 16 channels at default while driving only the twelve leg channels, which IS the
arm lock. Full account in `TRACK2_LOG.md`, 2026-08-10/11.

```
hung, 3-minute soak   16696 steps / 180 s = 92.8 Hz, 0 watchdog trips, 0 i2c errors,
                      overruns 12 (0.07 %), max_cmd_gap_ms 110 and FLAT, over_wd 0
inference             1.066 ms on the board against Track 1's 2.5 -- 1.4 ms straight off the loop
ONNX parity           1.907e-06 on the dev machine and on the board, same to the digit
```

**On the ground it cannot stand, and the operator's IMU hypothesis is refuted.** All three IMUs were
verified axis by axis (nose-down → accel x negative; roll-right → accel y positive; a left-foot-only
tilt moves only the left IMU, so the feet are not crossed). The two FOOT mounts had never been
zeroed — they were running on identity — but the true tilts are 3.2° and 0.6°, far too small to
matter. All three are now zeroed; re-zero upright after any tilt probing, because the endpoint
writes the file every time it succeeds.

**The finding that matters: the two hip yaws report a fictional joint velocity.** They have no
potentiometer, and `BridgeRobotIO._fill_open_loop` substitutes `vel = (cmd - prev_cmd)/0.01` — the
derivative of the COMMAND, with no rate limit. Measured standing: p99 of **33.4 and 20.3 rad/s**
against a bench load speed of **6.560 rad/s**, i.e. **5.1× faster than the servo can physically
move**, and 11–14× the sim's distribution. A standing policy jitters its commands by design, so the
substitution manufactures a huge fake velocity, the policy reads a joint flying away, and it pushes
harder. Track 1 validated this substitution for a WALKING policy, whose commands are smooth.

**The fix is 20 minutes in `pi5_run.py`, needs no GPU and no retraining**: slew-limit a follower of
the two commanded hip-yaw targets at 6.560 rad/s and override those two slots of `joint_pos` /
`joint_vel` before assembling the observation. Do it with the robot available, and hold the robot
upright for the re-measurement — the 2026-08-10 recording is contaminated because **the robot fell
during it** (`torso_grav_z` reached −0.264) and `/api/obsrec` returns percentiles, not rows, so the
pre-fall segment cannot be recovered afterwards.

---

## Status

| stage | state |
|---|---|
| **A** — docs, purge, four fixes | ✅ **DONE**. `SMOKE PASSED` (`--build` and `--hifi`) |
| **B** — actuator fidelity | ✅ **CLOSED 2026-08-06**. Gate 11, zero fitted numbers, residual at the bench's own noise floor |
| **C** — reward rewrite | ✅ **DONE 2026-08-06**. Capture-point objective wired; gate 35/35; `feet_air_time` dropped; Stage D budget rewritten against measured numbers |
| **D** — standing + catch step | ⚠️ **THE ASYMMETRY IS LATENCY-DRIVEN, AND THE SIM'S LATENCY IS 50 % TOO HIGH (2026-08-09)** — penalising a lean relocates it: roll → arms → pitch, three axes in one session, while at 6.5–10.5 ms every axis is small with no arm term at all. Separately, the loop was **measured at 22.4 ms** against the 26–42 (mean 34) the sim uses, because the tick / command period / PWM frame were summed at FULL width when each is a half-period phasing term. **RESOLVED 2026-08-10**: a policy trained against the measured latency is the new **GUI-confirmed champion** — acceptance-band survival 64.9 → 88.0 %, arms 10x better with no arm reward. But the TORSO ROLL did not move (-2.48 → -2.49°), so the latency reading holds for the ARMS and fails for the ROLL; they are two problems. Arm deployment question also settled: locking the four arm servos at the default pose is MEASURED free on three policies. |
| | **2026-08-08 evening** — `rew_arm_symmetry = -4.0` fixes the arms **20x** (mismatch 0.551 → 0.0275) with survival **67.1 %** (champion 64.9 %), plant unchanged at 150 ms and `load_share` back to 0.506 from 0.616 — **but the torso lean returns to -9.32°**. Doubling `rew_lean_bias` to -160 does NOT recover it (-7.61°), makes the arms 3.3x worse and costs 6.9 points of survival. **The policy wants a fixed amount of lateral asymmetry and puts it wherever the tax is lowest.** No candidate has both. `lateral_step_m` 14.0 / 16.0 / 18.6 / 19.8 mm and plant 160 / 140 / 120 / 130 ms for 34 / 17 / 8.5 / 0 ms of transport still stand. *(GUI verdict delivered 2026-08-09: champion kept — see the row above.)* |
| **E** | ⚙️ **STARTED AND HALF DONE 2026-08-10/11.** The champion is deployed, drives the real machine, and survives a three-minute hung soak with zero watchdog trips. It does **not** stand on the ground. See the deployment section above: the IMUs are cleared, the blocker is the hip-yaw open-loop velocity substitution, and the fix is software |
| **F** | not started. **Stage E is no longer about the UART** — transport is 0.55 ms of a 22.4 ms loop (measured 2026-08-09). What gates Stage D is the loop's THREE 100 Hz clocks, and the cheap half of that is a sim parameter, not firmware |

**Everything the operator ordered on 2026-08-07 is closed** (`TRACK2_LOG.md`, entries 2–4). The
next agent's brief and its 12-hour GPU grant are in `NEXT_AGENT_PROMPT.md`.

```
 A. cut the UART transport delay ── ANSWERED 2026-08-09, and it was never the UART: 54.9 bytes
                                    per command at 1 Mbaud is 0.55 ms, i.e. 3.7 % of the delay.
                                    `servo_first` (servoStep to the top of the MCU tick) shipped
                                    instead: command path 16.1 -> 10.7 ms, on at every boot
 C. measure lateral_step_m       ── DONE. 14.0 / 16.0 / 18.6 / 19.8 mm, plant 160 / 140 / 120 /
                                    130 ms, for 34 / 17 / 8.5 / 0 ms of transport
 D. the rightward lean           ── SOLVED. `rew_lean_bias = -80` from the start: -2.48 deg,
                                    survival and timing equal or better. Operator confirmed by eye
 B. stand taller                 ── DEAD. Already at full extension; +4..7 mm of CoM = +2.8 ms,
                                    not +10 ms. DO NOT SPEND THE RUN
 E. the latency knee             ── DONE, and THERE IS NO KNEE: 34/17/8.5/0 ms recovers
                                    0 / 38 / 64 / 100 % of the benefit. Every millisecond counts
                                    and the last ones count most
```

**THE CHAMPION IS `logs/rsl_rl/plen_teacher/2026-08-10_01-40-18/model_3749.pt`** (2026-08-10) —
the same recipe as the previous champion (`rew_lean_bias = -80`, both arm terms 0.0) trained against
the MEASURED loop latency instead of the overestimated one. **CONFIRMED CHAMPION: the operator
viewed it in the GUI on 2026-08-10 and confirmed it**, so it clears hard rule 6 as well as the
measurements below. Archived outside the worktree at
`logs/stages/2026-08-10_reallat_champion_candidate/` (directory name predates the decision).

```
                        pitch     roll   arm mismatch  surv%  plant   transport
  CHAMPION (2026-08-10) -2.23    -2.49     0.0557       88.0   140   17.1-27.7 ms
  prev champion         -3.19    -2.48     0.5531       64.9   150    26-42
  arm, instantaneous    +2.87    -9.32     0.0275       67.1   150    26-42
  arm, low-pass         -7.07    -4.63     0.0083       61.1   180    26-42
  lb160 (dominated)       --     -7.61     0.0914       58.0   190    26-42
  QuarterLat (low-pass) +2.21    -3.29     0.0173       95.2   140   6.5-10.5
```

`surv%` in this table is `track2_step_timing.py`'s per-push-event survival in the PLANAR acceptance
band 0.409 <= |dv| <= 0.56. Read down that column and the ladder is monotone in latency:
**64.9 (34 ms) -> 88.0 (22.4) -> 95.2/96.2 (8.5)**. Of the new champion's survivors, **100 %**
lifted a foot and planted it, against the previous champion's 91.9-94.5 %.

**Why this run and not the four before it.** One variable against the previous champion: the
latency. Warm start `model_1250`, 2500 iterations in ONE process, seed 0, 4096 envs, and — this is
load-bearing, see the resume defect below — **`Curriculum/push_scale` verified at 1.0000 with 576
iterations at the top, exactly matching the previous champion's.** The previous champion was also
re-probed AT THE NEW LATENCY so that "the policy got better" is separated from "the test got
easier"; with the test held identical the new run wins every high-dv bin (98.4 -> 99.5 overall on
`track2_arm_lock_probe.py`'s control group).

**The lean did NOT improve and that is the finding, not a caveat.** Roll -2.48 -> -2.49 deg, i.e.
unmoved, while the arms improved 10x and survival 1.4x on the same run. This handoff's own decision
rule for the RealLat run was "if survival moves but the lean does not, the reading is wrong and the
lean needs its own explanation again". **The ARM asymmetry is latency-driven. The TORSO ROLL is
not.** Stop treating them as one phenomenon.

**AND THE TORSO ROLL IS NOT A LEAN AT ALL (2026-08-10, inference-only, no GPU).** It is the
geometric shadow of an asymmetric hip-roll SPLAY, it carries no weight, and it grows with the push
curriculum rather than with training time:

```
  iter  push_scale   roll_deg   l_hip_roll  r_hip_roll   r/l    load_share
  1300     0.464       -0.00      +47.5       -72.0      1.52     0.486
  1750     0.588       -0.51      +63.0      -124.0      1.97     0.491
  2250     0.725       -0.43      +81.6      -138.3      1.69     0.493
  3000     0.931       -1.91     +107.0      -250.8      2.34     0.493
  3749     1.000       -2.48      +72.6      -280.7      3.87     0.485
```

* **No weight moves.** `load_share` stays 0.485-0.493 (0.5 = even) at every checkpoint, and the CoM
  sits +2.03 mm to the LEFT while the torso rolls RIGHT -- they cancel. **P9's "one leg permanently
  loaded is a hardware risk" does NOT apply to this champion.** 2.03 mm of a 46 mm support
  half-width.
* **The servos deliver what is asked** (position - target: left +1.5, right -0.5 mrad), so the
  standing posture is a pure COMMAND choice, not an actuator losing to load.
* **Two more causes died.** The ROM stop: `--hip_roll_limit 0.55` reproduces the baseline DIGIT FOR
  DIGIT, and neither hip roll is near a stop when standing. The robot model: forward kinematics over
  all 36 links puts the nominal-pose world CoM at **y = -0.012 mm**, with every left/right pair
  matching to 0.0 mg and 0 inertia. The URDF has no handedness.
* **The bench actuator asymmetry was re-opened and then REFUTED the same day, at inference, with no
  training.** Four tasks differing in ONE quantity -- how good the pair of lateral actuators is --
  run on the champion unchanged, 128 envs x 6000 steps each, acceptance-band survival:

  ```
    both hip rolls WEAK  (HipRollBothRight)   82.6 %  (701/849)
    hip rolls MIRRORED   (SwapRoll)           82.7 %  (675/816)
    AS MEASURED          (RealLat)            84.6 %  (660/780)
    both hip rolls STRONG(HipRollBothLeft)    83.5 %  (694/831)
  ```

  Per-arm SE ~1.3 points, whole range 2.0 points, and **the STRONG pair scores BELOW the robot as
  measured**. A stance built to protect the weak right hip roll would have to improve when that
  joint is made strong. **The hip rolls' measured identity does not set the standing asymmetry.**
  A first pass at `--steps 1500` said the opposite (90.6 % vs 86.6 %, monotone over four dv bands)
  and did not replicate at 4.6x the events -- small-sample noise, caught by re-asking with more n.
* **Nothing concrete is left as a mechanism.** Untested candidates: the other eight leg joints'
  `FREQ_FIT` entries (`hip_roll_bench_mode` generalises to them in a few lines); `com_displacement`
  randomization; and plain PPO symmetry breaking, which nothing rules out because every run on
  record descends from `model_1250` and none has been repeated at another seed.
* **Recommendation: deploy.** Four environments spanning the entire plausible range of
  lateral-actuator quality move survival by 2 points. The asymmetry is not costing this robot
  anything a hardware change could recover. Full write-up in `TRACK2_LOG.md`, 2026-08-10.

**THE ASYMMETRY IS CONSERVED AND IT RELOCATES — this outlives every checkpoint above.** Constrain
roll and it goes to the arms and to pitch; constrain the arms as well and it comes back to roll;
constrain the arms by TIME SCALE instead and it goes to pitch (-7.07°, which is what the operator
saw). Three axes, three relocations, one session. And the control is in the last row: at 6.5-10.5 ms
**every axis is small with no arm term at all**. It is latency, and reward shaping is whack-a-mole
against it. `rew_lean_bias` is roll-ONLY by design, which is why pitch went unwatched for so long —
`track2_lean_probe.py` reports it now.

**Deployment answer for the arms: SETTLED 2026-08-10, and the operator's plan is correct.** Lock the
four arm servos at the DEFAULT pose on the robot. Measured with `scripts/track2_arm_lock_probe.py`
(three lock modes as three groups of envs inside one Isaac app, same policy, same physics, same push
distribution, binned by dv, **with a control group**), on three different policies:

```
                            free (control)   default lock   mirror lock
  prev champion @ 26-42 ms       96.6            96.7           92.4      (4149 push events)
  prev champion @ RealLat        98.4            98.0           94.9
  CHAMPION      @ RealLat        99.5            99.1           97.4
```

**Locking at default is free. No retraining, and the visible arm asymmetry disappears.** Locking
both arms MIRRORED FORWARD is consistently worse and loses most at high dv.

**A URDF CoM calculation predicted the opposite ordering and was wrong.** The 42 deg swing does
carry the whole-body CoM +3.00 mm FORWARD out of a 7.9 mm rear bias (battery, 70 g of 356 g, at
x = -28.5 mm), so on fore-aft support margin the default lock "should" have cost ~6 ms and the
mirrored pose gained it. The geometry is sound — the model reproduces the probe's measured
`arm_com_y` to 0.08 mm — but **fore-aft margin is not the binding constraint**: the pushes are
planar-random and the recovery is a LATERAL step. Written up in
`PlenTrack2StandRealLatArmLockEnvCfg`'s docstring because the arithmetic is seductive and someone
will re-derive it.

Optional `PLEN-Track2-Stand-RealLat-ArmLock-v0` trains under the lock (cfg field `arm_lock_rad`,
read with `getattr` so nothing that omits it changes meaning). It has been RUN and verified — all
three probe groups report arms at ~0 mrad including the group that applies no override — but **no
policy has been trained with it**, because the lock measured free at inference, which demotes
training under it from a fix to a refinement.

**Three assumptions broken so far, all worth carrying forward.**

* `action_scale` is **not** the reach ceiling — no `clip_actions`, no clamp in the env, and the
  trained policy commands |action| = 2.0 on a hip roll. **Re-derived 2026-08-08 and the sweep had
  been on the WRONG JOINT**: `track2_splay_probe.py`'s `HIP_ROLL` was `rb_servo_*_hip`, whose world
  axis is `[0,0,1]` — the hip YAW. Corrected, with an upright guard (a collapsed splits was scoring
  as the widest stance) and swept to |action| = 4.0: the stance the robot actually holds is
  **45.9 mm half-width → dv 0.378**, and the widest TRUE splay, both hip rolls on their ROM stops,
  is **100.0 mm → dv 0.823**. The old 0.384 was the nominal stance's number arrived at by accident,
  so **the ±0.50 push range is still correct** — above the stance it holds, below the one it could
  reach. The new information is that **2.2× of stance width is available and unused**.
* `1/ω` is **not** a cliff: the zero-latency policy plants at 130 ms against a 91 ms budget and
  survives 94 % of windows.
* The lean was **not** free. It looked like it (2.7 % of the alive stream at 12°) and it was not:
  the policy pays 43 % of alive to keep it once it has one. Cheap to never acquire, expensive to
  give up — path dependence, not physics.

**The one-line state of the project, as of 2026-08-11: the policy is DEPLOYED and the work has moved
off the GPU.** The next thing that changes the robot's behaviour is a slew limiter in `pi5_run.py`,
not a reward term and not a training run. What follows in this section is still true about the
simulation and still explains the latency numbers the deployment inherits.

**The older one-line state: the reward design is done, and LATENCY is the only lever left
that moves anything.** Stage C's capture-point objective teaches a multi-step lateral catch recovery.
Every remaining defect — the lean on any axis, the arm posture, the missed catch steps — tracks the
loop delay and not the reward set: at 6.5-10.5 ms survival in the acceptance band is **95.2 %**
against **61.1 %** at the deploy delay, same recipe, one variable.

**And the sim has been using the wrong delay.** The loop was measured on 2026-08-09 at **22.4 ms**
(sensor 9.15 + inference 2.5 + command 10.7) against the 26-42 ms (mean 34) the sim applies, because
the MCU tick, the command period and the PWM frame were summed at FULL width when each is a
half-period phasing term. `PLEN-Track2-Stand-RealLat-v0` (transport_scale 0.659 → 17.1-27.7 ms) is
the deployable condition; the dose-response puts it at ~18 % survival where the old training
condition implies 8 %. **That is nearly twice what the firmware work bought, for no hardware work.**

Dimensions are **action 16 / obs 72 / state 132**. **Every checkpoint from before 2026-07-30 is
void** — dimensions, semantics, the robot model and the joint limits have all changed since.

Committed on branch `worktree-track2`; nothing pushed. `git -C ../track1 status` is clean.

## Standing rules that have each cost a session

`PYTHONPATH=$PWD/source/PLEN_ISSAC` before anything · `python -u` for every Isaac script · no GPU
training without explicit operator go · never two Isaac apps at once · additive only (no edits to
`tasks/direct/plen_issac/` or non-`track2_*` scripts) · 4096 envs for training, 1024 hits a false
plateau · **the GUI and the operator's eyes are the verdict, never the scalars** — this has
overturned a scalar-based "pass" three times · **Isaac may hang in teardown after a Python
exception**, holding the GPU and looking identical to "still running": wrap runs in `timeout` and
grep the log for `^Traceback` before believing an exit code.

**`--max_iterations` is ADDITIVE on `--resume`, but THE PUSH CURRICULUM IS NOT (found 2026-08-10).**
The curriculum advances on `common_step_counter` (`plen_track2_env.py:515`), the ENV's counter, which
starts at zero in every new process — so **every resume drops the push back to
`push_curriculum_start` (0.45)** and needs a further `push_curriculum_iters` (2000) to climb back to
1.0. A resume shorter than 2000 iterations therefore ends BELOW where it started, and the probes,
which derive the allowed push from the CHECKPOINT NUMBER, will happily test it far above anything it
trained at. This silently destroyed one comparison before anyone noticed (a 1149-iteration resume
went 0.821 -> 0.766). **Any run that will be compared must reach the top inside a SINGLE process, and
the check is that run's own `Curriculum/push_scale`, never the checkpoint number.**

**Watchers and kill patterns must not match themselves.** `pgrep -f`/`pkill -f` on a name that
appears in your own monitor's command line kills the monitor. Test liveness with `kill -0 <pid>`.

---

## What Stage A did

Deleted, not disabled: the Walk_Forward reference table, `_sample_ref`, the residual action space,
the gait clock and its 2 obs slots, RSI, the imitation reward, the reference-deviation termination,
`rew_joint_positions`, `rew_hip_yaw`, `rew_arm_posture`, `_standing_mask` + stand deadbands, and the
whole `push_step` / recovery-forgiveness machinery. **The action is now the joint target itself**:
`target = default + action_scale * action`.

Forced consequences: `contact_state`, `swing_contact` and `feet_clearance` were clock-defined and
died with it; `stance_feet_slip` survived re-gated on **actual** contact; the two privileged slots
that held the clock's target-contact flags now carry per-foot air time, which is the only reason the
state width is still 132.

Four fixes: the push-curriculum divisor (83×, which alone invalidated all four D15 runs),
`PLEN_CFG_HIFI` (was loading the main line's old walled USD), the recovery window's unit, and both
elbows → `type="fixed"`. `entropy_coef` 0.0007 → 0.00075.

---

## The actuator model as it stands

```
policy action (16)
  → target = default + action_scale·action        0.25 rad legs / 0.15 arms
  → quantize                                       0.0043 rad  (PCA9685 pulse grid, = 0.25°)
  → zero-order hold                                zoh_period_steps 1  (firmware 100 Hz)
  → drop-out gate                                  5e-4/step, bursts of 3–7 steps
  → transport delay ring buffer                    26–42 ms per episode (bench runs pinned to 5)
  → EMA                                            α 0.6 at 1 kHz, τ ≈ 2.5 ms — OUR filter; the
                                                   robot runs the same one, it is not servo physics
  → SERVO LOOP, per joint:
        e   = cmd(t − dead) − q(t − feedback_lag)  dead 17.0–37.5 ms; feedback_lag = 0
        e   = deadzone(e, servo_error_deadband)    0.0045–0.0303 rad (0.26–1.74°)
        ref += clamp(gain·e, ±max_speed)·dt        gain 20.5–37.8; max_speed 3.90–10.02 rad/s
  → backlash PLAY operator (with memory)           0.019–0.067 rad (1.1–3.8°)
  → PhysX DCMotor                                  PD 20 / 0.05, armature 2e-5,
                                                   torque–speed line 0.19 stall / 10.47 no-load,
                                                   effort cap 0.18, derate (0.8, 1.0)
```

Overshoot is a **consequence** of the loop structure, not an assertion.

### Provenance of every number

| status | terms |
|---|---|
| **measured on this robot** | dead time & gain (`FREQ_FIT`, joint fit to the 0.3–4.0 Hz sweep) · slew cap (`LARGE_AMP_SPEED_RAD_S`) · gear lash · servo deadband · joint limits (T11) · **stall torque 0.18 N·m** (lever arm + scale, 2026-08-05, bench supply, little unit-to-unit spread) · transport delay · quantization · EMA (from the shipped firmware) |
| **derived from measurement** | `torque_derate_range` (0.8 = the voltage ratio implied by the measured 19 % rail sag) · the median cap standing in for the six uninstrumented joints |
| **datasheet** | `velocity_limit` 10.47 (0.10 s/60° @ 4.8 V) · `saturation_effort` 0.19 |
| **still an outright guess** | **`armature` (2e-5) and `joint_friction_range` — the only two left** |
| **fitted to a residual** | **none. Zero.** |

---

## Stage B result

```bash
python -u scripts/track2_actuator_gate.py --headless --num_envs 64      # reads 11
```

Gate: **11 criteria failed**, per-amplitude scale — 25 cells judged, 10 skipped for range of motion,
1 held back as too thin.

| | value |
|---|---|
| speed cells outside tolerance | 4 of 24, median abs dev **13.6 %** |
| t90 cells outside tolerance | 6 of 25, median abs dev **10.3 %** |
| speed cells where sim is faster | 9 of 24 — **the one-way bias is gone** (was 18) |
| solo gain / solo lag | **10 of 10** / 9 of 10 |
| rest quiet | 16 of 16 |

**The count is NOT comparable to any figure quoted before 2026-08-05.** The criterion was rewritten
twice: from pooled medians to per-cell (joint × amplitude), then from a flat ±20 % to
`max(20 %, that cell's own robot-side repeat scatter)`.

All eleven sit at 15–30° amplitude, both directions. 60° and 90° are clean. `r_shin_r_ankle` owns
five of them and is the worst joint in the model.

**The residual is at the reference's noise floor.** The robot's own repeat scatter is 25.9 % on
speed at 15° (10.9 % at 90°, which reproduces the bench report's pooled figure exactly). Fitting
below that is fitting bench noise — this project has been burned by exactly that twice.

### Levers tested and REJECTED — do not re-litigate

global acceleration bound · joint friction (buys small-amplitude speed, costs `t90` twice as fast) ·
torque scaling (`--effort_scale` 1.0 → 0.2 changes nothing; the hung gate structurally cannot load
the joint) · **second-order servo loop** (rejected from the frequency sweep: 9 of 10 joints improve
0 %, their fits come back overdamped, ζ 2.45–3.00) · the bench's own 50 Hz command rate · servo
deadband ×1.5/×2.0 · gear lash ×1.5 · per-joint gain from the step alone (trades speed for lag,
total unchanged) · enlarging deadband or lash to chase the P9 shortfall

### What actually worked, in order

1. **Per-amplitude criterion** — the pooled medians compared two different amplitude mixtures
2. **Large-amplitude slew cap** — a cap must be fitted where it binds, not averaged with amplitudes
   where it never does
3. **`FEEDBACK_LAG_SCALE = 0`** — the fitted lag double-counted the loop's own first-order phase, and
   survived the criterion only because its "arrive early" effect cancelled the excess
4. **`FREQ_FIT`** — gain *and* per-joint dead time from one joint fit; the pure delay is 17–37.5 ms,
   not the uniform 38.6 that was in use, and that false delay was what forced the gain high
5. **Scatter-scaled tolerance** — stop returning verdicts the reference cannot support

---

## The habit that found four separate defects

**Before treating a residual as a model error, ask whether the two numbers being compared are the
same measurement.** Four times this session they were not, and each looked exactly like "the model
is wrong":

1. Sim and robot `t90` medians pooled over **different amplitude sets** (range of motion silently
   dropped 60/90° on six joints)
2. `loaded_speed` was a **median across amplitudes** applied as a hard slew cap
3. `feedback_lag_s` **double-counted** the loop's own phase
4. A flat ±20 % band **narrower than the reference's own repeat scatter** at 15°

Stage C carries the same hazard everywhere a reward term meets a threshold.

---

## Open against the real robot — needs hands, cannot be done from here

**P9 (2026-08-05) established that the steady-state shortfall is TORQUE**, and that it is
**1.68–1.95× worse weight-bearing than hung**. The gate hangs the robot, so everything Stage B
validated is the *easier* posture; a standing or catch-step task is the harder one. Quantitatively:
a leg joint stalls when the supported CoM is **43–51 mm** from its axis, and the leg is **133 mm**
long. Budget for the servos being marginal, not comfortable.

### Bench work still worth doing, in value order

1. **P9 on the other eight channels** — only CH5 and CH8 were run.
2. **A 15°-only step sweep with many more repeats** than the current 8–16. The only measurement that
   could move the remaining residual — but do it **only if Stage C or D proves sensitive to
   small-amplitude fidelity**. There is no evidence yet that it is.
3. **Hand-measure the mechanical stops** on the joints whose measured travel exceeds their URDF
   range, then re-run the conversion in `TRACK2_PLAN.md` §2:

   | joint | URDF total range | robot pos span | over by |
   |---|---|---|---|
   | `l_knee_l_shin` | 1.200 | **1.641** | **+0.441 rad (137 %)** |
   | `l_ankle_l_foot` | 1.200 | 1.358 | +0.158 (113 %) |
   | `r_knee_r_shin` | 1.200 | 1.284 | +0.084 (107 %) |

   Several joints are also **badly asymmetric about the default pose**, halving the usable symmetric
   swing — `r_knee_r_shin` and `l_knee_l_shin` allow 0.600 rad against robot command spans of 1.001
   and 1.132. Both knees and the left foot roll are exactly the joints a lateral catch-step needs.
   The hip roll was fixed this way already (one-sided 0.15 rad → symmetric ±0.55) and that single
   wall had pinned `lateral_step_m` at 0.009–0.015 m across four training runs.

### Hardware hazards

* ~~**The PCA9685's logic supply is on the SERVO rail**~~ — **FIXED, and this entry was STALE.
  Corrected by the operator 2026-08-11.** The module no longer takes its logic supply from the servo
  rail. It is left here struck through rather than deleted because the old text was quoted as live
  fact hours after the repair and a whole hypothesis was built on it: with the bridge gone, "servo
  current surge sags the rail and upsets the I2C devices" has lost its premise and must not be
  re-proposed without re-measuring. **If you are about to cite a hardware hazard from this file, ask
  the operator whether it is still true.**
* **`arduino-app-cli app start` recreates the container**, silently discarding calibration written to
  the container HOME. App running ≠ calibration survived — check `restored N calibrated channels`
  or `/api/fit?ch=5`.

---

## Files this work owns

```
TRACK2_PLAN.md              runbook. Stage A DONE, Stage B CLOSED
TRACK2_LOG.md               dated journal — every experiment, including the rejected ones
TRACK2_SIM2REAL.md          measured robot data (kept at the root deliberately)
deploy/plen_track2_champion/   THE DEPLOYMENT BUNDLE (2026-08-10). `pi5_run.py` is named for
                            Track 1's file on purpose — the board app hardcodes the name. README
                            explains the swap, the clamp and the offline self-tests.
                            **`deploy/` is UNTRACKED on this branch**, so it dies with the worktree.
                            Archived to `logs/stages/2026-08-10_track2_deploy_bundle/` (outside the
                            worktree, with the standing `obsrec` capture) for exactly that reason
scripts/track2_export_deploy.py   freezes the contract from the LIVE env and proves the ONNX
                            reproduces the PyTorch policy on real observations
NEXT_AGENT_PROMPT.md        the Stage C brief, paste-ready
PROMPT_MOTOR_DATA.md        bench-capture briefs, including P9
source/.../plen_track2/
  bench_sysid.py            all measured tables + FREQ_FIT, CELL_SCATTER, P9_SHORTFALL_DEG
  actuators_hifi.py         servo loop, play-operator backlash, drop-out, MG90S parameters
  capture_point.py          Stage C objective. PURE TORCH, no Isaac imports, so the gate needs none
  plen_track2_env.py        the purge, the servo chain, the IMU model, r_capture_point
  plen_track2_env_cfg.py    16/72/132, IMU model fields, curriculum divisor fix, Stage C weights
  assets_track2.py          PLEN_CFG_HIFI, DCMotor actuator groups
scripts/
  track2_smoke.py               Stage A gate — 99 checks
  track2_actuator_gate.py       Stage B gate, policy-free, plus every experiment flag
  track2_capture_point_gate.py  Stage C gate — 28 checks with no simulator, 35 with `--isaac`
  track2_bench_table.py         re-derives the frozen tables from their sources, no Isaac needed
  track2_residual_ab_probe.py   joint_stats / pin_air / hip_roll_limit
  track2_push_recovery_probe.py Stage D acceptance probe (its D15 baselines are VOID)
  track2_play_stand.py          GUI a Stage D checkpoint with the push PINNED. play.py resets the
                                curriculum to 0.3 and shows a robot with nothing to recover from;
                                this derives the ceiling from the checkpoint and enforces the D15 rule
  track2_stance_diag.py         what posture did the policy actually learn — stance, support
                                polygon (modelled vs really touching), foot tilt on BOTH axes,
                                contact force, xi during push windows
  track2_splay_probe.py         policy-free bound on stance width => `dv_stand` / `dv_step`.
                                CLOSED CHAIN: answers "can a standing robot push its feet apart",
                                NOT "can it walk itself to a wider stance" — do not confuse them.
                                REWRITTEN 2026-08-08: hip roll / hip yaw / ankle roll, symmetric AND
                                antisymmetric (the hip rolls are parallel, so a splay needs opposite
                                signs), to |action| 4.0, with `--min_base_height` / `--max_tilt_deg`
                                so a fallen robot cannot score as a wide stance. Its SYMMETRIC-mode
                                rows are still physically impossible and are not used
  track2_step_timing.py         `lateral_step_m`, plant timing and dist(xi,S), per PUSH EVENT.
                                Debounces the sole-edge bounce (≥40 ms of air = a step) and
                                excludes events whose episode died — a falling robot fakes all of it
  track2_lean_probe.py          the standing lean: base roll, CoM offset, per-leg load, hip-roll
                                command vs position vs ROM stop. `--nominal` is the policy-free
                                control that says whether a lean is the POLICY's or the MODEL's
  track2_height_probe.py        policy-free ceiling on CoM height => the real value of "stand taller"
  track2_symmetry_probe.py      is the robot mirror-symmetric in the frame the POLICY sees? Sensor
                                symmetry, action symmetry, the pinned kinematic mirror test, and
                                the arithmetic cost of a lean. This is where the hip rolls were
                                found to be PARALLEL rather than mirrored. Section E (new) does the
                                same for the ARMS and is what fixes `ARM_MIRROR_PAIRS`' sign
  track2_lean_probe.py          also prints the two arm scalars the reward terms charge (deviation
                                and mirror MISMATCH), so probe and training telemetry are the same
                                measurement
```

## The reward set as of 2026-08-08 (evening)

Three terms have been added since Stage C. All are additive and all default to 0.0 in
`PlenTrack2EnvCfg`, so no checkpoint trained before today changes meaning.

```
rew_lean_bias         -80.0   DEFAULT for the STAND FAMILY as of 2026-08-08   lean_bias_tau_s = 2.0
rew_arm_symmetry        0.0   sum over ARM_MIRROR_PAIRS of (q_r + s*q_l)^2, s = +1 (measured)
rew_arm_default_pose    0.0   sum (q_arm - default)^2 -- SCREENED AND LOST, kept for the record
```

`rew_lean_bias = -80` is now the default in `PlenTrack2StandEnvCfg` only; `PlenTrack2EnvCfg` keeps
0.0 so `PLEN-Track2-Flat-*` is untouched. `rew_arm_symmetry` stays at 0.0 until the operator's GUI
verdict picks a champion.

**The arm mirror sign is MEASURED, not assumed.** `ARM_MIRROR_PAIRS` says a symmetric arm pose is
`q_r = -q_l` for both pairs. `track2_symmetry_probe.py` section E proves it with the base pinned:
`torso_r_shoulder +0.15` and `torso_l_shoulder -0.15` move their hands identically (0.16 mm error)
while the same-signed pair is 20.54 mm apart. Get that sign wrong and the term rewards the pose it
exists to remove. This is the OPPOSITE of the hip rolls, which are parallel.

It penalises the SQUARE of a 2-second low-pass of the lateral gravity component — the standing lean
pays in full, a 0.3 s recovery roll pays ~2 %, ratio ~45x. Roll only; pitch is untouched because a
forward lean is how a biped accelerates into a step.

**Do not reach for `rew_base_rotation` instead.** It is instantaneous, and a catch step IS a roll:
measured, -60 straightens the robot to -0.64 deg and halves survival (50.9 -> 24.8 %) while the step
collapses 11.7 -> 3.8 mm and the plant slides 185 -> 290 ms. Cured symptom, dead patient.

**The term must be present FROM THE START.** Applied to an already-leaning checkpoint it barely
works (-80 moves -12.0 -> -9.6 deg in 400 iterations); applied from `model_1250` the lean never
develops at all.

Stage D gym ids: `PLEN-Track2-Stand-v0` (deployable), plus four ABLATIONS that are **not deployable**
— `-NoLat-` (transport 0), `-HalfLat-` (halved), `-QuarterLat-` (6.5–10.5 ms, for the latency knee)
and `-SwapRoll-` (the two hip rolls trade measured identity: gain, dead time, slew cap, deadband,
lash). The latency three tell you what latency costs; a policy trained in them has been told the
robot answers faster than it does. `-SwapRoll-` tells you the lean's handedness and nothing else.

`real_urdf/plen_real.urdf` (elbows fixed, hip-roll ±0.55, well-formed XML since 2026-08-06) is at
`source/PLEN_ISSAC/real_urdf/`, **not** under `plen_track2/` as this list used to say.

`usd_real/*.usd` is gitignored on purpose — it is generated from `plen_real.urdf`, which is tracked.
Regenerate with the conversion command in `TRACK2_PLAN.md` §2.

## Gate flags

`--dump_step` · `--dump_step_amp` · `--speed_pooled` · `--servo_accel` · `--effort_scale` ·
`--joint_friction` · `--fb_lag_scale` · `--gain_from_step` · `--no_freq_fit` · `--deadband_scale` ·
`--zoh_period` · `--backlash_scale` · `--rom_limits` · `--rig_latency` · `--uniform_dead_time` ·
`--uniform_servo_deadband` · `--fb_lag_at_solo_hz` · `--servo_gain` · `--gain_sweep` · `--lag_sweep` ·
`--solo_hz` · `--skip_hf` · `--randomized` · `--gui` · `--step_hold_s`

Every experiment in `TRACK2_LOG.md` is reproducible in one command because of these. Keep the
property: **add a flag, do not edit a constant, and change what ships only when the measurement says
to.**

## Before reporting anything done

```bash
python -u scripts/track2_bench_table.py
python -u scripts/track2_smoke.py --build          # then again with --hifi
python -u scripts/track2_actuator_gate.py --headless --num_envs 64      # must read 11
python -u scripts/track2_capture_point_gate.py --isaac --num_envs 64    # must read 35/35
git status --short -- source/PLEN_ISSAC/PLEN_ISSAC/tasks/direct/plen_issac   # must be empty
```

## What Stage C settled, and what it handed to Stage D

The reward set is the proposal's §四.4 minus `feet_air_time` (a 0.12 s catch step scores negative
against a 0.2 s threshold) plus the capture-point objective. **`rew_capture_point = -40.0` is
anchored, not chosen**: alive is +4.0/s, so the penalty is 24 % of alive at `dist` 0.024 m and equal
to alive at 0.100 m. Full derivation in `TRACK2_LOG.md` 2026-08-06.

**Three things Stage D inherits, in priority order:**

1. **The actuation budget does not close, and dv is the wrong knob.** Measured `h` = 0.1450 m (the
   CoM, not `base_height_target`'s 0.16), so 1/ω = **121.6 ms**. Every catch step from dv 0.10 to
   0.30 is ≤16°, so all land in the same 15° t90 cell: a fixed **125.0 ms** floor that shrinking dv
   does not move. **Latency is the lever** — transport (the UART tail) and servo dead time. See
   `TRACK2_PLAN.md` §Stage D; both the old plan table and the Stage C brief's replacement for it
   were wrong, in opposite directions.
2. **Two proposal divergences whose justification is a WALKING justification.** The command kernel
   is `exp(-50 e²)` where the proposal says `exp(-1000 e²)`, and base posture is −2.5 where the
   proposal says −5.0. Both were re-derived by the main line for reasons that a zero-command
   standing task voids. Neither was changed — no measurement settles them — but the kernel is now
   `cfg.lin_vel_tracking_sharpness`, so both A/Bs are one number. **First two Stage D axes.**
3. **RND carries the exploration load alone.** Weight 0.3. Change it **alone**, never in the same
   run as a reward-set change.
