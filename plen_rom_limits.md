# PLEN 16 軸旋轉行程實測（T11）

- 產生時間：2026-07-29T17:30:55
- 方法：T11 range-of-motion app (deploy/unoq_bringup/t11_rom_app), commanded-angle method -- no potentiometer, no ADC fit
- 機械原點：2026-07-25 (post wiper surgery); mirrors DEFAULT_DEG in sketch.ino
- URDF 比對基準：source/PLEN_ISSAC/urdf/plen.urdf @ e43af06
- 安全餘裕：0.05 rad（沿用 TRACK2_SIM2REAL.md (1e) 對髖翻滾的取法）
- 完成量測：16 / 16 軸

換算：`rad = (commanded_deg - default_deg) * sign * pi/180`。
十六路的 `rad_per_deg` 都是 pi/180（直接驅動，無連桿比），所以這個換算是精確的，
不像 T9 電位器路徑要靠 ADC 擬合外插 —— 那正是 TRACK2_SIM2REAL.md (1d) 只能採信十路中
兩路的原因。

## 建議的 URDF 極限

| URDF joint | CH | 現行 | 實測行程 | 建議 | URDF 偏緊（下／上） |
|---|---|---|---|---|---|
| `rb_servo_r_hip` | 0 | -1.57 .. 1.57 | -1.31 .. 0.96 | **-1.26 .. 0.91** | 0.00 / 0.00 |
| `r_hip_r_thigh` | 1 | -0.15 .. 1.50 | -0.52 .. 0.44 | **-0.47 .. 0.39** | 0.32 / 0.00 |
| `r_thigh_r_knee` | 2 | -0.95 .. 0.75 | -1.05 .. 0.87 | **-1.00 .. 0.82** | 0.05 / 0.07 |
| `r_knee_r_shin` | 3 | -0.90 .. 0.30 | -2.18 .. 0.70 | **-1.57 .. 0.65** | 0.67 / 0.35 ⚠脈寬到底 |
| `r_shin_r_ankle` | 4 | -0.95 .. 1.20 | -1.31 .. 0.79 | **-1.26 .. 0.74** | 0.31 / 0.00 ⚠脈寬到底 |
| `r_ankle_r_foot` | 5 | -0.80 .. 0.40 | -1.87 .. 0.49 | **-1.57 .. 0.44** | 0.77 / 0.04 ⚠脈寬到底 |
| `lb_servo_l_hip` | 6 | -1.57 .. 1.57 | -0.52 .. 1.83 | **-0.47 .. 1.57** | 0.00 / 0.00 |
| `l_hip_l_thigh` | 7 | -1.50 .. 0.15 | -0.44 .. 0.70 | **-0.39 .. 0.65** | 0.00 / 0.50 |
| `l_thigh_l_knee` | 8 | -0.75 .. 0.95 | -1.40 .. 1.40 | **-1.35 .. 1.35** | 0.60 / 0.40 ⚠脈寬到底 |
| `l_knee_l_shin` | 9 | -0.30 .. 0.90 | -0.73 .. 1.62 | **-0.68 .. 1.57** | 0.38 / 0.67 |
| `l_shin_l_ankle` | 10 | -1.20 .. 0.95 | -1.22 .. 0.79 | **-1.17 .. 0.74** | 0.00 / 0.00 |
| `l_ankle_l_foot` | 11 | -0.40 .. 0.80 | -0.52 .. 1.48 | **-0.47 .. 1.43** | 0.07 / 0.63 ⚠脈寬到底 |
| `torso_r_shoulder` | 12 | -1.57 .. 1.57 | -1.47 .. 1.68 | **-1.42 .. 1.57** | 0.00 / 0.00 ⚠脈寬到底 ⚠sign 未驗 |
| `torso_l_shoulder` | 13 | -1.57 .. 1.57 | -1.83 .. 1.31 | **-1.57 .. 1.26** | 0.00 / 0.00 ⚠脈寬到底 ⚠sign 未驗 |
| `r_shoulder_rs_servo` | 14 | -0.15 .. 1.57 | -0.17 .. 2.97 | **-0.12 .. 1.57** | 0.00 / 0.00 ⚠脈寬到底 ⚠sign 未驗 |
| `l_shoulder_ls_servo` | 15 | -1.57 .. 0.15 | -2.88 .. 0.09 | **-1.57 .. 0.04** | 0.00 / 0.00 ⚠sign 未驗 |

「URDF 偏緊」是現行極限比建議值少掉的行程，單位 rad，0 表示該側不需放寬。

## 路徑 B：改 URDF（`source/PLEN_ISSAC/urdf/plen.urdf`），然後重轉 USD

```xml
<!-- r_hip_r_thigh  (CH1 右髖翻滾) -->
- <limit effort="0.15" lower="-0.15" upper="1.5" velocity="8"/>
+ <limit effort="0.15" lower="-0.4736" upper="0.3863" velocity="8"/>
<!-- r_thigh_r_knee  (CH2 右髖俯仰) -->
- <limit effort="0.15" lower="-0.95" upper="0.75" velocity="8"/>
+ <limit effort="0.15" lower="-0.9972" upper="0.8227" velocity="8"/>
<!-- r_knee_r_shin  (CH3 右膝) -->
- <limit effort="0.15" lower="-0.9" upper="0.3" velocity="8"/>
+ <limit effort="0.15" lower="-1.5708" upper="0.6481" velocity="8"/>
<!-- r_shin_r_ankle  (CH4 右踝俯仰) -->
- <limit effort="0.15" lower="-0.95" upper="1.2" velocity="8"/>
+ <limit effort="0.15" lower="-1.259" upper="0.7354" velocity="8"/>
<!-- r_ankle_r_foot  (CH5 右踝翻滾) -->
- <limit effort="0.15" lower="-0.8" upper="0.4" velocity="8"/>
+ <limit effort="0.15" lower="-1.5708" upper="0.4387" velocity="8"/>
<!-- l_hip_l_thigh  (CH7 左髖翻滾) -->
- <limit effort="0.15" lower="-1.5" upper="0.15" velocity="8"/>
+ <limit effort="0.15" lower="-0.3863" upper="0.6481" velocity="8"/>
<!-- l_thigh_l_knee  (CH8 左髖俯仰) -->
- <limit effort="0.15" lower="-0.75" upper="0.95" velocity="8"/>
+ <limit effort="0.15" lower="-1.3463" upper="1.3463" velocity="8"/>
<!-- l_knee_l_shin  (CH9 左膝) -->
- <limit effort="0.15" lower="-0.3" upper="0.9" velocity="8"/>
+ <limit effort="0.15" lower="-0.683" upper="1.5708" velocity="8"/>
<!-- l_ankle_l_foot  (CH11 左踝翻滾) -->
- <limit effort="0.15" lower="-0.4" upper="0.8" velocity="8"/>
+ <limit effort="0.15" lower="-0.4736" upper="1.4335" velocity="8"/>
```

改完跑 `scripts/tools/convert_urdf.py` 重轉 USD —— 模擬載入的是 `usd/plen/plen.usd`，
只改 URDF 不重轉不會生效。

## 路徑 A：執行期覆寫（不必重轉 USD，先用這條驗證）

在 `_setup_scene()` 之後：

```python
_names = [
    "r_hip_r_thigh",
    "r_thigh_r_knee",
    "r_knee_r_shin",
    "r_shin_r_ankle",
    "r_ankle_r_foot",
    "l_hip_l_thigh",
    "l_thigh_l_knee",
    "l_knee_l_shin",
    "l_ankle_l_foot",
]
_lims = torch.tensor([
    [-0.4736, 0.3863],   # 右髖翻滾
    [-0.9972, 0.8227],   # 右髖俯仰
    [-1.5708, 0.6481],   # 右膝
    [-1.259, 0.7354],   # 右踝俯仰
    [-1.5708, 0.4387],   # 右踝翻滾
    [-0.3863, 0.6481],   # 左髖翻滾
    [-1.3463, 1.3463],   # 左髖俯仰
    [-0.683, 1.5708],   # 左膝
    [-0.4736, 1.4335],   # 左踝翻滾
], device=self.device)
_ids, _found = self.robot.find_joints(_names)
# find_joints() 不保證回傳查詢順序，逐關節值不同時務必用回傳的名稱對號。
_order = [_names.index(n) for n in _found]
self.robot.write_joint_position_limit_to_sim(_lims[_order], joint_ids=_ids)
```

## 注意事項

- These are MECHANICAL TRAVEL limits (servo stop + linkage), not a recommended usage range. TRACK2_SIM2REAL.md (1d) makes the same point about the hand-push survey.
- The joint was driven to its stop by the motor, not pushed by hand. A mark taken while the servo was still straining reads wider than the true stop.
- suggested_rad is measured_rad shrunk by margin_rad and intersected with the command path's own clamps (MCU +-90 deg, host clip_rad 1.6).
- clipped_by_pulse_range = the mark sits at 0 or 180 deg, i.e. the 600-2400 us pulse window ran out before the mechanism did. That channel's travel is a LOWER BOUND.
- CH12-15 (arms): the channel->URDF-joint map and the sign are by inspection, never verified on the robot (TRACK2_PLAN.md's arm task). sign_verified says so per channel; a wrong sign swaps which end is lower and which is upper.
- The two elbows are revolute in the URDF but have no servo, so nothing here constrains them.
- Every number is a difference against default_deg. If the mechanical origins moved, re-measure them with T7 before believing this file.

沒有舵機、本表量不到的 URDF 關節：
- `re_servo_r_elbow`（現行 -0.2 .. 0.35）
- `le_servo_l_elbow`（現行 -0.35 .. 0.2）

## 原始資料

| CH | 關節 | default° | sign | LO° | HI° | 備註 |
|---|---|---|---|---|---|---|
| 0 | 右髖偏航 | 85 | -1 | 30 | 160 |  |
| 1 | 右髖翻滾 | 60 | +1 | 30 | 85 |  |
| 2 | 右髖俯仰 | 95 | +1 | 35 | 145 |  |
| 3 | 右膝 | 125 | +1 | 0 | 165 |  |
| 4 | 右踝俯仰 | 135 | +1 | 60 | 180 |  |
| 5 | 右踝翻滾 | 107 | +1 | 0 | 135 |  |
| 6 | 左髖偏航 | 110 | -1 | 5 | 140 |  |
| 7 | 左髖翻滾 | 75 | +1 | 50 | 115 |  |
| 8 | 左髖俯仰 | 100 | +1 | 20 | 180 |  |
| 9 | 左膝 | 67 | +1 | 25 | 160 |  |
| 10 | 左踝俯仰 | 115 | +1 | 45 | 160 |  |
| 11 | 左踝翻滾 | 95 | +1 | 65 | 180 |  |
| 12 | 右肩伸展 前後擺 | 84 | +1 | 0 | 180 |  |
| 13 | 左肩伸展 前後擺 | 105 | +1 | 0 | 180 |  |
| 14 | 右臂上下平舉 | 10 | +1 | 0 | 180 |  |
| 15 | 左臂上下平舉 | 165 | +1 | 170 | 0 |  |
