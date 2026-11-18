# 論文骨架 — 每一節對應到哪份原始資料

> 目標場地：ICRA / IROS / CoRL / Humanoids **workshop**（4–6 頁），或 arXiv preprint。
> 定位：**測量與系統研究**，不是方法創新。所有數字都有出處，出處寫在每節末。

---

## 定位（這件事決定一切）

**不能寫**：「我們提出一個新框架」
→ Teacher-Student、TCN、RND、actuator network 全是既有方法（Lee / Kumar / Hwangbo / Burda / Katayama）。
reviewer 三行就打回。

**要寫**：「我們**量**了一件沒人量過的事」
→ sim2real 文獻幾乎都用 $200–2000 的致動器。**MG90S 一顆 $2，沒人系統性量過它在 RL 迴路裡的行為。**

**論文的一句話**：
> 我們把一台 12 自由度、3D 列印、用 $2 舵機的人形機器人整條 sim2real 管線走完，
> 並逐項報告標準假設在哪裡失效、失效多少、以及哪些「模型誤差」其實是量測誤差。

---

## 章節與資料對應

| § | 標題 | 主要內容 | 資料來源 |
|---|---|---|---|
| I | Introduction | 動機、貢獻清單（5 條） | — |
| II | Related Work | 特權學習、actuator net、低成本平台；**明講我們不提新方法** | 既有引用 |
| III | Platform | PLEN2 改型、PETG 356 g、12×MG90S、3×MPU-6050、10/12 電位器、UNO Q | `HARDWARE_UNOQ.md`, URDF |
| IV | Learning pipeline | 三階段、obs 62/114/50×62、action 12、4096 envs、100 Hz、DR 清單 | `plen_issac_env_cfg.py` |
| **V** | **Bench characterization** ⭐ | 逐關節 dead time / loaded speed / backlash / t10 / t90；**異質性是固定的** | `TRACK2_SIM2REAL.md` §1b, `plen_pot_calibration.json` |
| **VI** | **Where assumptions break** ⭐ | A 扭矩非死區(P9)｜B 延遲｜C wiper 耦合｜D 觀測分布 | `plen_p9_report.md`, `TRACK2_LOG.md` 2493–2545, `TRACK2_HANDOFF.md` 2026-08-12 |
| **VII** | **Ablations** ⭐ | 關節回授不可替代｜背隙/速度不是風險｜延遲劑量反應｜劣化會疊加 | `no_encoder_ablation.py`, `backlash_sweep.py`, `delay_sweep.py` |
| **VIII** | **Zero-fitted-parameter actuator model** ⭐ | 參數表+出處、gate 11/25、殘差在雜訊底、被否決的槓桿 | `TRACK2_HANDOFF.md` §Stage B result, `TRACK2_LOG.md` 2061–2080 |
| IX | Hardware results | ONNX 量化、p95 1.909 ms、0/30000、fp16 反而慢、I2C 是全部勝負、懸空走行 1.57 vs 1.58 s | `quantization_report.json`, track1 `HANDOFF.md` |
| X | Negative results & lessons | 四個假的模型誤差、GUI vs scalar、量測延遲重訓 64.9→88.0 | `TRACK2_HANDOFF.md` §The habit |
| XI | Limitations | **從未落地站立**、扭矩邊際、8/18 開迴路 | 誠實寫 |
| XII | Conclusion | — | — |

---

## 五條貢獻（Intro 用，也是 abstract 的骨幹）

1. **十顆 MG90S 的逐關節台架系統識別**，並指出關節間差異是**固定的個體特徵**（死時間 2.4×、速度 2.1×、背隙 2.6×），而非隨機 —— 這使 per-episode 的域隨機化在**結構上**無法涵蓋。
2. **穩態誤差歸因於扭矩不足而非死區**，以三假設互斥設計 + 342 筆軌跡完成，兩個競爭假設被證偽；並給出扭矩預算：$133$ mm 腿在 CoM 偏移 **43–51 mm** 時關節失速。
3. **一個零擬合參數的致動器模型** —— 每個值都是量的。仍有 11/25 判準未過，但殘差落在台架自身重複量測散度（15° 時 25.9%）之內。
4. **消融**：關節回授無法以命令替代（倒退走、跌倒率 ~150×）；背隙與速度在實測範圍內**不是**風險；延遲在 50–70 ms 之間崩潰。
5. **邊緣部署實測**：ONNX 四變體、p95 1.909 ms、5 分鐘 0/30000 逾時；**fp16 在無 `asimdhp` 的核心上比 fp32 慢** —— 通用建議在此反轉。

---

## 圖表清單

| # | 內容 | 有素材？ |
|---|---|---|
| Fig.1 | **實體機器人照片** | 🔴 **缺** |
| Fig.2 | 三階段學習流程圖 | 🟡 要畫 |
| Fig.3 | 台架系統識別：逐關節 dead time / speed / backlash 散點 | ✅ `plen_pot_calibration.json` |
| Fig.4 | P9 穩態落差 vs 幅度，懸空 vs 承重 | ✅ `plen_p9_report.md` |
| Fig.5 | 延遲劑量反應（跌倒率 vs 延遲，標出 50–70 ms 崖） | ✅ HANDOFF 表 |
| Fig.6 | 懸空走行：實機 vs 模擬關節軌跡 | 🟡 有數據，要畫 |
| Tab.I | 硬體規格 / BOM | ✅ |
| Tab.II | 台架系統識別全表（10 關節 × 5 欄） | ✅ |
| Tab.III | 模擬假設 vs 實測 | ✅ |
| Tab.IV | 致動器模型參數與出處 | ✅ |
| Tab.V | ONNX 變體 | ✅ |

---

## 不要放進論文的東西

- 專案管理細節（worktree、checkpoint 策展規則）
- 逐日流水帳
- 韌體踩坑（systemd drop-in、MessagePack 整數編碼）→ 這些是好工程，不是研究貢獻
- 任何 GUI 主觀判定當作**主要**證據（可當輔助，要標明是操作者目視）
